// CPU backend: executes the shared plan (NDHWC, padded channels, lifetime-shared slots) with rayon.
// The oracle for the GPU backends and the fallback without one.
use crate::par::chunks_mut_enumerate;
use crate::plan::{pack_bias, pack_weights, to_channels_last, Plan, Step};
use crate::shiva::{Act, Model, Op};

pub struct Session {
    plan: Plan,
    slots: Vec<Vec<f32>>,
    weights: Vec<(Vec<f32>, Vec<f32>)>,
}

fn act(a: Act, v: f32) -> f32 {
    match a {
        Act::None => v,
        Act::Swish => v / (1.0 + exp(-v)),
        Act::Sigmoid => 1.0 / (1.0 + exp(-v)),
    }
}

/// expf without a library call, so activation loops vectorize: Cephes' range reduction and
/// polynomial (≤ 1.1 ulp on the clamped range), 2^n from the exponent bits. aarch64 only: the
/// x86-64 baseline has no FMA, so `mul_add` would itself be a library call.
#[inline(always)]
fn exp(x: f32) -> f32 {
    if !cfg!(target_arch = "aarch64") {
        return x.exp();
    }
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = n.mul_add(-0.693_359_4, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let mut p = 1.987_569_1e-4_f32;
    for c in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        0.166_666_65,
        0.5,
    ] {
        p = p.mul_add(r, c);
    }
    let e = (p * r).mul_add(r, r) + 1.0;
    e * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// `out[r][c] = Σ_k a[k][r] · b[k][c]` for one block: `a` is depth × ROWS, `b` depth × cols.
fn matmul(a: &[f32], b: &[f32], out: &mut [f32], rows: usize, cols: usize, depth: usize) {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA were detected at run time.
        unsafe { tiles_avx2(a, b, out, rows, cols, depth) };
        return;
    }
    // Padded channel counts are multiples of 4, and of 8 above 4.
    if cols.is_multiple_of(8) {
        tiles::<8>(a, b, out, rows, cols, depth)
    } else {
        tiles::<4>(a, b, out, rows, cols, depth)
    }
}

/// Haswell (2013) and later: the x86-64 baseline is SSE2 without FMA, so the same tiles are also
/// compiled for AVX2 + FMA and chosen at run time; one binary serves every x86-64.
#[cfg(target_arch = "x86_64")]
fn avx2_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn tiles_avx2(a: &[f32], b: &[f32], out: &mut [f32], rows: usize, cols: usize, depth: usize) {
    if cols.is_multiple_of(8) {
        tiles_impl::<8, true>(a, b, out, rows, cols, depth)
    } else {
        tiles_impl::<4, true>(a, b, out, rows, cols, depth)
    }
}

/// Register tiles of 8 rows × C columns, which the compiler keeps in vector registers (NEON, SSE/AVX).
fn tiles<const C: usize>(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    depth: usize,
) {
    tiles_impl::<C, false>(a, b, out, rows, cols, depth)
}

/// `FUSED`: the caller is compiled with FMA, so `mul_add` is one instruction.
#[inline(always)]
fn tiles_impl<const C: usize, const FUSED: bool>(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    depth: usize,
) {
    const R: usize = 8;
    for r0 in (0..rows).step_by(R) {
        for c0 in (0..cols).step_by(C) {
            let mut acc = [[0f32; C]; R];
            for k in 0..depth {
                let x: &[f32; R] = a[k * ROWS + r0..][..R].try_into().unwrap();
                let w: &[f32; C] = b[k * cols + c0..][..C].try_into().unwrap();
                for (acc, &x) in acc.iter_mut().zip(x) {
                    for (acc, &w) in acc.iter_mut().zip(w) {
                        *acc = madd::<FUSED>(x, w, *acc);
                    }
                }
            }
            for (r, acc) in acc.iter().enumerate().take(rows - r0) {
                out[(r0 + r) * cols + c0..][..C].copy_from_slice(acc);
            }
        }
    }
}

/// Fused on aarch64, where FMA is baseline, and in FMA-enabled callers; elsewhere `mul_add` may be
/// a slow library call.
#[inline(always)]
fn madd<const FUSED: bool>(x: f32, w: f32, acc: f32) -> f32 {
    if FUSED || cfg!(target_arch = "aarch64") {
        x.mul_add(w, acc)
    } else {
        acc + x * w
    }
}

/// Positions per block: each block is packed (im2col) once and multiplied by the weights.
const ROWS: usize = 64;

/// Bias, residual and activation of `out` (positions × pout) from its sums.
fn finish(step: &Step, sums: &[f32], b: &[f32], residual: Option<&[f32]>, out: &mut [f32]) {
    let pout = step.shape.padded;
    if step.in_place {
        for (acc, sum) in out.chunks_mut(pout).zip(sums.chunks(pout)) {
            for ((a, &v), &bias) in acc.iter_mut().zip(sum).zip(b) {
                *a += v + bias;
            }
        }
    } else {
        for (acc, sum) in out.chunks_mut(pout).zip(sums.chunks(pout)) {
            for ((a, &v), &bias) in acc.iter_mut().zip(sum).zip(b) {
                *a = v + bias;
            }
        }
    }
    if let Some(r) = residual {
        for (a, &v) in out.iter_mut().zip(r) {
            *a += v;
        }
    }
    match step.node.act {
        Act::None => {}
        Act::Swish => out.iter_mut().for_each(|a| *a = act(Act::Swish, *a)),
        Act::Sigmoid => out.iter_mut().for_each(|a| *a = act(Act::Sigmoid, *a)),
    }
}

/// SME: one kernel call per output row (per x parity if transposed), loading x runs directly from
/// channel-planar copies of the input slices instead of packing 27 copies of every input. Same tap order and products as
/// `conv_impl`, minus its zero terms. Tasks take a few output slices and transpose each input
/// slice they need once.
#[cfg(all(feature = "sme", target_os = "macos", target_arch = "aarch64"))]
fn conv_rows(
    step: &Step,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    residual: Option<&[f32]>,
    out: &mut [f32],
) {
    use crate::sme::{conv_row, Tap};
    let n = &step.node;
    let [_, ih, iw] = step.inputs[0].dims;
    let [d, h, wd] = step.shape.dims;
    let (pin, pout, k, cin) = (step.inputs[0].padded, step.shape.padded, n.k, n.cin);
    let transposed = n.op == Op::ConvT;
    let stride = match n.op {
        Op::Conv { stride } => stride,
        _ => 1,
    };
    let dims = step.inputs[0].dims;
    // Input coordinate of output `o` for tap `t` on axis `a`.
    let source = |o: usize, t: usize, a: usize| -> Option<usize> {
        let s = if transposed {
            if o < t || !(o - t).is_multiple_of(2) {
                return None;
            }
            (o - t) / 2
        } else {
            (o * stride + t).checked_sub(step.pad_begin[a])?
        };
        (s < dims[a]).then_some(s)
    };
    let plane = ih * cin * iw;
    let slice = h * wd * pout;
    let per = d.div_ceil(64);
    chunks_mut_enumerate(out, per * slice, |(chunk, out)| {
        let mut planes: Vec<(usize, Vec<f32>)> = Vec::with_capacity(k);
        let mut spare: Vec<Vec<f32>> = Vec::new();
        let mut sums = vec![0f32; wd * pout];
        let mut taps = Vec::with_capacity(k * k * k);
        for (i, out) in out.chunks_mut(slice).enumerate() {
            let od = chunk * per + i;
            let needed: Vec<(usize, usize)> = (0..k)
                .filter_map(|td| source(od, td, 0).map(|s| (td, s)))
                .collect();
            planes.retain_mut(|(s, buf)| {
                let keep = needed.iter().any(|&(_, n)| n == *s);
                if !keep {
                    spare.push(std::mem::take(buf));
                }
                keep
            });
            for &(_, s) in &needed {
                if planes.iter().any(|(p, _)| *p == s) {
                    continue;
                }
                let mut buf = spare.pop().unwrap_or_else(|| vec![0.0; plane + 1]);
                let src = &x[s * ih * iw * pin..][..ih * iw * pin];
                for (row, dst) in src.chunks(iw * pin).zip(buf.chunks_mut(cin * iw)) {
                    for (xi, v) in row.chunks(pin).enumerate() {
                        for (c, &v) in v[..cin].iter().enumerate() {
                            dst[c * iw + xi] = v;
                        }
                    }
                }
                planes.push((s, buf));
            }
            for (oh, out) in out.chunks_mut(wd * pout).enumerate() {
                // ConvT: even and odd x take different taps; each parity is a unit-stride run.
                for parity in 0..if transposed { 2 } else { 1 } {
                    taps.clear();
                    for &(td, s) in &needed {
                        let buf = &planes.iter().find(|(p, _)| *p == s).unwrap().1;
                        for th in 0..k {
                            let Some(sh) = source(oh, th, 1) else {
                                continue;
                            };
                            for tx in 0..k {
                                if transposed && tx % 2 != parity {
                                    continue;
                                }
                                let x = if transposed {
                                    (parity as i64 - tx as i64) / 2
                                } else {
                                    tx as i64 - step.pad_begin[2] as i64
                                };
                                taps.push(Tap {
                                    row: buf[sh * cin * iw..].as_ptr(),
                                    x,
                                    w: w[((td * k + th) * k + tx) * cin * pout..][..cin * pout]
                                        .as_ptr(),
                                });
                            }
                        }
                    }
                    let (count, ostride) = if transposed {
                        ((wd + 1 - parity) / 2, 2 * pout)
                    } else {
                        (wd, pout)
                    };
                    // SAFETY: rows are whole planar rows of `buf` (one float of slack), weights
                    // whole cin × pout taps.
                    unsafe {
                        conv_row(
                            &taps,
                            cin,
                            iw,
                            stride,
                            count,
                            pout,
                            &mut sums[parity * pout..],
                            ostride,
                        )
                    };
                }
                let pos = (od * h + oh) * wd * pout;
                finish(step, &sums, b, residual.map(|r| &r[pos..]), out);
            }
        }
    });
}

/// `residual`: a separate residual buffer; for an in-place step `out` already holds it.
fn conv(step: &Step, x: &[f32], w: &[f32], b: &[f32], residual: Option<&[f32]>, out: &mut [f32]) {
    #[cfg(all(feature = "sme", target_os = "macos", target_arch = "aarch64"))]
    if crate::sme::available() {
        return conv_rows(step, x, w, b, residual, out);
    }
    if step.node.op == Op::ConvT {
        conv_impl::<true>(step, x, w, b, residual, out);
    } else {
        conv_impl::<false>(step, x, w, b, residual, out);
    }
}

fn conv_impl<const TRANSPOSED: bool>(
    step: &Step,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    residual: Option<&[f32]>,
    out: &mut [f32],
) {
    let n = &step.node;
    let [id, ih, iw] = step.inputs[0].dims;
    let [_, h, wd] = step.shape.dims;
    let (pin, pout, k) = (step.inputs[0].padded, step.shape.padded, n.k);
    let stride = match n.op {
        Op::Conv { stride } => stride,
        _ => 2,
    };
    let depth = k * k * k * n.cin;
    let run = |scratch: &mut (Vec<f32>, Vec<f32>), (block, out): (usize, &mut [f32])| {
        let (packed, sums) = scratch;
        if TRANSPOSED {
            packed.fill(0.0);
        }
        let rows = out.len() / pout;
        let origins: [[i64; 3]; ROWS] = std::array::from_fn(|row| {
            let pos = block * ROWS + row;
            let dst = [pos / (h * wd), pos / wd % h, pos % wd];
            std::array::from_fn(|a| {
                if TRANSPOSED {
                    dst[a] as i64
                } else {
                    (dst[a] * stride) as i64 - step.pad_begin[a] as i64
                }
            })
        });
        for (t, tap_out) in packed.chunks_exact_mut(n.cin * ROWS).enumerate() {
            let tap = [t / (k * k), t / k % k, t % k];
            for (row, dst) in origins[..rows].iter().enumerate() {
                let src: [i64; 3] = if TRANSPOSED {
                    if (0..3).any(|a| dst[a] < tap[a] as i64 || (dst[a] - tap[a] as i64) & 1 != 0) {
                        continue;
                    }
                    std::array::from_fn(|a| (dst[a] - tap[a] as i64) / 2)
                } else {
                    std::array::from_fn(|a| dst[a] + tap[a] as i64)
                };
                if src[0] < 0
                    || src[1] < 0
                    || src[2] < 0
                    || src[0] >= id as i64
                    || src[1] >= ih as i64
                    || src[2] >= iw as i64
                {
                    if !TRANSPOSED {
                        for channel in tap_out.as_chunks_mut::<ROWS>().0.iter_mut() {
                            channel[row] = 0.0;
                        }
                    }
                    continue;
                }
                let base = ((src[0] as usize * ih + src[1] as usize) * iw + src[2] as usize) * pin;
                for (channel, &value) in tap_out
                    .as_chunks_mut::<ROWS>()
                    .0
                    .iter_mut()
                    .zip(&x[base..base + n.cin])
                {
                    channel[row] = value;
                }
            }
        }
        matmul(packed, w, sums, rows, pout, depth);
        finish(
            step,
            sums,
            b,
            residual.map(|r| &r[block * ROWS * pout..]),
            out,
        );
    };
    let scratch = || (vec![0.0; depth * ROWS], vec![0.0; ROWS * pout]);
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(ROWS * pout)
            .enumerate()
            .with_min_len(16)
            .for_each_init(scratch, run);
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = scratch();
        for block in out.chunks_mut(ROWS * pout).enumerate() {
            run(&mut scratch, block);
        }
    }
}

fn concat(step: &Step, a: &[f32], b: &[f32], out: &mut [f32]) {
    let (sa, sb) = (step.inputs[0], step.inputs[1]);
    let [_, h, w] = step.shape.dims;
    let pout = step.shape.padded;
    let c = step.crop;
    chunks_mut_enumerate(out, pout, |(pos, o)| {
        o.fill(0.0);
        let (x, y, z) = (
            (pos / (h * w)) as i64 + c[0],
            (pos / w % h) as i64 + c[1],
            (pos % w) as i64 + c[2],
        );
        if x >= 0
            && y >= 0
            && z >= 0
            && x < sa.dims[0] as i64
            && y < sa.dims[1] as i64
            && z < sa.dims[2] as i64
        {
            let src =
                ((x as usize * sa.dims[1] + y as usize) * sa.dims[2] + z as usize) * sa.padded;
            o[..sa.channels].copy_from_slice(&a[src..src + sa.channels]);
        }
        o[sa.channels..sa.channels + sb.channels]
            .copy_from_slice(&b[pos * sb.padded..pos * sb.padded + sb.channels]);
    });
}

impl Session {
    pub fn new(plan: Plan) -> Self {
        let slots = plan.slots.iter().map(|&n| vec![0f32; n]).collect();
        Self {
            plan,
            slots,
            weights: vec![],
        }
    }

    pub fn load(&mut self, model: &Model) {
        self.weights = self
            .plan
            .steps
            .iter()
            .map(|s| {
                if s.node.op == Op::Concat {
                    (vec![], vec![])
                } else {
                    (
                        pack_weights(s, &model.weights)
                            .chunks(s.inputs[0].padded * s.shape.padded)
                            .flat_map(|tap| tap[..s.node.cin * s.shape.padded].iter().copied())
                            .collect(),
                        pack_bias(s, &model.weights),
                    )
                }
            })
            .collect();
    }

    /// NCDHW input (z fastest) -> the first output channel, same order.
    pub fn run(&mut self, input: &[f32]) -> Vec<f32> {
        let p = &self.plan;
        let packed = to_channels_last(input, p.input.channels, p.input.padded);
        self.slots[0][..packed.len()].copy_from_slice(&packed);
        for (i, step) in p.steps.iter().enumerate() {
            let len = step.shape.voxels() * step.shape.padded;
            let mut out = std::mem::take(&mut self.slots[step.slot]);
            {
                let slice = |s: usize, n: usize| &self.slots[s][..n];
                let size = |sh: &crate::plan::Shape| sh.voxels() * sh.padded;
                if step.node.op == Op::Concat {
                    concat(
                        step,
                        slice(step.input_slots[0], size(&step.inputs[0])),
                        slice(step.input_slots[1], size(&step.inputs[1])),
                        &mut out[..len],
                    );
                } else {
                    let x = slice(step.input_slots[0], size(&step.inputs[0]));
                    let (w, b) = &self.weights[i];
                    let residual = (step.node.add.is_some() && !step.in_place)
                        .then(|| slice(step.input_slots[1], len));
                    conv(step, x, w, b, residual, &mut out[..len]);
                }
            }
            self.slots[step.slot] = out;
        }
        let out = &self.slots[p.output_slot];
        (0..p.output.voxels())
            .map(|v| out[v * p.output.padded])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    // Runs of 70 outputs (a second 64-position pass), stride 1 and 2 and transposed, padded input
    // channels and an 8-wide output: integer data, so the row kernel must equal the packed path.
    #[cfg(all(feature = "sme", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn conv_rows_matches_packed() {
        use crate::plan::{same_pad_begin, Shape, Step};
        use crate::shiva::{Act, Node, Op};
        if !crate::sme::available() {
            return;
        }
        for (op, input, cout) in [
            (Op::Conv { stride: 1 }, [3usize, 4, 70], 24),
            (Op::Conv { stride: 2 }, [5, 4, 140], 8),
            (Op::ConvT, [2, 3, 70], 8),
        ] {
            let (cin, pin, k) = (5, 8, 3);
            let s = match op {
                Op::Conv { stride } => stride,
                _ => 1,
            };
            let dims = input.map(|n| {
                if op == Op::ConvT {
                    2 * n
                } else {
                    n.div_ceil(s)
                }
            });
            let step = Step {
                node: Node {
                    op: op.clone(),
                    out: String::new(),
                    x: vec![],
                    k,
                    same: true,
                    cin,
                    cout,
                    act: Act::None,
                    add: None,
                    w: (0, 0),
                    b: (0, 0),
                },
                inputs: vec![Shape {
                    dims: input,
                    channels: cin,
                    padded: pin,
                }],
                shape: Shape {
                    dims,
                    channels: cout,
                    padded: cout,
                },
                pad_begin: input.map(|n| same_pad_begin(n, k, s)),
                crop: [0; 3],
                in_place: false,
                slot: 0,
                input_slots: vec![],
            };
            let x: Vec<f32> = (0..input.iter().product::<usize>() * pin)
                .map(|i| (i % 7) as f32 - 3.0)
                .collect();
            let w: Vec<f32> = (0..k * k * k * cin * cout)
                .map(|i| (i % 5) as f32 - 2.0)
                .collect();
            let b: Vec<f32> = (0..cout).map(|i| i as f32).collect();
            let len = dims.iter().product::<usize>() * cout;
            let (mut rows, mut packed) = (vec![0.0; len], vec![0.0; len]);
            super::conv_rows(&step, &x, &w, &b, None, &mut rows);
            if op == Op::ConvT {
                super::conv_impl::<true>(&step, &x, &w, &b, None, &mut packed);
            } else {
                super::conv_impl::<false>(&step, &x, &w, &b, None, &mut packed);
            }
            assert_eq!(rows, packed, "{op:?}");
        }
    }

    type Matmul = fn(&[f32], &[f32], &mut [f32], usize, usize, usize);

    // A partial block (63 rows) and column tiles of 8 and 4 (24 and 12 columns): integer data, so
    // every kernel must be exact, and nothing past rows × cols is written.
    #[test]
    fn matmul_partial_tiles() {
        let (rows, depth) = (63, 17);
        for cols in [24usize, 12] {
            let a: Vec<_> = (0..depth * 64).map(|i| (i % 7) as f32 - 3.0).collect();
            let b: Vec<_> = (0..depth * cols).map(|i| (i % 5) as f32 - 2.0).collect();
            // matmul is AVX2 + FMA where available, so also check the portable kernels.
            let mut kernels: Vec<Matmul> = vec![super::matmul];
            if cols == 24 {
                kernels.push(super::tiles::<8>);
            } else {
                kernels.push(super::tiles::<4>);
            }
            for kernel in kernels {
                let mut out = vec![1234.0; rows * cols + 1];
                kernel(&a, &b, &mut out, rows, cols, depth);
                for r in 0..rows {
                    for c in 0..cols {
                        let expected: f32 =
                            (0..depth).map(|k| a[k * 64 + r] * b[k * cols + c]).sum();
                        assert_eq!(out[r * cols + c], expected);
                    }
                }
                assert_eq!(out[rows * cols], 1234.0);
            }
        }
    }
}
