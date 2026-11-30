// FP32 SME outer products (sme.c); M4 and later. Without it, cpu.rs uses the packed path.
unsafe extern "C" {
    fn shivai_sme_available() -> i32;
    fn shivai_sme_conv_row(
        taps: *const Tap,
        ntaps: usize,
        cin: usize,
        iw: usize,
        stride: usize,
        n: usize,
        cols: usize,
        out: *mut f32,
        ostride: usize,
    );
}

/// One convolution tap of an output row: `row` is a channel-planar input row (cin × iw floats, plus
/// one of slack for stride 2), `x` the input x of the row's first output, `w` the tap's cin × cols
/// weights.
#[repr(C)]
pub struct Tap {
    pub row: *const f32,
    pub x: i64,
    pub w: *const f32,
}

pub fn available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| unsafe { shivai_sme_available() != 0 })
}

/// `out[i * ostride + c] = Σ_tap Σ_ch row[ch][x + stride·i] · w[ch][c]` for `n` outputs, skipping x
/// outside 0..iw.
///
/// # Safety
/// Every tap's `row` and `w` must hold cin × iw (+1 when stride is 2) and cin × cols floats.
#[allow(clippy::too_many_arguments)] // mirrors the C signature
pub unsafe fn conv_row(
    taps: &[Tap],
    cin: usize,
    iw: usize,
    stride: usize,
    n: usize,
    cols: usize,
    out: &mut [f32],
    ostride: usize,
) {
    assert!(n == 0 || out.len() >= (n - 1) * ostride + cols);
    unsafe {
        shivai_sme_conv_row(
            taps.as_ptr(),
            taps.len(),
            cin,
            iw,
            stride,
            n,
            cols,
            out.as_mut_ptr(),
            ostride,
        )
    }
}
