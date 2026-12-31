"""CuPy operations on GPU arrays. Inputs are one-dimensional complex64."""
import cupy as cp

_CORRELATION = cp.RawKernel(r"""
extern "C" __global__
void correlate(const float2* x, const float2* t, float2* out, int n, int m) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n - m + 1) return;
    float real = 0.0f, imag = 0.0f;
    for (int k = 0; k < m; ++k) {
        float2 a = x[i+k], b = t[k];
        real += a.x*b.x + a.y*b.y;
        imag += a.y*b.x - a.x*b.y;
    }
    out[i].x = real; out[i].y = imag;
}
""", "correlate")


def _check(x):
    if not isinstance(x, cp.ndarray) or x.ndim != 1 or x.dtype != cp.complex64 or not x.flags.c_contiguous:
        raise ValueError("Expected contiguous 1D CuPy complex64 array")
    if x.size == 0:
        raise ValueError("Empty input")


def fft_gpu(x):
    _check(x)
    return cp.fft.fft(x)


def correlation_gpu(x, template):
    _check(x)
    _check(template)
    n, m = x.size, template.size
    if m > n:
        raise ValueError("Template longer than signal")
    out = cp.empty(n - m + 1, dtype=cp.complex64)
    _CORRELATION(((out.size + 255) // 256,), (256,),
                 (x, template, out, cp.int32(n), cp.int32(m)))
    return out

