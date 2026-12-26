import numpy as np

import numba as nb

from scipy.fft import fft


# ==========================================
# KONFIGURASI EKSPERIMEN
# ==========================================

NS = (
    10_000,
    100_000,
    1_000_000,
    10_000_000
)

PS = (1, 2, 4, 8)

OPS = (
    "fft",
    "batch",
    "corr"
)

TOL = 1e-4


# ==========================================
# MENYIAPKAN INPUT
# ==========================================

def problem(a, b, op, n):

    if op == "corr":

        # Template 128 sampel
        # Posisi awal 4096

        return (
            b[:n],
            b[4096:4224].copy()
        )

    x = a[:n]

    if op == "batch":

        x = x.reshape(10, -1)

    return x, None


# ==========================================
# REFERENSI PRESISI TINGGI
# ==========================================

def reference(x, h):

    u = x.astype(np.complex128)

    if h is None:

        return np.fft.fft(u)

    return np.correlate(

        u,

        h.astype(np.complex128),

        mode="valid"

    )


# ==========================================
# NORMALIZED RELATIVE ERROR
# ==========================================

def error(ref, y):

    if ref.shape != y.shape:

        raise ValueError(
            "Dimensi hasil berbeda."
        )

    a = ref.ravel()

    b = y.ravel()

    num = 0.0

    den = 0.0

    for i in range(
        0,
        a.size,
        262144
    ):

        s = slice(i, i + 262144)

        u = a[s].astype(np.complex128)

        v = u - b[s]

        num += np.vdot(v, v).real

        den += np.vdot(u, u).real

    if den == 0:

        raise ValueError(
            "Norma referensi nol."
        )

    return float(
        np.sqrt(num / den)
    )


# ==========================================
# OPERASI KORELASI SATU POSISI
# ==========================================

@nb.njit(inline="always")
def dot(x, h, i):

    v = np.complex64(0)

    for j in range(h.size):

        v += (

            x[i + j]
            * h[j].conjugate()

        )

    return v


# ==========================================
# KORELASI SEKUENSIAL
# ==========================================

@nb.njit
def serial(x, h):

    y = np.empty(

        x.size - h.size + 1,

        np.complex64

    )

    for i in range(y.size):

        y[i] = dot(x, h, i)

    return y


# ==========================================
# KORELASI PARALEL
# ==========================================

@nb.njit(parallel=True)
def parallel(x, h):

    y = np.empty(

        x.size - h.size + 1,

        np.complex64

    )

    for i in nb.prange(y.size):

        y[i] = dot(x, h, i)

    return y


# ==========================================
# PEMILIHAN METODE CPU
# ==========================================

def cpu(x, h, m, p):

    # FFT

    if h is None:

        if m == "numpy":

            return np.fft.fft(x)

        return fft(
            x,
            workers=p
        )


    # Korelasi NumPy

    if m == "numpy":

        return np.correlate(
            x,
            h,
            "valid"
        )


    # Korelasi satu thread

    if m == "loop":

        return serial(x, h)


    # Korelasi Numba paralel

    return parallel(x, h)


# ==========================================
# DAFTAR SKENARIO CPU
# ==========================================

def jobs(op, ps=PS):

    seq = [
        ("numpy", 1)
    ]

    if op == "corr":

        seq.append(
            ("loop", 1)
        )

    return seq + [

        ("par", p)

        for p in ps

    ]
