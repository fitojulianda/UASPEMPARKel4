import os

for key in (

    "OMP_NUM_THREADS",

    "OPENBLAS_NUM_THREADS",

    "MKL_NUM_THREADS"

):

    os.environ[key] = "1"

os.environ["NUMBA_THREADING_LAYER"] = "workqueue"


import numpy as np

import numba as nb

import pytest

from src.rf import (

    TOL,

    PS,

    OPS,

    problem,

    reference,

    error,

    cpu,

    serial,

    parallel

)


def sample():

    rng = np.random.default_rng(2026)

    x = (

        rng.normal(size=10000)

        + 1j * rng.normal(size=10000)

    ).astype(np.complex64)

    return x


def test_seed():

    a = sample()

    b = sample()

    assert np.array_equal(a, b)


def test_input():

    x = sample()

    assert x.dtype == np.complex64

    assert len(x) == 10000

    assert np.isfinite(x).all()


def test_fft():

    x = sample()

    ref = reference(x, None)

    for p in PS:

        if p > nb.config.NUMBA_NUM_THREADS:

            continue

        y = cpu(

            x,

            None,

            "par",

            p

        )

        assert error(ref, y) < TOL


def test_batch_fft():

    x = sample().reshape(10, -1)

    ref = reference(x, None)

    y = cpu(

        x,

        None,

        "par",

        2

    )

    assert error(ref, y) < TOL


def test_serial_correlation():

    x = sample()

    h = x[:128].copy()

    ref = reference(x, h)

    y = serial(x, h)

    assert len(y) == 9873

    assert error(ref, y) < TOL


def test_parallel_correlation():

    x = sample()

    h = x[:128].copy()

    ref = reference(x, h)

    for p in PS:

        if p > nb.config.NUMBA_NUM_THREADS:

            continue

        nb.set_num_threads(p)

        y = parallel(x, h)

        assert error(ref, y) < TOL


def test_pattern_detection():

    x = np.zeros(

        4096,

        dtype=np.complex64

    )

    h = sample()[:128].copy()

    posisi = 1200

    x[posisi:posisi + 128] = h

    y = parallel(

        x,

        h

    )

    peak = np.argmax(

        np.abs(y)

    )

    assert peak == posisi


def test_wrong_result():

    ref = np.ones(

        100,

        dtype=np.complex64

    )

    wrong = np.zeros(

        100,

        dtype=np.complex64

    )

    assert error(

        ref,

        wrong

    ) >= TOL


def test_gpu():

    if os.environ.get("RF_GPU") != "1":

        pytest.skip(
            "Pengujian GPU dijalankan di Colab."
        )

    from src.gpu import build


    def timer(label, fn, sync):

        sync()

        result = fn()

        sync()

        return result


    a = sample()

    b = sample()

    for op in OPS:

        x, h = problem(

            a,

            b,

            op,

            10000

        )

        ref = reference(x, h)

        execute = build(

            x,

            h,

            timer

        )

        y, *_ = execute()

        assert error(ref, y) < TOL
