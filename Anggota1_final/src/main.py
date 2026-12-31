from src.config import REL_TOL, SAMPLE_SIZES, WORKERS_LIST, generate_synthetic_signal
from src.fft_cpu import fft_parallel, fft_sequential, relative_error


def main():
    n = SAMPLE_SIZES[0]
    x = generate_synthetic_signal(n)
    y_ref = fft_sequential(x)

    print(f"RF Signal CPU FFT Check | N={n} | dtype={x.dtype} | tol={REL_TOL}")
    for w in WORKERS_LIST:
        y_par = fft_parallel(x, workers=w)
        err = relative_error(y_ref, y_par)
        status = "OK" if err < REL_TOL else "FAIL"
        print(f"  workers={w:<2} | rel_error={err:.2e} | {status}")


if __name__ == "__main__":
    main()
