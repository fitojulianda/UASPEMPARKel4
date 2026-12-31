import cupy as cp


def build(x, h, timer):
    sync = cp.cuda.Stream.null.synchronize

    def execute():
        if h is None:
            x_gpu = timer("h2d", lambda: cp.asarray(x), sync)
            y_gpu = timer("compute", lambda: cp.fft.fft(x_gpu), sync)
            y = timer("d2h", lambda: cp.asnumpy(y_gpu), sync)
        else:
            x_gpu = timer("h2d_x", lambda: cp.asarray(x), sync)
            h_gpu = timer("h2d_h", lambda: cp.asarray(h), sync)
            y_gpu = timer("compute", lambda: cp.correlate(x_gpu, h_gpu, mode="valid"), sync)
            y = timer("d2h", lambda: cp.asnumpy(y_gpu), sync)
        return (y,)

    return execute
