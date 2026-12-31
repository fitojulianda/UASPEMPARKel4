#!/usr/bin/env bash

set -euo pipefail

TASK="${1:-demo}"

MODE="${2:-final}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export NUMBA_THREADING_LAYER=workqueue

case "$MODE" in

    final|latihan|demo)
        ;;

    *)

        echo "Mode harus final, latihan atau demo"

        exit 1

        ;;

esac


case "$TASK" in

    data)

        uv sync --locked

        .venv/bin/python \
            -m data.prepare "$MODE"

        ;;


    demo)

        uv sync --locked

        .venv/bin/python \
            -m data.prepare latihan

        .venv/bin/python \
            -m pytest -v

        .venv/bin/python \
            -m bench.run cpu demo

        ;;


    cpu)

        uv sync --locked

        mkdir -p "results/$MODE"

        if [ "$MODE" != "demo" ] && \
           [ -e "results/$MODE/cpu.csv" ]; then

            echo "Arsipkan cpu.csv lama terlebih dahulu"

            exit 1

        fi

        .venv/bin/python \
            -m pytest -v

        {

            lscpu

            free -h

            uname -a

            .venv/bin/python --version

            uv pip freeze

        } > "results/$MODE/cpu_hardware.txt"

        .venv/bin/python \
            -m bench.run cpu "$MODE" \
            | tee "results/$MODE/cpu_log.txt"

        ;;


    gpu)

        uv sync --locked --extra gpu

        mkdir -p "results/$MODE"

        if [ "$MODE" != "demo" ] && \
           [ -e "results/$MODE/gpu.csv" ]; then

            echo "Arsipkan gpu.csv lama terlebih dahulu"

            exit 1

        fi

        RF_GPU=1 .venv/bin/python \
            -m pytest -v

        {

            nvidia-smi

            lscpu

            free -h

            uname -a

            .venv/bin/python --version

            uv pip freeze

        } > "results/$MODE/gpu_hardware.txt"

        .venv/bin/python \
            -m bench.run gpu "$MODE" \
            | tee "results/$MODE/gpu_log.txt"

        ;;


    report)

        uv sync --locked

        .venv/bin/python \
            -m results.analyze "$MODE" \
            | tee "results/$MODE/analysis_log.txt"

        ;;


    pack)

        if [ "$MODE" = "demo" ]; then

            INPUT="latihan"

        else

            INPUT="$MODE"

        fi

        test -f "data/$INPUT.npz"

        zip -q "colab_${MODE}.zip" \
            .python-version \
            pyproject.toml \
            uv.lock \
            src/*.py \
            bench/*.py \
            bench/all.sh \
            tests/*.py \
            "data/$INPUT.npz"

        echo "Paket Colab selesai dibuat"

        ;;


    *)

        echo "Pilihan tugas:"

        echo "data"

        echo "demo"

        echo "cpu"

        echo "gpu"

        echo "report"

        echo "pack"

        exit 1

        ;;

esac
