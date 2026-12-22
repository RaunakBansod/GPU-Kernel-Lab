#!/usr/bin/env python3
"""Generate a zero-config Google Colab / Kaggle T4 notebook for GPU-Kernel-Lab."""
import json
from pathlib import Path

NOTEBOOK = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "accelerator": "GPU",
    },
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# GPU-Kernel-Lab: Tesla T4 Build, Benchmark & Profile"],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!nvidia-smi\n",
                "!cmake -B build -DCMAKE_CUDA_ARCHITECTURES=75\n",
                "!cmake --build build -j4 2>&1 | tee build/ptxas.log\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!python3 profiler/parse_ptxas.py build/ptxas.log --out results/sm_75/ptxas.json\n",
                "!./build/bench_runner --size 4096\n",
            ],
        },
    ],
}

def main():
    out = Path("runners/notebooks/gpu_kernel_lab_t4.ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(NOTEBOOK, indent=2), encoding="utf-8")
    print(f"Wrote notebook -> {out}")

if __name__ == "__main__":
    main()
