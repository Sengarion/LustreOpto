#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only
"""First look at the converted CL 1B data (docs/RESEARCH_AND_PLAN.md §7).

Answers: is x the same signal on every row (the input)? How are x and y aligned? Which z column moves gain reduction, and which
moves the output's crest factor (attack)? Do train and test join up in time?

Usage:  .venv/bin/python -I tools/dataset/survey.py data/converted
"""

import json
import pathlib
import sys

import numpy as np

FS = 48000


def db(v):
    return 20.0 * np.log10(np.maximum(v, 1e-12))


def lag_of(a, b, max_lag=4800):
    """Lag (samples) of b relative to a, by FFT cross-correlation, plus the normalised peak."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    c = np.concatenate([c[-max_lag:], c[: max_lag + 1]])
    k = int(np.argmax(np.abs(c)))
    return k - max_lag, float(c[k] / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    root = pathlib.Path(sys.argv[1])
    tr = {k: np.load(root / "train" / f"{k}.npy", mmap_mode="r") for k in "xyz"}
    te = {k: np.load(root / "test" / f"{k}.npy", mmap_mode="r") for k in "xyz"}
    x, y, z = tr["x"], tr["y"], np.asarray(tr["z"])
    rows = x.shape[0]
    print("z identical in train/test:", np.array_equal(z, np.asarray(te["z"])))

    # 1. Is x the same on every row?
    seg = slice(0, 10 * FS)
    x0 = np.asarray(x[0, seg], dtype=np.float64)
    diffs = [float(np.max(np.abs(np.asarray(x[i, seg]) - x0))) for i in range(rows)]
    print(f"max |x[i] - x[0]| over first 10 s, worst row: {max(diffs):.3g} (x0 peak {np.max(np.abs(x0)):.3g})")

    # 2. Levels and alignment (on 10 s of programme starting at 30 s).
    seg = slice(30 * FS, 40 * FS)
    for i in (0, rows // 2, rows - 1):
        a, b = np.asarray(x[i, seg], np.float64), np.asarray(y[i, seg], np.float64)
        lag, peak = lag_of(a, b)
        print(f"row {i:3d} z={z[i].tolist()}: x peak {db(np.max(np.abs(a))):6.1f} dBFS rms {db(np.sqrt(np.mean(a*a))):6.1f} | "
              f"y peak {db(np.max(np.abs(b))):6.1f} rms {db(np.sqrt(np.mean(b*b))):6.1f} | lag y vs x {lag} samples, corr {peak:+.3f}")

    # 3. Continuity: does test start where train ends?
    tail = np.asarray(x[0, -FS:], np.float64)
    head = np.asarray(te["x"][0, :FS], np.float64)
    print(f"x train end rms {db(np.sqrt(np.mean(tail**2))):.1f} dBFS, test start rms {db(np.sqrt(np.mean(head**2))):.1f} dBFS, "
          f"jump at the join {abs(head[0] - tail[-1]):.3g}")

    # 4. Per-row overall gain change and output crest factor; then the mean per value of each z column.
    gr = np.empty(rows)
    crest = np.empty(rows)
    for i in range(rows):
        a = np.asarray(x[i], np.float64)
        b = np.asarray(y[i], np.float64)
        gr[i] = db(np.sqrt(np.mean(b * b))) - db(np.sqrt(np.mean(a * a)))
        crest[i] = db(np.max(np.abs(b))) - db(np.sqrt(np.mean(b * b)))
    out = {"gain_db": gr.tolist(), "crest_db": crest.tolist(), "z": z.tolist()}
    for j in range(4):
        vals = sorted(set(z[:, j].tolist()))
        g = [float(np.mean(gr[z[:, j] == v])) for v in vals]
        c = [float(np.mean(crest[z[:, j] == v])) for v in vals]
        print(f"z col {j}: values {vals} -> mean gain {['%.2f' % v for v in g]} dB, mean output crest {['%.2f' % v for v in c]} dB")
    (root / "survey.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
