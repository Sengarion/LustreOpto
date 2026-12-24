#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only
"""Frequency response: the hardware's against the plugin's, on the dataset's sine sweeps (plan §7.2).

The training split's input holds two exponential sine sweeps, about 20 Hz to 20 kHz:
  A: 28.05-31.95 s, level rising from about -44 to -15 dBFS RMS;
  B: 35.95-40.30 s, level falling from about -13 to below -70 dBFS RMS.
x is the interface's loopback capture of what was sent, so y / x is the unit alone (the interface's converters cancel).
For each sweep and row, the response is H1 = sum(conj X . Y) / sum(|X|^2) per 1/12-octave band (bias-free against
noise in the output), from one tapered FFT of the whole sweep, then normalised to its 1 kHz band. y lags x by one
sample (survey.py); the plugin's render is already aligned with x.

Only the rows that compress least are used: threshold 0 dBu (the first 27 training rows). Their spread shows how much
gain reduction still moves the response: a sweep maps time to frequency, so GR that changes during it looks like EQ.

Plugin renders come from the hidden "[colour]" test with LUSTREOPTO_COLOUR_SPLIT=train, LUSTREOPTO_COLOUR_ROWS=27 and
LUSTREOPTO_COLOUR_SECONDS=41 (see Tests/plugin/ColourRenderTests.cpp); give each as label=path.

It ends with the fit that sets dsp::AudioPathConstants::hfPoleHz: the hardware's top end as two coincident first-order
poles (one per transformer), and as one for comparison.

Usage:  .venv/bin/python -I tools/dataset/response.py data/converted 4x=data/derived/response_train_4x.npy [...]
"""

import pathlib
import sys

import numpy as np

FS = 48000
ROWS = 27
SWEEPS = {"A": (28.05, 31.95), "B": (35.95, 40.30)}
REPORT_HZ = (20, 25, 31.5, 40, 50, 63, 80, 100, 200, 500, 1000, 2000, 5000, 8000, 10000, 12500, 16000, 18000, 20000)


def band_edges():
    """1/12-octave bands centred on 1 kHz x 2^(k/12), from 16 Hz to 22 kHz."""
    k = np.arange(np.floor(12 * np.log2(16 / 1000)), np.ceil(12 * np.log2(22000 / 1000)) + 1)
    centres = 1000.0 * 2.0 ** (k / 12.0)
    return centres, centres * 2 ** (-1 / 24), centres * 2 ** (1 / 24)


def response(x, y, lag):
    """|H1| in dB per band, normalised at 1 kHz, for one sweep segment. y starts with x and runs `lag` samples
    longer (it lags x by `lag`)."""
    n = len(x)
    y = y[lag : lag + n]
    taper = np.ones(n)
    ramp = int(0.02 * FS)
    taper[:ramp] = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
    taper[-ramp:] = taper[:ramp][::-1]
    size = 1 << int(np.ceil(np.log2(n)))
    X = np.fft.rfft(x * taper, size)
    Y = np.fft.rfft(y * taper, size)
    f = np.fft.rfftfreq(size, 1 / FS)
    centres, lo, hi = band_edges()
    h = np.empty(len(centres))
    for i in range(len(centres)):
        sel = (f >= lo[i]) & (f < hi[i])
        h[i] = np.abs(np.sum(np.conj(X[sel]) * Y[sel]) / max(np.sum(np.abs(X[sel]) ** 2), 1e-30))
    db = 20 * np.log10(np.maximum(h, 1e-12))
    return centres, db - np.interp(np.log(1000.0), np.log(centres), db)


def table(root, renders):
    x_all = np.load(root / "train" / "x.npy", mmap_mode="r")
    y_all = np.load(root / "train" / "y.npy", mmap_mode="r")
    z = np.asarray(np.load(root / "train" / "z.npy"))
    assert np.all(z[:ROWS, 0] == 0.0), "the first 27 training rows should be threshold 0 dBu"
    sources = {"hardware": (y_all, 1)} | {label: (np.load(path, mmap_mode="r"), 0) for label, path in renders}
    results = {}
    for sweep, (t0, t1) in SWEEPS.items():
        seg = slice(int(t0 * FS), int(t1 * FS))
        for label, (data, lag) in sources.items():
            curves = []
            for r in range(ROWS):
                x = np.asarray(x_all[r, seg], np.float64)
                y = np.asarray(data[r, seg.start : seg.stop + lag], np.float64)
                centres, db = response(x, y, lag)
                curves.append(db)
            results[(sweep, label)] = (centres, np.array(curves))
    return results


def fit_hf_poles(centres, hardware_db, lo=1500.0, hi=20500.0):
    """Least-squares fit of the hardware's top end (sweep A median) by n coincident first-order poles at fp, for n = 1
    and 2 (two transformers): |H|^2 = (1 + (f/fp)^2)^-n, normalised at 1 kHz like the data. Grid search in 50 Hz steps.
    Returns {n: (fp, rms dB)}."""
    sel = (centres >= lo) & (centres <= hi)
    f, m = centres[sel], hardware_db[sel]
    out = {}
    for n in (1, 2):
        best = None
        for fp in np.arange(10000.0, 60000.0, 50.0):
            model = -10 * n * (np.log10(1 + (f / fp) ** 2) - np.log10(1 + (1000.0 / fp) ** 2))
            rms = float(np.sqrt(np.mean((model - m) ** 2)))
            if best is None or rms < best[1]:
                best = (float(fp), rms)
        out[n] = best
    return out


def main():
    root = pathlib.Path(sys.argv[1])
    renders = [arg.split("=", 1) for arg in sys.argv[2:]]
    results = table(root, renders)
    labels = ["hardware"] + [label for label, _ in renders]
    for sweep in SWEEPS:
        print(f"\nSweep {sweep} {SWEEPS[sweep]} s: median over {ROWS} rows (threshold 0 dBu), dB re 1 kHz; "
              f"[spread across rows, max - min]")
        print("     Hz  " + "  ".join(f"{label:>18}" for label in labels) + "   " +
              "  ".join(f"{label + ' - hw':>12}" for label in labels[1:]))
        for hz in REPORT_HZ:
            cells, medians = [], []
            for label in labels:
                centres, curves = results[(sweep, label)]
                i = int(np.argmin(np.abs(np.log(centres / hz))))
                med = float(np.median(curves[:, i]))
                medians.append(med)
                cells.append(f"{med:+7.2f} [{np.ptp(curves[:, i]):5.2f}]")
            diffs = [f"{m - medians[0]:+12.2f}" for m in medians[1:]]
            print(f"{hz:7g}  " + "  ".join(f"{c:>18}" for c in cells) + "   " + "  ".join(diffs))

    centres, curves = results[("A", "hardware")]
    print("\nHardware top end (sweep A median, 1.5-20.5 kHz) as n coincident first-order poles:")
    for n, (fp, rms) in fit_hf_poles(centres, np.median(curves, axis=0)).items():
        print(f"  n = {n}: pole {fp:.0f} Hz, {rms:.3f} dB RMS")


if __name__ == "__main__":
    main()
