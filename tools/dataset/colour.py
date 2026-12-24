#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only
"""Colour check: the hardware's distortion against the plugin's, on the dataset (DECISIONS 2026-11-24).

For each row of the test split, the hardware's output y and the plugin's output (rendered by the hidden
"[colour]" test, Tests/plugin/ColourRenderTests.cpp) are each fitted, frame by frame (20 ms), as a 32-tap
FIR of the input x (taps at lags -4...27, least squares). The fit absorbs gain, EQ and delay; what is left
over is distortion plus noise plus any gain change inside the frame. The "residual" of a frame is
10 log10(left over / output) in dB; a row's figure is the median over frames whose input is above -40 dBFS
RMS. The residual's spectrum is split into three bands to show where the colour sits.

The hardware's noise floor (recording chain included) comes from frames whose input is below -65 dBFS.

The same leftover is also given in absolute terms (dBFS, median over the same frames). That separates colour from a
fixed floor: the dataset has no makeup gain, so as GR grows the output falls and a constant floor rises against it
(DECISIONS 2026-11-24, follow-up: the hardware's "extra dirt" at heavy GR is such a floor, about -85 dBFS).

Usage:  .venv/bin/python -I tools/dataset/colour.py data/converted data/derived/colour_model_test.npy
"""

import pathlib
import sys

import numpy as np

FS = 48000
FRAME = 960
LAGS = np.arange(-4, 28)
BANDS = ((20, 300), (300, 3000), (3000, 20000))


def db(power):
    return 10.0 * np.log10(np.maximum(power, 1e-30))


def frame_fit(x, t, starts):
    """Residual energy, target energy and band residual energies for the frames at `starts`."""
    pad = 32
    xp = np.concatenate([np.zeros(pad), x.astype(np.float64), np.zeros(pad)])
    idx = starts[:, None] + np.arange(FRAME)[None, :]                       # (F, N)
    X = xp[(idx[:, :, None] - LAGS[None, None, :]) + pad]                    # (F, N, K)
    T = t.astype(np.float64)[idx]                                            # (F, N)
    A = np.einsum('fnk,fnj->fkj', X, X) + 1e-12 * np.eye(len(LAGS))[None]
    b = np.einsum('fnk,fn->fk', X, T)
    h = np.linalg.solve(A, b[..., None])[..., 0]
    R = T - np.einsum('fnk,fk->fn', X, h)
    spectrum = np.abs(np.fft.rfft(R * np.hanning(FRAME)[None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(FRAME, 1.0 / FS)
    bands = np.stack([spectrum[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) for lo, hi in BANDS], axis=1)
    return (R ** 2).sum(axis=1), (T ** 2).sum(axis=1), bands


def main():
    root = pathlib.Path(sys.argv[1])
    model = np.load(sys.argv[2], mmap_mode='r')
    x_all = np.load(root / 'test' / 'x.npy', mmap_mode='r')
    y_all = np.load(root / 'test' / 'y.npy', mmap_mode='r')
    z = np.asarray(np.load(root / 'test' / 'z.npy'))
    rows, count = model.shape

    print('row  thr  ratio a  r |  hardware  plugin   (residual dB re output, median of loud frames)'
          '  | absolute hw / plugin (dBFS) | band shares hw / plugin (<300, 300-3k, >3k Hz, % of residual)')
    hw_all, pl_all, floors = [], [], []
    hw_abs_all = []
    hw_bands_all, pl_bands_all = [], []

    for r in range(rows):
        x = np.asarray(x_all[r, :count])
        y = np.asarray(y_all[r, :count])
        m = np.asarray(model[r, :count])
        starts = np.arange(64, count - FRAME - 64, FRAME)
        rms = np.array([np.sqrt(np.mean(x[s:s + FRAME].astype(np.float64) ** 2)) for s in starts])
        loud = starts[20 * np.log10(np.maximum(rms, 1e-12)) > -40.0]
        quiet = starts[20 * np.log10(np.maximum(rms, 1e-12)) < -65.0]

        if len(quiet):
            floors.extend(db(np.mean(y[s:s + FRAME].astype(np.float64) ** 2)) for s in quiet)

        figures = []

        for target, store, band_store in ((y, hw_all, hw_bands_all), (m, pl_all, pl_bands_all)):
            res, tot, bands = [], [], []

            for k in range(0, len(loud), 200):
                a, b, c = frame_fit(x, target, loud[k:k + 200])
                res.append(a); tot.append(b); bands.append(c)

            res, tot, bands = np.concatenate(res), np.concatenate(tot), np.concatenate(bands)
            figure = float(np.median(db(res / tot)))
            absolute = float(np.median(db(res / FRAME)))
            share = bands.sum(axis=0) / bands.sum()
            store.append(figure)
            band_store.append(share)
            figures.append((figure, share, absolute))

        (h, hs, ha), (p, ps, pa) = figures
        hw_abs_all.append(ha)
        thr = -40.0 * z[r, 0]
        ratio = 2.0 + 8.0 * z[r, 1]
        print(f'{r:3d} {thr:5.0f} {ratio:5.1f} {int(round(z[r, 2] * 4))} {int(round(z[r, 3] * 4))} |'
              f'  {h:7.1f}  {p:7.1f}  |  {ha:6.1f} / {pa:6.1f}  |  {" ".join(f"{100 * v:3.0f}" for v in hs)}  /  '
              f'{" ".join(f"{100 * v:3.0f}" for v in ps)}')

    hw_all, pl_all = np.array(hw_all), np.array(pl_all)
    print(f'\nAll rows: hardware median {np.median(hw_all):.1f} dB, plugin median {np.median(pl_all):.1f} dB; '
          f'plugin - hardware: median {np.median(pl_all - hw_all):+.1f} dB, '
          f'range {np.min(pl_all - hw_all):+.1f} ... {np.max(pl_all - hw_all):+.1f} dB')
    print('Band shares of the residual (<300 / 300-3k / >3k Hz): hardware '
          + ' / '.join(f'{100 * v:.0f} %' for v in np.mean(hw_bands_all, axis=0))
          + ', plugin ' + ' / '.join(f'{100 * v:.0f} %' for v in np.mean(pl_bands_all, axis=0)))

    if floors:
        print(f'Hardware noise floor (quiet frames, recording chain included): median {np.median(floors):.1f} dBFS RMS')

    hw_abs_all = np.array(hw_abs_all)

    for thr_value in sorted(set(np.round(-40.0 * z[:, 0]))):
        sel = np.round(-40.0 * z[:, 0]) == thr_value
        print(f'  threshold {thr_value:5.0f} dBu: hardware {np.median(hw_all[sel]):6.1f} dB, '
              f'plugin {np.median(pl_all[sel]):6.1f} dB; hardware absolute {np.median(hw_abs_all[sel]):6.1f} dBFS')


if __name__ == '__main__':
    main()
