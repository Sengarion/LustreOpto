#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only
"""Static compression curve of the CL 1B recordings (docs/RESEARCH_AND_PLAN.md §7.2, Phase 2 check).

Uses the 12 fastest-timing rows (attack and release knob index 0), one per threshold x ratio, and keeps only frames where the
input level has been steady for a while, so the gain there is the static gain. Frames are split by crest factor into sine-like
(sweeps, tones: crest < 4.5 dB) and noise-like (crest > 9 dB): a peak detector compresses noise more than a sine of the same RMS,
an RMS detector doesn't, so the gap between the two curves says which detector the unit has.

Gain reduction is measured against the gain on quiet steady frames of the threshold 0 dBu row with the same ratio (the unit's
insertion gain plus the interface's: -5.5 dB at ratio 2, -6.0 dB at ratio 10, flat from -50 to -30 dBFS). Lower thresholds are
already compressing in that band, so their own quiet frames can't serve as the reference. For each row the script reports the input level (dBFS RMS) where the sine-like GR crosses 1 dB, which is
the hardware's threshold definition, and the GR slope above it (ideal 1 - 1/ratio).

Usage:  .venv/bin/python -I tools/dataset/static_curve.py data/converted [out.json]
"""

import json
import pathlib
import sys

import numpy as np

FS = 48000
WINDOW = FS // 20  # 50 ms RMS windows
HOP = FS // 100  # every 10 ms
STEADY_FRAMES = 10  # input RMS within STEADY_DB over the last 100 ms
STEADY_DB = 1.0
QUIET_DBFS = (-50.0, -30.0)  # steady frames here, at threshold 0 dBu, set the 0 dB GR reference
THRESHOLDS_DBU = (0.0, -10.0, -20.0, -30.0)  # z column 0 = -threshold / 40
RATIOS = (2.0, 6.0, 10.0)  # z column 1 = 0, 0.5, 1


def db(v):
    return 20.0 * np.log10(np.maximum(v, 1e-12))


def frames(a, b):
    """Per-frame input RMS, input peak and output RMS (dB), y advanced by its 1-sample lag."""
    b = np.concatenate([b[1:], b[-1:]])
    n = (len(a) - WINDOW) // HOP
    idx = np.arange(n)[:, None] * HOP + np.arange(WINDOW)[None, :]
    xa, yb = a[idx], b[idx]
    return db(np.sqrt(np.mean(xa * xa, axis=1))), db(np.max(np.abs(xa), axis=1)), db(np.sqrt(np.mean(yb * yb, axis=1)))


def steady_mask(level):
    """True where the input RMS stayed within STEADY_DB over the last STEADY_FRAMES frames."""
    win = np.lib.stride_tricks.sliding_window_view(level, STEADY_FRAMES)
    ok = (win.max(axis=1) - win.min(axis=1)) < STEADY_DB
    mask = np.zeros(level.shape, bool)
    mask[STEADY_FRAMES - 1 :] = ok
    return mask


def binned(level, gr, lo=-60.0, hi=0.0):
    """Median GR per 1 dB input-level bin with at least 5 frames."""
    out = []
    for c in np.arange(lo, hi, 1.0):
        sel = (level >= c) & (level < c + 1.0)
        if np.count_nonzero(sel) >= 5:
            out.append((float(c + 0.5), float(np.median(gr[sel])), int(np.count_nonzero(sel))))
    return out


def crossing(curve, target=1.0):
    """Input level where the binned GR first rises through target (linear interpolation)."""
    for (l0, g0, _), (l1, g1, _) in zip(curve, curve[1:]):
        if g0 < target <= g1 and l1 - l0 <= 2.0:
            return l0 + (target - g0) * (l1 - l0) / (g1 - g0)
    return None


def main():
    root = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else root / "static_curve.json"
    rows = []
    for split in ("train", "test"):
        x = np.load(root / split / "x.npy", mmap_mode="r")
        y = np.load(root / split / "y.npy", mmap_mode="r")
        z = np.asarray(np.load(root / split / "z.npy"))
        for i in range(z.shape[0]):
            if z[i, 2] != 0.0 or z[i, 3] != 0.0:
                continue
            lx, px, ly = frames(np.asarray(x[i], np.float64), np.asarray(y[i], np.float64))
            rows.append((split, i, -40.0 * float(z[i, 0]), RATIOS[int(round(float(z[i, 1]) * 2))], lx, px, ly, steady_mask(lx)))

    # Reference gain per ratio: quiet steady frames of the threshold 0 dBu rows (train and test pooled).
    reference = {}
    for ratio in RATIOS:
        g = [(ly - lx)[st & (lx > QUIET_DBFS[0]) & (lx < QUIET_DBFS[1])] for _, _, thr, r, lx, _, ly, st in rows
             if r == ratio and thr == 0.0]
        reference[ratio] = float(np.median(np.concatenate(g)))

    results = []
    for split, i, thr, ratio, lx, px, ly, steady in rows:
        crest = px - lx
        gr = reference[ratio] - (ly - lx)
        sine, noise = steady & (crest < 4.5), steady & (crest > 9.0)
        results.append({"split": split, "row": i, "threshold_dbu": thr, "ratio": ratio, "reference_gain_db": reference[ratio],
                        "sine": binned(lx[sine], gr[sine]), "noise": binned(lx[noise], gr[noise])})

    # Pool train and test per setting, then summarise.
    print("thr dBu  ratio | ref gain | sine: 1 dB GR at (dBFS RMS) -> dBu@0dBFS | GR slope (ideal) | noise-sine GR gap")
    summary = []
    for thr in THRESHOLDS_DBU:
        for ratio in RATIOS:
            rs = [r for r in results if r["threshold_dbu"] == thr and r["ratio"] == ratio]
            if not rs:
                continue
            sine = sorted(sum((r["sine"] for r in rs), []))
            noise = sorted(sum((r["noise"] for r in rs), []))
            merged = {}
            for lvl, g, n in sine:
                merged.setdefault(lvl, []).append((g, n))
            curve = [(lvl, float(np.average([g for g, _ in v], weights=[n for _, n in v])), sum(n for _, n in v))
                     for lvl, v in sorted(merged.items())]
            cross = crossing(curve)
            above = [(lvl, g) for lvl, g, _ in curve if cross is not None and lvl > cross + 4.0 and g > 2.0]
            slope = float(np.polyfit(*zip(*above), 1)[0]) if len(above) >= 3 else None
            gap = []
            nd = {lvl: g for lvl, g, _ in noise}
            for lvl, g, _ in curve:
                if lvl in nd and g > 1.0:
                    gap.append(nd[lvl] - g)
            entry = {
                "threshold_dbu": thr,
                "ratio": ratio,
                "reference_gain_db": float(np.mean([r["reference_gain_db"] for r in rs])),
                "one_db_gr_at_dbfs_rms": cross,
                "dbu_at_zero_dbfs": None if cross is None else thr - cross,
                "gr_slope": slope,
                "ideal_slope": 1.0 - 1.0 / ratio,
                "noise_minus_sine_gr_db": float(np.median(gap)) if gap else None,
                "sine_curve": curve,
            }
            summary.append(entry)
            fmt = lambda v, f: "  n/a " if v is None else f % v
            print(f"{thr:7.0f} {ratio:6.0f} | {entry['reference_gain_db']:7.2f}  | {fmt(cross, '%7.2f')} -> "
                  f"{fmt(entry['dbu_at_zero_dbfs'], '%6.2f')}           | {fmt(slope, '%5.2f')} ({1 - 1 / ratio:4.2f})"
                  f"      | {fmt(entry['noise_minus_sine_gr_db'], '%5.2f')}")
    out_path.write_text(json.dumps({"rows": results, "summary": summary}))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
