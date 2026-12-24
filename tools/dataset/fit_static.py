#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only
"""Fit the static gain computer to the measured sine curves (docs/RESEARCH_AND_PLAN.md §4.3, §7.4; Phase 2).

Reads static_curve.json (from static_curve.py). Every model keeps Lydkraft's threshold definition (the input level with 1 dB of
GR) and a C1 quadratic knee of width W. They differ in where the knee sits and in the ratio law:

- "input knee, nominal ratio": the classic feed-forward knee on the input level; slope above it 1 - 1/ratio.
- "input knee, linear slope law": as above, but the slope above the knee is s(m) = s2 + b (m - 2) for knob marking m, so the
  markings needn't be the real ratios.
- "output knee, linear slope law": the knee sits on the *output* level, which is what a feedback detector (sidechain after the
  opto) sees. Mapped back to the input it is about (1 + s/(1-s)/2) times wider, so high ratios get a much softer knee.

Free parameters: the dataset's dBu at 0 dBFS (sine RMS), W, and the ratio law's s2 and b where used. The formulas are written out
here from the derivation in docs/DECISIONS.md (2026-11-21), not taken from the C++. Writes static_fit.json next to the input.

Usage:  .venv/bin/python -I tools/dataset/fit_static.py data/converted/static_curve.json
"""

import json
import math
import pathlib
import sys

import numpy as np

GR_RANGE = (0.3, 40.0)  # fit only where the GR estimate is meaningful


def knee_offset(s, w):
    """Distance from the knee centre up to the 1 dB point, for a quadratic knee of width w and upper slope s."""
    return math.sqrt(2.0 * w / s) - w / 2.0 if w >= 2.0 / s else 1.0 / s


def gr_input_knee(x, thr, s, w):
    """GR (dB) at input level x for a knee on the input level; s = slope above the knee (1 - 1/ratio)."""
    v = x - (thr - knee_offset(s, w))
    if w <= 1e-9:
        return max(0.0, s * v)
    if v <= -w / 2:
        return 0.0
    if v >= w / 2:
        return s * v
    return s * (v + w / 2) ** 2 / (2 * w)


def gr_output_knee(x, thr, s, w):
    """GR (dB) at input level x for a knee of width w on the output level y = x - GR. The detector's own slope there is
    k = s / (1 - s) = ratio - 1, and its 1 dB point sits at output level thr - 1."""
    k = s / (1.0 - s)
    c = thr - 1.0 - knee_offset(k, w)
    p = x - c + w / 2
    if p <= 0.0:
        return 0.0
    if w <= 1e-9 or p >= w * (1 + k / 2):
        return max(0.0, s * (x - c))
    e = w * (math.sqrt(1 + 2 * k * p / w) - 1) / k
    return p - e


def nominal(ratio, p):
    return 1.0 - 1.0 / ratio


def linear_law(ratio, p):
    return p[2] + p[3] * (ratio - 2.0)


MODELS = {
    "input knee, nominal ratio": (gr_input_knee, nominal, [12.0, 10.0], [1.0, 3.0]),
    "input knee, linear slope law": (gr_input_knee, linear_law, [12.0, 10.0, 0.55, 0.04], [1.0, 3.0, 0.05, 0.01]),
    "output knee, linear slope law": (gr_output_knee, linear_law, [12.0, 10.0, 0.55, 0.04], [1.0, 3.0, 0.05, 0.01]),
}


def errors(model, p, summary):
    law, slope, _, _ = model
    out = []
    for e in summary:
        s = slope(e["ratio"], p)
        if not 0.05 < s < 0.995 or p[1] < 0.0:
            return None
        thr = e["threshold_dbu"] - p[0]
        out.append([law(lvl, thr, s, p[1]) - gr for lvl, gr, _ in e["sine_curve"] if GR_RANGE[0] <= gr <= GR_RANGE[1]])
    return out


def rms(model, p, summary):
    err = errors(model, p, summary)
    if err is None:
        return 1e9
    flat = np.concatenate([np.asarray(e) for e in err if e])
    return float(np.sqrt(np.mean(flat * flat)))


def nelder_mead(fun, x0, step, iters=4000):
    n = len(x0)
    pts = [np.array(x0, float)] + [np.array(x0, float) + np.eye(n)[i] * step[i] for i in range(n)]
    vals = [fun(q) for q in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        c = np.mean(pts[:-1], axis=0)
        r = c + (c - pts[-1])
        fr = fun(r)
        if fr < vals[0]:
            e = c + 2 * (c - pts[-1])
            fe = fun(e)
            pts[-1], vals[-1] = (e, fe) if fe < fr else (r, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = r, fr
        else:
            k = c + 0.5 * (pts[-1] - c)
            fk = fun(k)
            if fk < vals[-1]:
                pts[-1], vals[-1] = k, fk
            else:
                pts = [pts[0] + 0.5 * (q - pts[0]) for q in pts]
                vals = [fun(q) for q in pts]
    i = int(np.argmin(vals))
    return pts[i], vals[i]


def main():
    path = pathlib.Path(sys.argv[1])
    summary = json.load(open(path))["summary"]
    fits = {}
    for name, model in MODELS.items():
        best = None
        for w0 in (4.0, 12.0, 24.0):
            x0 = list(model[2])
            x0[1] = w0
            p, v = nelder_mead(lambda q: rms(model, q, summary), x0, model[3])
            if best is None or v < best[1]:
                best = (p, v)
        p, v = best
        err = errors(model, p, summary)
        fits[name] = {"params": p.tolist(), "rms_db": v}
        law_text = "" if len(p) < 4 else f", slope s(m) = {p[2]:.3f} + {p[3]:.4f} (m - 2)"
        print(f"{name}: dBu at 0 dBFS {p[0]:.2f}, knee {p[1]:.2f} dB{law_text} -> RMS {v:.3f} dB")
        for e, ee in zip(summary, err):
            if ee:
                ee = np.asarray(ee)
                print(f"   thr {e['threshold_dbu']:5.0f} ratio {e['ratio']:4.0f}: n {len(ee):3d}  mean {ee.mean():+5.2f}  "
                      f"max |err| {np.abs(ee).max():4.2f} dB")
    (path.parent / "static_fit.json").write_text(json.dumps(fits, indent=1))


if __name__ == "__main__":
    main()
