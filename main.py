"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} as a JSON
line to the matching .out file in MAKEFUN_OUTPUT_DIR.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure Python standard library.
"""

import json
import math
import os
import sys


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def qtl(sorted_xs, p):
    n = len(sorted_xs)
    if n == 0:
        return 0.0
    i = int(p * (n - 1))
    return sorted_xs[i]


# ---------------------------------------------------------------------------
# Series preparation
# ---------------------------------------------------------------------------

def split_floor(ts, lv):
    """Return indices of active readings.

    Inactive periods log low floor readings that form a separate low mode in
    log space.  Look for the largest multiplicative gap among the lower 60%
    of values; if the gap is wide enough, everything below it is floor.
    """
    n = len(lv)
    order = sorted(range(n), key=lambda i: lv[i])
    slv = [lv[i] for i in order]
    cut = max(2, int(0.6 * n))
    best_gap = 0.0
    best_k = -1
    for k in range(1, cut):
        g = slv[k] - slv[k - 1]
        if g > best_gap:
            best_gap = g
            best_k = k
    if best_k > 0 and best_gap > math.log(2.2):
        thr = 0.5 * (slv[best_k - 1] + slv[best_k])
        act = [i for i in range(n) if lv[i] > thr]
        # A split that leaves almost nothing active is not a floor split.
        if len(act) >= 4:
            return act

    # Wide-gap method over the full range: when floor readings dominate
    # the series, the floor/active gap sits above the 60% scan window.
    bg = 0.0
    bk = -1
    for k in range(1, n - 3):
        g = slv[k] - slv[k - 1]
        if g > bg:
            bg = g
            bk = k
    if bk > 0 and bg > math.log(4.0):
        thr = 0.5 * (slv[bk - 1] + slv[bk])
        act = [i for i in range(n) if lv[i] > thr]
        if len(act) >= 4:
            return act

    # Anchor method: floor readings cluster tightly around a low level.
    # Take the 10th percentile as the anchor; the floor mode sits within
    # ~1.6x of it.  Accept the split only if the two modes are clearly
    # separated and the floor readings recur across the series span (a
    # series that merely starts low, e.g. a rise, is not split).
    f0 = qtl(slv, 0.10)
    thr = f0 + math.log(1.6)
    low = [i for i in range(n) if lv[i] <= thr]
    high = [i for i in range(n) if lv[i] > thr]
    if 0.03 * n <= len(low) <= 0.70 * n and len(high) >= 4:
        med_lo = median([lv[i] for i in low])
        med_hi = median([lv[i] for i in high])
        span = ts[-1] - ts[0] if n > 1 else 0.0
        low_span = (max(ts[i] for i in low) - min(ts[i] for i in low)
                    if len(low) > 1 else 0.0)
        if med_hi - med_lo > math.log(2.0) and low_span >= 0.4 * span:
            return high
    return list(range(n))


def mark_glitches(at, al):
    """Flag isolated one-reading spikes inside the active series.

    A glitch is a single reading far above the local level whose immediate
    active neighbours sit far below it.  Glitches still count as active
    readings (rules A/B) but are removed before shape analysis.
    """
    m = len(al)
    gl = [False] * m
    for j in range(m):
        lo = None
        hi = None
        if j > 0:
            lo = al[j - 1]
        if j < m - 1:
            hi = al[j + 1]
        neigh = [x for x in (lo, hi) if x is not None]
        if not neigh:
            continue
        base = median(neigh)
        if al[j] - base > math.log(3.0):
            # also require the neighbours to agree with each other, so a
            # genuine step edge is not mistaken for a glitch
            if len(neigh) == 2 and abs(neigh[0] - neigh[1]) < math.log(1.8):
                gl[j] = True
            elif len(neigh) == 1:
                gl[j] = True
    return gl


def refine_rise_onset(ct, cl, j_clear, base, delta):
    delta_cross = 0.5 * delta
    """Refine the onset of a sustained rise by tangent extrapolation.

    A gradual rise leaves the baseline before any level threshold trips.
    Fit a least-squares line to the first clearly-departed points and
    report where that line crosses the baseline level.
    """
    xs = ct[j_clear:j_clear + 12]
    ys = cl[j_clear:j_clear + 12]
    k = len(xs)
    if k < 4:
        return None
    mx = sum(xs) / k
    my = sum(ys) / k
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(k))
    b = sxy / sxx
    if b <= 1e-9:
        return None
    # An abrupt jump followed by a flat stretch (e.g. stage one of a
    # two-stage rise) has no meaningful tangent: keep the plain boundary.
    if b * (xs[-1] - xs[0]) < 0.3 * (my - base):
        return None
    a = my - b * mx
    tc = (base - a) / b
    lo = ct[j_clear] - 16.0
    hi = ct[j_clear]
    tc = min(max(tc, lo), hi)
    estimates = [tc]
    # Raw crossing time of the half-delta level: the pure tangent
    # overshoots early on convex rises and the raw crossing runs late on
    # slow linear ones.
    for k in range(max(1, j_clear - 12), len(ct)):
        if cl[k] >= base + delta_cross and \
                median(cl[k:k + 5]) >= base + delta_cross:
            estimates.append(0.5 * (ct[k - 1] + ct[k]))
            break
    # Quadratic crossing: hugs a convex (accelerating) rise better than
    # the straight tangent.
    quad = quad_crossing(ct, cl, j_clear, base)
    if quad is not None and lo <= quad <= hi:
        estimates.append(quad)
    return median(estimates)


def quad_crossing(ct, cl, j_clear, base):
    """Fit y = a + b t + c t^2 to the first clearly-departed points and
    solve for where the curve crosses the baseline level."""
    xs = ct[j_clear:j_clear + 16]
    ys = cl[j_clear:j_clear + 16]
    k = len(xs)
    if k < 6:
        return None
    # Normal equations for the quadratic least-squares fit.
    s = [0.0] * 5
    ty = [0.0] * 3
    for i in range(k):
        x = xs[i]
        p = 1.0
        for e in range(5):
            s[e] += p
            if e < 3:
                ty[e] += p * ys[i]
            p *= x
    mtx = [[s[0], s[1], s[2], ty[0]],
           [s[1], s[2], s[3], ty[1]],
           [s[2], s[3], s[4], ty[2]]]
    # Gaussian elimination with partial pivoting.
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(mtx[r][col]))
        if abs(mtx[piv][col]) < 1e-12:
            return None
        mtx[col], mtx[piv] = mtx[piv], mtx[col]
        for r in range(3):
            if r != col:
                f = mtx[r][col] / mtx[col][col]
                for cc in range(col, 4):
                    mtx[r][cc] -= f * mtx[col][cc]
    a = mtx[0][3] / mtx[0][0]
    b = mtx[1][3] / mtx[1][1]
    c = mtx[2][3] / mtx[2][2]
    if abs(c) < 1e-12:
        if b <= 1e-9:
            return None
        return (base - a) / b
    disc = b * b - 4.0 * c * (a - base)
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    roots = [(-b - sq) / (2.0 * c), (-b + sq) / (2.0 * c)]
    cand = [r for r in roots if ct[j_clear] - 16.0 <= r <= ct[j_clear]]
    if not cand:
        return None
    return max(cand)


# ---------------------------------------------------------------------------
# Level tracking on the cleaned active series
# ---------------------------------------------------------------------------

def rolling_median(al, w):
    """Centred rolling median with odd window w (index space)."""
    m = len(al)
    h = w // 2
    out = []
    for j in range(m):
        a = max(0, j - h)
        b = min(m, j + h + 1)
        out.append(median(al[a:b]))
    return out


def first_departure(lev, base, delta, hold):
    """First index where lev reaches base+delta and the departure persists:
    the next `hold` points stay at/above base+delta*0.55 and the local
    median of the following points stays departed (a brief high patch at
    the very start, e.g. a restart transient, does not count)."""
    m = len(lev)
    for j in range(3, m):
        if lev[j] >= base + delta:
            ok = True
            for k in range(j, min(m, j + hold)):
                if lev[k] < base + delta * 0.55:
                    ok = False
                    break
            if ok:
                seg = lev[j:j + 15]
                if median(seg) < base + delta * 0.7:
                    ok = False
            if ok:
                return j
    return -1


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    lv = [math.log(v) for v in vs]

    act = split_floor(ts, lv)
    at = [ts[i] for i in act]
    al = [lv[i] for i in act]

    # Rules A and B take precedence regardless of shape.  Glitches during
    # active periods count as active readings, floor readings do not.
    if len(act) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    gl = mark_glitches(at, al)
    ct = [at[j] for j in range(len(at)) if not gl[j]]
    cl = [al[j] for j in range(len(at)) if not gl[j]]
    m = len(cl)
    if m < 10:
        return "no_change", None

    lev = rolling_median(cl, 7 if m >= 14 else 5)

    # Head baseline: robust level of the early part of the series.
    head_n = max(6, min(m // 3, 40))
    base = median(cl[:head_n])
    head_spread = median([abs(x - base) for x in cl[:head_n]]) * 1.4826
    delta = max(math.log(1.20), 3.0 * head_spread)
    delta = min(delta, math.log(1.6))

    j0 = first_departure(lev, base, delta, hold=4)
    if j0 < 0:
        return "no_change", None

    # Refine onset: walk back over raw points that already sit above a
    # low threshold (ramp starts count as onset).  Raw points, not the
    # centred rolling median: the centred window leaks future elevated
    # points backwards and would drag the onset too early.
    lo_thr = base + delta * 0.45
    j_on = j0
    steps = 0
    while j_on > 0 and steps < 10 and cl[j_on - 1] >= lo_thr:
        j_on -= 1
        steps += 1
    # If the crossing is a single-point artefact, keep j0.
    if j0 - j_on > 6 and median(cl[j_on:j0 + 1]) < base + delta * 0.5:
        j_on = j0

    pre_t = ct[:j_on]
    post_t = ct[j_on:]
    post_l = cl[j_on:]
    onset_t = 0.5 * (ct[j_on - 1] + ct[j_on]) if j_on > 0 else ct[0]

    # -- Rule C: a clear upward departure only at the very end -------------
    tail_span = at[-1] - (0.5 * (at[len(at) - len(post_t) - 1] + post_t[0])
                          if len(at) > len(post_t) else at[0])
    post_span_all = at[-1] - post_t[0] if post_t else 0.0
    is_tail_only = len(post_t) <= 6 or post_span_all < 14.0
    if is_tail_only:
        # Nothing earlier to classify: this is the only departure.
        if 2 <= len(post_t) <= 5 and tail_span < 7.0:
            return "insufficient_data", None
        if len(post_t) == 6 or 7.0 <= post_span_all < 14.0:
            return "insufficient_data", None
        if len(post_t) < 2:
            return "no_change", None
        # 7+ readings but compressed into <7 days: cannot confirm.
        if post_span_all < 7.0:
            return "insufficient_data", None

    # -- Confirmation gates -------------------------------------------------
    pre_ok = len(pre_t) >= 6 and (pre_t[-1] - pre_t[0]) >= 10.0 if pre_t else False
    post_ok = len(post_t) >= 7 and (post_t[-1] - post_t[0]) >= 14.0
    if not (pre_ok and post_ok):
        return "insufficient_data", None

    # -- Shape of the post-onset segment ------------------------------------
    post_med = median(post_l)
    tail_n = max(3, len(post_l) // 4)
    tail_med = median(post_l[-tail_n:])
    elev = [x for x in post_l if x > base + delta * 0.8]
    elev_med = median(elev) if elev else base
    # Recovered = the tail sits much closer to the baseline than to the
    # elevated level ("fully or mostly" back).  A step's plateau stays at
    # the elevated level, so its tail ratio is ~1 and it is not recovered.
    recovered = (len(elev) >= 4
                 and elev_med > base + delta
                 and tail_med - base < 0.6 * (elev_med - base))

    if recovered:
        # A post-gap elevation that starts at its peak and decays straight
        # back is a restart transient, not a genuine spike.
        peak_j = max(range(len(post_l)), key=lambda j: post_l[j])
        if peak_j <= 1 and len(post_l) >= 5:
            decay_ok = all(post_l[j + 1] <= post_l[j] + delta * 0.4
                           for j in range(len(post_l) - tail_n))
            if decay_ok:
                return "no_change", None
        return "spike_recovery", onset_t

    # Step vs sustained rise: does the level keep climbing after the
    # transition?  Compare the middle and last thirds of the post segment.
    third = max(2, len(post_l) // 3)
    mid_med = median(post_l[third:2 * third]) if len(post_l) >= 6 else post_med
    last_med = median(post_l[-third:])
    if last_med - mid_med > max(math.log(1.16), 2.5 * head_spread):
        refined = refine_rise_onset(ct, cl, j0, base, delta)
        if refined is not None:
            onset_t = refined
        return "sustained_rise", onset_t
    return "step_stable", onset_t


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
        label, onset = classify(ts, vs)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
