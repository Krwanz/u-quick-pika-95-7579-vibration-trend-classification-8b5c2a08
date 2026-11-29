#!/usr/bin/env python3
"""Vibration trend classification and change-onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} per matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure Python 3 standard library, deterministic.

Method (all work in log space, where multiplicative level changes are
additive and the noise is roughly homoscedastic):
  1. Split off low "floor" readings logged during inactive periods
     (a clear log gap, validated by the readings' time pattern).
  2. Flag isolated sensor glitches (single readings far from neighbours).
  3. Rules A/B: too few active readings, or too short an active span,
     mean insufficient_data, whatever the shape.
  4. A spike is a bump in a rolling median that rises clearly above the
     baseline and later returns most of the way toward it.
  5. Otherwise a single change point is found by a constant/constant
     scan; a change counts only if the level shift is large enough and
     significant.  A rise keeps climbing in the late post-onset window,
     a step sits on its plateau.
  6. A rise's onset is the last time the smoothed series was still at
     the early baseline level (a slow-starting rise leaves the baseline
     band only gradually, so a kink fit is biased).
  7. Rule C: a clear upward departure of only 2-5 readings at the very
     end, too short to confirm, means insufficient_data.
"""

import json
import math
import os
import sys

# --- tunables (log-space; values are positive amplitudes) -------------------
FLOOR_GAP_MIN = 0.35        # min log gap that can separate floor from active
FLOOR_MAX_SHARE = 0.50      # floor cluster is at most half the readings
CHANGE_MAG = 0.15           # min log level shift that counts as a real change
SPIKE_ELEV_MIN = 0.25       # min log elevation of a spike's middle (median)
SPIKE_PEAK_MIN = 0.40       # min log elevation of a spike's highest reading
SPIKE_RECOVERY_RATIO = 0.5  # end level must be this close to baseline vs peak
SPIKE_BUMP_MIN = 0.20       # rolling-median elevation that marks a bump
RISE_LATE_MIN = 0.12        # min fitted log rise over the late post-onset window
T_STAT_MIN = 3.0            # min t-statistic for a level / slope difference
GLITCH_DEV = 1.0            # log deviation from neighbours that marks a glitch
GLITCH_NEIGHBOUR = 0.6      # neighbours must agree this closely (log) for a glitch
TAIL_MAG = 0.15             # min log elevation of a tail departure (rule C)
TAIL_TIME = 7.0             # rule C: last active time minus departure midpoint
MIN_ACTIVE = 15             # rule A: fewer active readings -> insufficient_data
MIN_SPAN = 14.0             # rule B: active span under 14 days -> insufficient_data
ONSET_BAND = 0.15           # "still at baseline" band (log) for rise onsets


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _seg_const_sse(pz, pz2, a, b):
    """SSE of a constant fit to z[a:b] from prefix sums."""
    n = b - a
    if n <= 0:
        return 0.0
    s = pz[b] - pz[a]
    s2 = pz2[b] - pz2[a]
    v = s2 - s * s / n
    return v if v > 0.0 else 0.0


def _seg_lin_sse(pu, pu2, pz, puz, pz2, a, b):
    """SSE of a linear fit z ~ u to z[a:b] from prefix sums (u centred time)."""
    n = b - a
    if n <= 1:
        return 0.0
    su = pu[b] - pu[a]
    su2 = pu2[b] - pu2[a]
    sz = pz[b] - pz[a]
    suz = puz[b] - puz[a]
    sz2 = pz2[b] - pz2[a]
    den = n * su2 - su * su
    if den <= 1e-12:
        return _seg_const_sse(pz, pz2, a, b)
    beta = (n * suz - su * sz) / den
    alpha = (sz - beta * su) / n
    v = sz2 - alpha * sz - beta * suz
    return v if v > 0.0 else 0.0


def _lin_fit(pu, pu2, pz, puz, a, b):
    """Least-squares (alpha, beta) of z ~ u on [a, b); None if degenerate."""
    n = b - a
    if n < 2:
        return None
    su = pu[b] - pu[a]
    su2 = pu2[b] - pu2[a]
    sz = pz[b] - pz[a]
    suz = puz[b] - puz[a]
    den = n * su2 - su * su
    if den <= 1e-12:
        return None
    beta = (n * suz - su * sz) / den
    alpha = (sz - beta * su) / n
    return alpha, beta


def _slope_tstat(pu, pu2, pz, puz, pz2, a, b):
    """(beta, t-statistic) of the linear fit z ~ u on [a, b)."""
    n = b - a
    if n < 3:
        return None
    fit = _lin_fit(pu, pu2, pz, puz, a, b)
    if fit is None:
        return None
    alpha, beta = fit
    sz2 = pz2[b] - pz2[a]
    sz = pz[b] - pz[a]
    suz = puz[b] - puz[a]
    sse = sz2 - alpha * sz - beta * suz
    if sse < 0.0:
        sse = 0.0
    dof = n - 2
    if dof <= 0:
        return None
    su = pu[b] - pu[a]
    su2 = pu2[b] - pu2[a]
    sxx = su2 - su * su / n
    if sxx <= 1e-12:
        return None
    sig2 = sse / dof
    se = math.sqrt(sig2 / sxx) if sig2 > 0.0 else 0.0
    t = (beta / se) if se > 0.0 else (float("inf") if beta > 0.0 else 0.0)
    return beta, t


def _floor_split(times, vals):
    """Return the floor threshold, or None when no floor cluster is found.

    The low cluster must be separated from the rest by a clear log gap and
    must look like inactive floor readings: interleaved in time with the
    operating readings, or the operating readings concentrated in a short
    window at the end (a long inactive stretch), or dramatically lower.
    Candidate gaps are tried largest-first so a step gap never hides a
    floor gap.
    """
    n = len(vals)
    if n < 4:
        return None
    order = sorted(range(n), key=lambda i: vals[i])
    sv = [vals[i] for i in order]
    logs = [math.log(v) for v in sv]
    # The floor cluster is usually a minority, but a rule-A case can be
    # almost all floor (fewer than 15 active readings).  A large low
    # cluster is only trusted when the separation is dramatic, so a
    # spike or a step is never mistaken for floor.
    cands = []
    for k in range(2, n - 1):
        gap = logs[k] - logs[k - 1]
        share = k / n
        if share <= FLOOR_MAX_SHARE:
            if gap >= FLOOR_GAP_MIN:
                cands.append((gap, k))
        elif share <= 0.95:
            if gap >= 1.2:
                cands.append((gap, k))
    cands.sort(reverse=True)
    total_span = times[-1] - times[0]
    if total_span <= 0:
        return None
    for _gap, k in cands:
        thr = math.sqrt(sv[k - 1] * sv[k])
        low_t = [times[i] for i in range(n) if vals[i] < thr]
        high_t = [times[i] for i in range(n) if vals[i] >= thr]
        if len(low_t) < 2 or len(high_t) < 2:
            continue
        low_med = median([v for v in vals if v < thr])
        high_med = median([v for v in vals if v >= thr])
        low_max = max(v for v in vals if v < thr)
        if k / n > FLOOR_MAX_SHARE:
            # A large low cluster is only floor when it is dramatically
            # lower than the operating level: a big spike or step must
            # never be mistaken for floor.
            if low_med < 0.10 * high_med and low_max < 0.20 * high_med:
                return thr
            continue
        lo_t, hi_t = min(low_t), max(low_t)
        lo_h, hi_h = min(high_t), max(high_t)
        in_high = sum(1 for x in low_t if lo_h <= x <= hi_h) / len(low_t)
        in_low = sum(1 for x in high_t if lo_t <= x <= hi_t) / len(high_t)
        interleaved = max(in_high, in_low) > 0.5
        concentrated = (hi_h - lo_h) < 0.25 * total_span
        very_low = low_med < 0.08 * high_med and low_max < 0.15 * high_med
        if interleaved or concentrated or very_low:
            return thr
    return None


def _mark_glitches(times, z):
    """Flag isolated readings that deviate strongly from their neighbours.

    A glitch is a single reading far (in log) from the median of up to three
    neighbours on each side, while its immediate neighbours agree with that
    median. Multi-reading excursions (transients, ramps) are not glitches.
    Returns a list of booleans.
    """
    n = len(z)
    bad = [False] * n
    for i in range(n):
        neigh = [j for j in (i - 3, i - 2, i - 1, i + 1, i + 2, i + 3)
                 if 0 <= j < n]
        if len(neigh) < 2:
            continue
        m = median([z[j] for j in neigh])
        if abs(z[i] - m) <= GLITCH_DEV:
            continue
        adj = [j for j in (i - 1, i + 1) if 0 <= j < n]
        if adj and all(abs(z[j] - m) <= GLITCH_NEIGHBOUR for j in adj):
            bad[i] = True
    return bad


def _prefix_sums(us, zs):
    pu = [0.0]
    pu2 = [0.0]
    pz = [0.0]
    puz = [0.0]
    pz2 = [0.0]
    for u, z in zip(us, zs):
        pu.append(pu[-1] + u)
        pu2.append(pu2[-1] + u * u)
        pz.append(pz[-1] + z)
        puz.append(puz[-1] + u * z)
        pz2.append(pz2[-1] + z * z)
    return pu, pu2, pz, puz, pz2


def _rolling_median(z, half=2):
    m = len(z)
    out = []
    for i in range(m):
        lo = max(0, i - half)
        hi = min(m, i + half + 1)
        out.append(median(z[lo:hi]))
    return out


def _find_spike(ct, cz):
    """Find a spike (elevated bump with recovery); return (i1, i2) or None.

    A bump is a run of the rolling median clearly above the overall level.
    Its edges are refined by the biggest local median jumps, then the bump
    must show a real elevation and a recovery most of the way back toward
    the earlier level.
    """
    m = len(ct)
    if m < 15:
        return None
    sm = _rolling_median(cz, 2)
    base = median(cz)
    thr = base + SPIKE_BUMP_MIN
    runs = []
    i = 0
    while i < m:
        if sm[i] > thr:
            j = i
            while j < m and sm[j] > thr:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    best = None
    for (a, b) in runs:
        # a bump that never comes down is a step or a rise, not a spike
        if b >= m - 2:
            continue
        if ct[b - 1] - ct[a] < 1.5:
            continue
        # the spike's onset is the biggest upward jump anywhere inside
        # the bump run (a level shift earlier in the run must not win)
        i1 = a
        best_jump = None
        for j in range(max(1, a), min(m - 3, b)):
            up = median(cz[j:j + 3]) - median(cz[max(0, j - 3):j])
            if best_jump is None or up > best_jump:
                best_jump = up
                i1 = j
        # the recovery edge is the biggest downward jump after the onset
        i2 = b
        best_drop = None
        for j in range(max(i1 + 3, b - 3), min(m - 3, b + 4)):
            drop = median(cz[max(0, j - 3):j]) - median(cz[j:j + 3])
            if best_drop is None or drop > best_drop:
                best_drop = drop
                i2 = j
        if i2 - i1 < 3:
            continue
        if ct[i2 - 1] - ct[i1] < 2.0:
            continue
        # confirmed-change requirements on the onset
        if i1 < 6 or ct[i1 - 1] - ct[0] < 10.0:
            continue
        if m - i1 < 7 or ct[-1] - ct[i1] < 14.0:
            continue
        m_pre = median(cz[:i1])
        m_mid = median(cz[i1:i2])
        m_post = median(cz[i2:])
        elev = m_mid - m_pre
        if elev < SPIKE_ELEV_MIN:
            continue
        peak = max(cz[i1:i2]) - m_pre
        if peak < SPIKE_PEAK_MIN:
            continue
        rec = (m_post - m_pre) / elev if elev > 0 else 1.0
        if rec >= SPIKE_RECOVERY_RATIO:
            continue
        score = elev - 0.5 * max(0.0, rec)
        if best is None or score > best[0]:
            best = (score, i1, i2)
    if best is None:
        return None
    return best[1], best[2]


def _rise_onset(ct, cz, cap_t):
    """Last time the smoothed series was still at the early baseline level.

    A slow-starting rise leaves the baseline band only gradually, so a kink
    fit lands far too early or too late; the last still-at-baseline reading
    is the most robust onset estimate.  The scan stops at cap_t (the
    mid-rise point), so a late dip can never masquerade as the onset.
    """
    m = len(ct)
    if m < 15:
        return None
    k = max(10, m // 4)
    level0 = median(cz[:k])
    diffs = [cz[i + 1] - cz[i] for i in range(m - 1)]
    med_d = median(diffs)
    mad = median([abs(d - med_d) for d in diffs])
    sig = 1.4826 * mad / math.sqrt(2) if mad > 0 else 0.1
    delta = max(ONSET_BAND, 1.0 * sig)
    sm = _rolling_median(cz, 1)
    last = None
    for i in range(m):
        if cap_t is not None and ct[i] >= cap_t:
            break
        if sm[i] <= level0 + delta:
            last = ct[i]
    return last


def _rule_c_tail(at, az, glitch):
    """True when rule C applies: 2-5 elevated readings at the very end."""
    idx = [k for k in range(len(at)) if not glitch[k]]
    if len(idx) < MIN_ACTIVE:
        return False
    for k_tail in (2, 3, 4, 5):
        if len(idx) <= k_tail:
            continue
        tail_idx = idx[-k_tail:]
        pre_idx = idx[:-k_tail]
        base = median([az[k] for k in pre_idx])
        tail_z = [az[k] for k in tail_idx]
        tail_med = median(tail_z)
        if tail_med - base < TAIL_MAG:
            continue
        above = sum(1 for z in tail_z if z - base >= 0.10)
        if above < (k_tail + 1) // 2:
            continue
        # the departure must still be up at the end, not decayed away
        if tail_z[-1] - base < 0.10:
            continue
        # a return to an earlier high regime does not trigger C
        if _level_seen_before(pre_idx, at, az, tail_med):
            continue
        # time condition on full active timestamps (glitches included)
        first_tail_t = at[tail_idx[0]]
        pre_pos = tail_idx[0] - 1
        if pre_pos < 0:
            continue
        t_pre = at[pre_pos]
        midpoint = 0.5 * (t_pre + first_tail_t)
        if at[-1] - midpoint < TAIL_TIME:
            return True
    return False


def _level_seen_before(pre_idx, at, az, tail_med):
    """True if some sustained pre-tail stretch sat near the tail level."""
    if len(pre_idx) < 5:
        return False
    for s in range(len(pre_idx) - 4):
        w = pre_idx[s:s + 5]
        if at[w[-1]] - at[w[0]] < 5.0:
            continue
        if abs(median([az[k] for k in w]) - tail_med) < 0.12:
            if at[w[-1]] < at[pre_idx[-1]] - 7.0:
                return True
    return False


def classify(t, y):
    """Return (label, onset_time or None) for one series."""
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    # --- active vs floor -------------------------------------------------
    thr = _floor_split(t, y)
    active = [i for i in range(n) if thr is None or y[i] >= thr]
    if len(active) < MIN_ACTIVE:
        return "insufficient_data", None
    at = [t[i] for i in active]
    if at[-1] - at[0] < MIN_SPAN:
        return "insufficient_data", None

    # --- glitches (values only; glitch timestamps still count as active) --
    az = [math.log(y[i]) for i in active]
    glitch = _mark_glitches(at, az)
    clean = [k for k in range(len(active)) if not glitch[k]]
    if len(clean) < 8:
        # Too few trustworthy readings to confirm any change.
        return "no_change", None
    ct = [at[k] for k in clean]
    cz = [az[k] for k in clean]
    m = len(ct)
    t0 = ct[0]
    us = [x - t0 for x in ct]
    pu, pu2, pz, puz, pz2 = _prefix_sums(us, cz)
    sse0 = _seg_const_sse(pz, pz2, 0, m)

    def level(a, b):
        return median(cz[a:b])

    # --- spike check (a bump that rises and recovers) ----------------------
    spike = _find_spike(ct, cz)
    if spike is not None:
        i1, _i2 = spike
        onset = 0.5 * (ct[i1 - 1] + ct[i1])
        onset = min(max(onset, t[0]), t[-1])
        return "spike_recovery", onset

    # --- candidate split constraints (confirmed-change requirements) -----
    def ok_split(i):
        if i < 6 or m - i < 7:
            return False
        if ct[i - 1] - ct[0] < 10.0:
            return False
        if ct[-1] - ct[i] < 14.0:
            return False
        return True

    # --- best single step (constant / constant) ---------------------------
    best_step = None  # (sse, i)
    for i in range(m):
        if not ok_split(i):
            continue
        sse = _seg_const_sse(pz, pz2, 0, i) + _seg_const_sse(pz, pz2, i, m)
        if best_step is None or sse < best_step[0]:
            best_step = (sse, i)

    # residual scale from the step model, for significance tests
    best_sse = best_step[0] if best_step else sse0
    dof = max(m - 3, 1)
    sig = math.sqrt(best_sse / dof) if best_sse > 0 else 1e-6
    if sig <= 0:
        sig = 1e-6

    def tstat_diff(d, na, nb):
        se = sig * math.sqrt(1.0 / na + 1.0 / nb)
        if se <= 0:
            return float("inf") if d > 0 else 0.0
        return d / se

    # --- step / rise / no change ------------------------------------------
    if best_step is not None:
        _sse_s, i_s = best_step
        m_pre = level(0, i_s)
        m_post = level(i_s, m)
        d = m_post - m_pre
        if d >= CHANGE_MAG and tstat_diff(d, i_s, m - i_s) >= T_STAT_MIN:
            # rise or step? A rise keeps climbing: compare the level just
            # after the change (past any ramp) with the level at the end.
            # A step sits on its plateau, so the two levels agree.
            cand_onset = _rise_onset(ct, cz, cap_t=ct[i_s])
            is_rise = False
            if cand_onset is not None:
                early = [cz[k] for k in range(m)
                         if cand_onset + 3.0 <= ct[k] <= cand_onset + 13.0]
                late = [cz[k] for k in range(m) if ct[k] >= ct[-1] - 10.0]
                if len(early) >= 3 and len(late) >= 3:
                    diff = median(late) - median(early)
                    # significance from the within-window scatter, NOT the
                    # step-model residual: for a curved rise the step model
                    # leaves large residuals, which would hide a real climb.
                    devs = [abs(z - median(early)) for z in early]
                    devs += [abs(z - median(late)) for z in late]
                    sig_w = 1.4826 * median(devs)
                    if sig_w <= 0:
                        sig_w = sig
                    se = sig_w * math.sqrt(1.0 / len(early) + 1.0 / len(late))
                    if diff >= CHANGE_MAG and (se <= 0 or diff / se >= T_STAT_MIN):
                        is_rise = True
            if not is_rise:
                # fall back to the late post-onset slope: a rise keeps
                # climbing in the late window, a step is flat there.
                post_span = ct[-1] - ct[i_s]
                late_start_t = ct[i_s] + 0.4 * post_span
                li = i_s
                while li < m and ct[li] < late_start_t:
                    li += 1
                if m - li >= 5 and ct[-1] - ct[li] >= 7.0:
                    res = _slope_tstat(pu, pu2, pz, puz, pz2, li, m)
                    if res is not None:
                        beta, tstat = res
                        rise_fit = beta * (us[-1] - us[li])
                        if beta > 0 and tstat >= T_STAT_MIN and rise_fit >= RISE_LATE_MIN:
                            is_rise = True
            if is_rise:
                onset = cand_onset
                if onset is None:
                    onset = 0.5 * (ct[i_s - 1] + ct[i_s])
                onset = min(max(onset, t[0]), t[-1])
                return "sustained_rise", onset
            onset = 0.5 * (ct[i_s - 1] + ct[i_s])
            onset = min(max(onset, t[0]), t[-1])
            return "step_stable", onset

    # --- rule C: a clear upward departure only at the very end ------------
    if _rule_c_tail(at, az, glitch):
        return "insufficient_data", None
    return "no_change", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    y = [float(x) for x in data["values"]]
    try:
        label, onset = classify(t, y)
    except Exception:
        label, onset = "insufficient_data", None
    if onset is not None:
        onset = float(onset)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
