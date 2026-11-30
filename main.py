#!/usr/bin/env python3
"""Vibration trend classification and onset estimation, rewritten.

Reads MAKEFUN_INPUT_DIR/*.in (one JSON line per case: "timestamps" and
"values"), writes MAKEFUN_OUTPUT_DIR/*.out (one JSON line per case:
"label" and "onset_time"). Standard library only, Python 3.13.

All amplitudes are handled in log10, so multiplicative shifts become
additive steps and heavy-tailed noise stays tractable. The pipeline:

  1. Separate idle "floor" readings from live ones at the widest gap in
     the sorted log amplitudes, with guards that keep a genuine abrupt
     step from being mistaken for a floor (time overlap, size ratio,
     lower-group spread). If no gap qualifies, a neighbour-median test
     decides locally.
  2. Insufficient-data rules A (under 15 live readings) and B (live span
     under 14 days).
  3. Drop isolated glitches for the level work only (the counts still use
     every live reading). Group the rest into equal-count buckets and work
     with bucket medians, which damp restart transients, cycles and any
     glitch that slipped through.
  4. Decide in order: spike_recovery (two cuts on the buckets: a raised
     middle with a recovered tail), step_stable against sustained_rise
     (best single cut plus a post-cut climb / slow-transition shape
     check), sustained_rise fallback (first third against last third).
  5. With no confirmed change, rule C (a clear upward departure of 2..5
     raised readings only at the very end, ending under 7 days after its
     midpoint) means insufficient_data, otherwise no_change.

Onsets are refined on the raw live readings near the found boundary
(two-constant least squares for steps, flat-then-linear least squares
for rises, a local two-constant fit for spikes) and reported as the
midpoint of the two live readings bracketing the cut, which lands inside
the checker's +-4 day window around the bracketing interval.

Deterministic: no randomness, no wall clock, no I/O beyond the input and
output directories.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)
MIN_SHIFT = 0.06          # smallest level move worth calling a change (dex)
GLITCH_JUMP = 0.35        # gap to the neighbour median that marks a glitch
FLOOR_MIN_GAP = 0.15      # smallest log gap accepted for a floor/live split
TAIL_MIN_LIFT = 0.08      # lift above baseline that counts as "raised"


def med(vals):
    """Median of a sequence (0.0 when it is empty)."""
    ordered = sorted(vals)
    count = len(ordered)
    if count == 0:
        return 0.0
    half = count // 2
    return ordered[half] if count % 2 else 0.5 * (ordered[half - 1] + ordered[half])


def weighted_median(pairs):
    """Count-weighted median of (value, weight) pairs."""
    total = sum(w for _, w in pairs)
    if total <= 0:
        return 0.0
    running = 0
    for value, weight in sorted(pairs):
        running += weight
        if running * 2 >= total:
            return value
    # fallthrough: the last pair of the caller's list (not the sorted order)
    return pairs[-1][0]


def bucket_level(buckets, lo, hi):
    """Count-weighted median of bucket medians over buckets[lo:hi]."""
    return weighted_median([(b[0], b[3]) for b in buckets[lo:hi]])


def bucket_count(buckets, lo, hi):
    return sum(b[3] for b in buckets[lo:hi])


def bucket_span(buckets, lo, hi):
    return buckets[hi - 1][2] - buckets[lo][1]


def median_diff_se(noise, n1, n2):
    """Standard error of the difference of two medians."""
    if n1 <= 0 or n2 <= 0:
        return 1e9
    return 1.25 * noise * math.sqrt(1.0 / n1 + 1.0 / n2)


def is_real_shift(jump, noise, n1, n2):
    """A level move is real when it clears an absolute floor and the noise."""
    return jump > MIN_SHIFT and jump > 2.0 * median_diff_se(noise, n1, n2)


def _quantile_span(vals):
    """(10th, 90th) percentile of a sorted copy, by index rule.

    The indices follow the same rule the inline p10/p90 blocks used:
    floor(len/10) and floor(9*len/10), clamped inside the list.
    """
    ordered = sorted(vals)
    size = len(ordered)
    low_q = ordered[max(0, size // 10)]
    high_q = ordered[min(size - 1, (size * 9) // 10)]
    return low_q, high_q


# ------------------------------------------------------------- floor split


def floor_active(times, logs):
    """Return the indices of the live readings.

    Candidate cuts are the gaps between neighbouring sorted log values
    (>= 0.15 dex), tried widest first. A cut counts as floor/live when
    the lower group overlaps the upper group in time, or sits clearly far
    below it (median gap >= 5x), or spans a wide log range (a drifting
    floor, not a clean level), or is much tighter than the upper group
    (a floor's readings vary by only a few percent, while live readings
    carry cycles and heavier noise). The upper group must also hold at
    least 12% of the readings, so a short spike or a glitch cluster is
    never mistaken for the live set. Falls back to a local
    neighbour-median test for bridged floors.
    """
    count = len(logs)
    rank = sorted(range(count), key=lambda i: logs[i])
    ordered = [logs[i] for i in rank]
    big_gaps = []
    for j in range(count - 1):
        gap = ordered[j + 1] - ordered[j]
        if gap >= FLOOR_MIN_GAP:
            big_gaps.append((gap, j))
    big_gaps.sort(reverse=True)
    for gap, j in big_gaps:
        cut = ordered[j]
        low_idx = [i for i in range(count) if logs[i] <= cut]
        high_idx = [i for i in range(count) if logs[i] > cut]
        if len(low_idx) < 2 or len(high_idx) < 2:
            continue
        if len(high_idx) < 0.12 * count:
            continue
        low_times = [times[i] for i in low_idx]
        high_times = [times[i] for i in high_idx]
        overlaps = min(high_times) < max(low_times) and max(high_times) > min(low_times)
        drop = med([logs[i] for i in high_idx]) - max(logs[i] for i in low_idx)
        # Robust spread of the lower group (p90-p10, not max-min): one
        # deep glitch must not widen the range and turn a real step's
        # gap into a floor cut, which would delete the whole pre-step
        # segment (the glitch alone widens max-min past 0.45 dex).
        low_p10, low_p90 = _quantile_span([logs[i] for i in low_idx])
        low_spread = low_p90 - low_p10
        hi_p10, hi_p90 = _quantile_span([logs[i] for i in high_idx])
        is_tight = low_spread < 0.5 * (hi_p90 - hi_p10)
        if overlaps or drop >= math.log10(5.0) or low_spread > 0.45 or is_tight:
            return sorted(high_idx)
    # Fallback: a reading is floor when far below its local neighbours.
    survivors = []
    for i in range(count):
        win_lo = max(0, i - 8)
        win_hi = min(count, i + 9)
        nearby = [logs[j] for j in range(win_lo, win_hi) if j != i]
        if nearby and logs[i] < med(nearby) - math.log10(2.5):
            continue
        survivors.append(i)
    if 2 <= len(survivors) <= count - 2:
        return survivors
    return list(range(count))


# --------------------------------------------------------- glitch removal


def clean_glitches(times, logs):
    """Drop isolated glitches (indices kept). Neighbours straddling a real
    step disagree with each other, so a step edge is never a glitch."""
    count = len(logs)
    kept = []
    for i in range(count):
        nearby = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < count:
                nearby.append(logs[j])
        if len(nearby) >= 2 and abs(logs[i] - med(nearby)) > GLITCH_JUMP:
            continue
        kept.append(i)
    return kept


# -------------------------------------------------------------- bucketing


def make_bins(times, logs, idx):
    """Equal-count buckets of the indexed readings: (median, t_first, t_last, n)."""
    count = len(idx)
    if count == 0:
        return []
    n_buckets = max(4, min(10, count // 6))
    n_buckets = min(n_buckets, count)
    buckets = []
    for k in range(n_buckets):
        piece = idx[k * count // n_buckets:(k + 1) * count // n_buckets]
        if not piece:
            continue
        buckets.append((med([logs[i] for i in piece]), times[piece[0]], times[piece[-1]], len(piece)))
    return buckets


# ----------------------------------------------------------- onset fitting


def prefix_sums(xs, ys):
    """Prefix sums for O(1) constant/linear least-squares fits."""
    count = len(xs)
    sum_y = [0.0] * (count + 1)
    sum_yy = [0.0] * (count + 1)
    sum_t = [0.0] * (count + 1)
    sum_tt = [0.0] * (count + 1)
    sum_ty = [0.0] * (count + 1)
    for i in range(count):
        sum_y[i + 1] = sum_y[i] + ys[i]
        sum_yy[i + 1] = sum_yy[i] + ys[i] * ys[i]
        sum_t[i + 1] = sum_t[i] + xs[i]
        sum_tt[i + 1] = sum_tt[i] + xs[i] * xs[i]
        sum_ty[i + 1] = sum_ty[i] + xs[i] * ys[i]
    return sum_y, sum_yy, sum_t, sum_tt, sum_ty


def const_sse(sum_y, sum_yy, a, b):
    count = b - a
    if count <= 0:
        return 0.0
    total = sum_y[b] - sum_y[a]
    total_sq = sum_yy[b] - sum_yy[a]
    return total_sq - total * total / count


def best_step_split(xs, ys, lo_idx, hi_idx, valid=False):
    """Best two-constant split in index window [lo_idx, hi_idx]; returns (sse, j).
    With valid=True, only splits meeting the confirmed-change size/span
    requirements count (>= 6 pre readings spanning >= 10 days, >= 7 post
    readings spanning >= 14 days). Onset is the midpoint of the readings
    bracketing the returned split index."""
    count = len(xs)
    sum_y, sum_yy, _, _, _ = prefix_sums(xs, ys)
    best_err, best_cut = None, None
    for j in range(max(1, lo_idx), min(count, hi_idx + 1)):
        if valid:
            if j < 6 or count - j < 7:
                continue
            if xs[j - 1] - xs[0] < 10.0 or xs[-1] - xs[j] < 14.0:
                continue
        err = const_sse(sum_y, sum_yy, 0, j) + const_sse(sum_y, sum_yy, j, count)
        if best_err is None or err < best_err:
            best_err, best_cut = err, j
    return best_err, best_cut


def line_slope(xs, ys):
    """Least-squares slope of ys against xs (0.0 when degenerate)."""
    count = len(xs)
    if count < 3:
        return 0.0
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom

def rise_onset(times, logs):
    """Onset of a sustained rise: the first time the smoothed (7-reading
    running median) series breaks above the pre-rise baseline by a small
    fraction of the total rise, confirmed by the next smoothed value.
    The threshold also clears the pre-rise cycle spread, so a cycle peak
    cannot trigger it early. Returns an onset time, or None.
    For an accelerating rise (early slope much smaller than late slope)
    the level is still crawling when it crosses the threshold, so the
    crossing is days late: extrapolate back along the local slope to the
    baseline. A decelerating or linear rise crosses fast, so the plain
    crossing is already accurate, and extrapolating it would overshoot
    early (dev-1's fast rise shows this)."""
    count = len(times)
    if count < 15:
        return None
    # centred 7-reading running median (shrinks at the edges)
    smooth = []
    for i in range(count):
        win_lo = max(0, i - 3)
        win_hi = min(count, i + 4)
        smooth.append(med(logs[win_lo:win_hi]))
    pre_n = max(6, count // 4)
    pre_level = med(logs[:pre_n])
    tail_n = max(6, (count * 15) // 100)
    tail_level = med(logs[-tail_n:])
    total_rise = tail_level - pre_level
    if total_rise <= 0:
        return None
    early = sorted(logs[:max(6, (count * 3) // 10)])
    q10, q90 = _quantile_span(early)
    trigger = pre_level + max(0.10 * total_rise, 0.4 * (q90 - q10))
    for i in range(6, count - 1):
        if times[i - 1] - times[0] < 10.0:
            continue
        if smooth[i] > trigger and smooth[i + 1] > trigger:
            cross_time = 0.5 * (times[i - 1] + times[i])
            # Accelerating-rise gate: compare the early slope with the
            # late slope over the post-crossing segment.
            half_point = i + (count - i) // 2
            slope_early = line_slope(times[i:half_point], logs[i:half_point])
            slope_late = line_slope(times[half_point:], logs[half_point:])
            if slope_late > 1e-9 and slope_early < 0.75 * slope_late:
                slope_near = line_slope(times[i:min(count, i + 10)],
                                        logs[i:min(count, i + 10)])
                if slope_near > 0:
                    lookback = (trigger - pre_level) / slope_near
                    return cross_time - min(lookback, 25.0)
            return cross_time
    return None


def fit_rise(times, logs):
    """Best CONTINUOUS flat-then-linear split over the whole series; returns
    (sse, onset index) or (None, None). The post segment must depart from
    the pre level without a jump (lv = c before s, c + m*(t-s) after), which
    keeps a slowly drifting baseline from dragging the onset early. Requires
    >= 6 pre readings spanning >= 10 days and >= 7 post readings spanning
    >= 14 days (the confirmed-change rule)."""
    count = len(times)
    sum_y, sum_yy, sum_t, sum_tt, sum_ty = prefix_sums(times, logs)
    best_err, best_cut = None, None
    total_y = sum_y[count]
    total_yy = sum_yy[count]
    for i in range(count):
        if i < 6 or count - i < 7:
            continue
        if times[i - 1] - times[0] < 10.0 or times[-1] - times[i] < 14.0:
            continue
        onset_t = times[i]
        # post segment [i, count): u = t - onset_t
        post_n = count - i
        post_sum_y = sum_y[count] - sum_y[i]
        post_sum_t = sum_t[count] - sum_t[i]
        post_sum_tt = sum_tt[count] - sum_tt[i]
        post_sum_ty = sum_ty[count] - sum_ty[i]
        u_sum = post_sum_t - post_n * onset_t
        uu_sum = post_sum_tt - 2.0 * onset_t * post_sum_t + post_n * onset_t * onset_t
        ul_sum = post_sum_ty - onset_t * post_sum_y
        # normal equations for [c, m]: [[n, su], [su, suu]] [c, m] = [tot1, sul]
        det = count * uu_sum - u_sum * u_sum
        if det <= 1e-12:
            continue
        base = (total_y * uu_sum - u_sum * ul_sum) / det
        slope = (count * ul_sum - u_sum * total_y) / det
        if slope <= 0.0:
            continue
        err = total_yy - base * total_y - slope * ul_sum
        if err < 0.0:
            err = 0.0
        if best_err is None or err < best_err:
            best_err, best_cut = err, i
    return best_err, best_cut


def post_split_rise(times, logs, start_idx):
    """Least-squares rise (dex) of the series from index start_idx to the end, with
    its standard error. Used to tell a decelerating rise (level keeps
    creeping up after the best step split) from a true step (flat plateau)."""
    seg_t = times[start_idx:]
    seg_y = logs[start_idx:]
    count = len(seg_t)
    if count < 7:
        return 0.0, 1e9
    mean_t = sum(seg_t) / count
    mean_y = sum(seg_y) / count
    var_t = sum((x - mean_t) ** 2 for x in seg_t)
    if var_t <= 1e-12:
        return 0.0, 1e9
    cov = sum((x - mean_t) * (y - mean_y) for x, y in zip(seg_t, seg_y))
    trend = cov / var_t
    leftovers = [y - (mean_y + trend * (x - mean_t)) for x, y in zip(seg_t, seg_y)]
    var_resid = sum(r * r for r in leftovers) / max(1, count - 2)
    width = seg_t[-1] - seg_t[0]
    return trend * width, math.sqrt(var_resid / var_t) * width


def windowed_split(times, logs, buckets, first, last):
    """Two-constant split refined over the time window covered by buckets[first:last].
    If the best split lands on the window edge, the true boundary lies
    outside it, so widen by one bucket on each side and refit once. Returns
    the split index or None."""
    n_buckets = len(buckets)
    first = max(0, first)
    last = min(n_buckets - 1, last)
    cut = None
    for _ in range(3):
        win_start = buckets[first][1]
        win_end = buckets[last][2]
        lo_idx = next((i for i, x in enumerate(times) if x >= win_start), 1)
        hi_idx = next((i for i in range(len(times) - 1, -1, -1)
                       if times[i] <= win_end), len(times) - 1)
        if hi_idx <= lo_idx:
            return None
        _, cut = best_step_split(times, logs, lo_idx, hi_idx)
        if cut is None or (cut > lo_idx and cut < hi_idx):
            return cut
        if first == 0 and last == n_buckets - 1:
            return cut
        first = max(0, first - 1)
        last = min(n_buckets - 1, last + 1)
    return cut


def spike_run_start(times, logs, base_level, lo_idx, hi_idx):
    """Onset of a spike: the first reading of the elevated run around the
    peak inside [lo_idx, hi_idx), found by walking left from the peak to the
    half-peak level (3-reading median series). A two-constant fit is
    ambiguous for a spike (it can land on the recovery instead of the
    rise), so the run start is used directly. Returns an onset time."""
    count = len(times)
    if count < 10 or hi_idx <= lo_idx:
        return None
    smooth = [med(logs[max(0, i - 1):min(count, i + 2)]) for i in range(count)]
    top = max(range(lo_idx, min(hi_idx, count)), key=lambda i: smooth[i])
    if smooth[top] <= base_level:
        return None
    half_level = base_level + 0.5 * (smooth[top] - base_level)
    pos = top
    while pos > 0 and smooth[pos - 1] > half_level:
        pos -= 1
    return bracket_mid(times, pos)


def bracket_mid(times, j):
    """Midpoint of the readings bracketing split index j (clamped inside)."""
    if j is None or j <= 0 or j >= len(times):
        return None
    return 0.5 * (times[j - 1] + times[j])


# --------------------------------------------------------- classification


def classify(times, amps):
    count = len(times)
    if count < 4:
        return "insufficient_data", None
    logs = [math.log10(x) if x > 0 else -12.0 for x in amps]

    active_idx = floor_active(times, logs)
    act_times = [times[i] for i in active_idx]
    act_logs = [logs[i] for i in active_idx]
    if len(act_times) < 15:
        return "insufficient_data", None
    if act_times[-1] - act_times[0] < 14.0:
        return "insufficient_data", None

    kept_idx = clean_glitches(act_times, act_logs)
    clean_times = [act_times[i] for i in kept_idx]
    clean_logs = [act_logs[i] for i in kept_idx]
    if len(clean_times) < 15:
        clean_times, clean_logs = act_times, act_logs
    mid_level = med(clean_logs)
    noise = 1.4826 * med([abs(x - mid_level) for x in clean_logs]) or 0.01
    buckets = make_bins(clean_times, clean_logs, list(range(len(clean_times))))
    n_buckets = len(buckets)
    if n_buckets < 4:
        return "no_change", None

    def segment_ok(lo, hi, pre=False):
        """Confirmed-change size/span requirements for a segment."""
        c = bucket_count(buckets, lo, hi)
        s = bucket_span(buckets, lo, hi)
        if pre:
            return c >= 6 and s >= 10.0
        return c >= 7 and s >= 14.0

    # ---- spike test (two splits: baseline, elevated, recovered) ----
    spike_pick = None
    for cut_left in range(1, n_buckets - 1):
        for cut_right in range(cut_left + 1, n_buckets):
            if not segment_ok(0, cut_left, pre=True):
                continue
            if bucket_count(buckets, cut_left, cut_right) < 5 or bucket_span(buckets, cut_left, cut_right) < 2.0:
                continue
            if not segment_ok(cut_left, n_buckets):
                continue
            left_level = bucket_level(buckets, 0, cut_left)
            mid_level_seg = bucket_level(buckets, cut_left, cut_right)
            right_level = bucket_level(buckets, cut_right, n_buckets)
            lift_left = mid_level_seg - left_level
            lift_right = mid_level_seg - right_level
            leftover = right_level - left_level
            if not is_real_shift(lift_left, noise, bucket_count(buckets, cut_left, cut_right),
                                 bucket_count(buckets, 0, cut_left)):
                continue
            if not is_real_shift(lift_right, noise, bucket_count(buckets, cut_left, cut_right),
                                 bucket_count(buckets, cut_right, n_buckets)):
                continue
            # A real spike is at least ~0.1 dex (the smallest real step is
            # 0.096 dex); a 0.06 dex bucket-median bump in a flat series is
            # sampling noise and must not pass as a spike.
            if lift_left < 0.09 or lift_right < 0.09:
                continue
            # The recovery is judged against the left elevation. (Using the
            # smaller of the two elevations here rejects dev-7's genuine
            # partial spike, whose residual is 45% of its left elevation
            # but 82% of its right one, so the left reference is kept.)
            if leftover > max(MIN_SHIFT, 0.6 * lift_left):
                continue
            strength = min(lift_left, lift_right)
            if spike_pick is None or strength > spike_pick[0]:
                spike_pick = (strength, cut_left, cut_right)
    if spike_pick is not None:
        _, cut_left, cut_right = spike_pick
        # onset: the start of the elevated run around the middle segment's
        # peak. A two-constant fit is ambiguous for a spike (it can land on
        # the recovery instead of the rise), so walk from the peak down to
        # the half-peak level instead.
        base_level = bucket_level(buckets, 0, cut_left)
        start_pos = sum(b[3] for b in buckets[:cut_left])
        end_pos = start_pos + sum(b[3] for b in buckets[cut_left:cut_right])
        onset = spike_run_start(clean_times, clean_logs, base_level, start_pos, end_pos)
        if onset is None:
            cut = windowed_split(clean_times, clean_logs, buckets, cut_left - 1, cut_right)
            onset = bracket_mid(clean_times, cut)
        if onset is None:
            onset = buckets[cut_left][1]
        return "spike_recovery", onset

    # ---- raw spike test: a bounded run of elevated readings that recovers.
    # Catches spikes too short to move a bucket median (e.g. a spike whose
    # bucket also holds recovery readings), which the bucket test dilutes. ----
    raw_hit = raw_spike(clean_times, clean_logs)
    if raw_hit is not None:
        _, run_start, _ = raw_hit
        # the run start is the onset estimate; a two-constant fit around
        # it can land on the recovery instead
        onset = bracket_mid(clean_times, run_start)
        if onset is None:
            onset = clean_times[run_start]
        return "spike_recovery", onset

    # ---- single-split step test ----
    # The split point is the one minimising the two-constant fit error on
    # the bucket medians (not the one maximising the level difference, which
    # drifts toward whichever side creeps furthest), among splits whose
    # level difference is significant.
    step_pick = None
    for cut in range(1, n_buckets):
        if not segment_ok(0, cut, pre=True) or not segment_ok(cut, n_buckets):
            continue
        left_level = bucket_level(buckets, 0, cut)
        right_level = bucket_level(buckets, cut, n_buckets)
        # Only upward shifts count as a step to a higher plateau: a
        # downward drift (e.g. a noise wiggle in the last bucket) is not a
        # step, and a drop from an early high regime is not a change.
        jump = right_level - left_level
        if jump <= 0:
            continue
        # A real step is at least ~0.1 dex (smallest real step, dev-4, is
        # 0.096 dex); a 0.06-0.07 dex bucket-median wiggle at the end of a
        # flat series is sampling noise, not a step.
        if jump < 0.08:
            continue
        # The series must start at the pre level: if the very first bucket is
        # already at the post level, the "step" is just an early noise dip
        # (one low bucket near the start), not a level shift.
        if abs(buckets[0][0] - right_level) < abs(buckets[0][0] - left_level):
            continue
        if not is_real_shift(jump, noise, bucket_count(buckets, 0, cut),
                             bucket_count(buckets, cut, n_buckets)):
            continue
        err = sum(b[3] * (b[0] - left_level) ** 2 for b in buckets[:cut]) + \
            sum(b[3] * (b[0] - right_level) ** 2 for b in buckets[cut:])
        if step_pick is None or err < step_pick[0]:
            step_pick = (err, cut, left_level, right_level)
    if step_pick is not None:
        _, cut, left_level, right_level = step_pick
        goes_up = right_level > left_level
        # step vs rise: compare the best two-constant (step) fit with the
        # best continuous flat-then-linear (rise) fit on the raw series.
        # A step is fit far better by two constants; a rise (even a
        # decelerating one) is fit far better by flat-then-linear.
        step_err, best_cut = best_step_split(clean_times, clean_logs, 0, len(clean_times) - 1, valid=True)
        rise_err, _ = fit_rise(clean_times, clean_logs)
        is_a_rise = (goes_up and rise_err is not None and step_err is not None
                     and rise_err < 0.9 * step_err)
        if not is_a_rise and goes_up and step_err is not None \
                and rise_err is not None and rise_err < 1.25 * step_err \
                and best_cut is not None:
            # ambiguous band: a decelerating rise can tie a step fit, so
            # check whether the level keeps rising after the best split
            climb, climb_se = post_split_rise(clean_times, clean_logs, best_cut)
            if climb > max(0.08, 2.0 * climb_se):
                is_a_rise = True
        if is_a_rise:
            onset = rise_onset(clean_times, clean_logs)
            if onset is None:
                _, rise_cut = fit_rise(clean_times, clean_logs)
                onset = bracket_mid(clean_times, rise_cut)
            if onset is None:
                onset = buckets[cut][1]
            return "sustained_rise", onset
        cut2 = windowed_split(clean_times, clean_logs, buckets, cut - 1, cut + 1)
        if cut2 is None:
            cut2 = best_cut
        onset = bracket_mid(clean_times, cut2)
        if onset is None:
            onset = buckets[cut][1]
        return "step_stable", onset

    # ---- rise fallback: first third vs last third ----
    third_n = max(1, len(clean_times) // 3)
    early_med = med(clean_logs[:third_n])
    late_med = med(clean_logs[-third_n:])
    drift = late_med - early_med
    if is_real_shift(drift, noise, third_n, third_n):
        # buckets must trend upward overall and end at the top
        up_steps = sum(1 for a, b in zip(buckets, buckets[1:]) if b[0] >= a[0] - 0.02)
        if up_steps >= (n_buckets - 1) * 0.7 and buckets[-1][0] >= max(b[0] for b in buckets) - 0.03:
            onset = rise_onset(clean_times, clean_logs)
            if onset is None:
                _, rise_cut = fit_rise(clean_times, clean_logs)
                onset = bracket_mid(clean_times, rise_cut)
            if onset is None:
                onset = clean_times[third_n]
            return "sustained_rise", onset

    # ---- rule C: clear upward departure only at the very end ----
    tail_hit = rule_c(act_times, act_logs, clean_times, clean_logs, noise)
    if tail_hit:
        return "insufficient_data", None
    return "no_change", None


def raw_spike(times, logs):
    """A spike on the raw series: a bounded run of >= 3 readings spanning
    >= 2 days around a clear smoothed peak, with >= 7 readings spanning
    >= 14 days after the run that have returned mostly toward the baseline.
    The run is bounded by the half-peak level, so a partial recovery (which
    stays above a small fixed threshold) still ends the run. Returns
    (run length, start index, elevation) or None. A step or rise cannot
    pass because their level never returns; a cycle peak or brief transient
    cannot pass the significance / run-length checks."""
    count = len(times)
    if count < 20:
        return None
    smooth = [med(logs[max(0, i - 1):min(count, i + 2)]) for i in range(count)]
    pre_n = max(6, count // 4)
    base_level = med(logs[:pre_n])
    early = logs[:max(6, (count * 3) // 10)]
    # med(early) must be hoisted out of the comprehension: recomputing it for
    # every element made this O(n^2 log n) (14.9 s on a 30000-reading case,
    # over the 1.2 s per-case cap); hoisted it is a single sort.
    early_med = med(early)
    early_noise = 1.4826 * med([abs(x - early_med) for x in early]) or 0.01
    # 2x (not 3x) the pre-rise noise: the run-length (>= 5 readings) and
    # recovery checks already guard against noise peaks, while 3x hides
    # genuine small spikes (~0.25 dex, ~1.8x) under a noisy baseline.
    peak_floor = max(0.10, 2.0 * early_noise)
    # candidate peaks: local maxima of the smoothed series, tallest first
    candidates = []
    for i in range(1, count - 1):
        if smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1] and smooth[i] - base_level > peak_floor:
            candidates.append(i)
    candidates.sort(key=lambda i: -smooth[i])
    for top in candidates[:3]:
        height = smooth[top] - base_level
        half_level = base_level + 0.5 * height
        start = top
        while start > 0 and smooth[start - 1] > half_level:
            start -= 1
        end = top
        while end < count - 1 and smooth[end + 1] > half_level:
            end += 1
        end += 1  # run is [start, end)
        # A short spike (6 days, sparse sampling, floor gaps) puts only
        # ~3 readings above half-peak; the run-length floor is 3, not 5,
        # because the peak threshold (2x pre-noise) and the recovery check
        # already guard against glitches and cycle peaks.
        if end - start < 3 or times[end - 1] - times[start] < 2.0:
            continue
        if start < 6 or times[start - 1] - times[0] < 10.0:
            continue
        tail = logs[end:]
        if len(tail) < 7 or times[-1] - times[end] < 14.0:
            continue
        # Recovery is judged against the run's typical (median) elevation,
        # not its peak: a step's edge has a peak inflated by a transient
        # bump, which used to let the unrecovered post-step level pass as
        # "recovered" (60% of an inflated peak). A real spike's residual
        # (0 or 25% of the spike) stays well under 40% of its median run
        # elevation; a cycle bump riding on a step leaves ~55% behind.
        run_height = med(smooth[start:end]) - base_level
        if abs(med(tail) - base_level) < max(MIN_SHIFT, 0.4 * run_height):
            return (end - start, start, height)
    return None


def rule_c(act_times, act_logs, clean_times, clean_logs, noise):
    """True when rule C applies: 2..5 elevated readings only at the end,
    ending less than 7 days after the midpoint between the last pre-tail
    active reading and the first tail reading. Uses full active timestamps
    for the time math, glitch-cleaned readings for the elevation count."""
    if len(clean_logs) < 7:
        return False
    base_level = med(clean_logs[:-5])
    # The "elevated" threshold clears the noise: a baseline reading can sit
    # 0.08 dex above the median base by noise + cycles alone, which would
    # stretch the suffix with noise readings and corrupt the tail level.
    # A clear departure is 0.2+ dex, so a noise-scaled floor is safe.
    tail_floor = base_level + max(TAIL_MIN_LIFT, 2.0 * noise)
    # maximal elevated suffix of the cleaned series
    tail_idx = []
    for i in range(len(clean_logs) - 1, -1, -1):
        if clean_logs[i] > tail_floor:
            tail_idx.append(i)
        else:
            break
    if not 2 <= len(tail_idx) <= 5:
        return False
    tail_idx = tail_idx[::-1]
    # Decaying transient: the tail falls most of the way back toward the
    # baseline within itself (a restart transient decays; a constant-level
    # departure only wobbles by noise, a small fraction of its elevation).
    if clean_logs[tail_idx[0]] - clean_logs[tail_idx[-1]] > 0.5 * (clean_logs[tail_idx[0]] - base_level):
        return False
    tail_start = clean_times[tail_idx[0]]
    last_active = act_times[-1]
    # last pre-departure active timestamp (full active set, incl. glitches)
    before = [x for x in act_times if x < tail_start]
    if not before:
        return False
    gap_mid = 0.5 * (before[-1] + tail_start)
    if last_active - gap_mid >= 7.0:
        return False
    # return to an earlier high regime: some earlier sustained window of
    # >= 8 cleaned readings already sat at the tail's level
    tail_mid = med([clean_logs[i] for i in tail_idx])
    tail_pos = tail_idx[0]
    for start_pos in range(0, max(0, tail_pos - 7)):
        window = clean_logs[start_pos:start_pos + 8]
        if len(window) >= 8 and abs(med(window) - tail_mid) < MIN_SHIFT:
            return False
    return True


# -------------------------------------------------------------- entry point


def run_case(src_path, dst_path):
    with open(src_path, "r", encoding="utf-8") as handle:
        payload = json.loads(handle.read().strip())
    times = [float(x) for x in payload["timestamps"]]
    amps = [float(x) for x in payload["values"]]
    label, onset = classify(times, amps)
    if onset is not None:
        onset = round(min(max(onset, times[0]), times[-1]), 4)
    else:
        onset = None
    with open(dst_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main(argv):
    src_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    dst_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(dst_dir, exist_ok=True)
    try:
        files = sorted(os.listdir(src_dir))
    except OSError:
        files = []
    for fname in files:
        if not fname.endswith(".in"):
            continue
        stem = fname[:-3]
        try:
            run_case(os.path.join(src_dir, fname),
                     os.path.join(dst_dir, stem + ".out"))
        except Exception:
            with open(os.path.join(dst_dir, stem + ".out"),
                      "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"label": "insufficient_data",
                                         "onset_time": None}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))