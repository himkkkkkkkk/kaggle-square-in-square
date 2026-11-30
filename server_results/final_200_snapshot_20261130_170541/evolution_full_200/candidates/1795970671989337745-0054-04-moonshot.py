import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")

PROCESS_START = time.time()
WALL_BUDGET = 8.20
HARD_BUDGET = 9.35

STATS = {
    "phases": {},
    "exceptions": [],
    "seeds_valid": 0,
    "accepted_improvements": 0,
    "elapsed": 0.0,
    "best_side": None,
}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 50:
        STATS["exceptions"].append(
            {
                "phase": phase,
                "type": type(error).__name__,
                "message": str(error)[:240],
            }
        )


def bump(name, calls=0, valid=0, accepted=0, seconds=0.0):
    st = phase_stats(name)
    st["calls"] += calls
    st["valid"] += valid
    st["accepted"] += accepted
    st["seconds"] += seconds


def geo_bounds(a):
    xy = np.asarray(a, dtype=float)[:, :2]
    th = np.asarray(a, dtype=float)[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (
        float(np.min(xy[:, 0] - h)),
        float(np.max(xy[:, 0] + h)),
        float(np.min(xy[:, 1] - h)),
        float(np.max(xy[:, 1] + h)),
    )


def layout_side(layout):
    try:
        a = np.asarray(layout, dtype=float)
    except Exception:
        return 0.0
    if a.ndim != 2 or a.shape[1] < 3 or len(a) == 0:
        return 0.0
    mnx, mxx, mny, mxy = geo_bounds(a)
    return float(max(mxx - mnx, mxy - mny))


def center_layout(layout):
    a = np.asarray(layout, dtype=float).copy()
    if a.ndim != 2 or len(a) == 0:
        return a
    mnx, mxx, mny, mxy = geo_bounds(a)
    a[:, 0] -= 0.5 * (mnx + mxx)
    a[:, 1] -= 0.5 * (mny + mxy)
    return a


def wrap_angles(layout):
    a = np.asarray(layout, dtype=float).copy()
    if len(a):
        a[:, 2] = (a[:, 2] + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
    return a


def rotate_layout(layout, angle):
    a = np.asarray(layout, dtype=float).copy()
    if len(a) and abs(angle) > 1e-15:
        c, s = math.cos(angle), math.sin(angle)
        x, y = a[:, 0].copy(), a[:, 1].copy()
        a[:, 0] = c * x - s * y
        a[:, 1] = s * x + c * y
        a[:, 2] += angle
    return wrap_angles(center_layout(a))


def rotated_side(a, angle):
    c, s = math.cos(angle), math.sin(angle)
    xr = c * a[:, 0] - s * a[:, 1]
    yr = s * a[:, 0] + c * a[:, 1]
    th = a[:, 2] + angle
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return float(
        max(
            np.max(xr + h) - np.min(xr - h),
            np.max(yr + h) - np.min(yr - h),
        )
    )


def best_global_rotation(layout, coarse=48, fine=12):
    started = time.time()
    bump("global_rotation", calls=1)
    try:
        arr = center_layout(np.asarray(layout, dtype=float))
        if len(arr) <= 1:
            return arr
        cnum = max(12, int(coarse))
        angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
        sides = np.array([rotated_side(arr, float(a)) for a in angles])
        imin = int(np.argmin(sides))
        span = math.pi / (2.0 * cnum)
        best_angle, best_val = float(angles[imin]), float(sides[imin])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(best_angle - span, best_angle + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 40},
            )
            if float(res.fun) < best_val - 1e-13:
                best_angle, best_val = float(res.x), float(res.fun)
        except Exception as error:
            record_exception("rotation_scalar", error)
        for a_test in np.linspace(
            best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True
        ):
            s_test = rotated_side(arr, float(a_test))
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, float(a_test)
        out = rotate_layout(arr, best_angle)
        bump("global_rotation", valid=1, seconds=time.time() - started)
        return out
    except Exception as error:
        record_exception("best_global_rotation", error)
        bump("global_rotation", seconds=time.time() - started)
        return center_layout(np.asarray(layout, dtype=float))


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array(
        [[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float
    )
    return center_layout(arr)


def pair_data(a, first, second):
    P = len(first)
    if P == 0:
        return (
            np.zeros((0, 4), dtype=float),
            np.zeros((0, 4, 2), dtype=float),
            np.zeros((0, 4), dtype=float),
            np.zeros((0, 4), dtype=float),
        )
    x, y, th = a[:, 0], a[:, 1], a[:, 2]
    c = np.cos(th)
    s = np.sin(th)
    axes = np.empty((P, 4, 2), dtype=float)
    axes[:, 0, 0] = c[first]
    axes[:, 0, 1] = s[first]
    axes[:, 1, 0] = -s[first]
    axes[:, 1, 1] = c[first]
    axes[:, 2, 0] = c[second]
    axes[:, 2, 1] = s[second]
    axes[:, 3, 0] = -s[second]
    axes[:, 3, 1] = c[second]

    dui = axes[:, :, 0] * c[first, None] + axes[:, :, 1] * s[first, None]
    dvi = axes[:, :, 0] * (-s[first, None]) + axes[:, :, 1] * c[first, None]
    duj = axes[:, :, 0] * c[second, None] + axes[:, :, 1] * s[second, None]
    dvj = axes[:, :, 0] * (-s[second, None]) + axes[:, :, 1] * c[second, None]
    H = 0.5 * (np.abs(dui) + np.abs(dvi) + np.abs(duj) + np.abs(dvj))

    delta = np.stack((x[first] - x[second], y[first] - y[second]), axis=1)
    dot_d = np.sum(axes * delta[:, None, :], axis=2)
    return np.abs(dot_d) - H, axes, dot_d, H


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
    first, second = np.triu_indices(n, 1)
    sep, _, _, _ = pair_data(a, first, second)
    max_sep = np.max(sep, axis=1)
    overlap = np.maximum(0.0, -max_sep)
    return float(np.max(overlap)) if len(overlap) else -1.0


def is_overlap_free(layout, tol=1e-7):
    return max_overlap_layout(layout) <= tol


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if (
        arr.ndim != 2
        or arr.shape[1] != 3
        or len(arr) != n
        or not np.all(np.isfinite(arr))
    ):
        return None
    if not is_overlap_free(arr, tol=1e-7):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception:
        return None
    if not getattr(er, "valid", False):
        return None
    side = float(getattr(er, "side_length", layout_side(arr)))
    return arr, side, er


def _batch_sep(cx, cy, cth, a):
    if len(a) == 0:
        return np.zeros((len(cx), 0), dtype=float)
    cj = np.cos(a[:, 2])[None, :]
    sj = np.sin(a[:, 2])[None, :]
    ujx, ujy = cj, sj
    vjx, vjy = -sj, cj

    ci = np.cos(cth)[:, None]
    si = np.sin(cth)[:, None]
    uix, uiy = ci, si
    vix, viy = -si, ci

    dx = cx[:, None] - a[None, :, 0]
    dy = cy[:, None] - a[None, :, 1]

    t1 = np.abs(dx * uix + dy * uiy) - (
        0.5 + 0.5 * (np.abs(ujx * uix + ujy * uiy) + np.abs(vjx * uix + vjy * uiy))
    )
    t2 = np.abs(dx * vix + dy * viy) - (
        0.5 + 0.5 * (np.abs(ujx * vix + ujy * viy) + np.abs(vjx * vix + vjy * viy))
    )
    t3 = np.abs(dx * ujx + dy * ujy) - (
        0.5 + 0.5 * (np.abs(uix * ujx + uiy * ujy) + np.abs(vix * ujx + viy * ujy))
    )
    t4 = np.abs(dx * vjx + dy * vjy) - (
        0.5 + 0.5 * (np.abs(uix * vjx + uiy * vjy) + np.abs(vix * vjx + viy * vjy))
    )
    return np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))


def make_patch_cells(theta, P, Q):
    if P <= 0 or Q <= 0:
        return np.zeros((0, 2), dtype=float)
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)
    out = []
    for i in range(int(P)):
        for j in range(int(Q)):
            out.append((i * ux + j * vx, i * uy + j * vy))
    return np.asarray(out, dtype=float)


def place_patch(rel, L, corner, pad, theta):
    if len(rel) == 0:
        return np.zeros((0, 2), dtype=float), np.zeros(0, dtype=float)
    h = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    mnx, mny = float(np.min(rel[:, 0])), float(np.min(rel[:, 1]))
    mxx, mxy = float(np.max(rel[:, 0])), float(np.max(rel[:, 1]))
    half = 0.5 * float(L)

    if corner == 0:      # lower-left
        ax = -half + h - mnx + pad
        ay = -half + h - mny + pad
    elif corner == 1:    # lower-right
        ax = half - h - mxx - pad
        ay = -half + h - mny + pad
    elif corner == 2:    # upper-left
        ax = -half + h - mnx + pad
        ay = half - h - mxy - pad
    else:                # upper-right
        ax = half - h - mxx - pad
        ay = half - h - mxy - pad

    centers = rel + np.array([ax, ay], dtype=float)
    keep = (
        (np.abs(centers[:, 0]) + h <= half + 1e-9)
        & (np.abs(centers[:, 1]) + h <= half + 1e-9)
    )
    centers = centers[keep]
    return centers, np.full(len(centers), float(theta), dtype=float)


def build_patches(L, specs):
    groups = []
    for corner, theta, P, Q, pad in specs:
        rel = make_patch_cells(theta, P, Q)
        if len(rel) == 0:
            continue
        centers, ang = place_patch(rel, L, corner, pad, theta)
        if len(centers):
            groups.append(np.column_stack([centers, ang]))
    if not groups:
        return np.zeros((0, 3), dtype=float), []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            sep = _batch_sep(
                groups[i][:, 0], groups[i][:, 1], groups[i][:, 2], groups[j]
            )
            if sep.size and np.min(sep) < -1e-7:
                return None, None
    return np.vstack(groups), groups


def axis_positions_1d(L, mode):
    lo = -0.5 * L + 0.5
    hi = 0.5 * L - 0.5
    if hi < lo - 1e-12:
        return np.zeros(0, dtype=float)

    if mode == 0:
        start = math.ceil(lo - 1e-9)
        cnt = int(math.floor(hi - start + 1e-9)) + 1
        arr = start + np.arange(max(0, cnt), dtype=float)
    elif mode == 1:
        start = math.ceil(lo - 0.5 - 1e-9) + 0.5
        cnt = int(math.floor(hi - start + 1e-9)) + 1
        arr = start + np.arange(max(0, cnt), dtype=float)
    else:
        span = hi - lo
        m = int(math.floor(span + 1e-9)) + 1
        if m <= 0:
            return np.zeros(0, dtype=float)
        if mode == 2:
            start = -0.5 * (m - 1)
        elif mode == 3:
            start = hi - (m - 1)
        else:
            start = lo
        arr = start + np.arange(m, dtype=float)

    return arr[(arr >= lo - 1e-9) & (arr <= hi + 1e-9)]


def fill_score(x, y, mode):
    r2 = x * x + y * y
    if mode == 0:
        return r2                 # center first
    if mode == 1:
        return -r2                # boundary first
    if mode == 2:
        return x + y              # lower-left first
    if mode == 3:
        return -x - y             # upper-right first
    if mode == 4:
        return np.abs(x) - np.abs(y)
    if mode == 5:
        return np.maximum(np.abs(x), np.abs(y))
    return r2


AXIS_MODES = [
    (2, 2), (0, 0), (1, 1), (3, 3), (4, 4),
    (2, 0), (0, 2), (2, 4), (4, 2), (3, 1), (1, 3),
]
BINARY_MODES = [(2, 2), (0, 0), (3, 3)]


def available_count(n, L, specs, axis_modes):
    patch_layout, _ = build_patches(L, specs)
    if patch_layout is None:
        return -1
    patch_count = len(patch_layout)
    if patch_count > n:
        return -1

    best = -1
    for mx, my in axis_modes:
        xs = axis_positions_1d(L, mx)
        ys = axis_positions_1d(L, my)
        if len(xs) == 0 or len(ys) == 0:
            avail = patch_count
        else:
            X, Y = np.meshgrid(xs, ys, indexing="ij")
            axx = X.ravel()
            axy = Y.ravel()
            if patch_count:
                sep = _batch_sep(
                    axx, axy, np.zeros(len(axx), dtype=float), patch_layout
                )
                if sep.size:
                    keep = np.min(sep, axis=1) >= -1e-7
                    axx = axx[keep]
                    axy = axy[keep]
            avail = patch_count + len(axx)
        if avail > best:
            best = avail
    return best


def build_from_spec(n, L, specs, axis_modes, fill_mode):
    patch_layout, _ = build_patches(L, specs)
    if patch_layout is None:
        return None
    patch_count = len(patch_layout)
    if patch_count > n:
        return None
    need = n - patch_count
    if need == 0:
        return center_layout(wrap_angles(patch_layout))

    best_arr = None
    best_side = float("inf")
    for mx, my in axis_modes:
        xs = axis_positions_1d(L, mx)
        ys = axis_positions_1d(L, my)
        if len(xs) == 0 or len(ys) == 0:
            continue
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        axx = X.ravel()
        axy = Y.ravel()
        if patch_count:
            sep = _batch_sep(
                axx, axy, np.zeros(len(axx), dtype=float), patch_layout
            )
            if sep.size:
                keep = np.min(sep, axis=1) >= -1e-7
                axx = axx[keep]
                axy = axy[keep]
        if len(axx) < need:
            continue

        score = fill_score(axx, axy, fill_mode)
        order = np.argsort(score)[:need]
        sel = np.column_stack(
            [axx[order], axy[order], np.zeros(need, dtype=float)]
        )
        arr = (
            np.vstack([patch_layout, sel])
            if patch_count
            else sel.copy()
        )
        arr = center_layout(wrap_angles(arr))
        if not np.all(np.isfinite(arr)):
            continue
        side = layout_side(arr)
        if side < best_side - 1e-12:
            best_side = side
            best_arr = arr
    return best_arr


def candidate_pairs(target, max_area, limit):
    max_area = max(1, int(max_area))
    maxp = min(12, max(1, int(math.sqrt(max_area)) + 2))
    arr = []
    for P in range(1, maxp + 1):
        for Q in range(1, maxp + 1):
            area = P * Q
            if 1 <= area <= max_area:
                arr.append((abs(area - target), area, P, Q))
    arr.sort()
    out = []
    seen = set()
    for _, area, P, Q in arr:
        key = (P, Q)
        key2 = (Q, P)
        if key in seen or key2 in seen:
            continue
        seen.add(key)
        out.append((P, Q))
        if len(out) >= limit:
            break
    return out


def make_specs(n, rng):
    k = math.isqrt(n)
    r = n - k * k
    thetas = [0.45, 0.55, 0.635, 0.707, 0.785, 0.964]
    target_net = max(1.0, 3.0 * max(1, r))

    pairs2 = candidate_pairs(max(1.0, 1.5 * max(1, r)), n // 2, 8)
    pairs1 = candidate_pairs(target_net, n, 8)
    pairs4 = candidate_pairs(max(1.0, 0.75 * max(1, r)), max(1, n // 4), 6)

    raw = []

    # Two opposite-corner patches, same orientation and shape.
    for theta in thetas:
        for P, Q in pairs2:
            area = 2 * P * Q
            if area > n:
                continue
            for pad in (0.0, 0.06):
                for cp in ((0, 3), (1, 2)):
                    pr = abs(area - target_net) + float(rng.random()) * 0.8
                    raw.append(
                        (
                            pr,
                            [
                                (cp[0], theta, P, Q, pad),
                                (cp[1], theta, P, Q, pad),
                            ],
                        )
                    )

    # One corner patch.
    for theta in thetas:
        for P, Q in pairs1:
            area = P * Q
            if area > n:
                continue
            for pad in (0.0, 0.06):
                for c in range(4):
                    pr = abs(area - target_net) + 0.2 + float(rng.random()) * 0.8
                    raw.append((pr, [(c, theta, P, Q, pad)]))

    # Four corner patches.
    for theta in thetas:
        for P, Q in pairs4:
            area = 4 * P * Q
            if area > n:
                continue
            pr = abs(area - target_net) + 0.5 + float(rng.random())
            raw.append(
                (
                    pr,
                    [(c, theta, P, Q, 0.0) for c in range(4)],
                )
            )

    # A few mixed two-corner patches.
    if len(pairs2) >= 2:
        tries = min(60, 12 * len(thetas))
        for _ in range(tries):
            t1 = thetas[int(rng.integers(len(thetas)))]
            t2 = thetas[int(rng.integers(len(thetas)))]
            P, Q = pairs2[int(rng.integers(len(pairs2)))]
            P2, Q2 = pairs2[int(rng.integers(len(pairs2)))]
            if P * Q + P2 * Q2 > n:
                continue
            cp = ((0, 3), (1, 2))[int(rng.integers(2))]
            pad = (0.0, 0.06)[int(rng.integers(2))]
            area = P * Q + P2 * Q2
            pr = abs(area - target_net) + 0.3 + float(rng.random())
            raw.append(
                (
                    pr,
                    [
                        (cp[0], t1, P, Q, pad),
                        (cp[1], t2, P2, Q2, pad),
                    ],
                )
            )

    raw.sort(key=lambda item: item[0])
    out = []
    seen = set()
    for _, spec in raw:
        key = tuple(spec)
        if key in seen:
            continue
        seen.add(key)
        out.append(spec)
    return out


def find_L_for_spec(n, spec, low, high):
    if high <= low:
        return None
    if available_count(n, high, spec, BINARY_MODES) < n:
        return None
    if available_count(n, low, spec, BINARY_MODES) >= n:
        return low

    lo = float(low)
    hi = float(high)
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if available_count(n, mid, spec, BINARY_MODES) >= n:
            hi = mid
        else:
            lo = mid
    return hi


def clamp_to_square(a, L):
    a = np.asarray(a, dtype=float).copy()
    if len(a) == 0:
        return a
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    half = 0.5 * float(L)
    if np.any(h > half + 1e-12):
        return None
    lo = -half + h
    hi = half - h
    np.clip(a[:, 0], lo, hi, out=a[:, 0])
    np.clip(a[:, 1], lo, hi, out=a[:, 1])
    return a


def shrink_relax(base, target, rng, max_iter=32, heat=0.0, stop_at=None):
    started = time.time()
    bump("shrink_relax", calls=1)
    try:
        if stop_at is not None and time.time() > stop_at:
            return None
        a = center_layout(wrap_angles(np.asarray(base, dtype=float)))
        if len(a) == 0:
            return None
        cur = layout_side(a)
        if cur <= 1e-15 or target <= 0.0:
            return None
        if target < cur - 1e-13:
            a[:, :2] *= float(target) / cur
            a = center_layout(a)

        for it in range(int(max_iter)):
            if time.time() > stop_at or time_left() < 0.03:
                return None
            a = clamp_to_square(a, target)
            if a is None:
                return None

            if heat > 0.0 and it % 4 == 0:
                k = max(1, min(len(a) // 20, len(a)))
                idx = rng.choice(len(a), size=k, replace=False)
                decay = max(0.0, 1.0 - it / float(max_iter))
                a[idx, 2] += rng.normal(0.0, heat * decay, size=len(idx))
                a = wrap_angles(a)

            first, second = np.triu_indices(len(a), 1)
            if len(first) == 0:
                if is_overlap_free(a, tol=5e-7):
                    bump("shrink_relax", valid=1, seconds=time.time() - started)
                    return center_layout(wrap_angles(a))
                continue

            sep, axes, dot_d, _ = pair_data(a, first, second)
            kaxis = np.argmax(sep, axis=1)
            max_sep = sep[np.arange(len(first)), kaxis]
            ov = max_sep < -1e-10
            if not np.any(ov):
                if is_overlap_free(a, tol=5e-7):
                    bump("shrink_relax", valid=1, seconds=time.time() - started)
                    return center_layout(wrap_angles(a))
                continue

            ids = np.nonzero(ov)[0]
            axis = axes[ids, kaxis[ids]]
            dot = dot_d[ids, kaxis[ids]]
            sgn = np.where(dot >= 0.0, 1.0, -1.0)
            v = axis * sgn[:, None]
            delta = np.minimum(-max_sep[ids], 1.5)
            f1 = first[ids]
            f2 = second[ids]
            disp = np.zeros((len(a), 2), dtype=float)
            for d in range(2):
                disp[:, d] = (
                    np.bincount(
                        f1, weights=0.5 * delta * v[:, d], minlength=len(a)
                    )
                    - np.bincount(
                        f2, weights=0.5 * delta * v[:, d], minlength=len(a)
                    )
                )
            deg = np.bincount(f1, minlength=len(a)) + np.bincount(
                f2, minlength=len(a)
            )
            disp /= np.maximum(deg, 1)[:, None]
            step = 0.65 + 0.20 * float(rng.random())
            a[:, :2] += step * disp
            if it % 10 == 0:
                a[:, 0] += rng.normal(0.0, 0.0015, size=len(a))
                a[:, 1] += rng.normal(0.0, 0.0015, size=len(a))

        a = clamp_to_square(a, target)
        if a is not None and is_overlap_free(a, tol=5e-7):
            bump("shrink_relax", valid=1, seconds=time.time() - started)
            return center_layout(wrap_angles(a))
        bump("shrink_relax", seconds=time.time() - started)
        return None
    except Exception as error:
        record_exception("shrink_relax", error)
        bump("shrink_relax", seconds=time.time() - started)
        return None


def load_incumbents():
    try:
        if INCUMBENTS.exists():
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                return loaded
    except Exception as error:
        record_exception("load_incumbents", error)
    return {}


def _dump_json(path, obj):
    try:
        text = json.dumps(obj, separators=(",", ":"))
    except Exception as error:
        record_exception("dump_json_encode", error)
        return
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except Exception as error:
        record_exception("dump_json_write", error)
        try:
            path.write_text(text)
        except Exception as error2:
            record_exception("dump_json_fallback", error2)


def write_state(nv, layout, cache):
    key = str(nv)
    changed = False
    out_val = cache.get(key)

    res = certify_candidate(nv, layout) if layout is not None else None
    if res is not None:
        arr, side, _ = res
        old = cache.get(key)
        if old is not None:
            old_res = certify_candidate(nv, old)
            if old_res is not None and old_res[1] <= side + 1e-12:
                out_val = old
            else:
                out_val = center_layout(arr).tolist()
                cache[key] = out_val
                changed = True
        else:
            out_val = center_layout(arr).tolist()
            cache[key] = out_val
            changed = True
    else:
        if key not in cache:
            g = center_layout(grid_layout(nv))
            gr = certify_candidate(nv, g)
            out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            cache[key] = out_val
            changed = True
        else:
            out_val = cache.get(key)

    if out_val is not None:
        res2 = certify_candidate(nv, out_val)
        if res2 is None:
            g = center_layout(grid_layout(nv))
            gr = certify_candidate(nv, g)
            out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            cache[key] = out_val
            changed = True

    if changed:
        _dump_json(INCUMBENTS, cache)

    _dump_json(RESULT, {key: out_val})
    STATS.update(
        {
            "n": nv,
            "seed": int(os.environ.get("SEARCH_SEED", "0")),
            "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
            "best_side": layout_side(out_val) if out_val else None,
            "elapsed": time.time() - PROCESS_START,
        }
    )
    _dump_json(STATS_PATH, STATS)


def run_algorithm():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)
    cache = load_incumbents()
    rng = np.random.default_rng(int(os.environ.get("SEARCH_SEED", "0")))

    best_layout = None
    best_side = float("inf")

    cold = os.environ.get("SEARCH_COLD_START") == "1"
    if (not cold) and key in cache:
        res = certify_candidate(n, cache[key])
        if res is not None:
            best_layout, best_side = res[0], res[1]

    if best_layout is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        else:
            best_layout, best_side = g, layout_side(g)

    if n <= 1:
        write_state(n, best_layout, cache)
        return

    root = math.isqrt(n)
    if root * root == n:
        write_state(n, best_layout, cache)
        return

    def consider(cand):
        nonlocal best_layout, best_side
        if cand is None:
            return False
        try:
            side = layout_side(cand)
        except Exception:
            return False
        if side >= best_side - 1e-10:
            return False
        res = certify_candidate(n, cand)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            STATS["accepted_improvements"] += 1
            bump("accept", calls=1, accepted=1)
            return True
        return False

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
            if arr.ndim == 2 and arr.shape == (n, 3) and np.all(np.isfinite(arr)):
                val = arr.tolist()
            else:
                val = center_layout(grid_layout(n)).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
        except Exception as error:
            record_exception("watchdog", error)
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, _watchdog)
        remaining = HARD_BUDGET - (time.time() - PROCESS_START)
        if remaining > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(remaining))
            alarm_set = True
    except Exception as error:
        record_exception("set_alarm", error)
        alarm_set = False

    if best_side > layout_side(best_layout) + 1e-12:
        best_side = layout_side(best_layout)

    if time_left() > 1.0:
        try:
            rot = best_global_rotation(
                best_layout,
                coarse=48 if n <= 400 else 32,
                fine=12 if n <= 400 else 8,
            )
            consider(rot)
        except Exception as error:
            record_exception("initial_rotation", error)

    # New structural primitive: corner-clipped rotated patches embedded in an
    # axis-aligned fill.  Binary-search the container side for each patch family.
    specs = make_specs(n, rng)
    low = max(1.0, math.sqrt(n) * 0.90)
    high = math.isqrt(n) + 1.20
    deadline_new = PROCESS_START + max(3.4, 0.62 * WALL_BUDGET)

    for spec in specs:
        if time.time() > deadline_new or time_left() < 2.0:
            break
        L = find_L_for_spec(n, spec, low, high)
        if L is None:
            continue

        valid_any = False
        for fill_mode in (0, 1, 2):
            if time_left() < 1.4:
                break
            cand = build_from_spec(n, L, spec, AXIS_MODES, fill_mode)
            if cand is not None:
                valid_any = True
                if consider(cand):
                    STATS["seeds_valid"] += 1
        if not valid_any:
            for Ltry in (L + 0.01, L + 0.05):
                if Ltry > high + 1e-9 or time_left() < 1.4:
                    break
                for fill_mode in (0, 1):
                    cand = build_from_spec(n, Ltry, spec, AXIS_MODES, fill_mode)
                    if cand is not None:
                        valid_any = True
                        if consider(cand):
                            STATS["seeds_valid"] += 1
                if valid_any:
                    break

    if time_left() > 1.0:
        try:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 240 else 36,
                fine=16 if n <= 240 else 10,
            )
            consider(rot)
        except Exception as error:
            record_exception("mid_rotation", error)

    # Local compaction and shake-relax on the best structural incumbent.
    low_bound = math.sqrt(n)
    for frac in (0.02, 0.04, 0.07, 0.11, 0.16, 0.23, 0.32, 0.45):
        if time_left() < 0.95:
            break
        gap = best_side - low_bound
        if gap <= 1e-7:
            break
        target = best_side - gap * frac
        if target <= low_bound + 1e-6:
            target = low_bound + 1e-6
        if target >= best_side - 1e-10:
            continue
        stop_at = time.time() + max(0.14, min(0.48, time_left() * 0.18))
        cand = shrink_relax(
            best_layout,
            target,
            rng,
            max_iter=32,
            heat=0.0035 if frac > 0.12 else 0.0,
            stop_at=stop_at,
        )
        if cand is not None:
            consider(cand)

    if time_left() > 0.45:
        try:
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 240 else 48,
                fine=24 if n <= 240 else 12,
            )
            consider(rot)
        except Exception as error:
            record_exception("final_rotation", error)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass

    final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    res = certify_candidate(n, final)
    if res is None:
        res = certify_candidate(n, best_layout)
    if res is None:
        final = center_layout(grid_layout(n))
    else:
        final = center_layout(res[0])
    write_state(n, final, cache)


def main():
    try:
        run_algorithm()
    except Exception as error:
        record_exception("run_algorithm", error)
        try:
            n = int(sys.argv[1])
            cache = load_incumbents()
            write_state(n, center_layout(grid_layout(n)), cache)
        except Exception as error2:
            record_exception("main_fallback", error2)


if __name__ == "__main__":
    main()
