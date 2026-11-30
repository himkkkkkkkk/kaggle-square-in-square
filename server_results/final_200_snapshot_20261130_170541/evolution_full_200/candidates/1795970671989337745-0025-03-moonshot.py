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
STATS = {"phases": {}, "exceptions": []}

PROCESS_START = time.time()
WALL_BUDGET = 8.25
HARD_BUDGET = 9.20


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


def tracked_phase(name):
    def deco(fn):
        def wrapper(*args, **kwargs):
            started = time.time()
            stat = phase_stats(name)
            stat["calls"] += 1
            try:
                out = fn(*args, **kwargs)
                if out is not None:
                    stat["valid"] += 1
                return out
            except Exception as error:
                record_exception(name, error)
                raise
            finally:
                stat["seconds"] += time.time() - started

        wrapper.__name__ = name
        return wrapper

    return deco


def geo_bounds(a):
    xy = a[:, :2]
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (
        float(np.min(xy[:, 0] - h)),
        float(np.max(xy[:, 0] + h)),
        float(np.min(xy[:, 1] - h)),
        float(np.max(xy[:, 1] + h)),
    )


def layout_side(layout):
    a = np.asarray(layout, dtype=float)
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
        a[:, 2] = (a[:, 2] + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0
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


@tracked_phase("global_rotation")
def best_global_rotation(layout, coarse=48, fine=12):
    arr = center_layout(np.asarray(layout, dtype=float))
    n = len(arr)
    if n <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    imin = int(np.argmin(sides))
    minima = [
        i
        for i in range(cnum)
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12
        and sides[i] <= sides[(i + 1) % cnum] + 1e-12
    ]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle = float(angles[imin])
    best_val = float(sides[imin])
    for idx in minima[: min(len(minima), 8)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 40},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception as error:
            record_exception("rotation_minimize_scalar", error)
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_val - 1e-13:
                best_val = s_test
                best_angle = a_test
    for a_test in np.linspace(
        best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True
    ):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val = float(s_test)
            best_angle = float(a_test)
    return rotate_layout(arr, best_angle)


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
    if len(sep) == 0:
        return -1.0
    max_sep = np.max(sep, axis=1)
    overlap = np.maximum(0.0, -max_sep)
    return float(np.max(overlap)) if len(overlap) else -1.0


def is_overlap_free(layout, tol=1e-7):
    return max_overlap_layout(layout) <= tol


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception as error:
        record_exception("certify_prepare", error)
        return None
    if (
        arr.ndim != 2
        or arr.shape != (n, 3)
        or not np.all(np.isfinite(arr))
    ):
        return None
    if not is_overlap_free(arr, tol=1e-7):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception as error:
        record_exception("certify_evaluate", error)
        return None
    if not getattr(er, "valid", False):
        return None
    return arr, float(er.side_length), er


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
        0.5
        + 0.5
        * (
            np.abs(ujx * uix + ujy * uiy)
            + np.abs(vjx * uix + vjy * uiy)
        )
    )
    t2 = np.abs(dx * vix + dy * viy) - (
        0.5
        + 0.5
        * (
            np.abs(ujx * vix + ujy * viy)
            + np.abs(vjx * vix + vjy * viy)
        )
    )
    t3 = np.abs(dx * ujx + dy * ujy) - (
        0.5
        + 0.5
        * (
            np.abs(uix * ujx + uiy * ujy)
            + np.abs(vix * ujx + viy * ujy)
        )
    )
    t4 = np.abs(dx * vjx + dy * vjy) - (
        0.5
        + 0.5
        * (
            np.abs(uix * vjx + uiy * vjy)
            + np.abs(vix * vjx + viy * vjy)
        )
    )
    return np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))


def build_mix_at_H(n, H, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches):
    if H <= 0.5:
        return None
    hth = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    if H + 1e-10 < max(0.5, hth):
        return None

    rots = np.zeros((0, 3), dtype=float)
    if P > 0 and Q > 0:
        ux, uy = math.cos(theta), math.sin(theta)
        vx, vy = -math.sin(theta), math.cos(theta)
        rel = []
        for i in range(int(P)):
            for j in range(int(Q)):
                rel.append([i * ux - j * vx, i * uy - j * vy])
        rel = np.asarray(rel, dtype=float)
        mnx, mny = float(np.min(rel[:, 0])), float(np.min(rel[:, 1]))
        base_x = -H + hth + float(padx) * H - mnx
        base_y = -H + hth + float(pady) * H - mny
        lower = rel + np.array([base_x, base_y], dtype=float)
        if np.any(np.abs(lower[:, 0]) + hth > H + 1e-9) or np.any(
            np.abs(lower[:, 1]) + hth > H + 1e-9
        ):
            return None
        lower_rot = np.column_stack(
            [lower, np.full(len(lower), theta, dtype=float)]
        )
        rots = lower_rot
        if bool(two_patches):
            upper = lower_rot.copy()
            upper[:, 0] *= -1.0
            upper[:, 1] *= -1.0
            if np.any(np.abs(upper[:, 0]) + hth > H + 1e-9) or np.any(
                np.abs(upper[:, 1]) + hth > H + 1e-9
            ):
                pass
            else:
                sep_cross = _batch_sep(
                    lower[:, 0],
                    lower[:, 1],
                    np.full(len(lower), theta),
                    upper,
                )
                if not (sep_cross.size and np.min(sep_cross) < -1e-8):
                    rots = np.vstack([lower_rot, upper])

    R = len(rots)
    if R > n:
        return None

    half = 0.5
    lo_x = -H + half - float(ox)
    hi_x = H - half - float(ox)
    lo_y = -H + half - float(oy)
    hi_y = H - half - float(oy)
    imin = int(math.ceil(lo_x - 1e-12))
    imax = int(math.floor(hi_x + 1e-12))
    jmin = int(math.ceil(lo_y - 1e-12))
    jmax = int(math.floor(hi_y + 1e-12))
    if imin > imax or jmin > jmax:
        need = n - R
        if need != 0:
            return None
        arr = rots.copy()
        if len(arr) != n:
            return None
        return center_layout(wrap_angles(arr))

    xs = np.arange(imin, imax + 1, dtype=float) + float(ox)
    ys = np.arange(jmin, jmax + 1, dtype=float) + float(oy)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    axx = X.ravel()
    axy = Y.ravel()
    if R:
        sep = _batch_sep(axx, axy, np.zeros(len(axx)), rots)
        if sep.size:
            keep = np.min(sep, axis=1) >= -1e-8
            axx = axx[keep]
            axy = axy[keep]
    need = n - R
    if need < 0 or len(axx) < need:
        return None

    if need > 0:
        if sel_mode == 0:
            score = np.maximum(np.abs(axx), np.abs(axy))
        elif sel_mode == 1:
            score = axx * axx + axy * axy
        elif sel_mode == 2:
            score = -axx + axy
        elif sel_mode == 3:
            score = axx - axy
        elif sel_mode == 4:
            score = -np.maximum(np.abs(axx), np.abs(axy))
        else:
            score = axx * axx + axy * axy
        order = np.argsort(score)[:need]
        sel_x = axx[order]
        sel_y = axy[order]
        axis_pts = np.column_stack(
            [sel_x, sel_y, np.zeros(need, dtype=float)]
        )
    else:
        axis_pts = np.zeros((0, 3), dtype=float)

    if R:
        arr = np.vstack([rots, axis_pts]) if len(axis_pts) else rots.copy()
    else:
        arr = axis_pts.copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


def auto_mix(n, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches, low, high):
    best = build_mix_at_H(
        n, high, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches
    )
    if best is None:
        return None
    best_side = layout_side(best)
    lo = float(low)
    hi = float(high)
    for _ in range(10):
        if hi - lo < 1e-5:
            break
        mid = 0.5 * (lo + hi)
        cand = build_mix_at_H(
            n, mid, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches
        )
        if cand is None:
            lo = mid
        else:
            hi = mid
            cs = layout_side(cand)
            if cs < best_side:
                best_side = cs
                best = cand
    return best


def make_templates(n, rng):
    m = int(math.isqrt(n))
    maxdim = min(12, max(2, m + 2))
    angles = [
        math.pi / 4.0,
        -math.pi / 4.0,
        0.42403,
        -0.42403,
        math.atan(0.5),
        -math.atan(0.5),
        math.atan(1.0 / 3.0),
        -math.atan(1.0 / 3.0),
    ]
    pads = [
        (0.02, 0.02),
        (0.08, 0.05),
        (0.16, 0.10),
        (0.10, 0.16),
        (0.24, 0.20),
        (0.34, 0.12),
        (0.12, 0.34),
        (0.00, 0.00),
        (0.42, 0.42),
    ]
    offsets = [
        (0.0, 0.0),
        (0.5, 0.5),
        (0.5, 0.0),
        (0.0, 0.5),
        (0.25, 0.25),
        (0.75, 0.75),
    ]
    base = []
    for P in range(2, maxdim + 1):
        for Q in range(max(1, P - 1), min(maxdim, P + 2) + 1):
            R = P * Q
            if R > n:
                continue
            for th in (angles[0], angles[1], angles[2], angles[3]):
                for two in (True, False):
                    if two and 2 * R > n:
                        continue
                    base.append((th, P, Q, 0.12, 0.10, 0.0, 0.0, 0, two))
                    base.append((th, P, Q, 0.04, 0.18, 0.5, 0.5, 1, two))
                    base.append((th, P, Q, 0.22, 0.08, 0.0, 0.5, 2, two))
    rect = [
        (2, 5),
        (3, 4),
        (3, 7),
        (4, 6),
        (5, 7),
        (6, 8),
        (7, 9),
        (2, 8),
        (5, 10),
        (6, 10),
        (8, 10),
    ]
    for P, Q in rect:
        if P <= maxdim and Q <= maxdim and P * Q <= n:
            for th in (angles[0], angles[1], angles[2], angles[3]):
                for off in ((0.0, 0.0), (0.5, 0.5)):
                    for two in (False, True):
                        if two and 2 * P * Q > n:
                            continue
                        base.append((th, P, Q, 0.14, 0.08, off[0], off[1], 0, two))
                        base.append((th, P, Q, 0.05, 0.20, off[0], off[1], 1, two))
    for off in ((0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.0, 0.5)):
        base.append((0.0, 0, 0, 0.0, 0.0, off[0], off[1], 0, False))

    if base:
        order = rng.permutation(len(base))
        base = [base[int(i)] for i in order]

    limit = 112 if n <= 80 else 84 if n <= 150 else 66
    selected = base[: int(0.70 * limit)]

    extra = []
    trials = max(80, 2 * limit)
    for _ in range(trials):
        P = int(rng.integers(1, maxdim + 1))
        Q = int(rng.integers(1, maxdim + 1))
        if P * Q > n:
            continue
        th = float(angles[int(rng.integers(len(angles)))])
        pad = pads[int(rng.integers(len(pads)))]
        off = offsets[int(rng.integers(len(offsets)))]
        md = int(rng.integers(0, 5))
        two = bool(rng.integers(0, 2))
        if two and 2 * P * Q > n:
            two = False
        extra.append((th, P, Q, pad[0], pad[1], off[0], off[1], md, two))
    if extra:
        order = rng.permutation(len(extra))
        extra = [extra[int(i)] for i in order]

    selected.extend(extra[: max(0, limit - len(selected))])
    return selected[:limit]


@tracked_phase("construct_mix")
def generate_mix_seeds(n, rng, high, deadline):
    if n < 2:
        return []
    low = max(0.55, 0.78 * math.sqrt(n))
    params = make_templates(n, rng)
    seeds = []
    for th, P, Q, px, py, ox, oy, md, two in params:
        if time.time() > deadline:
            break
        cand = auto_mix(n, th, P, Q, px, py, ox, oy, md, two, low, high)
        if cand is None:
            continue
        if not is_overlap_free(cand, tol=2e-6):
            continue
        s = layout_side(cand)
        if s < high - 1e-7:
            seeds.append((s, cand))
    seeds.sort(key=lambda item: item[0])
    return seeds


def perturb_layout(layout, rng, strength=0.08, shift=None):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n == 0:
        return a
    if shift is None:
        shift = 0.035 * strength
    k = max(1, min(n, max(1, int(0.10 * n))))
    idx = rng.choice(n, size=k, replace=False)
    a[idx, 2] += rng.normal(0.0, strength, size=len(idx))
    k2 = max(1, min(n, max(1, int(0.06 * n))))
    idx2 = rng.choice(n, size=k2, replace=False)
    a[idx2, 0] += rng.normal(0.0, shift, size=len(idx2))
    a[idx2, 1] += rng.normal(0.0, shift, size=len(idx2))
    return wrap_angles(center_layout(a))


def project_to_target(base, target, rng, max_iter=260, stop_at=None):
    a = center_layout(wrap_angles(np.asarray(base, dtype=float)))
    n = len(a)
    if n <= 1 or target <= 0.0:
        return None
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None

    cur = layout_side(a)
    if cur <= 1e-15:
        return None
    if target < cur - 1e-13:
        a[:, :2] *= float(target) / cur
        a = center_layout(wrap_angles(a))

    half = 0.5 * float(target)
    th = a[:, 2]
    hvec = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    if np.any(hvec > half + 1e-9):
        return None

    first, second = np.triu_indices(n, 1)
    row = np.arange(len(first))

    for it in range(int(max_iter)):
        if time_left() < 0.03:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None

        th = a[:, 2]
        hvec = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
        np.clip(a[:, 0], -half + hvec, half - hvec, out=a[:, 0])
        np.clip(a[:, 1], -half + hvec, half - hvec, out=a[:, 1])

        sep, axes, dot_d, _ = pair_data(a, first, second)
        if len(sep) == 0:
            return center_layout(wrap_angles(a))
        kaxis = np.argmax(sep, axis=1)
        max_sep = sep[row, kaxis]
        ov = max_sep < -1e-9
        if not np.any(ov):
            cand = center_layout(wrap_angles(a))
            if is_overlap_free(cand, tol=2e-8) and layout_side(cand) <= target + 2e-6:
                return cand
            return None

        ids = np.nonzero(ov)[0]
        axis = axes[ids, kaxis[ids]]
        sgn = np.where(dot_d[ids, kaxis[ids]] >= 0.0, 1.0, -1.0)
        v = axis * sgn[:, None]
        depth = np.minimum(-max_sep[ids], 1.5)
        f1 = first[ids]
        f2 = second[ids]
        disp = np.zeros((n, 2), dtype=float)
        for d in range(2):
            w = 0.5 * depth * v[:, d]
            disp[:, d] = (
                np.bincount(f1, weights=w, minlength=n)
                - np.bincount(f2, weights=w, minlength=n)
            )
        deg = np.bincount(f1, minlength=n) + np.bincount(f2, minlength=n)
        disp /= np.maximum(deg, 1)[:, None]
        a[:, :2] += 1.02 * disp

        if it % 24 == 0:
            k = max(1, n // 12)
            idx = rng.choice(n, size=k, replace=False)
            a[idx, 2] += rng.normal(0.0, 0.0018, size=k)
            k2 = max(1, n // 20)
            idx2 = rng.choice(n, size=k2, replace=False)
            a[idx2, 0] += rng.normal(0.0, 0.0007, size=k2)
            a[idx2, 1] += rng.normal(0.0, 0.0007, size=k2)
            a = wrap_angles(a)

    cand = center_layout(wrap_angles(a))
    if is_overlap_free(cand, tol=2e-8) and layout_side(cand) <= target + 2e-6:
        return cand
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

    arr = None
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception as error:
        record_exception("write_state_prepare", error)

    res = certify_candidate(nv, arr) if arr is not None else None
    if res is not None:
        arr, side, _ = res
        old = cache.get(key)
        better = True
        if isinstance(old, list):
            old_res = certify_candidate(nv, old)
            if old_res is not None and old_res[1] <= side + 1e-12:
                better = False
        if better:
            out_val = center_layout(arr).tolist()
            cache[key] = out_val
            changed = True
        else:
            out_val = old
    else:
        if key not in cache:
            try:
                g = center_layout(grid_layout(nv))
                gr = certify_candidate(nv, g)
                out_val = (
                    center_layout(gr[0]).tolist()
                    if gr is not None
                    else g.tolist()
                )
            except Exception as error:
                record_exception("write_state_grid", error)
                out_val = []
            cache[key] = out_val
            changed = True
        else:
            out_val = cache.get(key)

    if out_val is None:
        try:
            out_val = center_layout(grid_layout(nv)).tolist()
            cache[key] = out_val
            changed = True
        except Exception as error:
            record_exception("write_state_none", error)
            out_val = []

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

    low_bound = math.sqrt(n)
    if best_side <= low_bound + 1e-9:
        write_state(n, best_layout, cache)
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        write_state(n, best_layout, cache)
        return

    phase_stats("accept")
    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("watchdog_disable_timer", error)
        try:
            arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
            if (
                arr.ndim == 2
                and arr.shape == (n, 3)
                and np.all(np.isfinite(arr))
            ):
                val = arr.tolist()
            else:
                val = center_layout(grid_layout(n)).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS.update(
                {
                    "n": n,
                    "seed": int(os.environ.get("SEARCH_SEED", "0")),
                    "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
                    "best_side": layout_side(val),
                    "elapsed": time.time() - PROCESS_START,
                    "watchdog": True,
                }
            )
            _dump_json(STATS_PATH, STATS)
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

    def accept(cand):
        nonlocal best_layout, best_side
        stat = phase_stats("accept")
        stat["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            stat["accepted"] += 1
            return True
        return False

    diverse = []

    try:
        rot = best_global_rotation(
            best_layout,
            coarse=42 if n <= 120 else 32,
            fine=10 if n <= 120 else 6,
        )
        if layout_side(rot) < best_side - 1e-12:
            accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    construct_deadline = PROCESS_START + min(
        2.45, max(0.70, 0.32 * WALL_BUDGET)
    )
    ceil_sqrt = int(math.ceil(math.sqrt(n)))
    high = min(
        best_side + 0.75,
        float(ceil_sqrt) + 1.50,
    )
    high = max(high, math.sqrt(n) + 0.15)

    try:
        seeds = generate_mix_seeds(n, rng, high, construct_deadline)
    except Exception as error:
        record_exception("generate_mix_seeds_call", error)
        seeds = []

    for s, arr in seeds[:12]:
        if len(diverse) < 20:
            diverse.append(arr.copy())
        if s < best_side - 1e-8:
            accept(arr)

    if not diverse:
        diverse.append(best_layout.copy())
        if seeds:
            diverse.extend([arr.copy() for _, arr in seeds[:6]])

    for arr in seeds[:6]:
        if len(diverse) < 20:
            diverse.append(arr.copy())

    fracs = [
        0.0025,
        0.0045,
        0.0075,
        0.0120,
        0.0180,
        0.0260,
        0.0370,
        0.0510,
        0.0680,
        0.0880,
    ]
    attempts = 0
    stale = 0
    max_attempts = 180 if n <= 90 else 130 if n <= 150 else 90
    while time_left() > 0.55 and attempts < max_attempts:
        attempts += 1
        if best_side <= low_bound + 1e-9:
            break

        frac = fracs[attempts % len(fracs)]
        target = best_side - max(0.00025, best_side * frac)
        if target <= low_bound + 1e-7:
            target = low_bound + 1e-6
        if target >= best_side - 1e-10:
            target = best_side * 0.9990

        if attempts % 5 == 0 and diverse:
            base = diverse[int(rng.integers(len(diverse)))].copy()
        elif attempts % 3 == 0:
            base = perturb_layout(
                best_layout,
                rng,
                strength=0.015 + 0.085 * rng.random(),
            )
        else:
            base = best_layout.copy()

        stop_at = time.time() + (
            0.38 if n <= 90 else 0.32 if n <= 150 else 0.26
        )
        if stop_at > PROCESS_START + WALL_BUDGET - 0.32:
            stop_at = PROCESS_START + WALL_BUDGET - 0.32
        iters = 420 if n <= 80 else 300 if n <= 135 else 220

        cand = None
        try:
            cand = project_to_target(
                base,
                target,
                rng,
                max_iter=iters,
                stop_at=stop_at,
            )
        except Exception as error:
            record_exception("project_to_target_call", error)

        if cand is not None:
            cs = layout_side(cand)
            if cs < best_side - 1e-8:
                if accept(cand):
                    stale = 0
                    continue
        stale += 1

        if stale % 18 == 0 and time_left() > 0.75:
            try:
                rot = best_global_rotation(
                    best_layout,
                    coarse=26 if n <= 120 else 18,
                    fine=6,
                )
                if layout_side(rot) < best_side - 1e-12:
                    accept(rot)
                    stale = 0
            except Exception as error:
                record_exception("local_rotation", error)

    try:
        if time_left() > 0.35:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 150 else 40,
                fine=16 if n <= 150 else 8,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("final_rotation", error)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("disable_alarm", error)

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
