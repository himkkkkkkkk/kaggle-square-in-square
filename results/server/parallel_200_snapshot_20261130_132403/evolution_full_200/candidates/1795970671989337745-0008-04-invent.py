import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")
STATS = {"phases": {}, "exceptions": []}

PROCESS_START = time.time()
WALL_BUDGET = 7.9
HARD_BUDGET = 9.2


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 50:
        STATS["exceptions"].append({
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error)[:240],
        })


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
    return float(max(np.max(xr + h) - np.min(xr - h),
                     np.max(yr + h) - np.min(yr - h)))


@tracked_phase("best_global_rotation")
def best_global_rotation(layout, coarse=64, fine=18):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    imin = int(order[0])
    minima = [
        i for i in range(cnum)
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12
        and sides[i] <= sides[(i + 1) % cnum] + 1e-12
    ]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 8)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 40},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, a_test
    for a_test in np.linspace(
        best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True
    ):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array(
        [[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float
    )
    return center_layout(arr)


def neighbor_pairs(layout, radius=1.55, max_pairs=300000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 260:
        return np.triu_indices(n, 1)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception:
        pairs = None
    if pairs is None or len(pairs) == 0:
        return np.triu_indices(n, 1)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1])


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
    first, second = neighbor_pairs(a, radius=1.75, max_pairs=300000)
    if len(first) == 0:
        return -1.0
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


@tracked_phase("shrink_relax")
def shrink_relax(base, target, rng, max_iter=60, heat=0.0, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(np.asarray(base, dtype=float))
    if len(a) == 0:
        return None
    cur = layout_side(a)
    if cur <= 1e-15 or target <= 0.0:
        return None
    if target < cur - 1e-13:
        a[:, :2] *= target / cur
        a = center_layout(a)
    for it in range(int(max_iter)):
        if time_left() < 0.03:
            return None
        if stop_at is not None and time.time() > stop_at:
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
        first, second = neighbor_pairs(a, radius=1.55, max_pairs=250000)
        if len(first) == 0:
            if is_overlap_free(a, tol=5e-7):
                return center_layout(wrap_angles(a))
            continue
        sep, axes, dot_d, _ = pair_data(a, first, second)
        kaxis = np.argmax(sep, axis=1)
        max_sep = sep[np.arange(len(first)), kaxis]
        ov = max_sep < -1e-10
        if not np.any(ov):
            if is_overlap_free(a, tol=5e-7):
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
                np.bincount(f1, weights=0.5 * delta * v[:, d], minlength=len(a))
                - np.bincount(f2, weights=0.5 * delta * v[:, d], minlength=len(a))
            )
        deg = np.bincount(f1, minlength=len(a)) + np.bincount(
            f2, minlength=len(a)
        )
        disp /= np.maximum(deg, 1)[:, None]
        step = 0.65 + 0.20 * rng.random()
        a[:, :2] += step * disp
        if it % 10 == 0:
            a[:, 0] += rng.normal(0.0, 0.0015, size=len(a))
            a[:, 1] += rng.normal(0.0, 0.0015, size=len(a))
    a = clamp_to_square(a, target)
    if a is not None and is_overlap_free(a, tol=5e-7):
        return center_layout(wrap_angles(a))
    return None


def perturb_layout(layout, rng, strength=0.10):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n == 0:
        return a
    k = max(1, min(n, max(1, int(0.12 * n))))
    idx = rng.choice(n, size=k, replace=False)
    a[idx, 2] += rng.normal(0.0, strength, size=len(idx))
    if n > 1:
        k2 = max(1, min(n, max(1, int(0.06 * n))))
        idx2 = rng.choice(n, size=k2, replace=False)
        a[idx2, 0] += rng.normal(0.0, strength * 0.035, size=len(idx2))
        a[idx2, 1] += rng.normal(0.0, strength * 0.035, size=len(idx2))
    return wrap_angles(center_layout(a))


# ---- new primitive: staircase corners + centered diagonal lattice ----

def _build_shapes():
    shapes = []
    seen = set()
    for cap in range(1, 15):
        for flat in (1, 2, 3):
            maxh = cap + flat - 1
            for htry in range(1, min(maxh, 15) + 1):
                widths = []
                count = 0
                for t in range(htry):
                    w = min(cap, cap + flat - 1 - t)
                    if w < 1:
                        break
                    widths.append(w)
                    count += w
                if count <= 0 or not widths:
                    continue
                height = len(widths)
                key = (cap, flat, height, count)
                if key in seen:
                    continue
                seen.add(key)
                shapes.append({
                    "cap": int(cap),
                    "flat": int(flat),
                    "height": int(height),
                    "count": int(count),
                    "maxdim": int(max(cap, height)),
                })
    return shapes


SHAPES = _build_shapes()

CORNERS = {
    "TL": (-1.0, 1.0),
    "TR": (1.0, 1.0),
    "BL": (-1.0, -1.0),
    "BR": (1.0, -1.0),
}


def _staircase_cells(a, sx, sy, cap, flat, height):
    cells = []
    for t in range(int(height)):
        w = min(int(cap), int(cap) + int(flat) - 1 - t)
        if w < 1:
            break
        y = sy * (a - t)
        if abs(y) > a + 1e-9:
            return None
        for j in range(int(w)):
            x = sx * (a - j)
            if abs(x) > a + 1e-9:
                return None
            cells.append((x, y, 0.0))
    return cells


def _diag_extent(m, q, theta):
    c = math.cos(theta)
    s = math.sin(theta)
    h = 0.5 * (abs(c) + abs(s))
    ux, uy = c, s
    vx, vy = -s, c
    mx = 0.0
    my = 0.0
    for i in range(int(m)):
        du = i - (m - 1) * 0.5
        for j in range(int(q)):
            dv = j - (q - 1) * 0.5
            x = du * ux + dv * vx
            y = du * uy + dv * vy
            mx = max(mx, abs(x) + h)
            my = max(my, abs(y) + h)
    return max(mx, my)


@tracked_phase("scdc_build")
def build_scdc_at_H(n, H, spec):
    if H <= 0.5:
        return None
    a = float(H) - 0.5
    if a < 0.5:
        return None

    fixed = []
    seen = set()
    for cname, shape in spec["blocks"]:
        sx, sy = CORNERS[cname]
        cells = _staircase_cells(
            a, sx, sy, shape["cap"], shape["flat"], shape["height"]
        )
        if cells is None:
            return None
        for x, y, th in cells:
            key = (round(x, 8), round(y, 8), 0.0)
            if key not in seen:
                seen.add(key)
                fixed.append((x, y, 0.0))

    m, q, theta, cx, cy = spec["diag"]
    if m * q > n:
        return None
    c = math.cos(theta)
    s = math.sin(theta)
    hth = 0.5 * (abs(c) + abs(s))
    ux, uy = c, s
    vx, vy = -s, c
    diag = []
    for i in range(int(m)):
        du = i - (m - 1) * 0.5
        for j in range(int(q)):
            dv = j - (q - 1) * 0.5
            x = cx + du * ux + dv * vx
            y = cy + du * uy + dv * vy
            if abs(x) + hth > H + 1e-9 or abs(y) + hth > H + 1e-9:
                return None
            diag.append((x, y, theta))

    fixed_count = len(fixed) + len(diag)
    if fixed_count > n:
        return None
    need = n - fixed_count
    fill = []
    if need > 0:
        ox, oy = spec.get("offset", (0.0, 0.0))
        lo_x = -a - ox
        hi_x = a - ox
        lo_y = -a - oy
        hi_y = a - oy
        imin = int(math.ceil(lo_x - 1e-12))
        imax = int(math.floor(hi_x + 1e-12))
        jmin = int(math.ceil(lo_y - 1e-12))
        jmax = int(math.floor(hi_y + 1e-12))
        if imin > imax or jmin > jmax:
            return None
        xs = np.arange(imin, imax + 1, dtype=float) + ox
        ys = np.arange(jmin, jmax + 1, dtype=float) + oy
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        axx = X.ravel()
        axy = Y.ravel()
        obstacles = fixed + diag
        if obstacles:
            obs = np.asarray(obstacles, dtype=float)
            sep = _batch_sep(axx, axy, np.zeros(len(axx)), obs)
            if sep.size:
                keep = np.min(sep, axis=1) >= -1e-7
                axx = axx[keep]
                axy = axy[keep]
        if len(axx) < need:
            return None
        mode = int(spec.get("fill_mode", 0)) % 5
        if mode == 0:
            score = np.maximum(np.abs(axx), np.abs(axy))
        elif mode == 1:
            score = axx * axx + axy * axy
        elif mode == 2:
            score = -axx + axy
        elif mode == 3:
            score = axx - axy
        else:
            score = -np.maximum(np.abs(axx), np.abs(axy))
        order = np.argsort(score)[:need]
        for k in order:
            fill.append((float(axx[k]), float(axy[k]), 0.0))

    arr = np.asarray(fixed + diag + fill, dtype=float)
    if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
        return None
    arr = center_layout(wrap_angles(arr))
    if max_overlap_layout(arr) > 5e-7:
        return None
    return arr


def _make_patch_options(n, rng):
    options = []
    seen = set()
    mmax = min(18, max(1, n))
    for m in range(1, mmax + 1):
        qmax = min(18, n // m)
        if qmax < 1:
            continue
        qs = {
            1,
            qmax,
            max(1, qmax // 2),
            max(1, int(round(math.sqrt(max(1, n / float(m)))))),
        }
        for q in qs:
            if q < 1 or m * q > n:
                continue
            thetas = [math.pi / 4.0]
            if m != q:
                thetas.append(-math.pi / 4.0)
            for theta in thetas:
                key = (m, q, round(theta, 6))
                if key in seen:
                    continue
                seen.add(key)
                ext = _diag_extent(m, q, theta)
                options.append((m, q, theta, ext, m * q))
    rng.shuffle(options)
    return options[:90]


def generate_scdc_specs(n, rng):
    patches = _make_patch_options(n, rng)
    modes = [
        ("4same", ["TL", "TR", "BL", "BR"], []),
        ("3same+1", ["TL", "TR", "BL"], ["BR"]),
        ("2opp+2", ["TL", "BR"], ["TR", "BL"]),
        ("2opp+1", ["TL", "BR"], ["TR"]),
        ("2opp", ["TL", "BR"], []),
        ("2adj+2", ["TL", "TR"], ["BL", "BR"]),
        ("2adj", ["TL", "TR"], []),
        ("1+3", ["TL"], ["TR", "BL", "BR"]),
        ("1+2", ["TL"], ["TR", "BR"]),
        ("1+0", ["TL"], []),
    ]
    single = {"cap": 1, "flat": 1, "height": 1, "count": 1, "maxdim": 1}
    specs = []
    for mode_name, large, extra in modes:
        nl = len(large)
        ne = len(extra)
        for m, q, theta, ext, dcount in patches:
            rem_axis = n - dcount - ne
            if rem_axis < 0 or nl <= 0:
                continue
            target_per = rem_axis / float(nl)
            cand = []
            for shape in SHAPES:
                if shape["count"] * nl + ne > rem_axis:
                    continue
                diff = target_per - shape["count"]
                if diff < -0.75:
                    continue
                cand.append((abs(diff), shape))
            cand.sort(key=lambda item: item[0])
            used = set()
            for _, shape in cand[:3]:
                key = (shape["cap"], shape["flat"], shape["height"])
                if key in used:
                    continue
                used.add(key)
                blocks = [(cname, shape) for cname in large]
                for cname in extra:
                    blocks.append((cname, single))
                axis_count = nl * shape["count"] + ne
                leftover = n - dcount - axis_count
                if leftover < 0:
                    continue
                fill_mode = int((n + m + q + nl + ne) % 5)
                offsets = [(0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.0, 0.5)]
                offset = offsets[int(rng.integers(len(offsets)))] if leftover > 0 else (0.0, 0.0)
                hblock = 0.5 * max(1, shape["maxdim"])
                hest = max(0.5 * math.sqrt(n), ext, hblock)
                score = hest + 0.02 * leftover + 0.001 * abs(axis_count + dcount - n)
                specs.append({
                    "mode": mode_name,
                    "blocks": blocks,
                    "diag": (m, q, theta, 0.0, 0.0),
                    "fill_mode": fill_mode,
                    "offset": offset,
                    "H_est": hest,
                    "score": score,
                })
    specs.sort(key=lambda s: s["score"])
    selected = []
    per_mode = {}
    for spec in specs:
        mode = spec["mode"]
        if per_mode.get(mode, 0) >= 14:
            continue
        per_mode[mode] = per_mode.get(mode, 0) + 1
        selected.append(spec)
        if len(selected) >= 120:
            break
    if len(selected) < 120:
        for spec in specs:
            if spec in selected:
                continue
            selected.append(spec)
            if len(selected) >= 120:
                break
    rng.shuffle(selected)
    return selected


def search_scdc(n, rng, deadline, start_best, accept):
    stat = phase_stats("scdc_search")
    stat["calls"] += 1
    specs = generate_scdc_specs(n, rng)
    cur_best = float(start_best)
    for spec in specs:
        if time.time() > deadline:
            break
        H_high = 0.5 * cur_best * 0.9994
        if H_high <= 0.55:
            continue
        lo = max(0.5 * math.sqrt(n), float(spec.get("H_est", 0.0)))
        if lo >= H_high:
            arr = build_scdc_at_H(n, H_high, spec)
            if arr is None:
                continue
            best_arr = arr
        else:
            arr_high = build_scdc_at_H(n, H_high, spec)
            if arr_high is None:
                continue
            best_arr = arr_high
            hi = H_high
            lo_local = lo
            for _ in range(7):
                if time.time() > deadline:
                    break
                mid = 0.5 * (lo_local + hi)
                arr = build_scdc_at_H(n, mid, spec)
                if arr is not None:
                    hi = mid
                    best_arr = arr
                else:
                    lo_local = mid
        side = layout_side(best_arr)
        if side < cur_best - 1e-9:
            stat["valid"] += 1
            if accept(best_arr):
                cur_best = side
                stat["accepted"] += 1
    return cur_best


# ---- legacy penalty compaction, kept deliberately small ----

def pack_penalty_grad(z, n, first, second, rho_fit, rho_ov, L):
    x = z[0:3 * n:3]
    y = z[1:3 * n:3]
    th = z[2:3 * n:3]
    c = np.cos(th)
    s = np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    dh = 0.5 * (-np.sign(c) * s + np.sign(s) * c)

    half_L = 0.5 * float(L)
    v1 = np.maximum(0.0, h + x - half_L)
    v2 = np.maximum(0.0, h - x - half_L)
    v3 = np.maximum(0.0, h + y - half_L)
    v4 = np.maximum(0.0, h - y - half_L)
    F = rho_fit * float((v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4).sum())
    gx = rho_fit * 2.0 * (v1 - v2)
    gy = rho_fit * 2.0 * (v3 - v4)
    gth = rho_fit * 2.0 * (v1 + v2 + v3 + v4) * dh

    P = len(first)
    if P > 0:
        ci = c[first]
        si = s[first]
        cj = c[second]
        sj = s[second]
        dx = x[first] - x[second]
        dy = y[first] - y[second]

        uix, uiy = ci, si
        vix, viy = -si, ci
        ujx, ujy = cj, sj
        vjx, vjy = -sj, cj

        pr0 = dx * uix + dy * uiy
        pr1 = dx * vix + dy * viy
        pr2 = dx * ujx + dy * ujy
        pr3 = dx * vjx + dy * vjy

        cij = ci * cj + si * sj
        sij = si * cj - ci * sj

        dui0 = np.ones(P)
        dui1 = np.zeros(P)
        dui2 = cij
        dui3 = sij
        dvi0 = np.zeros(P)
        dvi1 = np.ones(P)
        dvi2 = -sij
        dvi3 = cij
        duj0 = cij
        duj1 = -sij
        duj2 = np.ones(P)
        duj3 = np.zeros(P)
        dvj0 = sij
        dvj1 = cij
        dvj2 = np.zeros(P)
        dvj3 = np.ones(P)

        pr = np.stack([pr0, pr1, pr2, pr3], axis=1)
        dui = np.stack([dui0, dui1, dui2, dui3], axis=1)
        dvi = np.stack([dvi0, dvi1, dvi2, dvi3], axis=1)
        duj = np.stack([duj0, duj1, duj2, duj3], axis=1)
        dvj = np.stack([dvj0, dvj1, dvj2, dvj3], axis=1)

        H = 0.5 * (np.abs(dui) + np.abs(dvi) + np.abs(duj) + np.abs(dvj))
        sep = np.abs(pr) - H
        kmax = np.argmax(sep, axis=1)
        row = np.arange(P)

        prbest = pr[row, kmax]
        sepmax = sep[row, kmax]
        spm = np.sign(prbest)

        ax_x = np.stack([uix, vix, ujx, vjx], axis=1)
        ax_y = np.stack([uiy, viy, ujy, vjy], axis=1)
        uk_x = ax_x[row, kmax]
        uk_y = ax_y[row, kmax]

        e = np.maximum(0.0, -sepmax)
        coeff = -2.0 * e * rho_ov

        gxi = coeff * spm * uk_x
        gyi = coeff * spm * uk_y

        dproj_dth_i = np.where(
            kmax == 0,
            dx * vix + dy * viy,
            np.where(kmax == 1, -(dx * uix + dy * uiy), 0.0),
        )
        dproj_dth_j = np.where(
            kmax == 2,
            dx * vjx + dy * vjy,
            np.where(kmax == 3, -(dx * ujx + dy * ujy), 0.0),
        )

        G = 0.5 * (np.sign(sij) * cij - np.sign(cij) * sij)
        gthi = coeff * (spm * dproj_dth_i - G)
        gthj = coeff * (spm * dproj_dth_j + G)

        F += rho_ov * float(np.sum(e * e))
        gx = (
            gx
            + np.bincount(first, weights=gxi, minlength=n)
            + np.bincount(second, weights=-gxi, minlength=n)
        )
        gy = (
            gy
            + np.bincount(first, weights=gyi, minlength=n)
            + np.bincount(second, weights=-gyi, minlength=n)
        )
        gth = (
            gth
            + np.bincount(first, weights=gthi, minlength=n)
            + np.bincount(second, weights=gthj, minlength=n)
        )

    g = np.empty_like(z)
    g[0:3 * n:3] = gx
    g[1:3 * n:3] = gy
    g[2:3 * n:3] = gth
    return F, g


@tracked_phase("penalty_compact")
def penalty_compact(seed, n, rng, target, max_iter=20, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if target < 1.41421356237 and n > 1:
        return None
    hmax = 0.5 * float(np.max(np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))))
    if target < 2.0 * hmax + 1e-7:
        return None
    cur_side = layout_side(a)
    if cur_side <= 1e-15:
        return None
    if cur_side > target:
        scale = float(target) / cur_side
        a[:, :2] *= scale
        a = center_layout(wrap_angles(a))
        hvec = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
        if np.any(hvec > 0.5 * target + 1e-9):
            return None

    if n <= 260:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=1.90, max_pairs=180000)
        if len(first) == 0 and n > 1:
            first, second = np.triu_indices(n, 1)

    z = np.empty(3 * n, dtype=float)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]

    lb = np.full(3 * n, -float(target) / 2.0)
    ub = np.full(3 * n, float(target) / 2.0)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds_list = list(zip(lb, ub))

    stages = (60.0, 600.0, 6000.0)
    for rho in stages:
        if time_left() < 0.03:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(10, iters // 2)
        try:
            res = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 18.0 * rho, rho, float(target)),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_list,
                options={
                    "maxiter": iters,
                    "maxfun": 3 * iters,
                    "ftol": 1e-12,
                    "gtol": 1e-8,
                },
            )
            z = res.x
        except Exception as error:
            record_exception("penalty_lbfgs", error)
            return None

    new = np.empty((n, 3), dtype=float)
    new[:, 0] = z[0::3]
    new[:, 1] = z[1::3]
    new[:, 2] = z[2::3]
    new = center_layout(wrap_angles(new))
    if not np.all(np.isfinite(new)):
        return None
    if max_overlap_layout(new) > 5e-7:
        return None
    if layout_side(new) > float(target) + 2e-4:
        return None
    return new


# ---- io and driver ----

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
                    center_layout(gr[0]).tolist() if gr is not None else g.tolist()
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
    STATS.update({
        "n": nv,
        "seed": int(os.environ.get("SEARCH_SEED", "0")),
        "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
        "best_side": layout_side(out_val) if out_val else None,
        "elapsed": time.time() - PROCESS_START,
    })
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
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        write_state(n, best_layout, cache)
        return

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

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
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

    try:
        rot = best_global_rotation(
            best_layout, coarse=64 if n <= 400 else 36, fine=18 if n <= 400 else 10
        )
        if layout_side(rot) < best_side - 1e-12:
            accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    # Reserve a substantial first block for the new staircase/diagonal primitive.
    new_end = PROCESS_START + max(2.5, 0.38 * WALL_BUDGET)
    try:
        best_side = search_scdc(n, rng, new_end, best_side, accept)
    except Exception as error:
        record_exception("search_scdc", error)

    # Legacy local improvement after the new primitive.
    attempt = 0
    max_attempts = 34 if n <= 200 else 22
    fracs = [0.04, 0.08, 0.13, 0.19, 0.27, 0.36, 0.46, 0.58, 0.70, 0.82]
    while time_left() > 0.62 and attempt < max_attempts:
        attempt += 1
        low = math.sqrt(n)
        gap = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        if gap > 1e-9:
            target = best_side - gap * frac
        else:
            target = best_side * 0.9994
        if target <= low + 1e-7:
            target = low + 1e-6
        if target >= best_side - 1e-10:
            target = best_side * 0.9996

        if attempt % 3 == 0:
            base = perturb_layout(best_layout, rng, 0.03 + 0.08 * rng.random())
        else:
            base = best_layout.copy()

        stop_at = time.time() + max(0.24, min(0.55, time_left() * 0.30))
        heat = 0.006 if (attempt % 3 == 0) else 0.0
        cand = shrink_relax(
            base,
            target,
            rng,
            max_iter=(76 if n <= 250 else 48),
            heat=heat,
            stop_at=stop_at,
        )
        if cand is None and time_left() > 1.1 and attempt % 2 == 0:
            cand = penalty_compact(
                base,
                n,
                rng,
                target,
                max_iter=(26 if n <= 90 else 18 if n <= 170 else 14),
                stop_at=min(stop_at + 0.12, time.time() + 0.35),
            )
        if cand is None:
            continue
        if not is_overlap_free(cand, tol=5e-7):
            continue
        if n <= 180 and time_left() > 0.35:
            try:
                cand_rot = best_global_rotation(
                    cand, coarse=20 if n <= 120 else 16, fine=5
                )
                if layout_side(cand_rot) < layout_side(cand) - 1e-12:
                    cand = cand_rot
            except Exception as error:
                record_exception("attempt_rotation", error)
        accept(cand)
        if time_left() < 0.55:
            break

    try:
        if time_left() > 0.30:
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 220 else 48,
                fine=22 if n <= 220 else 10,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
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
