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

PROCESS_START = time.time()
WALL_BUDGET = 7.7
HARD_BUDGET = 9.2
NEW_PRIMITIVE_FRACTION = 0.45

STATS = {
    "phases": {},
    "exceptions": [],
    "valid_seeds": 0,
    "accepted_improvements": 0,
}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 80:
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


@tracked_phase("best_global_rotation")
def best_global_rotation(layout, coarse=48, fine=14):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    imin = int(order[0])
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
    for idx in minima[: min(6, len(minima))]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 36},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception as error:
            record_exception("global_rotation_scalar", error)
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


def neighbor_pairs(layout, radius=1.55, max_pairs=260000):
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
    except Exception as error:
        record_exception("neighbor_kdtree", error)
        pairs = None
    if pairs is None or len(pairs) == 0:
        return np.triu_indices(n, 1)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return (
        np.ascontiguousarray(pairs[:, 0]),
        np.ascontiguousarray(pairs[:, 1]),
    )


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
    first, second = neighbor_pairs(a, radius=1.75, max_pairs=260000)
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
    except Exception as error:
        record_exception("certify_prepare", error)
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


def patch_points(shape, p1, p2):
    if shape == 0:
        k = max(1, int(p1))
        m = max(1, int(p2))
        ii = np.arange(k, dtype=float) - 0.5 * (k - 1)
        jj = np.arange(m, dtype=float) - 0.5 * (m - 1)
        I, J = np.meshgrid(ii, jj, indexing="ij")
        return I.ravel(), J.ravel()
    if shape == 1:
        r = max(0, int(p1))
        pts = []
        for i in range(-r, r + 1):
            for j in range(-r, r + 1):
                if abs(i) + abs(j) <= r:
                    pts.append((float(i), float(j)))
        if not pts:
            pts = [(0.0, 0.0)]
        arr = np.asarray(pts, dtype=float)
        return arr[:, 0], arr[:, 1]
    return np.zeros(0, dtype=float), np.zeros(0, dtype=float)


def build_template_at_H(n, H, template):
    theta, shape, p1, p2, shx, shy, axis_mode = template
    c, s = math.cos(theta), math.sin(theta)
    hth = 0.5 * (abs(c) + abs(s))
    if H + 1e-9 < hth:
        return None
    I, J = patch_points(shape, p1, p2)
    R = len(I)
    if R == 0 or R > n:
        return None
    x = I * c - J * s + float(shx)
    y = I * s + J * c + float(shy)
    if np.any(np.abs(x) + hth > H + 2e-7) or np.any(
        np.abs(y) + hth > H + 2e-7
    ):
        return None
    rots = np.column_stack([x, y, np.full(R, float(theta), dtype=float)])
    need = n - R
    if need == 0:
        return center_layout(wrap_angles(rots))
    if H + 1e-9 < 0.5:
        return None

    D = int(math.ceil(2.0 * H)) + 3
    cx = []
    cy = []
    score = []
    seen = set()
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for i in range(D + 1):
                xx = sx * (H - 0.5 - i)
                if abs(xx) > H - 0.5 + 2e-7:
                    continue
                for j in range(D + 1):
                    yy = sy * (H - 0.5 - j)
                    if abs(yy) > H - 0.5 + 2e-7:
                        continue
                    key = (round(xx * 1e7), round(yy * 1e7))
                    if key in seen:
                        continue
                    seen.add(key)
                    if axis_mode == 0:
                        sc = i + j + 0.006 * max(i, j)
                    elif axis_mode == 1:
                        sc = max(i, j) + 0.12 * (i + j)
                    elif axis_mode == 2:
                        sc = i * i + j * j
                    elif axis_mode == 3:
                        sc = (i + j) - 0.035 * max(i, j)
                    else:
                        sc = i + j
                    cx.append(xx)
                    cy.append(yy)
                    score.append(sc)
    if not cx:
        return None
    cx = np.asarray(cx, dtype=float)
    cy = np.asarray(cy, dtype=float)
    score = np.asarray(score, dtype=float)
    order = np.argsort(score, kind="mergesort")

    if R:
        sep = _batch_sep(cx, cy, np.zeros(len(cx), dtype=float), rots)
        ok = np.min(sep, axis=1) >= -1e-8
    else:
        ok = np.ones(len(cx), dtype=bool)

    selx = []
    sely = []
    for idx in order:
        if not ok[idx]:
            continue
        xx = float(cx[idx])
        yy = float(cy[idx])
        if selx:
            ax = np.asarray(selx, dtype=float)
            ay = np.asarray(sely, dtype=float)
            if np.any(
                (np.abs(ax - xx) < 1.0 - 1e-8)
                & (np.abs(ay - yy) < 1.0 - 1e-8)
            ):
                continue
        selx.append(xx)
        sely.append(yy)
        if len(selx) >= need:
            break
    if len(selx) < need:
        return None
    axis = np.column_stack(
        [
            np.asarray(selx[:need], dtype=float),
            np.asarray(sely[:need], dtype=float),
            np.zeros(need, dtype=float),
        ]
    )
    arr = np.vstack([rots, axis]) if R else axis
    return center_layout(wrap_angles(arr))


def build_template_min(n, template, deadline, iterations):
    if time.time() > deadline:
        return None
    theta, shape, p1, p2, shx, shy, axis_mode = template
    c, s = math.cos(theta), math.sin(theta)
    hth = 0.5 * (abs(c) + abs(s))
    I, J = patch_points(shape, p1, p2)
    if len(I) == 0 or len(I) > n:
        return None
    x = I * c - J * s + float(shx)
    y = I * s + J * c + float(shy)
    hpatch = max(
        float(np.max(np.abs(x))) + hth if len(x) else hth,
        float(np.max(np.abs(y))) + hth if len(y) else hth,
        hth,
    )
    lo = max(0.5 * math.sqrt(n) * 0.93, hpatch + 1e-9, 0.5)
    hi = max(lo + 0.75, 0.5 * math.sqrt(n) + 3.0, hpatch + 1.5)

    best = None
    for _ in range(5):
        cand = build_template_at_H(n, hi, template)
        if cand is not None:
            best = cand
            break
        hi *= 1.25
    if best is None:
        return None

    for _ in range(max(4, int(iterations))):
        if time.time() > deadline:
            break
        mid = 0.5 * (lo + hi)
        cand = build_template_at_H(n, mid, template)
        if cand is not None:
            hi = mid
            best = cand
        else:
            lo = mid
    cand = build_template_at_H(n, hi, template)
    if cand is not None:
        best = cand
    return center_layout(wrap_angles(best))


def select_dims(Rt, n, max_count=4):
    if Rt <= 0:
        return [(1, 1)] if n >= 1 else []
    dims = set()
    maxk = min(n, 16)
    for k in range(1, maxk + 1):
        for fac in (0.68, 0.84, 1.0, 1.20, 1.46):
            m = int(round(float(Rt) * fac / float(k)))
            m = max(1, min(n, m))
            if k * m <= n:
                dims.add((k, m))
                dims.add((m, k))
    if not dims:
        return [(1, 1)]

    def dim_score(km):
        k, m = km
        prod = k * m
        aspect = abs(math.log((k + 0.2) / (m + 0.2)))
        return aspect + 1.25 * abs(prod - Rt) / float(max(1, Rt))

    ordered = sorted(dims, key=dim_score)
    out = []
    for km in ordered:
        if km not in out:
            out.append(km)
        if len(out) >= max_count:
            break
    return out


def generate_templates(n, rng):
    if n < 4:
        return []
    fracs = [0.38, 0.30, 0.46, 0.24, 0.54, 0.20, 0.62, 0.16, 0.70]
    angles = [
        math.pi / 4.0,
        0.78,
        -0.78,
        0.68,
        -0.68,
        0.86,
        -0.86,
        0.58,
        -0.58,
    ]
    shifts = [
        (0.0, 0.0),
        (0.5, 0.5),
        (-0.5, 0.5),
        (0.5, -0.5),
        (0.0, 0.5),
        (0.5, 0.0),
    ]
    primary = []
    for fi, frac in enumerate(fracs):
        Rt = max(1, int(round(n * frac)))
        dims = select_dims(Rt, n, max_count=4)
        use_angles = angles if fi < 3 else angles[:3]
        for k, m in dims:
            for theta in use_angles:
                primary.append((theta, 0, k, m, 0.0, 0.0, 0))
                if fi < 2:
                    primary.append((theta, 0, k, m, 0.0, 0.0, 1))
                if fi < 3:
                    for sh in shifts[1:3]:
                        primary.append((theta, 0, k, m, sh[0], sh[1], 0))
        if fi < 5:
            r = int(round((math.sqrt(1.0 + 2.0 * Rt) - 1.0) / 2.0))
            if r >= 1 and (2 * r * r + 2 * r + 1) <= n:
                for theta in use_angles[:3]:
                    primary.append((theta, 1, r, 0, 0.0, 0.0, 0))

    secondary = []
    for t in primary[:100]:
        theta, shape, p1, p2, _shx, _shy, axis_mode = t
        for sh in shifts[1:]:
            if len(secondary) < 140:
                secondary.append(
                    (theta, shape, p1, p2, sh[0], sh[1], (axis_mode + 1) % 2)
                )
    if secondary:
        order = rng.permutation(len(secondary))
        secondary = [secondary[int(i)] for i in order]
    return primary + secondary


@tracked_phase("corner_lattice_search")
def search_corner_lattice(n, rng, deadline):
    templates = generate_templates(n, rng)
    seeds = []
    valid = 0
    for idx, template in enumerate(templates):
        if time.time() > deadline:
            break
        if idx < 24:
            iters = 18
        elif idx < 90:
            iters = 12
        else:
            iters = 8
        try:
            arr = build_template_min(n, template, deadline, iters)
        except Exception as error:
            record_exception("corner_lattice_build", error)
            continue
        if arr is None:
            continue
        if max_overlap_layout(arr) > 1e-7:
            continue
        valid += 1
        side = layout_side(arr)
        seeds.append((side, arr, template))
        if len(seeds) > 12:
            seeds.sort(key=lambda item: item[0])
            seeds = seeds[:10]

    seeds.sort(key=lambda item: item[0])
    refined = []
    for _side, _arr, template in seeds[:3]:
        if time.time() > deadline:
            break
        try:
            cand = build_template_min(
                n, template, min(deadline, time.time() + 0.22), 20
            )
        except Exception as error:
            record_exception("corner_lattice_refine", error)
            continue
        if cand is not None and is_overlap_free(cand, tol=1e-7):
            refined.append((layout_side(cand), cand, template))

    combined = seeds + refined
    combined.sort(key=lambda item: item[0])
    deduped = []
    for side, arr, template in combined:
        if not deduped or side < deduped[-1][0] - 1e-10:
            deduped.append((side, arr, template))
        if len(deduped) >= 8:
            break
    STATS["valid_seeds"] += int(valid)
    return deduped


def perturb_layout(layout, rng, strength=0.08):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n == 0:
        return a
    k = max(1, min(n, max(1, int(0.10 * n))))
    idx = rng.choice(n, size=k, replace=False)
    a[idx, 2] += rng.normal(0.0, strength, size=len(idx))
    if n > 2:
        k2 = max(1, min(n, max(1, int(0.045 * n))))
        idx2 = rng.choice(n, size=k2, replace=False)
        a[idx2, 0] += rng.normal(0.0, strength * 0.030, size=len(idx2))
        a[idx2, 1] += rng.normal(0.0, strength * 0.030, size=len(idx2))
    return wrap_angles(center_layout(a))


def pack_penalty_grad(z, n, first, second, rho_fit, rho_ov, L):
    x = z[0 : 3 * n : 3]
    y = z[1 : 3 * n : 3]
    th = z[2 : 3 * n : 3]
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
    g[0 : 3 * n : 3] = gx
    g[1 : 3 * n : 3] = gy
    g[2 : 3 * n : 3] = gth
    return F, g


@tracked_phase("penalty_compact")
def penalty_compact(seed, n, rng, target, max_iter=30, stop_at=None):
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


@tracked_phase("penalty_local")
def local_compaction(n, rng, bases, accept, local_end):
    checked = 0
    for base in bases:
        if time.time() > local_end:
            break
        if base is None or not is_overlap_free(base, tol=1e-6):
            continue
        cur = center_layout(wrap_angles(np.asarray(base, dtype=float)))
        cur_side = layout_side(cur)
        if cur_side <= 1e-12:
            continue
        for frac in (0.035, 0.075, 0.14, 0.24, 0.36, 0.52):
            if time.time() > local_end:
                break
            low = math.sqrt(n)
            gap = max(0.0, cur_side - low)
            target = cur_side - max(gap * frac, cur_side * 0.0011)
            if target <= low + 1e-7:
                target = low + 1e-6
            if target >= cur_side - 1e-10:
                continue
            stop_at = min(local_end, time.time() + 0.32)
            try:
                cand = penalty_compact(
                    cur,
                    n,
                    rng,
                    target,
                    max_iter=(30 if n <= 90 else 22 if n <= 160 else 16),
                    stop_at=stop_at,
                )
            except Exception as error:
                record_exception("local_penalty", error)
                cand = None
            checked += 1
            if cand is None or not is_overlap_free(cand, tol=5e-7):
                continue
            new_side = layout_side(cand)
            if new_side < cur_side - 1e-8:
                cur = cand
                cur_side = new_side
                accept(cand)

    attempt = 0
    while time.time() < local_end and attempt < 18:
        attempt += 1
        if attempt % 3 == 0:
            base = perturb_layout(best_layout_holder[0], rng, 0.025 + 0.075 * rng.random())
        else:
            base = center_layout(wrap_angles(np.asarray(best_layout_holder[0], dtype=float)))
        cur_side = layout_side(base)
        if cur_side <= 1e-12:
            continue
        low = math.sqrt(n)
        gap = max(0.0, cur_side - low)
        target = cur_side - max(gap * (0.03 + 0.05 * (attempt % 5)), cur_side * 0.0010)
        if target <= low + 1e-7:
            target = low + 1e-6
        if target >= cur_side - 1e-10:
            continue
        stop_at = min(local_end, time.time() + 0.30)
        try:
            cand = penalty_compact(
                base,
                n,
                rng,
                target,
                max_iter=(28 if n <= 90 else 20 if n <= 160 else 15),
                stop_at=stop_at,
            )
        except Exception as error:
            record_exception("local_perturb_penalty", error)
            cand = None
        checked += 1
        if cand is not None and is_overlap_free(cand, tol=5e-7):
            accept(cand)
    STATS["phases"]["penalty_local"]["checked_calls"] = checked
    return None


best_layout_holder = [None]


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
        old_res = certify_candidate(nv, cache.get(key)) if key in cache else None
        if old_res is not None:
            out_val = cache.get(key)
        else:
            try:
                g = center_layout(grid_layout(nv))
                gr = certify_candidate(nv, g)
                out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            except Exception as error:
                record_exception("write_state_grid", error)
                out_val = []
            cache[key] = out_val
            changed = True

    if out_val is None:
        try:
            g = center_layout(grid_layout(nv))
            out_val = g.tolist()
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
            "final_best_side": layout_side(out_val) if out_val else None,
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
    cold = os.environ.get("SEARCH_COLD_START") == "1"

    best_layout = None
    best_side = float("inf")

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
    best_layout_holder[0] = best_layout

    if n <= 1:
        write_state(n, best_layout, cache)
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
            best_layout_holder[0] = best_layout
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
        except Exception as error:
            record_exception("accept_prepare", error)
            return False
        if (
            arr.ndim != 2
            or arr.shape != (n, 3)
            or not np.all(np.isfinite(arr))
        ):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout = res[0]
            best_layout_holder[0] = best_layout
            best_side = res[1]
            stat["accepted"] += 1
            STATS["accepted_improvements"] += 1
            return True
        return False

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("watchdog_timer", error)
        try:
            arr = center_layout(wrap_angles(np.asarray(best_layout_holder[0], dtype=float)))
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

    best_side = max(best_side, layout_side(best_layout))

    primitive_end = PROCESS_START + NEW_PRIMITIVE_FRACTION * WALL_BUDGET
    try:
        seeds = search_corner_lattice(n, rng, primitive_end)
    except Exception as error:
        record_exception("corner_lattice_phase", error)
        seeds = []

    for _side, arr, _template in seeds[:6]:
        if time_left() < 1.0:
            break
        try:
            if n <= 240:
                rot = best_global_rotation(arr, coarse=32, fine=8)
                if layout_side(rot) < layout_side(arr) - 1e-12:
                    accept(rot)
        except Exception as error:
            record_exception("seed_rotation", error)
        accept(arr)

    if time_left() > 1.0:
        try:
            rot = best_global_rotation(best_layout, coarse=64, fine=14)
            accept(rot)
        except Exception as error:
            record_exception("early_best_rotation", error)

    local_end = PROCESS_START + WALL_BUDGET - 0.35
    bases = [best_layout]
    for _side, arr, _template in seeds[:5]:
        bases.append(arr)
    if time_left() > 0.9:
        try:
            local_compaction(n, rng, bases, accept, local_end)
        except Exception as error:
            record_exception("local_compaction_phase", error)

    if time_left() > 0.45:
        try:
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 220 else 64,
                fine=22 if n <= 220 else 12,
            )
            accept(rot)
        except Exception as error:
            record_exception("final_rotation", error)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("cancel_alarm", error)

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
