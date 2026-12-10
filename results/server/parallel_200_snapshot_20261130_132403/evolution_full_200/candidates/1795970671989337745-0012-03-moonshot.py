import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")

PROCESS_START = time.time()
WALL_BUDGET = 7.55
HARD_BUDGET = 9.05

STATS = {"phases": {}, "exceptions": []}

QSEP = 1.0 + 1.0 / math.sqrt(2.0)
A_MARGIN = 0.5 + 1.0 / math.sqrt(2.0)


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
                return None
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
        i
        for i in range(cnum)
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12
        and sides[i] <= sides[(i + 1) % cnum] + 1e-12
    ]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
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
    return np.triu_indices(n, 1)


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


def cap_count(caps):
    return (1 if caps & 1 else 0) + (1 if caps & 2 else 0)


def band_interval(L, t, caps):
    if t <= 0:
        return 0.0, 0.0
    A_max = L / math.sqrt(2.0) - 1.0
    lo = -A_max
    hi = A_max
    if caps & 1:
        a_bl = (-L + 1.0) / math.sqrt(2.0)
        lo = max(lo, a_bl + A_MARGIN)
    if caps & 2:
        a_tr = (L - 1.0) / math.sqrt(2.0)
        hi = min(hi, a_tr - A_MARGIN)
    return float(lo), float(hi)


def min_L_band(t, caps):
    if t <= 0:
        return 0.0
    need = max(0.0, float(t - 1))
    lo = 1.0
    hi = max(6.0, 2.5 * (t + 2.0))
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        a, b = band_interval(mid, t, caps)
        if b - a >= need - 1e-12:
            hi = mid
        else:
            lo = mid
    return hi


def axis_candidates(L, H, order_mode=0):
    half = 0.5
    nspan = int(math.floor(L + 2.0))
    xs = []
    ys = []
    for i in range(nspan + 1):
        xl = -H + half + i
        xr = H - half - i
        yb = -H + half + i
        yt = H - half - i
        if abs(xl) + half <= H + 1e-9:
            xs.append(xl)
        if abs(xr) + half <= H + 1e-9:
            xs.append(xr)
        if abs(yb) + half <= H + 1e-9:
            ys.append(yb)
        if abs(yt) + half <= H + 1e-9:
            ys.append(yt)
    xs = sorted(set(round(float(v), 12) for v in xs))
    ys = sorted(set(round(float(v), 12) for v in ys))
    pts = []
    for x in xs:
        for y in ys:
            if abs(x) + half <= H + 1e-9 and abs(y) + half <= H + 1e-9:
                pts.append((float(x), float(y)))
    if order_mode == 1:
        pts.sort(key=lambda p: (min(p[0], p[1]), abs(p[0] - p[1])))
    elif order_mode == 2:
        pts.sort(key=lambda p: (abs(p[0] - p[1]), -p[0] - p[1]))
    else:
        corners = [(-H + half, -H + half), (H - half, -H + half),
                   (-H + half, H - half), (H - half, H - half)]
        pts.sort(
            key=lambda p: min(
                (p[0] - cx) * (p[0] - cx) + (p[1] - cy) * (p[1] - cy)
                for cx, cy in corners
            )
        )
    return pts


def candidate_clear(x, y, arr):
    if len(arr) == 0:
        return True
    sep = _batch_sep(
        np.array([float(x)]), np.array([float(y)]), np.array([0.0]), arr
    )
    return bool(sep.size == 0 or np.min(sep) >= -1e-7)


@tracked_phase("chain_build")
def build_chain_layout(n, L, w1, w2, caps, t, shift=0.5, order_mode=0):
    L = float(max(L, 0.0))
    if L <= 1e-12:
        return None
    H = 0.5 * L
    if L < math.sqrt(max(1, n)) - 1e-7:
        return None
    if w1 < 0 or w2 < 0:
        return None
    if w1 > 0 and w1 > L + 1e-9:
        return None
    if w2 > 0 and w2 > L + 1e-9:
        return None

    arr_parts = []

    if w1 > 0:
        cells = []
        for j in range(int(w1)):
            for i in range(int(w1) - j):
                x = -H + 0.5 + i
                y = H - 0.5 - j
                if abs(x) + 0.5 <= H + 1e-9 and abs(y) + 0.5 <= H + 1e-9:
                    cells.append([x, y, 0.0])
        arr_parts.extend(cells)

    if w2 > 0:
        cells = []
        for j in range(int(w2)):
            for i in range(int(w2) - j):
                x = H - 0.5 - i
                y = -H + 0.5 + j
                if abs(x) + 0.5 <= H + 1e-9 and abs(y) + 0.5 <= H + 1e-9:
                    cells.append([x, y, 0.0])
        arr_parts.extend(cells)

    if caps & 1:
        x = -H + 0.5
        y = -H + 0.5
        if abs(x) + 0.5 <= H + 1e-9 and abs(y) + 0.5 <= H + 1e-9:
            arr_parts.append([x, y, 0.0])

    if caps & 2:
        x = H - 0.5
        y = H - 0.5
        if abs(x) + 0.5 <= H + 1e-9 and abs(y) + 0.5 <= H + 1e-9:
            arr_parts.append([x, y, 0.0])

    if len(arr_parts) + int(t) > n:
        return None

    if t > 0:
        lo, hi = band_interval(L, int(t), caps)
        need = float(t - 1)
        if hi - lo < need - 1e-9:
            return None
        slack = max(0.0, hi - lo - need)
        start = lo + slack * float(shift)
        for k in range(int(t)):
            a = start + float(k)
            x = a / math.sqrt(2.0)
            y = a / math.sqrt(2.0)
            h = 0.5 * (abs(math.cos(math.pi / 4.0)) + abs(math.sin(math.pi / 4.0)))
            if abs(x) + h > H + 1e-8 or abs(y) + h > H + 1e-8:
                return None
            arr_parts.append([x, y, math.pi / 4.0])

    if len(arr_parts) > n:
        return None

    arr = np.asarray(arr_parts, dtype=float)
    if len(arr) and max_overlap_layout(arr) > 1e-7:
        return None

    need_extra = n - len(arr)
    if need_extra < 0:
        return None
    if need_extra > 0:
        cands = axis_candidates(L, H, order_mode=order_mode)
        parts = arr.tolist()
        for x, y in cands:
            if len(parts) >= n:
                break
            added = np.asarray(parts, dtype=float)
            if candidate_clear(x, y, added):
                parts.append([float(x), float(y), 0.0])
        if len(parts) < n:
            return None
        arr = np.asarray(parts, dtype=float)

    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    if max_overlap_layout(arr) > 1e-7:
        return None
    return center_layout(wrap_angles(arr))


def staircase_count(w):
    if w <= 0:
        return 0
    return int(w) * (int(w) + 1) // 2


@tracked_phase("chain_parameter_search")
def generate_chain_seeds(n, rng, deadline, best_side_ref):
    lower = math.sqrt(n)
    if n <= 1:
        return []
    Wmax = int(math.sqrt(2.0 * n)) + 5
    max_extra = 34 if n <= 140 else 26
    params = []
    for w1 in range(0, Wmax + 1):
        c1 = staircase_count(w1)
        if c1 > n:
            break
        for w2 in range(0, Wmax + 1):
            c2 = staircase_count(w2)
            base_axes = c1 + c2
            if base_axes > n:
                break
            for caps in range(4):
                base = base_axes + cap_count(caps)
                if base > n:
                    continue
                max_t = n - base
                t_lo = max(0, max_t - max_extra)
                for t in range(t_lo, max_t + 1):
                    extra = max_t - t
                    L_req = lower
                    wmax = max(w1, w2)
                    if wmax > 0:
                        L_req = max(L_req, float(wmax) + QSEP)
                    if t > 0:
                        L_req = max(L_req, min_L_band(t, caps))
                    if L_req > lower * 1.55 + 2.0:
                        continue
                    params.append((L_req, w1, w2, caps, t, extra))
    if not params:
        return []
    params.sort(key=lambda p: p[0])
    # Keep low-side candidates, plus a sprinkling of different caps/rows.
    chosen = params[:180]
    seen = set((p[1], p[2], p[3], p[4]) for p in chosen)
    if len(params) > 180:
        order = rng.permutation(len(params))
        for idx in order[: max(20, len(params) // 20)]:
            p = params[int(idx)]
            key = (p[1], p[2], p[3], p[4])
            if key not in seen:
                chosen.append(p)
                seen.add(key)
    shifts = (0.5, 0.0, 1.0, 0.25, 0.75)
    seeds = []
    built = 0
    for L_req, w1, w2, caps, t, extra in chosen:
        if time.time() > deadline or time_left() < 1.0:
            break
        mults = (1.0,)
        if extra > 0:
            mults = (1.0, 1.012, 1.035, 1.070)
        for mult in mults:
            L = max(lower, float(L_req) * float(mult))
            ok = None
            for shift in shifts:
                arr = build_chain_layout(
                    n,
                    L,
                    w1,
                    w2,
                    caps,
                    t,
                    shift=shift,
                    order_mode=(built + int(t) + caps) % 3,
                )
                built += 1
                if arr is not None:
                    ok = arr
                    break
            if ok is not None:
                side = layout_side(ok)
                if side < best_side_ref + 0.35:
                    seeds.append((side, ok.copy()))
                break
    seeds.sort(key=lambda item: item[0])
    # Deduplicate near-identical layouts.
    unique = []
    for side, arr in seeds:
        if not unique or side < unique[-1][0] - 1e-7:
            unique.append((side, arr))
        if len(unique) >= 7:
            break
    return unique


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
def penalty_compact(seed, n, rng, target, max_iter=36, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    if time_left() < 0.03:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return a if layout_side(a) <= target + 1e-6 else None
    hmax = 0.5 * float(np.max(np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))))
    if target < 2.0 * hmax + 1e-8:
        return None
    cur_side = layout_side(a)
    if cur_side <= 1e-15:
        return None
    if cur_side > target:
        scale = float(target) / cur_side
        a[:, :2] *= scale
        a = center_layout(wrap_angles(a))
        hvec = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
        if np.any(hvec > 0.5 * target + 1e-8):
            return None

    first, second = np.triu_indices(n, 1)
    z = np.empty(3 * n, dtype=float)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]

    lb = np.full(3 * n, -float(target) / 2.0 - 1e-7)
    ub = np.full(3 * n, float(target) / 2.0 + 1e-7)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds_list = list(zip(lb, ub))

    stages = (60.0, 650.0, 7000.0)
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
                args=(n, first, second, 20.0 * rho, rho, float(target)),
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
    if max_overlap_layout(new) > 2e-5:
        return None
    if layout_side(new) > float(target) + 4e-4:
        return None
    return new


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
def shrink_relax(base, target, rng, max_iter=90, heat=0.0, stop_at=None):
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
        if heat > 0.0 and it % 5 == 0:
            k = max(1, min(len(a) // 18, len(a)))
            idx = rng.choice(len(a), size=k, replace=False)
            decay = max(0.0, 1.0 - it / float(max_iter))
            a[idx, 2] += rng.normal(0.0, heat * decay, size=len(idx))
            a = wrap_angles(a)
        first, second = np.triu_indices(len(a), 1)
        if len(first) == 0:
            if is_overlap_free(a, tol=8e-7):
                return center_layout(wrap_angles(a))
            continue
        sep, axes, dot_d, _ = pair_data(a, first, second)
        kaxis = np.argmax(sep, axis=1)
        max_sep = sep[np.arange(len(first)), kaxis]
        ov = max_sep < -1e-10
        if not np.any(ov):
            if is_overlap_free(a, tol=8e-7):
                return center_layout(wrap_angles(a))
            continue
        ids = np.nonzero(ov)[0]
        axis = axes[ids, kaxis[ids]]
        dot = dot_d[ids, kaxis[ids]]
        sgn = np.where(dot >= 0.0, 1.0, -1.0)
        v = axis * sgn[:, None]
        delta = np.minimum(-max_sep[ids], 1.75)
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
        step = 0.62 + 0.24 * rng.random()
        a[:, :2] += step * disp
        if it % 12 == 0:
            a[:, 0] += rng.normal(0.0, 0.0012, size=len(a))
            a[:, 1] += rng.normal(0.0, 0.0012, size=len(a))
    a = clamp_to_square(a, target)
    if a is not None and is_overlap_free(a, tol=8e-7):
        return center_layout(wrap_angles(a))
    return None


def perturb_layout(layout, rng, strength=0.10):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n == 0:
        return a
    k = max(1, min(n, max(1, int(0.14 * n))))
    idx = rng.choice(n, size=k, replace=False)
    a[idx, 2] += rng.normal(0.0, strength, size=len(idx))
    if n > 1:
        k2 = max(1, min(n, max(1, int(0.08 * n))))
        idx2 = rng.choice(n, size=k2, replace=False)
        a[idx2, 0] += rng.normal(0.0, strength * 0.045, size=len(idx2))
        a[idx2, 1] += rng.normal(0.0, strength * 0.045, size=len(idx2))
    return wrap_angles(center_layout(a))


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

    cold = os.environ.get("SEARCH_COLD_START") == "1"
    best_layout = None
    best_side = float("inf")

    if (not cold) and key in cache:
        res = certify_candidate(n, cache[key])
        if res is not None:
            best_layout, best_side = res[0], res[1]

    if n <= 1:
        if best_layout is None:
            best_layout = center_layout(grid_layout(n))
        write_state(n, best_layout, cache)
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        elif best_layout is None:
            best_layout = g
            best_side = layout_side(g)
        write_state(n, best_layout, cache)
        return

    if best_layout is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        else:
            best_layout, best_side = g, layout_side(g)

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
        if not is_overlap_free(arr, tol=8e-7):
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

    # New structural primitive phase: reserve a substantial early window.
    primitive_end = PROCESS_START + max(2.9, 0.47 * WALL_BUDGET)
    seeds = []
    try:
        seed_list = generate_chain_seeds(n, rng, primitive_end, best_side)
        for side, arr in seed_list:
            accept(arr)
            seeds.append(arr.copy())
    except Exception as error:
        record_exception("chain_seed_phase", error)

    if not seeds:
        seeds.append(best_layout.copy())

    # Add a few biased variants of the best structural seeds.
    if best_layout is not None:
        seeds.append(best_layout.copy())
    if len(seeds) < 4:
        try:
            g = center_layout(grid_layout(n))
            if is_overlap_free(g, tol=1e-6):
                seeds.append(g)
        except Exception as error:
            record_exception("grid_seed_add", error)

    try:
        if time_left() > 1.0:
            rot = best_global_rotation(
                best_layout,
                coarse=72 if n <= 220 else 48,
                fine=19 if n <= 220 else 12,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    # Local refinement from best and diverse structural seeds.
    fracs = (0.018, 0.035, 0.060, 0.095, 0.145, 0.215, 0.305, 0.420, 0.560, 0.720)
    attempt = 0
    while time_left() > 0.68 and attempt < 90:
        attempt += 1
        low = math.sqrt(n)
        gap = max(0.0, best_side - low)
        if attempt <= 4 and seeds:
            base = seeds[min(len(seeds) - 1, attempt - 1)].copy()
        elif attempt % 5 == 0 and seeds:
            base = seeds[int(rng.integers(len(seeds)))].copy()
        elif attempt % 3 == 0:
            base = perturb_layout(best_layout, rng, 0.035 + 0.11 * rng.random())
        else:
            base = best_layout.copy()

        frac = fracs[(attempt - 1) % len(fracs)]
        if gap > 1e-9:
            target = best_side - gap * frac
        else:
            target = best_side * (1.0 - min(0.012, 0.0015 + 0.010 * frac))
        if target <= low + 1e-7:
            target = low + 1e-6
        if target >= best_side - 1e-10:
            target = best_side * 0.9995

        stop_at = time.time() + max(0.22, min(0.58, time_left() * 0.30))
        heat = 0.006 if attempt % 3 == 0 else 0.0
        cand = shrink_relax(
            base,
            target,
            rng,
            max_iter=(100 if n <= 120 else 78 if n <= 190 else 58),
            heat=heat,
            stop_at=stop_at,
        )
        if cand is not None and is_overlap_free(cand, tol=6e-7):
            accept(cand)
        if time_left() < 1.25:
            break

        if attempt % 2 == 1:
            pstop = min(stop_at + 0.16, time.time() + 0.42)
            cand2 = penalty_compact(
                base,
                n,
                rng,
                target,
                max_iter=(46 if n <= 90 else 32 if n <= 165 else 22),
                stop_at=pstop,
            )
            if cand2 is not None:
                if not is_overlap_free(cand2, tol=8e-7):
                    cand2 = shrink_relax(
                        cand2,
                        target,
                        rng,
                        max_iter=30,
                        heat=0.0,
                        stop_at=min(pstop + 0.10, time.time() + 0.25),
                    )
                if cand2 is not None:
                    accept(cand2)

        if attempt % 4 == 0 and time_left() > 0.55:
            try:
                cand3 = best_global_rotation(
                    best_layout,
                    coarse=32 if n <= 140 else 20,
                    fine=7,
                )
                if layout_side(cand3) < best_side - 1e-12:
                    accept(cand3)
            except Exception as error:
                record_exception("attempt_rotation", error)

    try:
        if time_left() > 0.30:
            rot = best_global_rotation(
                best_layout,
                coarse=128 if n <= 220 else 64,
                fine=30 if n <= 220 else 12,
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
