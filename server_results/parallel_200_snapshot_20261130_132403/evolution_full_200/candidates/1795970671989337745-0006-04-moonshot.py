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
WALL_BUDGET = 7.15
HARD_BUDGET = 8.75
SQRT2 = math.sqrt(2.0)

STATS = {
    "phases": {},
    "exceptions": [],
    "valid_seeds": 0,
    "accepted_improvements": 0,
}


def elapsed():
    return time.time() - PROCESS_START


def time_left():
    return WALL_BUDGET - elapsed()


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 80:
        STATS["exceptions"].append({
            "phase": str(phase),
            "type": type(error).__name__,
            "message": str(error)[:240],
        })


def note_phase(name, valid=False, accepted=False, seconds=0.0):
    st = phase_stats(name)
    st["calls"] += 1
    if valid:
        st["valid"] += 1
    if accepted:
        st["accepted"] += 1
    st["seconds"] += float(seconds)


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
    return float(max(np.max(xr + h) - np.min(xr - h),
                     np.max(yr + h) - np.min(yr - h)))


def best_global_rotation(layout, coarse=32, fine=8):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    imin = int(order[0])
    minima = [i for i in range(cnum)
              if sides[i] <= sides[(i - 1) % cnum] + 1e-12
              and sides[i] <= sides[(i + 1) % cnum] + 1e-12]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-12, "maxiter": 32},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception as error:
            record_exception("rotation_scalar", error)
            a_ref, s_ref = a0, float(sides[idx])
        if s_ref < best_val - 1e-13:
            best_val, best_angle = s_ref, a_ref
    for a_test in np.linspace(best_angle - span, best_angle + span,
                              max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


def pair_sep_all(a):
    n = len(a)
    if n <= 1:
        return np.zeros(0, dtype=float)
    first, second = np.triu_indices(n, 1)
    x, y, th = a[:, 0], a[:, 1], a[:, 2]
    ci = np.cos(th)[first]
    si = np.sin(th)[first]
    cj = np.cos(th)[second]
    sj = np.sin(th)[second]
    uix, uiy = ci, si
    vix, viy = -si, ci
    ujx, ujy = cj, sj
    vjx, vjy = -sj, cj
    dx = x[first] - x[second]
    dy = y[first] - y[second]
    pr0 = dx * uix + dy * uiy
    pr1 = dx * vix + dy * viy
    pr2 = dx * ujx + dy * ujy
    pr3 = dx * vjx + dy * vjy
    cij = ci * cj + si * sj
    sij = si * cj - ci * sj
    H0 = 0.5 * (np.abs(np.ones_like(ci)) + np.abs(np.zeros_like(ci))
                + np.abs(cij) + np.abs(sij))
    H1 = 0.5 * (np.abs(np.zeros_like(ci)) + np.abs(np.ones_like(ci))
                + np.abs(sij) + np.abs(cij))
    H = np.stack([H0, H1, H0, H1], axis=1)
    pr = np.stack([pr0, pr1, pr2, pr3], axis=1)
    sep = np.abs(pr) - H
    return np.max(sep, axis=1)


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    if len(a) <= 1:
        return -1.0
    sep = pair_sep_all(a)
    if len(sep) == 0:
        return -1.0
    overlap = np.maximum(0.0, -sep)
    return float(np.max(overlap)) if len(overlap) else -1.0


def is_overlap_free(layout, tol=1e-7):
    return max_overlap_layout(layout) <= tol


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception as error:
        record_exception("certify_parse", error)
        return None
    if (arr.ndim != 2 or arr.shape != (n, 3)
            or not np.all(np.isfinite(arr))):
        return None
    if not is_overlap_free(arr, tol=1e-7):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception as error:
        record_exception("certify_eval", error)
        return None
    if not getattr(er, "valid", False):
        return None
    return arr, float(er.side_length), er


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0]
                    for i in range(n)], dtype=float)
    return center_layout(arr)


def random_grid_seed(n, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    cells = [(i, j) for i in range(w) for j in range(w)]
    rng.shuffle(cells)
    pts = [[i + 0.5, j + 0.5, 0.0] for i, j in cells[:n]]
    return center_layout(np.array(pts, dtype=float))


def row_stagger_seed(n, rng, variant=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    k = math.isqrt(n)
    if k * k == n:
        return grid_layout(n)
    if variant % 3 == 0:
        W = k + 1
    elif variant % 3 == 1:
        W = max(1, k)
    else:
        W = min(n, k + 2)
    W = max(1, min(int(W), int(n)))
    Hh = max(1, (n + W - 1) // W)
    base = n // Hh
    rem = n - base * Hh
    counts = [base] * Hh
    order = list(range(Hh))
    if variant % 2 == 1:
        rng.shuffle(order)
    else:
        order = sorted(
            range(Hh),
            key=lambda i: (abs(i - (Hh - 1) / 2.0), i),
            reverse=True,
        )
    for i in order[:rem]:
        counts[i] += 1
    for i in range(Hh):
        while counts[i] > W:
            counts[i] -= 1
            j = min(range(Hh), key=lambda t: counts[t])
            counts[j] += 1
    pts = []
    y = 0.0
    for i, c in enumerate(counts):
        c = max(0, min(int(c), W))
        x0 = 0.5 * (W - c)
        for j in range(c):
            pts.append([x0 + j + 0.5, y + 0.5, 0.0])
        y += 1.0
    if len(pts) < n:
        while len(pts) < n:
            pts.append([0.5, 0.5, 0.0])
    arr = np.array(pts[:n], dtype=float)
    arr[:, 0] -= 0.5 * W
    arr[:, 1] -= 0.5 * Hh
    return center_layout(wrap_angles(arr))


def rotated_grid(a, b):
    pts = np.empty((a * b, 3), dtype=float)
    cx = (a + b - 2.0) / 2.0
    cy = (a - b) / 2.0
    k = 0
    for i in range(a):
        for j in range(b):
            x = (i + j - cx) / SQRT2
            y = (i - j - cy) / SQRT2
            pts[k, 0] = x
            pts[k, 1] = y
            pts[k, 2] = math.pi / 4.0
            k += 1
    return pts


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
        0.5 + 0.5 * (np.abs(ujx * uix + ujy * uiy)
                     + np.abs(vjx * uix + vjy * uiy)))
    t2 = np.abs(dx * vix + dy * viy) - (
        0.5 + 0.5 * (np.abs(ujx * vix + ujy * viy)
                     + np.abs(vjx * vix + vjy * viy)))
    t3 = np.abs(dx * ujx + dy * ujy) - (
        0.5 + 0.5 * (np.abs(uix * ujx + uiy * ujy)
                     + np.abs(vix * ujx + viy * ujy)))
    t4 = np.abs(dx * vjx + dy * vjy) - (
        0.5 + 0.5 * (np.abs(uix * vjx + uiy * vjy)
                     + np.abs(vix * vjx + viy * vjy)))
    return np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))


def axis_candidates(H, central):
    D = float(H) - 0.5
    if D < -1e-9:
        return (np.zeros(0), np.zeros(0), np.zeros(0))
    K = int(math.floor(2.0 * D + 1e-9)) + 1
    idx = np.arange(K + 1, dtype=float)
    best = {}
    for sx, sy in ((1.0, 1.0), (1.0, -1.0),
                   (-1.0, 1.0), (-1.0, -1.0)):
        xv = sx * (D - idx)
        mx = np.abs(xv) <= D + 1e-9
        yv = sy * (D - idx)
        my = np.abs(yv) <= D + 1e-9
        if not np.any(mx) or not np.any(my):
            continue
        X = xv[mx][:, None] + np.zeros((1, int(np.sum(my))), dtype=float)
        Y = yv[my][None, :] + np.zeros((int(np.sum(mx)), 1), dtype=float)
        Dp = idx[mx][:, None] + idx[my][None, :]
        for x, y, d in zip(X.ravel(), Y.ravel(), Dp.ravel()):
            key = (round(float(x), 9), round(float(y), 9))
            old = best.get(key)
            if old is None or float(d) < old:
                best[key] = float(d)
    if not best:
        return (np.zeros(0), np.zeros(0), np.zeros(0))
    keys = list(best.keys())
    cx = np.array([k[0] for k in keys], dtype=float)
    cy = np.array([k[1] for k in keys], dtype=float)
    depth = np.array([best[k] for k in keys], dtype=float)
    if len(central):
        minsep = np.full(len(cx), 1.0, dtype=float)
        for s0 in range(0, len(cx), 128):
            s1 = min(len(cx), s0 + 128)
            sep = _batch_sep(
                cx[s0:s1], cy[s0:s1],
                np.zeros(s1 - s0, dtype=float), central,
            )
            if sep.shape[1]:
                minsep[s0:s1] = np.min(sep, axis=1)
        keep = minsep >= -1e-7
        cx, cy, depth = cx[keep], cy[keep], depth[keep]
    return cx, cy, depth


def select_axis_cells(cx, cy, depth, m, rng, mode=0):
    if m <= 0:
        return np.zeros((0, 3), dtype=float)
    if len(cx) < m:
        return None
    if mode == 0:
        score = depth + 1e-6 * rng.random(len(depth))
    elif mode == 1:
        score = depth + 0.65 * rng.random(len(depth))
    elif mode == 2:
        score = -(cx * cx + cy * cy)
    else:
        score = rng.random(len(depth))
    order = np.argsort(score, kind="mergesort")
    sel = np.empty((m, 3), dtype=float)
    count = 0
    for idx in order.tolist():
        x = float(cx[idx])
        y = float(cy[idx])
        ok = True
        if count:
            dx = np.abs(sel[:count, 0] - x)
            dy = np.abs(sel[:count, 1] - y)
            if np.any((dx < 1.0 - 1e-9) & (dy < 1.0 - 1e-9)):
                ok = False
        if ok:
            sel[count, 0] = x
            sel[count, 1] = y
            sel[count, 2] = 0.0
            count += 1
            if count == m:
                break
    if count < m:
        return None
    return sel


def structural_seed_candidate(n, a, b, scale, rng, mode):
    ab = int(a) * int(b)
    if ab >= n:
        return None
    m = n - ab
    central = rotated_grid(int(a), int(b))
    w = (a + b) / (2.0 * SQRT2)
    sqrt_n = math.sqrt(n)
    L = max(2.0 * w + 1e-7, float(scale) * sqrt_n)
    H = 0.5 * L
    if m == 0:
        return center_layout(wrap_angles(central))
    cx, cy, depth = axis_candidates(H, central)
    note_phase("structural_axis_candidates", valid=(len(cx) > 0),
               seconds=0.0)
    if len(cx) < m:
        return None
    sel = select_axis_cells(cx, cy, depth, m, rng, mode)
    if sel is None:
        return None
    arr = np.vstack([central, sel])
    arr = center_layout(wrap_angles(arr))
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def generate_structural_seeds(n, rng, deadline, max_keep=18):
    seeds = []
    sqrt_n = math.sqrt(n)
    maxA = min(n, int(2.2 * sqrt_n) + 5)
    maxBcap = min(n, int(2.4 * sqrt_n) + 6)
    scales = (0.96, 1.00, 1.04, 1.08, 1.13, 1.19, 1.27, 1.38, 1.52)

    def add_seed(arr):
        if arr is None or len(arr) != n:
            return
        sd = layout_side(arr)
        if sd <= 0.0:
            return
        seeds.append((sd, center_layout(arr)))
        if len(seeds) > max_keep * 10:
            seeds.sort(key=lambda t: t[0])
            del seeds[max_keep * 6:]

    for a in range(1, maxA + 1):
        if time.time() > deadline:
            break
        abase = a
        maxB = min(maxBcap, n // max(1, abase))
        for b in range(1, maxB + 1):
            if time.time() > deadline:
                break
            ab = abase * b
            if ab >= n:
                continue
            w = (a + b) / (2.0 * SQRT2)
            if 2.0 * w > 1.95 * sqrt_n + 5.0:
                continue
            successes = 0
            for ci, scale in enumerate(scales):
                if time.time() > deadline or successes >= 2:
                    break
                mode = (a + b + ci) % 3
                try:
                    arr = structural_seed_candidate(
                        n, a, b, scale, rng, mode
                    )
                except Exception as error:
                    record_exception("structural_candidate", error)
                    arr = None
                note_phase("structural_candidate", valid=(arr is not None))
                if arr is None:
                    continue
                add_seed(arr)
                successes += 1

    attempts = 0
    while time.time() < deadline and attempts < 450:
        attempts += 1
        a = int(rng.integers(1, maxA + 1))
        maxB = min(maxBcap, n // max(1, a))
        if maxB < 1:
            continue
        b = int(rng.integers(1, maxB + 1))
        ab = a * b
        if ab >= n:
            continue
        w = (a + b) / (2.0 * SQRT2)
        if 2.0 * w > 2.0 * sqrt_n + 6.0:
            continue
        scale = 0.92 + 0.68 * float(rng.random())
        mode = int(rng.integers(0, 4))
        try:
            arr = structural_seed_candidate(n, a, b, scale, rng, mode)
        except Exception as error:
            record_exception("structural_random", error)
            arr = None
        note_phase("structural_random_candidate", valid=(arr is not None))
        if arr is not None:
            add_seed(arr)

    seeds.sort(key=lambda t: t[0])
    out = []
    seen = set()
    for sd, arr in seeds:
        key = (round(sd, 9), round(float(np.sum(arr[:, 0])), 6),
               round(float(np.sum(arr[:, 1])), 6))
        if key in seen:
            continue
        seen.add(key)
        out.append(arr)
        if len(out) >= max_keep:
            break
    return out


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

        H = 0.5 * (np.abs(dui) + np.abs(dvi)
                   + np.abs(duj) + np.abs(dvj))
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
            kmax == 0, dx * vix + dy * viy,
            np.where(kmax == 1, -(dx * uix + dy * uiy), 0.0),
        )
        dproj_dth_j = np.where(
            kmax == 2, dx * vjx + dy * vjy,
            np.where(kmax == 3, -(dx * ujx + dy * ujy), 0.0),
        )

        G = 0.5 * (np.sign(sij) * cij - np.sign(cij) * sij)
        gthi = coeff * (spm * dproj_dth_i - G)
        gthj = coeff * (spm * dproj_dth_j + G)

        F += rho_ov * float(np.sum(e * e))
        gx = (gx + np.bincount(first, weights=gxi, minlength=n)
              + np.bincount(second, weights=-gxi, minlength=n))
        gy = (gy + np.bincount(first, weights=gyi, minlength=n)
              + np.bincount(second, weights=-gyi, minlength=n))
        gth = (gth + np.bincount(first, weights=gthi, minlength=n)
               + np.bincount(second, weights=gthj, minlength=n))

    g = np.empty_like(z)
    g[0:3 * n:3] = gx
    g[1:3 * n:3] = gy
    g[2:3 * n:3] = gth
    return F, g


def compact_step(layout, n, rng, target_L, deadline):
    started = time.time()
    try:
        a = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        if len(a) != n or not np.all(np.isfinite(a)):
            note_phase("compact_step", valid=False,
                       seconds=time.time() - started)
            return None
        cur = layout_side(a)
        if cur <= 1e-12 or target_L <= 0.0:
            note_phase("compact_step", valid=False,
                       seconds=time.time() - started)
            return None
        if target_L < cur:
            a[:, :2] *= float(target_L) / cur
            a = center_layout(a)
        first, second = np.triu_indices(n, 1)
        z = np.empty(3 * n, dtype=float)
        z[0::3] = a[:, 0]
        z[1::3] = a[:, 1]
        z[2::3] = a[:, 2]
        lb = np.full(3 * n, -np.inf)
        ub = np.full(3 * n, np.inf)
        lb[2::3] = -math.pi / 4.0
        ub[2::3] = math.pi / 4.0
        bounds_list = list(zip(lb, ub))
        if n <= 50:
            maxiter = 75
            rhos = (40.0, 400.0, 4000.0)
        elif n <= 130:
            maxiter = 42
            rhos = (60.0, 600.0)
        else:
            maxiter = 26
            rhos = (100.0, 1000.0)
        for rho in rhos:
            if time.time() > deadline:
                break
            try:
                res = minimize(
                    pack_penalty_grad, z,
                    args=(n, first, second, 5.0 * rho, rho,
                          float(target_L)),
                    method="L-BFGS-B", jac=True, bounds=bounds_list,
                    options={"maxiter": maxiter, "maxfun": 2 * maxiter,
                             "ftol": 1e-12, "gtol": 1e-8},
                )
                z = res.x
            except Exception as error:
                record_exception("compact_minimize", error)
                break
        new = np.empty((n, 3), dtype=float)
        new[:, 0] = z[0::3]
        new[:, 1] = z[1::3]
        new[:, 2] = z[2::3]
        new = center_layout(wrap_angles(new))
        if not np.all(np.isfinite(new)):
            note_phase("compact_step", valid=False,
                       seconds=time.time() - started)
            return None
        if not is_overlap_free(new, tol=1e-6):
            note_phase("compact_step", valid=False,
                       seconds=time.time() - started)
            return None
        sd = layout_side(new)
        if sd < cur - 1e-9:
            note_phase("compact_step", valid=True,
                       seconds=time.time() - started)
            return center_layout(new)
        note_phase("compact_step", valid=False,
                   seconds=time.time() - started)
        return None
    except Exception as error:
        record_exception("compact_step", error)
        note_phase("compact_step", valid=False,
                   seconds=time.time() - started)
        return None


def compact_search(layout, n, rng, deadline, max_steps=12):
    try:
        a = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception as error:
        record_exception("compact_search_parse", error)
        return None
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if not is_overlap_free(a, tol=1e-6):
        return None
    best = a.copy()
    best_side = layout_side(best)
    improved = False
    factors = (
        0.9990, 0.9970, 0.9940, 0.9900, 0.9850, 0.9790,
        0.9720, 0.9640, 0.9550, 0.9450, 0.9340, 0.9220,
        0.9100, 0.8950, 0.8780, 0.8580, 0.8350, 0.8100,
    )
    for k in range(max_steps):
        if time.time() > deadline or time_left() < 0.12:
            break
        factor = factors[min(k, len(factors) - 1)]
        target = best_side * factor
        per_deadline = min(deadline, time.time() + (0.55 if n <= 70 else 0.34))
        cand = compact_step(best, n, rng, target, per_deadline)
        if cand is not None:
            sd = layout_side(cand)
            if sd < best_side - 1e-10:
                best = cand
                best_side = sd
                improved = True
                continue
        if k >= 4 and not improved:
            break
    if improved:
        return center_layout(best)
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
        record_exception("json_dump_encode", error)
        return
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except Exception as error:
        record_exception("json_dump_write", error)
        try:
            path.write_text(text)
        except Exception as error2:
            record_exception("json_dump_write_fallback", error2)


def write_state(n, layout, cache, best_side=None):
    key = str(n)
    changed = False
    out_val = cache.get(key)

    arr = None
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception as error:
        record_exception("write_state_parse", error)
        arr = None

    res = certify_candidate(n, arr) if arr is not None else None
    if res is not None:
        arr, side, _ = res
        old = cache.get(key)
        better = True
        if isinstance(old, list):
            old_res = certify_candidate(n, old)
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
                g = center_layout(grid_layout(n))
                gr = certify_candidate(n, g)
                if gr is not None:
                    out_val = center_layout(gr[0]).tolist()
                else:
                    out_val = g.tolist()
            except Exception as error:
                record_exception("write_state_fallback", error)
                out_val = []
            cache[key] = out_val
            changed = True
        else:
            out_val = cache.get(key)

    if out_val is None:
        try:
            out_val = center_layout(grid_layout(n)).tolist()
            cache[key] = out_val
            changed = True
        except Exception as error:
            record_exception("write_state_empty", error)
            out_val = []

    if changed:
        _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: out_val})

    final_side = None
    try:
        if out_val:
            final_side = layout_side(np.asarray(out_val, dtype=float))
    except Exception as error:
        record_exception("write_state_side", error)
    STATS.update({
        "n": n,
        "seed": int(os.environ.get("SEARCH_SEED", "0")),
        "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
        "best_side": final_side,
        "requested_best_side": best_side,
        "elapsed": elapsed(),
        "valid_seeds": STATS.get("valid_seeds", 0),
        "accepted_improvements": STATS.get("accepted_improvements", 0),
    })
    _dump_json(STATS_PATH, STATS)


def run_algorithm():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)
    rng = np.random.default_rng(int(os.environ.get("SEARCH_SEED", "0")))
    cache = load_incumbents()

    best_layout = None
    best_side = float("inf")

    cold = os.environ.get("SEARCH_COLD_START") == "1"
    if not cold and key in cache:
        res = certify_candidate(n, cache[key])
        if res is not None:
            best_layout, best_side = res[0], res[1]
            note_phase("cached_incumbent", valid=True)

    if best_layout is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        else:
            best_layout, best_side = g, layout_side(g)
        note_phase("grid_initial", valid=(res is not None))

    if n <= 1:
        write_state(n, best_layout if len(best_layout) == n else grid_layout(n),
                    cache, best_side)
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
        write_state(n, best_layout, cache, best_side)
        return

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("watchdog_timer", error)
        try:
            current = best_layout
            arr = center_layout(wrap_angles(np.asarray(current, dtype=float)))
            if (arr.ndim == 2 and arr.shape == (n, 3)
                    and np.all(np.isfinite(arr))):
                val = arr.tolist()
            else:
                val = center_layout(grid_layout(n)).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS.update({
                "n": n,
                "seed": int(os.environ.get("SEARCH_SEED", "0")),
                "cold_start": cold,
                "best_side": layout_side(np.asarray(val, dtype=float)),
                "elapsed": elapsed(),
                "watchdog": True,
            })
            _dump_json(STATS_PATH, STATS)
        except Exception as error:
            record_exception("watchdog_write", error)
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, _watchdog)
        rem = HARD_BUDGET - elapsed()
        if rem > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(rem))
            alarm_set = True
    except Exception as error:
        record_exception("alarm_setup", error)
        alarm_set = False

    def accept(cand):
        nonlocal best_layout, best_side
        note_phase("accept", valid=False)
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception as error:
            record_exception("accept_parse", error)
            return False
        if arr.ndim != 2 or arr.shape != (n, 3):
            return False
        if not np.all(np.isfinite(arr)):
            return False
        sd0 = layout_side(arr)
        if sd0 >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        arr, side, _ = res
        if side < best_side - 1e-12:
            best_layout = center_layout(arr)
            best_side = side
            STATS["accepted_improvements"] = STATS.get("accepted_improvements", 0) + 1
            note_phase("accept", valid=True, accepted=True)
            return True
        return False

    seed_pool = []

    def add_seed(cand, source):
        nonlocal seed_pool
        if cand is None:
            return
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception as error:
            record_exception("seed_ingest_" + source, error)
            return
        if arr.ndim != 2 or arr.shape != (n, 3):
            return
        if not np.all(np.isfinite(arr)):
            return
        sd = layout_side(arr)
        if sd <= 0.0:
            return
        seed_pool.append((sd, arr, source))
        STATS["valid_seeds"] = STATS.get("valid_seeds", 0) + 1
        note_phase("seed_ingest", valid=True)

    try:
        g = center_layout(grid_layout(n))
        add_seed(g, "grid")
        for v in range(4 if n <= 60 else 2):
            add_seed(row_stagger_seed(n, rng, v), "row_stagger")
        for v in range(4 if n <= 80 else 2):
            add_seed(random_grid_seed(n, rng), "random_grid")
    except Exception as error:
        record_exception("baseline_seeds", error)

    new_phase_end = PROCESS_START + 0.56 * WALL_BUDGET
    early_structural_deadline = min(
        new_phase_end,
        PROCESS_START + 0.40 * WALL_BUDGET,
    )

    structural = []
    try:
        structural = generate_structural_seeds(
            n, rng, early_structural_deadline, max_keep=24
        )
    except Exception as error:
        record_exception("structural_generation", error)
        structural = []

    for arr in structural[:10]:
        add_seed(arr, "structural")

    seed_pool.sort(key=lambda t: t[0])
    for sd, arr, source in seed_pool[:8]:
        try:
            if is_overlap_free(arr, tol=1e-6):
                accept(arr)
        except Exception as error:
            record_exception("accept_initial_seed", error)

    try:
        if best_side < float("inf") and time_left() > 0.55:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 100 else (44 if n <= 160 else 30),
                fine=18 if n <= 100 else (12 if n <= 160 else 8),
            )
            if layout_side(rot) < best_side - 1e-12 and is_overlap_free(rot, tol=1e-6):
                accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    while elapsed() < 0.36 * WALL_BUDGET and time_left() > 0.55:
        try:
            a = int(rng.integers(1, min(n, int(2.1 * math.sqrt(n)) + 5) + 1))
            maxb = min(n // max(1, a), int(2.5 * math.sqrt(n)) + 6)
            if maxb < 1:
                break
            b = int(rng.integers(1, maxb + 1))
            if a * b >= n:
                continue
            scale = 0.92 + 0.70 * float(rng.random())
            mode = int(rng.integers(0, 4))
            arr = structural_seed_candidate(n, a, b, scale, rng, mode)
            note_phase("structural_extra", valid=(arr is not None))
            if arr is not None:
                add_seed(arr, "structural_extra")
                if is_overlap_free(arr, tol=1e-6):
                    accept(arr)
        except Exception as error:
            record_exception("structural_extra_loop", error)
            break

    seed_pool.sort(key=lambda t: t[0])

    try:
        rot = best_global_rotation(
            best_layout,
            coarse=48 if n <= 120 else (30 if n <= 180 else 22),
            fine=12 if n <= 120 else 8,
        )
        if layout_side(rot) < best_side - 1e-12 and is_overlap_free(rot, tol=1e-6):
            accept(rot)
    except Exception as error:
        record_exception("rotation_pre_local", error)

    local_deadline = PROCESS_START + WALL_BUDGET - 0.55
    try:
        if n <= 40:
            max_local_seeds = 6
            max_steps = 18
        elif n <= 100:
            max_local_seeds = 4
            max_steps = 13
        elif n <= 160:
            max_local_seeds = 3
            max_steps = 9
        else:
            max_local_seeds = 2
            max_steps = 7
        local_pool = []
        local_pool.append(best_layout.copy())
        for sd, arr, source in seed_pool[:max_local_seeds * 2]:
            local_pool.append(arr)
        used = 0
        for base in local_pool:
            if used >= max_local_seeds:
                break
            if time.time() > local_deadline or time_left() < 0.28:
                break
            used += 1
            slice_end = min(local_deadline, time.time() + 0.70)
            cand = compact_search(base, n, rng, slice_end, max_steps=max_steps)
            note_phase("compact_search", valid=(cand is not None))
            if cand is not None:
                if is_overlap_free(cand, tol=1e-6):
                    accept(cand)
            if time_left() < 0.28:
                break
    except Exception as error:
        record_exception("local_compact_phase", error)

    try:
        if time_left() > 0.32:
            rot = best_global_rotation(
                best_layout,
                coarse=80 if n <= 120 else (48 if n <= 180 else 32),
                fine=18 if n <= 120 else (10 if n <= 180 else 6),
            )
            if layout_side(rot) < best_side - 1e-12 and is_overlap_free(rot, tol=1e-6):
                accept(rot)
    except Exception as error:
        record_exception("rotation_final", error)

    if time_left() > 0.24:
        try:
            cand = compact_search(
                best_layout, n, rng,
                min(PROCESS_START + WALL_BUDGET - 0.08,
                    time.time() + 0.55),
                max_steps=8,
            )
            note_phase("compact_final", valid=(cand is not None))
            if cand is not None and is_overlap_free(cand, tol=1e-6):
                accept(cand)
        except Exception as error:
            record_exception("compact_final_phase", error)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("alarm_clear", error)

    final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    res = certify_candidate(n, final)
    if res is not None:
        final = center_layout(res[0])
    else:
        fallback = center_layout(grid_layout(n))
        res2 = certify_candidate(n, fallback)
        if res2 is not None:
            final = center_layout(res2[0])
        else:
            final = fallback

    write_state(n, final, cache, best_side)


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
