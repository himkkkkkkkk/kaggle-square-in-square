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
WALL_BUDGET = 7.4
HARD_BUDGET = 8.8
STATS = {
    "phases": {},
    "exceptions": [],
    "accepted_count": 0,
    "accepted": [],
}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 60:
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


def note_accept(n, phase, side):
    STATS["accepted_count"] = int(STATS.get("accepted_count", 0)) + 1
    STATS["accepted"].append({"n": int(n), "phase": phase, "side": float(side)})
    if len(STATS["accepted"]) > 30:
        STATS["accepted"] = STATS["accepted"][-30:]
    phase_stats(phase)["accepted"] += 1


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
    return float(max(
        np.max(xr + h) - np.min(xr - h),
        np.max(yr + h) - np.min(yr - h),
    ))


@tracked_phase("best_global_rotation")
def best_global_rotation(layout, coarse=64, fine=16):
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
                options={"xatol": 1e-13, "maxiter": 36},
            )
            a_ref = float(res.x)
            s_ref = float(res.fun)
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
    H = 0.5 * (
        np.abs(dui) + np.abs(dvi) + np.abs(duj) + np.abs(dvj)
    )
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


def _anchor_base(vals, H, h, code, pad):
    lim = 0.5 * float(H) - h
    mn, mx = float(np.min(vals)), float(np.max(vals))
    if code == 0:
        return -lim + float(pad) * H - mn
    if code == 2:
        return lim - float(pad) * H - mx
    return -0.5 * (mn + mx) + (float(pad) - 0.25) * H


@tracked_phase("patch_blocks")
def patch_blocks(H, theta, P, Q, ax, ay, padx, pady, mirror):
    if H <= 0.0 or P <= 0 or Q <= 0:
        return None
    th = float(theta)
    c, s = math.cos(th), math.sin(th)
    h = 0.5 * (abs(c) + abs(s))
    if H < 2.0 * h + 1e-12:
        return None
    ux, uy = c, s
    vx, vy = -s, c
    rel = np.empty((int(P) * int(Q), 2), dtype=float)
    k = 0
    for i in range(int(P)):
        for j in range(int(Q)):
            rel[k, 0] = i * ux + j * vx
            rel[k, 1] = i * uy + j * vy
            k += 1
    bx = _anchor_base(rel[:, 0], H, h, int(ax), float(padx))
    by = _anchor_base(rel[:, 1], H, h, int(ay), float(pady))
    xy = rel + np.array([bx, by], dtype=float)
    if np.any(np.abs(xy[:, 0]) + h > 0.5 * H + 1e-8):
        return None
    if np.any(np.abs(xy[:, 1]) + h > 0.5 * H + 1e-8):
        return None
    first = np.column_stack([xy, np.full(len(xy), th, dtype=float)])
    if not bool(mirror):
        return first
    sec = first.copy()
    sec[:, 0] *= -1.0
    sec[:, 1] *= -1.0
    if np.any(np.abs(sec[:, 0]) + h > 0.5 * H + 1e-8):
        return None
    if np.any(np.abs(sec[:, 1]) + h > 0.5 * H + 1e-8):
        return None
    sep = _batch_sep(first[:, 0], first[:, 1], first[:, 2], sec)
    if sep.size and float(np.min(sep)) < -1e-7:
        return None
    return np.vstack([first, sec])


def axis_score(x, y, mode):
    if mode == 0:
        return -np.maximum(np.abs(x), np.abs(y))
    if mode == 1:
        return x * x + y * y
    if mode == 2:
        return -x
    if mode == 3:
        return -y
    if mode == 4:
        return -(x + y)
    if mode == 5:
        return x + y
    if mode == 6:
        return -x + y
    if mode == 7:
        return x - y
    return np.abs(x) + np.abs(y)


def build_patch_fill(n, H, theta, P, Q, ax, ay, padx, pady, mirror,
                     ox, oy, mode):
    if H <= 1.0 + 1e-10:
        return None
    rots = patch_blocks(H, theta, P, Q, ax, ay, padx, pady, mirror)
    if rots is None or len(rots) > n:
        return None
    lim = 0.5 * (float(H) - 1.0)
    if lim < -1e-12:
        return None
    oxf, oyf = float(ox), float(oy)
    imin = int(math.ceil(-lim - oxf - 1e-12))
    imax = int(math.floor(lim - oxf + 1e-12))
    jmin = int(math.ceil(-lim - oyf - 1e-12))
    jmax = int(math.floor(lim - oyf + 1e-12))
    if imin > imax or jmin > jmax:
        return None
    xs = np.arange(imin, imax + 1, dtype=float) + oxf
    ys = np.arange(jmin, jmax + 1, dtype=float) + oyf
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    axx = X.ravel()
    axy = Y.ravel()
    if len(rots):
        sep = _batch_sep(axx, axy, np.zeros(len(axx)), rots)
        if sep.size:
            keep = np.min(sep, axis=1) >= -1e-7
            axx = axx[keep]
            axy = axy[keep]
    need = int(n) - len(rots)
    if need < 0 or len(axx) < need:
        return None
    if need > 0:
        score = axis_score(axx, axy, int(mode))
        order = np.argsort(score)[:need]
        axis_pts = np.column_stack(
            [axx[order], axy[order], np.zeros(need, dtype=float)]
        )
    else:
        axis_pts = np.zeros((0, 3), dtype=float)
    if len(rots) and len(axis_pts):
        arr = np.vstack([rots, axis_pts])
    elif len(rots):
        arr = rots.copy()
    else:
        arr = axis_pts.copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    if layout_side(arr) > float(H) + 2e-6:
        return None
    return center_layout(wrap_angles(arr))


def generate_patch_templates(n, rng):
    if n < 2:
        return []
    maxp = min(14, max(2, int(math.sqrt(n)) + 2))
    thetas = [
        0.0, 0.22, -0.22, 0.42, -0.42, 0.58, -0.58,
        0.72, -0.72, 0.95, -0.95, 1.15, -1.15,
        math.pi / 4.0, -math.pi / 4.0,
    ]
    pads = [
        (0.0, 0.0), (0.04, 0.02), (0.10, 0.05), (0.02, 0.10),
        (0.16, 0.08), (0.08, 0.16), (0.22, 0.12), (0.12, 0.22),
    ]
    offsets = [(0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.0, 0.5)]
    modes = [0, 2, 3, 4, 5, 6, 7]
    anchors_corner = [(0, 0), (2, 2), (0, 2), (2, 0)]
    anchors_any = anchors_corner + [(1, 1), (0, 1), (1, 0), (2, 1), (1, 2)]
    templates = []

    p_lim = min(10, int(math.sqrt(n)) + 1)
    for P in range(1, p_lim + 1):
        for Q in range(1, p_lim + 1):
            prod = P * Q
            if 2 * prod <= n and prod >= max(1, n // 14):
                for theta in [0.58, -0.58, 0.72, -0.72, 0.95, -0.95,
                              math.pi / 4.0]:
                    templates.append(
                        (theta, P, Q, 0, 0, 0.0, 0.0, True, 0.0, 0.0, 0)
                    )
                    templates.append(
                        (theta, P, Q, 2, 2, 0.0, 0.0, True, 0.0, 0.0, 0)
                    )

    for _ in range(230):
        if rng.random() < 0.56:
            target = rng.uniform(0.10, 0.46) * n
        else:
            target = rng.uniform(0.0, 0.18) * n
        p_hi = min(maxp, max(2, int(math.sqrt(max(1.0, target))) + 3))
        P = int(rng.integers(1, p_hi + 1))
        q_hi = min(maxp, max(2, int(target / max(1, P)) + 2))
        Q = int(rng.integers(1, q_hi + 1))
        if P * Q > n:
            continue
        mirror = (rng.random() < 0.56) and (2 * P * Q <= n)
        if mirror:
            ax, ay = anchors_corner[int(rng.integers(len(anchors_corner)))]
        else:
            ax, ay = anchors_any[int(rng.integers(len(anchors_any)))]
        th = thetas[int(rng.integers(len(thetas)))]
        px, py = pads[int(rng.integers(len(pads)))]
        ox, oy = offsets[int(rng.integers(len(offsets)))]
        md = modes[int(rng.integers(len(modes)))]
        templates.append((th, P, Q, ax, ay, px, py, mirror, ox, oy, md))

    rng.shuffle(templates)
    return templates[:300]


@tracked_phase("patch_fill_search")
def patch_fill_search(n, best_layout, best_side, rng, deadline):
    templates = generate_patch_templates(n, rng)
    best = best_layout
    bside = float(best_side)
    low = max(1.0, math.sqrt(n))
    for tpl in templates:
        if time.time() > deadline or time_left() < 0.35:
            break
        hi = bside - 1e-6
        if hi <= low + 1e-7:
            break
        cand_hi = build_patch_fill(n, hi, *tpl)
        if cand_hi is None:
            continue
        lo = low
        bestc = cand_hi
        for _ in range(11):
            if time.time() > deadline or time_left() < 0.30:
                break
            if hi - lo < 2e-4:
                break
            mid = 0.5 * (lo + hi)
            cand = build_patch_fill(n, mid, *tpl)
            if cand is not None:
                hi = mid
                bestc = cand
            else:
                lo = mid
        cs = layout_side(bestc)
        if cs < bside - 1e-7:
            res = certify_candidate(n, bestc)
            if res is not None and res[1] < bside - 1e-10:
                best, bside = res[0], res[1]
                note_accept(n, "patch_fill_search", bside)
    return best, bside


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


@tracked_phase("penalty_layout_solve")
def penalty_layout_solve(seed, n, target, rng, max_iter=40, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    try:
        a = center_layout(wrap_angles(np.asarray(seed, dtype=float))).copy()
    except Exception:
        return None
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    target = float(target)
    if target <= 0.0:
        return None
    hmax = 0.5 * float(np.max(np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))))
    if target < 2.0 * hmax + 1e-7:
        return None
    cur = layout_side(a)
    if cur <= 1e-15:
        return None
    if cur > target:
        a[:, :2] *= target / cur
        a = center_layout(wrap_angles(a))
    hvec = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    if np.any(hvec > 0.5 * target + 1e-9):
        return None

    if n <= 180:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=1.9, max_pairs=150000)
        if len(first) == 0 and n > 1:
            first, second = np.triu_indices(n, 1)

    z = np.empty(3 * n, dtype=float)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]

    lb = np.full(3 * n, -0.5 * target)
    ub = np.full(3 * n, 0.5 * target)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds_list = list(zip(lb, ub))

    stages = (80.0, 800.0, 7000.0)
    for rho in stages:
        if time.time() > (stop_at if stop_at is not None else 1e30):
            return None
        if time_left() < 0.05:
            return None
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(10, iters // 2)
        try:
            res = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 25.0 * rho, rho, target),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_list,
                options={
                    "maxiter": iters,
                    "maxfun": 4 * iters,
                    "ftol": 1e-12,
                    "gtol": 1e-7,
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
    if max_overlap_layout(new) > 2e-6:
        return None
    if layout_side(new) > target + 5e-4:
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


@tracked_phase("compact_iterative")
def compact_iterative(base, target, rng, max_iter=90, heat=0.0, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(base, dtype=float))).copy()
    if len(a) == 0:
        return None
    cur = layout_side(a)
    if cur <= 1e-15 or target <= 0.0:
        return None
    if target < cur - 1e-13:
        a[:, :2] *= target / cur
        a = center_layout(a)
    for it in range(int(max_iter)):
        if time_left() < 0.04:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        a = clamp_to_square(a, target)
        if a is None:
            return None
        if heat > 0.0 and it % 5 == 0:
            k = max(1, min(len(a) // 24, len(a)))
            idx = rng.choice(len(a), size=k, replace=False)
            decay = max(0.0, 1.0 - it / float(max_iter))
            a[idx, 2] += rng.normal(0.0, heat * decay, size=len(idx))
            a = wrap_angles(a)
        first, second = neighbor_pairs(a, radius=1.62, max_pairs=240000)
        if len(first) == 0:
            if is_overlap_free(a, tol=5e-7):
                return center_layout(wrap_angles(a))
            continue
        sep, axes, dot_d, _ = pair_data(a, first, second)
        kaxis = np.argmax(sep, axis=1)
        max_sep = sep[np.arange(len(first)), kaxis]
        ov = max_sep < -1e-9
        if not np.any(ov):
            if is_overlap_free(a, tol=5e-7):
                return center_layout(wrap_angles(a))
            continue
        ids = np.nonzero(ov)[0]
        axis = axes[ids, kaxis[ids]]
        dot = dot_d[ids, kaxis[ids]]
        sgn = np.where(dot >= 0.0, 1.0, -1.0)
        v = axis * sgn[:, None]
        delta = np.minimum(-max_sep[ids], 1.2)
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
        step = 0.72 + 0.18 * rng.random()
        a[:, :2] += step * disp
        if it % 12 == 0:
            a[:, 0] += rng.normal(0.0, 0.0012, size=len(a))
            a[:, 1] += rng.normal(0.0, 0.0012, size=len(a))
    a = clamp_to_square(a, target)
    if a is not None and is_overlap_free(a, tol=5e-7):
        return center_layout(wrap_angles(a))
    return None


def perturb_layout(layout, rng, strength=0.08):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n == 0:
        return a
    k = max(1, min(n, max(1, int(0.10 * n))))
    idx = rng.choice(n, size=k, replace=False)
    a[idx, 2] += rng.normal(0.0, strength, size=len(idx))
    if n > 1:
        k2 = max(1, min(n, max(1, int(0.05 * n))))
        idx2 = rng.choice(n, size=k2, replace=False)
        a[idx2, 0] += rng.normal(0.0, strength * 0.030, size=len(idx2))
        a[idx2, 1] += rng.normal(0.0, strength * 0.030, size=len(idx2))
    return wrap_angles(center_layout(a))


def random_seed(n, target, rng):
    arr = np.empty((n, 3), dtype=float)
    angles = rng.uniform(-0.65, 0.65, size=n)
    for i in range(n):
        th = float(angles[i])
        h = 0.5 * (abs(math.cos(th)) + abs(math.sin(th)))
        lim = 0.5 * float(target) - h
        if lim < 1e-9:
            th = 0.0
            h = 0.5
            lim = max(1e-9, 0.5 * float(target) - h)
        arr[i, 0] = rng.uniform(-lim, lim)
        arr[i, 1] = rng.uniform(-lim, lim)
        arr[i, 2] = th
    return center_layout(wrap_angles(arr))


@tracked_phase("small_pack_search")
def small_pack_search(n, best_layout, best_side, rng, deadline):
    best = best_layout
    bside = float(best_side)
    low = max(1.0, math.sqrt(n))
    fails = 0
    attempts = 0
    while time.time() < deadline and fails < 5 and attempts < 22:
        attempts += 1
        gap = max(0.0, bside - low)
        if gap <= 1e-7:
            break
        frac = [0.12, 0.18, 0.25, 0.08, 0.32, 0.05][attempts % 6]
        target = bside - gap * frac
        if target <= low + 1e-7:
            target = low + 1e-6
        seeds = [best]
        nseed = 6 if n <= 5 else 4
        for _ in range(nseed):
            seeds.append(random_seed(n, target, rng))
        improved = False
        for seed in seeds:
            if time.time() > deadline:
                break
            cand = penalty_layout_solve(
                seed,
                n,
                target,
                rng,
                max_iter=52 if n <= 6 else 36,
                stop_at=deadline,
            )
            if cand is None:
                continue
            cs = layout_side(cand)
            if cs < bside - 1e-7:
                res = certify_candidate(n, cand)
                if res is not None and res[1] < bside - 1e-10:
                    best, bside = res[0], res[1]
                    note_accept(n, "small_pack_search", bside)
                    improved = True
                    break
        if improved:
            fails = 0
        else:
            fails += 1
    return best, bside


@tracked_phase("local_refine")
def local_refine(n, best_layout, best_side, rng, deadline):
    best = best_layout
    bside = float(best_side)
    attempts = 0
    max_attempts = 46 if n <= 80 else 26
    fracs = [0.025, 0.05, 0.09, 0.14, 0.20, 0.28, 0.38, 0.50, 0.65]
    while (
        time.time() < deadline
        and attempts < max_attempts
        and time_left() > 0.55
    ):
        attempts += 1
        low = max(1.0, math.sqrt(n))
        gap = max(0.0, bside - low)
        frac = fracs[attempts % len(fracs)]
        if gap > 1e-9:
            target = bside - gap * frac
        else:
            target = bside * (1.0 - 0.0005 - 0.0012 * frac)
        if target <= low + 1e-7:
            target = low + 1e-6
        if target >= bside - 1e-10:
            continue
        base = best
        if attempts % 4 == 0:
            base = perturb_layout(best, rng, 0.03 + 0.08 * rng.random())
        heat = 0.004 if attempts % 3 == 0 else 0.0
        stop = min(deadline, time.time() + 0.42)
        cand = compact_iterative(
            base,
            target,
            rng,
            max_iter=115 if n <= 80 else 76,
            heat=heat,
            stop_at=stop,
        )
        if (
            cand is None
            and n <= 95
            and time.time() < deadline - 0.15
            and time_left() > 0.60
        ):
            cand = penalty_layout_solve(
                base,
                n,
                target,
                rng,
                max_iter=28,
                stop_at=min(deadline, time.time() + 0.50),
            )
        if cand is None:
            continue
        if layout_side(cand) >= bside - 1e-8:
            continue
        res = certify_candidate(n, cand)
        if res is not None and res[1] < bside - 1e-10:
            best, bside = res[0], res[1]
            note_accept(n, "local_refine", bside)
    return best, bside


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
        "n": int(nv),
        "seed": int(os.environ.get("SEARCH_SEED", "0")),
        "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
        "final_best_side": layout_side(out_val) if out_val else None,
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

    def accept(cand, phase):
        nonlocal best_layout, best_side
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape != (n, 3):
            return False
        if not np.all(np.isfinite(arr)):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            note_accept(n, phase, best_side)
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
            STATS.update({
                "n": int(n),
                "seed": int(os.environ.get("SEARCH_SEED", "0")),
                "cold_start": cold,
                "final_best_side": layout_side(val) if val else None,
                "elapsed": time.time() - PROCESS_START,
                "watchdog": True,
            })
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

    try:
        rot = best_global_rotation(
            best_layout, coarse=48 if n <= 320 else 32, fine=12
        )
        if layout_side(rot) < best_side - 1e-12:
            accept(rot, "initial_rotation")
    except Exception as error:
        record_exception("initial_rotation", error)

    new_end = PROCESS_START + 0.46 * WALL_BUDGET

    if n <= 13 and time.time() < new_end:
        try:
            cand, cside = small_pack_search(
                n, best_layout, best_side, rng, min(new_end, time.time() + 2.05)
            )
            if cside < best_side - 1e-10:
                res = certify_candidate(n, cand)
                if res is not None and res[1] < best_side - 1e-10:
                    best_layout, best_side = res[0], res[1]
                    note_accept(n, "small_pack_search", best_side)
        except Exception as error:
            record_exception("small_phase", error)

    if time.time() < new_end and time_left() > 0.8:
        try:
            cand, cside = patch_fill_search(
                n, best_layout, best_side, rng, min(new_end, time.time() + 2.9)
            )
            if cside < best_side - 1e-10:
                res = certify_candidate(n, cand)
                if res is not None and res[1] < best_side - 1e-10:
                    best_layout, best_side = res[0], res[1]
                    note_accept(n, "patch_fill_search", best_side)
        except Exception as error:
            record_exception("patch_phase", error)

    try:
        if time_left() > 0.9:
            rot = best_global_rotation(
                best_layout,
                coarse=80 if n <= 240 else 48,
                fine=20 if n <= 240 else 10,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot, "mid_rotation")
    except Exception as error:
        record_exception("mid_rotation", error)

    local_end = PROCESS_START + WALL_BUDGET - 0.45
    if time.time() < local_end and time_left() > 0.65:
        try:
            cand, cside = local_refine(
                n, best_layout, best_side, rng, min(local_end, time.time() + 2.9)
            )
            if cside < best_side - 1e-10:
                res = certify_candidate(n, cand)
                if res is not None and res[1] < best_side - 1e-10:
                    best_layout, best_side = res[0], res[1]
                    note_accept(n, "local_refine", best_side)
        except Exception as error:
            record_exception("local_phase", error)

    try:
        if time_left() > 0.30:
            rot = best_global_rotation(
                best_layout,
                coarse=112 if n <= 220 else 56,
                fine=28 if n <= 220 else 12,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot, "final_rotation")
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
