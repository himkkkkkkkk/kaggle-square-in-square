import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")

TIME_LIMIT = 8.15
START_TIME = time.time()

CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


def bounds(a):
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
    minx, maxx, miny, maxy = bounds(a)
    return float(max(maxx - minx, maxy - miny))


def center_layout(layout):
    a = np.asarray(layout, dtype=float).copy()
    if a.ndim != 2 or len(a) == 0:
        return a
    minx, maxx, miny, maxy = bounds(a)
    a[:, 0] -= 0.5 * (minx + maxx)
    a[:, 1] -= 0.5 * (miny + maxy)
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


def best_global_rotation(layout, coarse=96, fine=24):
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
    best_angle, best_side = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 8 if cnum >= 64 else 3)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda a: rotated_side(arr, float(a)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 48},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_side - 1e-13:
                best_side, best_angle = s_test, a_test
    for a in np.linspace(best_angle - span, best_angle + span,
                         max(4, int(fine)), endpoint=True):
        s = rotated_side(arr, float(a))
        if s < best_side - 1e-13:
            best_side, best_angle = s, float(a)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0]
                    for i in range(n)], dtype=float)
    return center_layout(arr)


def neighbor_pairs(layout, radius=OPT_RADIUS, max_pairs=40000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 24:
        return np.triu_indices(n, 1)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception:
        return np.array([], dtype=int), np.array([], dtype=int)
    if pairs is None or len(pairs) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1])


def _pair_terms(x, y, c, s, first, second):
    ci, si, cj, sj = c[first], s[first], c[second], s[second]
    ui = np.stack((ci, si), axis=1)
    vi = np.stack((-si, ci), axis=1)
    uj = np.stack((cj, sj), axis=1)
    vj = np.stack((-sj, cj), axis=1)
    axes = np.stack((ui, vi, uj, vj), axis=1)
    dui = np.sum(axes * ui[:, None, :], axis=2)
    dvi = np.sum(axes * vi[:, None, :], axis=2)
    duj = np.sum(axes * uj[:, None, :], axis=2)
    dvj = np.sum(axes * vj[:, None, :], axis=2)
    hi = 0.5 * (np.abs(dui) + np.abs(dvi))
    hj = 0.5 * (np.abs(duj) + np.abs(dvj))
    delta = np.stack((x[first] - x[second], y[first] - y[second]), axis=1)
    dot_d = np.sum(axes * delta[:, None, :], axis=2)
    sep = hi + hj - np.abs(dot_d)
    return axes, delta, dui, dvi, duj, dvj, hi, hj, dot_d, sep


def max_overlap(layout, first, second):
    a = np.asarray(layout, dtype=float)
    if len(a) <= 1 or len(first) == 0:
        return -1.0
    th = a[:, 2]
    sep = _pair_terms(a[:, 0], a[:, 1], np.cos(th), np.sin(th),
                      first, second)[-1]
    return float(np.max(np.min(sep, axis=1)))


def is_overlap_free(layout, radius=CHECK_RADIUS, tol=1e-7):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return True
    f, s = neighbor_pairs(a, radius=radius, max_pairs=90000)
    if len(f) == 0:
        return True
    return bool(max_overlap(a, f, s) <= tol)


def perturb_layout(layout, rng, pos_sigma, ang_sigma):
    a = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(a)
    a[:, :2] += rng.normal(0.0, pos_sigma, (n, 2))
    a[:, 2] += rng.normal(0.0, ang_sigma, n)
    return wrap_angles(center_layout(a))


def _add_overlap_grad(gx, gy, gth, x, y, cos, sin, first, second,
                      penalty, energy):
    axes, delta, dui, dvi, duj, dvj, _, _, dot_d, sep = _pair_terms(
        x, y, cos, sin, first, second
    )
    e = np.maximum(np.min(sep, axis=1), 0.0)
    energy += penalty * float(np.sum(e ** 2))
    active = e > 0.0
    if not np.any(active):
        return energy
    idx = np.where(active)[0]
    k = np.argmin(sep[idx], axis=1)
    coeff = 2.0 * penalty * e[idx]
    a = axes[idx, k]
    d = delta[idx]
    sg = np.sign(dot_d[idx, k])
    ax, ay = a[:, 0], a[:, 1]
    np.add.at(gx, first[idx], coeff * (-sg * ax))
    np.add.at(gy, first[idx], coeff * (-sg * ay))
    np.add.at(gx, second[idx], coeff * (sg * ax))
    np.add.at(gy, second[idx], coeff * (sg * ay))
    du, dv = dui[idx, k], dvi[idx, k]
    duj_s, dvj_s = duj[idx, k], dvj[idx, k]
    owner_i = k <= 1
    if np.any(owner_i):
        ii, kk, cf = idx[owner_i], k[owner_i], coeff[owner_i]
        ss, dd = sg[owner_i], d[owner_i]
        duj_i, dvj_i = duj_s[owner_i], dvj_s[owner_i]
        c_i, s_i = cos[first[ii]], sin[first[ii]]
        c_j, s_j = cos[second[ii]], sin[second[ii]]
        apx = np.where(kk == 0, -s_i, -c_i)
        apy = np.where(kk == 0, c_i, -s_i)
        h_a = 0.5 * (np.sign(duj_i) * (apx * c_j + apy * s_j) +
                     np.sign(dvj_i) * (apx * (-s_j) + apy * c_j))
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, first[ii], cf * (h_a - ss * ap_d))
        np.add.at(gth, second[ii],
                  cf * 0.5 * (np.sign(duj_i) * dvj_i -
                              np.sign(dvj_i) * duj_i))
    owner_j = ~owner_i
    if np.any(owner_j):
        jj, kk, cf = idx[owner_j], k[owner_j], coeff[owner_j]
        ss, dd = sg[owner_j], d[owner_j]
        du_i, dv_i = du[owner_j], dv[owner_j]
        c_j, s_j = cos[second[jj]], sin[second[jj]]
        c_i, s_i = cos[first[jj]], sin[first[jj]]
        apx = np.where(kk == 2, -s_j, -c_j)
        apy = np.where(kk == 2, c_j, -s_j)
        h_i = 0.5 * (np.sign(du_i) * (apx * c_i + apy * s_i) +
                     np.sign(dv_i) * (apx * (-s_i) + apy * c_i))
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, second[jj], cf * (h_i - ss * ap_d))
        np.add.at(gth, first[jj],
                  cf * 0.5 * (np.sign(du_i) * dv_i -
                              np.sign(dv_i) * du_i))
    return energy


def energy_grad(flat, n, first, second, half_side):
    sq = flat.reshape(n, 3)
    x, y, th = sq[:, 0], sq[:, 1], sq[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    h_prime = 0.5 * (-np.sign(c) * s + np.sign(s) * c)
    bx, by = np.abs(x) + h - half_side, np.abs(y) + h - half_side
    bx_pos, by_pos = np.maximum(bx, 0.0), np.maximum(by, 0.0)
    energy = float(np.sum(bx_pos ** 2) + np.sum(by_pos ** 2))
    gx = 2.0 * bx_pos * np.sign(x)
    gy = 2.0 * by_pos * np.sign(y)
    gth = 2.0 * (bx_pos + by_pos) * h_prime
    if n > 1 and len(first):
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s,
                                   first, second, 1.0, energy)
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def relax_energy(layout, side, n, first, second, maxiter=90):
    layout = center_layout(np.asarray(layout, dtype=float))
    half = side / 2.0
    x0 = layout.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -half, half)
    x0[1::3] = np.clip(x0[1::3], -half, half)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            energy_grad, x0, args=(n, first, second, half),
            method="L-BFGS-B", jac=True,
            bounds=[(-half, half), (-half, half),
                    (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-10,
                     "maxls": 35, "maxcor": 20},
        )
        return center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)), res
    except Exception:
        return layout, None


def direct_energy_grad(flat, n, first, second, penalty):
    sq = flat.reshape(n, 3)
    x, y, th = sq[:, 0], sq[:, 1], sq[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    h_prime = 0.5 * (-np.sign(c) * s + np.sign(s) * c)
    xmin, xmax, ymin, ymax = x - h, x + h, y - h, y + h
    ixmin, ixmax = int(np.argmin(xmin)), int(np.argmax(xmax))
    iymin, iymax = int(np.argmin(ymin)), int(np.argmax(ymax))
    wx, wy = float(xmax[ixmax] - xmin[ixmin]), float(ymax[iymax] - ymin[iymin])
    gx, gy, gth = np.zeros(n), np.zeros(n), np.zeros(n)
    if wx >= wy:
        side, coeff = wx, 2.0 * wx
        gx[ixmax] += coeff
        gx[ixmin] -= coeff
        gth[ixmax] += coeff * h_prime[ixmax]
        gth[ixmin] += coeff * h_prime[ixmin]
    else:
        side, coeff = wy, 2.0 * wy
        gy[iymax] += coeff
        gy[iymin] -= coeff
        gth[iymax] += coeff * h_prime[iymax]
        gth[iymin] += coeff * h_prime[iymin]
    energy = side * side
    if n > 1 and len(first):
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s,
                                   first, second, penalty, energy)
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def direct_relax(layout, n, first, second, penalty=80.0, maxiter=140):
    arr = center_layout(np.asarray(layout, dtype=float))
    if n <= 0:
        return arr, 0.0, -1.0
    if n <= 1:
        return arr, layout_side(arr), -1.0
    if time_left() <= 0.05:
        return arr, layout_side(arr), 1.0
    limit = max(5.0, math.sqrt(n) * 1.8 + 2.0)
    x0 = arr.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -limit, limit)
    x0[1::3] = np.clip(x0[1::3], -limit, limit)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            direct_energy_grad, x0, args=(n, first, second, float(penalty)),
            method="L-BFGS-B", jac=True,
            bounds=[(-limit, limit), (-limit, limit),
                    (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10,
                     "maxls": 40, "maxcor": 20},
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def pbd_repair(layout, target_side, n, first, second, rng=None,
               iters=120, damp=0.72, shake=0.003, soft=False):
    if n <= 1 or target_side <= 1e-9:
        return None
    if time_left() <= 0.05:
        return None
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    half = 0.5 * float(target_side)
    if half <= 0.0:
        return None
    tol = 1e-9
    prev_max = float("inf")
    stuck = 0
    for it_no in range(int(iters)):
        if (it_no & 3) == 0 and time_left() <= 0.06:
            return None
        th = arr[:, 2]
        c, s = np.cos(th), np.sin(th)
        h = 0.5 * (np.abs(c) + np.abs(s))
        lo, hi = -half + h, half - h
        if soft:
            mid = 0.5 * (lo + hi)
            wid = np.maximum(0.5 * (hi - lo), 0.0)
            arr[:, 0] = np.clip(arr[:, 0], mid - wid, mid + wid)
            arr[:, 1] = np.clip(arr[:, 1], mid - wid, mid + wid)
        else:
            if np.any(lo > hi + 1e-12):
                return None
            arr[:, 0] = np.clip(arr[:, 0], lo, hi)
            arr[:, 1] = np.clip(arr[:, 1], lo, hi)
        if len(first) == 0:
            break
        axes, delta, _, _, _, _, _, _, _, sep = _pair_terms(
            arr[:, 0], arr[:, 1], c, s, first, second
        )
        min_sep = np.min(sep, axis=1)
        cur_max = float(np.max(min_sep))
        if cur_max <= tol:
            break
        if cur_max > prev_max - 1e-7:
            stuck += 1
        else:
            stuck, prev_max = 0, cur_max
        if stuck > 14 and rng is not None:
            arr[:, :2] += rng.normal(0.0, shake, (n, 2))
            arr[:, 2] += rng.normal(0.0, 0.018, n)
            if n > 24 and time_left() > 0.25:
                f_new, s_new = neighbor_pairs(arr, radius=OPT_RADIUS, max_pairs=50000)
                if len(f_new):
                    first, second = f_new, s_new
            if n <= 120 and rng.random() < 0.32:
                kk = max(1, min(n, int(0.08 * n) + 1))
                pick = rng.choice(n, size=kk, replace=False)
                arr[pick, 2] += rng.choice(
                    [-math.pi / 2.0, -math.pi / 4.0,
                     math.pi / 4.0, math.pi / 2.0], size=kk
                )
            stuck, prev_max = 0, float("inf")
            continue
        active = min_sep > tol
        if not np.any(active):
            break
        idx = np.where(active)[0]
        k = np.argmin(sep[idx], axis=1)
        a = axes[idx, k]
        sign_s = np.where(np.sum(a * delta[idx], axis=1) >= 0.0, 1.0, -1.0)
        push = (0.5 * damp * min_sep[idx])[:, None] * sign_s[:, None] * a
        np.add.at(arr[:, 0], first[idx], push[:, 0])
        np.add.at(arr[:, 1], first[idx], push[:, 1])
        np.add.at(arr[:, 0], second[idx], -push[:, 0])
        np.add.at(arr[:, 1], second[idx], -push[:, 1])
    if soft:
        return wrap_angles(center_layout(arr))
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    lo, hi = -half + h, half - h
    if np.any(lo > hi + 1e-12):
        return None
    arr[:, 0] = np.clip(arr[:, 0], lo, hi)
    arr[:, 1] = np.clip(arr[:, 1], lo, hi)
    if max_overlap(arr, first, second) <= 2e-8:
        arr = center_layout(arr)
        side = layout_side(arr)
        if side <= target_side + 1e-6:
            return arr, side
    return None


def _norm_block(arr, m):
    arr = wrap_angles(np.asarray(arr, dtype=float).copy())
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != m or
            not np.all(np.isfinite(arr))):
        return None
    minx, maxx, miny, maxy = bounds(arr)
    w, h = maxx - minx, maxy - miny
    if w <= 1e-12 or h <= 1e-12:
        return None
    arr[:, 0] -= minx
    arr[:, 1] -= miny
    return arr, float(w), float(h)


def _grid_block(m, cols):
    cols = max(1, int(cols))
    arr = np.zeros((m, 3), dtype=float)
    for idx in range(m):
        arr[idx, 0] = idx % cols + 0.5
        arr[idx, 1] = idx // cols + 0.5
    return arr


def collect_blocks(n, layouts, max_blocks=240):
    entries = []
    seen = set()

    def add(m, arr, tag):
        if m <= 0 or m >= n:
            return
        res = _norm_block(arr, m)
        if res is None:
            return
        arr2, w, h = res
        key = (int(m), int(round(w * 1e6)), int(round(h * 1e6)))
        if key in seen:
            return
        seen.add(key)
        entries.append((int(m), arr2, float(w), float(h), str(tag)))

    for key, val in layouts.items():
        try:
            m = int(key)
        except Exception:
            continue
        if 1 <= m < n:
            add(m, val, "c" + str(m))

    mset = set()
    for m in range(1, min(n - 1, 64) + 1):
        mset.add(m)
    for q in range(1, min(34, n - 1) + 1):
        mset.add(n - q)
    for d in range(2, 13):
        for mm in (n // d, (n + d - 1) // d):
            if 1 <= mm < n:
                mset.add(mm)
    p = 2
    while p * p < n:
        mset.add(p * p)
        p += 1
    for q in range(1, min(8, n - 1) + 1):
        mset.add(n - q)

    for m in mset:
        if m <= 0 or m >= n:
            continue
        root = max(1, int(math.isqrt(m)))
        cols_set = {
            root,
            root + 1,
            max(1, root - 1),
            max(1, int(math.ceil(m / max(1, root + 1)))),
            max(1, int(math.ceil(m / max(1, root)))),
            1,
            min(m, max(1, root + 2)),
        }
        for cols in list(cols_set)[:6]:
            add(m, _grid_block(m, cols), "g%d_%d" % (m, cols))

    if len(entries) > max_blocks:
        scored = []
        for e in entries:
            m, arr, w, h, tag = e
            density = m / (w * h + 1e-12)
            size = math.sqrt(m)
            score = density * (0.35 + 0.65 * min(1.0, m / max(1.0, n / 3.0)))
            score += 0.20 * size / math.sqrt(max(1, n))
            scored.append((score, e))
        scored.sort(key=lambda x: -x[0])
        keep = []
        seen_tags = set()
        for score, e in scored[:int(0.72 * max_blocks)]:
            keep.append(e)
            seen_tags.add(e[4])
        for e in sorted(entries, key=lambda x: -x[0])[:40]:
            if e[4] not in seen_tags:
                keep.append(e)
                seen_tags.add(e[4])
        for e in sorted(entries,
                        key=lambda x: -(x[0] / (x[2] * x[3] + 1e-12)))[:30]:
            if e[4] not in seen_tags:
                keep.append(e)
                seen_tags.add(e[4])
        entries = keep[:max_blocks]

    blocks = []
    for m, arr, w, h, tag in entries:
        rot = arr.copy()
        x, y = rot[:, 0].copy(), rot[:, 1].copy()
        rot[:, 0] = -y
        rot[:, 1] = x
        rot[:, 2] += math.pi / 2.0
        rot = wrap_angles(rot)
        minx, maxx, miny, maxy = bounds(rot)
        rot[:, 0] -= minx
        rot[:, 1] -= miny
        rw, rh = maxx - minx, maxy - miny
        blocks.append({
            "m": int(m),
            "arr": arr,
            "w": float(w),
            "h": float(h),
            "rot": rot,
            "rw": float(rw),
            "rh": float(rh),
            "tag": tag,
        })
    return blocks


def guillotine_pack(n, S, blocks, rng, deadline, restarts=8):
    if not blocks or n <= 0 or S <= 0:
        return None
    m_arr = np.array([b["m"] for b in blocks], dtype=float)
    w0 = np.array([b["w"] for b in blocks], dtype=float)
    h0 = np.array([b["h"] for b in blocks], dtype=float)
    w1 = np.array([b["rw"] for b in blocks], dtype=float)
    h1 = np.array([b["rh"] for b in blocks], dtype=float)
    BM = len(blocks)
    best_arr = None
    best_side = float("inf")
    eps = 1e-8

    for _restart in range(int(restarts)):
        if time_left() < 0.15 or time.time() > deadline:
            break
        free = [(0.0, 0.0, float(S), float(S))]
        placed = []
        remaining = int(n)
        fail = False
        steps = 0

        while remaining > 0 and steps < 220:
            steps += 1
            if time_left() < 0.12 or time.time() > deadline:
                fail = True
                break
            free = [rc for rc in free
                    if rc[2] - rc[0] > eps and rc[3] - rc[1] > eps]
            if not free:
                fail = True
                break

            fillable = 0
            for x0, y0, x1, y1 in free:
                w, h = x1 - x0, y1 - y0
                if w >= 1.0 - eps and h >= 1.0 - eps:
                    fillable += int(math.floor(w + 1e-8)) * int(math.floor(h + 1e-8))

            if fillable >= remaining and (remaining <= 8 or rng.random() < 0.62):
                break

            areas = np.array([(rc[2] - rc[0]) * (rc[3] - rc[1])
                              for rc in free])
            if rng.random() < 0.66:
                topn = min(len(free), 5)
                ridx = int(np.random.default_rng(rng.integers(0, 2**31)).choice(
                    np.argsort(-areas)[:topn]
                ))
            else:
                ridx = int(rng.integers(0, len(free)))
            rect = free[ridx]
            x0, y0, x1, y1 = rect
            rw, rh = x1 - x0, y1 - y0

            fit0 = (w0 <= rw + eps) & (h0 <= rh + eps) & (m_arr <= remaining)
            fit1 = (w1 <= rw + eps) & (h1 <= rh + eps) & (m_arr <= remaining)
            idx0 = np.where(fit0)[0]
            idx1 = np.where(fit1)[0]
            if len(idx0) + len(idx1) == 0:
                if fillable >= remaining:
                    break
                fail = True
                break

            scores0 = np.zeros(len(idx0), dtype=float)
            if len(idx0):
                scores0 = (
                    m_arr[idx0] / (rw * rh + 1e-9)
                    + 0.15 * (m_arr[idx0] / remaining)
                    - 0.05 * ((rw - w0[idx0]) / max(rw, 1e-9)
                              + (rh - h0[idx0]) / max(rh, 1e-9))
                    + rng.normal(0.0, 0.02, len(idx0))
                )
            scores1 = np.zeros(len(idx1), dtype=float)
            if len(idx1):
                scores1 = (
                    m_arr[idx1] / (rw * rh + 1e-9)
                    + 0.15 * (m_arr[idx1] / remaining)
                    - 0.05 * ((rw - w1[idx1]) / max(rw, 1e-9)
                              + (rh - h1[idx1]) / max(rh, 1e-9))
                    + rng.normal(0.0, 0.02, len(idx1))
                )
            all_scores = np.concatenate([scores0, scores1])
            all_idx = np.concatenate([idx0, idx1])
            all_or = np.concatenate([
                np.zeros(len(idx0), dtype=int),
                np.ones(len(idx1), dtype=int),
            ])
            if len(all_scores) == 0:
                if fillable >= remaining:
                    break
                fail = True
                break

            topn = min(len(all_scores), 7)
            if len(all_scores) > topn:
                top_idx = np.argpartition(-all_scores, topn - 1)[:topn]
            else:
                top_idx = np.arange(len(all_scores))
            top_idx = top_idx[np.argsort(-all_scores[top_idx])]
            if rng.random() < 0.55:
                sel = int(top_idx[0])
            else:
                sel = int(top_idx[int(rng.integers(0, len(top_idx)))])
            bi = int(all_idx[sel])
            orient = int(all_or[sel])
            mm = int(m_arr[bi])
            w = (w1[bi] if orient else w0[bi])
            h = (h1[bi] if orient else h0[bi])

            free.pop(ridx)
            split_vertical = (rw - w) >= (rh - h)
            if rng.random() < 0.35:
                split_vertical = not split_vertical
            if split_vertical:
                if x1 - (x0 + w) > eps:
                    free.append((x0 + w, y0, x1, y1))
                if y1 - (y0 + h) > eps:
                    free.append((x0, y0 + h, x0 + w, y1))
            else:
                if x1 - (x0 + w) > eps:
                    free.append((x0 + w, y0, x1, y0 + h))
                if y1 - (y0 + h) > eps:
                    free.append((x0, y0 + h, x1, y1))
            placed.append((bi, orient, x0, y0))
            remaining -= mm

        if fail:
            continue

        fillers = []
        if remaining > 0:
            free.sort(key=lambda rc: -((rc[2] - rc[0]) * (rc[3] - rc[1])))
            for x0, y0, x1, y1 in free:
                if remaining <= 0:
                    break
                w, h = x1 - x0, y1 - y0
                if w < 1.0 - eps or h < 1.0 - eps:
                    continue
                nx = int(math.floor(w + 1e-8))
                ny = int(math.floor(h + 1e-8))
                for j in range(ny):
                    if remaining <= 0:
                        break
                    for i in range(nx):
                        if remaining <= 0:
                            break
                        fillers.append([x0 + i + 0.5, y0 + j + 0.5, 0.0])
                        remaining -= 1
        if remaining != 0:
            continue

        parts = []
        for bi, orient, x, y in placed:
            arr = blocks[bi]["rot"] if orient else blocks[bi]["arr"]
            part = arr.copy()
            part[:, 0] += x
            part[:, 1] += y
            parts.append(part)
        if fillers:
            parts.append(np.asarray(fillers, dtype=float))
        if not parts:
            continue
        arr = np.vstack(parts)
        if len(arr) != n or not np.all(np.isfinite(arr)):
            continue
        arr = center_layout(wrap_angles(arr))
        if not is_overlap_free(arr):
            continue
        side = layout_side(arr)
        if side < best_side - 1e-9:
            best_side = side
            best_arr = arr.copy()

    if best_arr is not None:
        return best_arr, best_side
    return None


def _deflate_removal(k, q, rng, mode):
    allcells = [(r, c) for r in range(k) for c in range(k)]
    if q <= 0:
        return set()
    if q >= k * k:
        return set(allcells)
    if mode == 0:
        best = None
        for w in range(1, k + 1):
            h = (q + w - 1) // w
            if h <= k and w * h >= q:
                score = (w * h - q) + 0.02 * abs(w - h)
                if best is None or score < best[0]:
                    best = (score, w, h)
        if best is None:
            return set(allcells[:q])
        _, w, h = best
        r0 = max(0, (k - h) // 2)
        c0 = max(0, (k - w) // 2)
        rect = [(r, c) for r in range(r0, min(k, r0 + h))
                for c in range(c0, min(k, c0 + w))]
        rect.sort(key=lambda rc: (abs(rc[0] - (k - 1) / 2.0) +
                                  abs(rc[1] - (k - 1) / 2.0)))
        return set(rect[:q])
    if mode == 1:
        best = None
        for w in range(1, k + 1):
            h = (q + w - 1) // w
            if h <= k and w * h >= q:
                score = (w * h - q) + 0.02 * abs(w - h)
                if best is None or score < best[0]:
                    best = (score, w, h)
        if best is None:
            return set(allcells[:q])
        _, w, h = best
        corner = int(rng.integers(0, 4))
        r0 = 0 if corner < 2 else k - h
        c0 = 0 if corner % 2 == 0 else k - w
        rect = [(r, c) for r in range(r0, min(k, r0 + h))
                for c in range(c0, min(k, c0 + w))]
        rect.sort(key=lambda rc: ((rc[0] - r0) ** 2 + (rc[1] - c0) ** 2))
        return set(rect[:q])
    if mode == 2:
        rem = set()
        row = int(rng.integers(0, k))
        for c in range(k):
            rem.add((row, c))
        if q > k:
            row2 = (row + 1) % k
            need = q - k
            cols = list(rng.permutation(k)[:min(k, need)])
            for c in cols:
                rem.add((row2, int(c)))
        if len(rem) > q:
            rem = set(list(rem)[:q])
        while len(rem) < q:
            rem.add(allcells[int(rng.integers(0, len(allcells)))])
        return rem
    if mode == 3:
        rem = set()
        start = (int(rng.integers(0, k)), int(rng.integers(0, k)))
        frontier = [start]
        while len(rem) < q and frontier:
            idx = int(rng.integers(0, len(frontier)))
            cur = frontier.pop(idx)
            if cur in rem:
                continue
            rem.add(cur)
            r, c = cur
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if (0 <= rr < k and 0 <= cc < k and
                        (rr, cc) not in rem and (rr, cc) not in frontier):
                    frontier.append((rr, cc))
        while len(rem) < q:
            rem.add(allcells[int(rng.integers(0, len(allcells)))])
        return rem
    cells = allcells[:]
    if rng.random() < 0.5:
        cells.sort(key=lambda rc: abs((rc[0] - rc[1]) - (k - 1) / 2.0))
    else:
        rng.shuffle(cells)
    return set(cells[:q])


def deflate_repack(n, rng, target_side=None, mode=None, maxiter=100):
    if n <= 1:
        return None
    k = math.isqrt(n - 1) + 1
    if k * k == n:
        return None
    q = k * k - n
    if q <= 0 or q >= k * k:
        return None
    if mode is None:
        mode = int(rng.integers(0, 5))
    rem = _deflate_removal(k, q, rng, int(mode))
    if len(rem) != q:
        return None
    cells = [(r, c) for r in range(k) for c in range(k) if (r, c) not in rem]
    if len(cells) != n:
        return None
    arr = np.array([[c + 0.5, r + 0.5, 0.0] for r, c in cells], dtype=float)
    arr = center_layout(arr)
    if n <= 140:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(arr, radius=4.6, max_pairs=90000)
    if len(first) == 0:
        return None
    out, sd, ov = direct_relax(arr, n, first, second, penalty=190.0,
                               maxiter=max(60, int(maxiter)))
    if not np.all(np.isfinite(out)):
        return None
    best = None
    if ov <= 1e-7 and is_overlap_free(out):
        best = (center_layout(wrap_angles(out)), float(layout_side(out)))
        if target_side is not None and best[1] <= float(target_side) + 1e-9:
            return best
    goals = []
    if target_side is not None and target_side > 1e-9:
        goals.append(float(target_side))
    if best is not None:
        goals.append(max(1e-9, best[1] * 0.997))
        goals.append(max(1e-9, best[1] * 0.985))
    goals.append(max(1e-9, k * 0.985))
    goals = sorted(set(goals))
    f2, s2 = neighbor_pairs(out, radius=OPT_RADIUS, max_pairs=90000)
    if len(f2) == 0:
        return best
    for goal in goals:
        if time_left() < 0.55:
            break
        if best is not None and best[1] <= goal + 1e-9:
            continue
        cand = pbd_repair(out, goal, n, f2, s2, rng,
                          iters=min(150, max(50, int(maxiter))))
        if cand is not None and is_overlap_free(cand[0]):
            if best is None or cand[1] < best[1] - 1e-12:
                best = (center_layout(wrap_angles(cand[0])), float(cand[1]))
    return best


def _staggered_row_indices(R, cnt, mode, rng):
    if cnt <= 0 or R <= 0:
        return []
    cnt = min(int(cnt), int(R))
    if mode == 0:
        return list(range(cnt))
    if mode == 1:
        return list(range(R - cnt, R))
    if mode == 2:
        idx = sorted(set(min(R - 1, int((i + 0.5) * R / cnt))
                          for i in range(cnt)))
        if len(idx) < cnt:
            for i in range(R):
                if i not in idx:
                    idx.append(i)
                    if len(idx) == cnt:
                        break
        return sorted(idx)
    if mode == 3:
        start = max(0, (R - cnt) // 2)
        return list(range(start, min(R, start + cnt)))
    if rng is None:
        return list(range(cnt))
    return sorted(int(v) for v in rng.choice(R, size=cnt, replace=False))


def staggered_seed(n, mode=0, rng=None, R=None):
    if n <= 1:
        return None
    if R is not None:
        R = int(R)
        if R < 1 or R > n:
            return None
        base = n // R
        extra = n % R
        if base < 1:
            return None
        rows = [base] * R
        if extra > 0:
            idx = _staggered_row_indices(R, extra, mode, rng)
            for i in idx:
                rows[i] += 1
    else:
        k = math.isqrt(n)
        if k * k == n:
            return None
        r = n - k * k
        if r <= k:
            R, base, add = k, k, r
        else:
            K = k + 1
            q = K * K - n
            if q <= 0 or q > K:
                return None
            R, base, add = K, K, -q
        rows = [base] * R
        if add > 0:
            idx = _staggered_row_indices(R, add, mode, rng)
            for i in idx:
                rows[i] += 1
        elif add < 0:
            idx = _staggered_row_indices(R, -add, mode, rng)
            for i in idx:
                rows[i] -= 1
    if sum(rows) != n or any(L <= 0 for L in rows):
        return None
    W = max(rows)
    H = R
    parts = []
    for i, L in enumerate(rows):
        if mode == 1:
            off = -0.5 * (W - 1)
        elif mode == 2:
            off = 0.5 * (W - 1) - (L - 1)
        elif mode == 3:
            if i % 2 == 0:
                off = -0.5 * (W - 1)
            else:
                off = 0.5 * (W - 1) - (L - 1)
        else:
            span = max(0.0, float(W - L))
            off = -0.5 * (L - 1)
            if mode == 4:
                if rng is not None and span > 1e-12:
                    off += float(rng.uniform(-0.45, 0.45)) * span
            elif mode == 5:
                if span > 1e-12:
                    off += (0.35 if i % 2 == 0 else -0.35) * span
        y = i + 0.5 - 0.5 * H
        xs = off + np.arange(L, dtype=float)
        block = np.zeros((L, 3), dtype=float)
        block[:, 0] = xs
        block[:, 1] = y
        parts.append(block)
    if not parts:
        return None
    arr = center_layout(np.vstack(parts))
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return wrap_angles(arr)


def staggered_repack(n, rng, target_side=None, mode=0, maxiter=100, R=None):
    if time_left() <= 0.08:
        return None
    seed = staggered_seed(n, mode, rng, R=R)
    if seed is None or len(seed) != n or not np.all(np.isfinite(seed)):
        return None
    seed = center_layout(wrap_angles(seed))
    if not is_overlap_free(seed, tol=1e-8):
        return None
    side0 = layout_side(seed)
    if side0 <= 1e-9:
        return None
    best = None
    f0, s0 = neighbor_pairs(seed, radius=OPT_RADIUS + 0.8, max_pairs=90000)
    if n > 1 and len(f0) == 0:
        f0, s0 = neighbor_pairs(seed, radius=OPT_RADIUS + 1.8, max_pairs=90000)
    if time_left() > 0.10:
        try:
            out, sd, ov = direct_relax(seed, n, f0, s0, penalty=210.0,
                                       maxiter=max(45, int(maxiter)))
        except Exception:
            out, sd, ov = None, float("inf"), 1.0
        if out is not None and ov <= 1e-7 and is_overlap_free(out):
            sd = layout_side(out)
            best = (center_layout(wrap_angles(out)), float(sd))
    if target_side is not None and target_side > 1e-9 and time_left() > 0.12:
        goal = float(target_side)
        if goal < side0 * 0.9995:
            scale = goal / side0
            b = seed.copy()
            b[:, 0] *= scale
            b[:, 1] *= scale
            b = center_layout(wrap_angles(b))
            f1, s1 = neighbor_pairs(b, radius=OPT_RADIUS + 0.9, max_pairs=90000)
            if n > 1 and len(f1) == 0:
                f1, s1 = f0, s0
            if time_left() > 0.12:
                try:
                    cand = pbd_repair(b, goal, n, f1, s1, rng,
                                      iters=min(165, max(60, int(maxiter) + 25)))
                except Exception:
                    cand = None
                if cand is not None and is_overlap_free(cand[0]):
                    sd = layout_side(cand[0])
                    if best is None or sd < best[1] - 1e-12:
                        best = (center_layout(wrap_angles(cand[0])), float(sd))
            if time_left() > 0.12:
                try:
                    out, sd, ov = direct_relax(b, n, f1, s1, penalty=190.0,
                                               maxiter=max(45, int(maxiter)))
                except Exception:
                    out, sd, ov = None, float("inf"), 1.0
                if out is not None and ov <= 1e-7 and is_overlap_free(out):
                    sd = layout_side(out)
                    if best is None or sd < best[1] - 1e-12:
                        best = (center_layout(wrap_angles(out)), float(sd))
    if best is not None and target_side is not None and time_left() > 0.15:
        goal = min(float(target_side), best[1] * 0.997)
        if goal < best[1] - 1e-9:
            f2, s2 = neighbor_pairs(best[0], radius=OPT_RADIUS + 0.5,
                                    max_pairs=90000)
            if n > 1 and len(f2) == 0:
                f2, s2 = f0, s0
            try:
                cand = pbd_repair(best[0], goal, n, f2, s2, rng, iters=115)
            except Exception:
                cand = None
            if cand is not None and is_overlap_free(cand[0]):
                sd = layout_side(cand[0])
                if sd < best[1] - 1e-12:
                    best = (center_layout(wrap_angles(cand[0])), float(sd))
    return best


def compress_layout(layout, side, n, rng, deadline, trials=8):
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    if n <= 1:
        return best_layout, best_side
    for t in range(int(trials)):
        if time_left() < 0.20 or time.time() > deadline:
            break
        if t == 0:
            delta = 0.002
        elif t == 1:
            delta = 0.005
        elif t == 2:
            delta = 0.010
        else:
            delta = float(rng.uniform(0.001, 0.030))
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        base = best_layout.copy()
        mode = t % 5
        try:
            if mode == 0:
                scale = target / max(1e-12, layout_side(base))
                b = base.copy()
                b[:, 0] *= scale
                b[:, 1] *= scale
                b = center_layout(wrap_angles(b))
            elif mode == 1:
                b = base.copy()
                minx, maxx, miny, maxy = bounds(b)
                w, h = maxx - minx, maxy - miny
                if w > 1e-12:
                    b[:, 0] *= target / w
                if h > 1e-12:
                    b[:, 1] *= target / h
                b = center_layout(wrap_angles(b))
            elif mode == 2:
                scale = target / max(1e-12, layout_side(base))
                b = base.copy()
                b[:, 0] *= scale
                b[:, 1] *= scale
                b[:, 2] += rng.normal(0.0, 0.012, n)
                b = center_layout(wrap_angles(b))
            elif mode == 3:
                b = base.copy()
                k = max(1, min(n, int(0.22 * n) + 1))
                idx = rng.choice(n, size=k, replace=False)
                b[idx, 2] += rng.choice(
                    [-math.pi / 2.0, math.pi / 2.0,
                     -math.pi / 4.0, math.pi / 4.0],
                    size=k
                )
                b[:, :2] += rng.normal(0.0, 0.010, (n, 2))
                scale = target / max(1e-12, layout_side(b))
                b[:, 0] *= scale
                b[:, 1] *= scale
                b = center_layout(wrap_angles(b))
            else:
                b = base.copy()
                piv = np.mean(b[:, :2], axis=0)
                ang = float(rng.normal(0.0, 0.02))
                c, s = math.cos(ang), math.sin(ang)
                x = b[:, 0] - piv[0]
                y = b[:, 1] - piv[1]
                b[:, 0] = c * x - s * y + piv[0]
                b[:, 1] = s * x + c * y + piv[1]
                b[:, 2] += ang
                b = center_layout(wrap_angles(b))
                scale = target / max(1e-12, layout_side(b))
                b[:, 0] *= scale
                b[:, 1] *= scale
                b = center_layout(wrap_angles(b))
        except Exception:
            continue

        f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6, max_pairs=70000)
        if len(f) == 0 and n > 1:
            f, s2 = np.triu_indices(n, 1)
        try:
            cand = pbd_repair(b, target, n, f, s2, rng, iters=145)
        except Exception:
            cand = None
        if cand is not None and is_overlap_free(cand[0]):
            arr, sd = cand
            if sd < best_side - 1e-12:
                if time_left() > 0.20 and time.time() < deadline:
                    out, sd2, ov = direct_relax(arr, n, f, s2,
                                                penalty=115.0, maxiter=100)
                    if ov <= 1e-7 and is_overlap_free(out):
                        sd3 = layout_side(out)
                        if sd3 < best_side - 1e-12:
                            best_layout = center_layout(wrap_angles(out))
                            best_side = float(sd3)
                    else:
                        best_layout = center_layout(wrap_angles(arr))
                        best_side = float(sd)
                else:
                    best_layout = center_layout(wrap_angles(arr))
                    best_side = float(sd)

        if time_left() > 0.25 and time.time() < deadline:
            try:
                out, sd, ov = direct_relax(b, n, f, s2,
                                           penalty=155.0, maxiter=105)
            except Exception:
                out, sd, ov = None, float("inf"), 1.0
            if out is not None and ov <= 1e-7 and is_overlap_free(out):
                if sd < best_side - 1e-12:
                    best_layout = center_layout(wrap_angles(out))
                    best_side = float(sd)
                    f2, s3 = neighbor_pairs(best_layout, radius=OPT_RADIUS,
                                            max_pairs=70000)
                    if len(f2):
                        cand2 = pbd_repair(best_layout, target, n, f2, s3,
                                           rng, iters=105)
                        if cand2 is not None and cand2[1] < best_side - 1e-12:
                            best_layout = center_layout(wrap_angles(cand2[0]))
                            best_side = float(cand2[1])
    return best_layout, best_side


def local_search(n, layout, side, rng, deadline, layouts):
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    cur_layout = best_layout.copy()
    cur_side = best_side
    first, second = neighbor_pairs(cur_layout, radius=OPT_RADIUS)
    delta = 0.004
    fails = 0
    it = 0
    while time_left() > 0.40 and time.time() < deadline and it < 380:
        it += 1
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        move = int(rng.integers(0, 10))
        cand = None
        try:
            if move == 0:
                b = perturb_layout(cur_layout, rng, 0.005, 0.010)
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                       max_pairs=70000)
                out = pbd_repair(b, target, n, f, s2, rng, iters=145)
                cand = None if out is None else out[0]
            elif move == 1:
                b = cur_layout.copy()
                b[:, :2] += rng.normal(0.0, 0.010, (n, 2))
                b[:, 2] += rng.normal(0.0, 0.020, n)
                b = center_layout(wrap_angles(b))
                fb, sb = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                        max_pairs=70000)
                if len(fb) == 0 and n > 1:
                    fb, sb = first, second
                out, sd, ov = direct_relax(b, n, fb, sb,
                                           penalty=120.0, maxiter=105)
                if ov <= 1e-7:
                    cand = out
            elif move == 2:
                res = compress_layout(cur_layout, cur_side, n, rng,
                                      min(deadline, time.time() + 0.55),
                                      trials=1)
                if res is not None:
                    cand = res[0]
            elif move == 3:
                b = cur_layout.copy()
                k = max(2, min(n, int(math.sqrt(n)) + 3))
                idx = rng.choice(n, size=k, replace=False)
                ang = float(rng.choice([-math.pi / 2.0, math.pi / 2.0,
                                        -math.pi / 4.0, math.pi / 4.0]))
                piv = b[idx, :2].mean(axis=0)
                c, s = math.cos(ang), math.sin(ang)
                rel = b[idx, :2] - piv
                b[idx, 0] = c * rel[:, 0] - s * rel[:, 1] + piv[0]
                b[idx, 1] = s * rel[:, 0] + c * rel[:, 1] + piv[1]
                b[idx, 2] += ang
                b = center_layout(wrap_angles(b))
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.7,
                                       max_pairs=70000)
                out = pbd_repair(b, target, n, f, s2, rng, iters=135)
                cand = None if out is None else out[0]
            elif move == 4:
                b = perturb_layout(cur_layout, rng, 0.002, 0.006)
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS,
                                       max_pairs=70000)
                out = pbd_repair(b, target, n, f, s2, rng, iters=155)
                cand = None if out is None else out[0]
            elif move == 5:
                b = cur_layout.copy()
                k = max(1, min(n, int(0.12 * n) + 1))
                idx = rng.choice(n, size=k, replace=False)
                b[idx, 2] += rng.choice(
                    [-math.pi / 2.0, math.pi / 2.0,
                     -math.pi / 4.0, math.pi / 4.0],
                    size=k
                )
                b[:, :2] += rng.normal(0.0, 0.006, (n, 2))
                b = center_layout(wrap_angles(b))
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                       max_pairs=70000)
                out = pbd_repair(b, target, n, f, s2, rng, iters=130)
                cand = None if out is None else out[0]
            elif move == 6:
                got = deflate_repack(n, rng, target_side=target,
                                     mode=int(rng.integers(0, 5)),
                                     maxiter=95)
                if got is not None:
                    cand = got[0]
            elif move == 7:
                b = cur_layout.copy()
                y = b[:, 1]
                q = float(rng.uniform(0.18, 0.42))
                if rng.random() < 0.5:
                    y0 = float(np.quantile(y, 1.0 - q))
                    mask = y >= y0
                else:
                    y1 = float(np.quantile(y, q))
                    mask = y <= y1
                if np.count_nonzero(mask) < 1:
                    mask = np.ones(n, dtype=bool)
                dx = float(rng.normal(0.0, 0.07))
                b[mask, 0] += dx
                b[mask, 2] += rng.normal(0.0, 0.012, np.count_nonzero(mask))
                b = center_layout(wrap_angles(b))
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                       max_pairs=70000)
                out = pbd_repair(b, target, n, f, s2, rng, iters=140)
                cand = None if out is None else out[0]
                if cand is None and time_left() > 0.30:
                    out, sd, ov = direct_relax(b, n, f, s2,
                                               penalty=130.0, maxiter=95)
                    if ov <= 1e-7:
                        cand = out
            elif move == 8:
                b = cur_layout.copy()
                x = b[:, 0]
                q = float(rng.uniform(0.18, 0.42))
                if rng.random() < 0.5:
                    x0 = float(np.quantile(x, 1.0 - q))
                    mask = x >= x0
                else:
                    x1 = float(np.quantile(x, q))
                    mask = x <= x1
                if np.count_nonzero(mask) < 1:
                    mask = np.ones(n, dtype=bool)
                dy = float(rng.normal(0.0, 0.07))
                b[mask, 1] += dy
                b[mask, 2] += rng.normal(0.0, 0.012, np.count_nonzero(mask))
                b = center_layout(wrap_angles(b))
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                       max_pairs=70000)
                out = pbd_repair(b, target, n, f, s2, rng, iters=140)
                cand = None if out is None else out[0]
                if cand is None and time_left() > 0.30:
                    out, sd, ov = direct_relax(b, n, f, s2,
                                               penalty=130.0, maxiter=95)
                    if ov <= 1e-7:
                        cand = out
            else:
                b = cur_layout.copy()
                cx, cy = np.median(b[:, 0]), np.median(b[:, 1])
                qx = -1.0 if rng.random() < 0.5 else 1.0
                qy = -1.0 if rng.random() < 0.5 else 1.0
                mask = ((b[:, 0] - cx) * qx >= 0.0) & ((b[:, 1] - cy) * qy >= 0.0)
                if np.count_nonzero(mask) < 2:
                    mask = np.ones(n, dtype=bool)
                piv = b[mask, :2].mean(axis=0)
                ang = float(rng.normal(0.0, 0.05))
                c, s = math.cos(ang), math.sin(ang)
                rel = b[mask, :2] - piv
                b[mask, 0] = c * rel[:, 0] - s * rel[:, 1] + piv[0]
                b[mask, 1] = s * rel[:, 0] + c * rel[:, 1] + piv[1]
                b[mask, 2] += ang
                b = center_layout(wrap_angles(b))
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                       max_pairs=70000)
                out = pbd_repair(b, target, n, f, s2, rng, iters=140)
                cand = None if out is None else out[0]
        except Exception:
            cand = None

        if cand is not None and is_overlap_free(cand):
            sd = layout_side(cand)
            if sd < best_side - 1e-12:
                res = certify_candidate(n, cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    cur_layout = best_layout.copy()
                    cur_side = best_side
                    first, second = neighbor_pairs(cur_layout,
                                                   radius=OPT_RADIUS)
                    fails = 0
                    delta = min(0.050, delta * 1.5)
                    continue
            if sd < cur_side - 1e-12 and sd <= best_side * 1.020:
                cur_layout = center_layout(wrap_angles(cand))
                cur_side = float(sd)
                first, second = neighbor_pairs(cur_layout, radius=OPT_RADIUS)
                fails = max(0, fails - 1)
            else:
                fails += 1
        else:
            fails += 1

        delta *= 0.80
        if delta < 2e-5:
            delta = 0.004
        if fails > 55:
            cur_layout = best_layout.copy()
            cur_side = best_side
            first, second = neighbor_pairs(cur_layout, radius=OPT_RADIUS)
            fails = 0
            delta = 0.004

    try:
        rot = best_global_rotation(best_layout, coarse=120, fine=40)
        res = certify_candidate(n, rot)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
    except Exception:
        pass
    return best_layout, best_side


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or
            not np.all(np.isfinite(arr))):
        return None
    if not is_overlap_free(arr):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception:
        return None
    if not getattr(er, "valid", False):
        return None
    return arr, float(er.side_length), er


def write_output(nv, layout):
    key = str(nv)
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        arr = center_layout(grid_layout(nv))

    res = certify_candidate(nv, arr)
    if res is None:
        g = center_layout(grid_layout(nv))
        res = certify_candidate(nv, g)
        if res is not None:
            arr = res[0]

    merged = {}
    try:
        if INCUMBENTS.exists():
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                merged = loaded
    except Exception:
        merged = {}

    if res is not None:
        arr, side, _ = res
        old = merged.get(key)
        better = True
        if isinstance(old, list):
            old_res = certify_candidate(nv, old)
            if old_res is not None and old_res[1] <= side + 1e-12:
                better = False
        if better:
            merged[key] = arr.tolist()
    elif key not in merged:
        merged[key] = center_layout(grid_layout(nv)).tolist()

    try:
        INCUMBENTS.write_text(json.dumps(merged))
    except Exception:
        pass

    out = {}
    try:
        if RESULT.exists():
            prev = json.loads(RESULT.read_text())
            if isinstance(prev, dict):
                out = prev
    except Exception:
        out = {}
    if key in merged:
        out[key] = merged[key]
    elif res is not None:
        out[key] = center_layout(res[0]).tolist()
    else:
        out[key] = center_layout(grid_layout(nv)).tolist()
    try:
        RESULT.write_text(json.dumps(out))
    except Exception:
        pass


def main():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)

    cached = {}
    if INCUMBENTS.exists():
        try:
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                cached = loaded
        except Exception:
            cached = {}

    layouts = {str(k): v for k, v in cached.items()
               if isinstance(v, list)}
    rng = np.random.default_rng()

    best_layout = None
    best_side = float("inf")
    if key in layouts:
        res = certify_candidate(n, layouts[key])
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
        write_output(n, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and (not np.isfinite(best_side) or
                                res[1] < best_side - 1e-12):
            best_layout, best_side = res[0], res[1]
        write_output(n, best_layout)
        return

    k_near = math.isqrt(n)
    r_near = n - k_near * k_near
    q_near = (k_near + 1) * (k_near + 1) - n
    near_square = min(r_near, q_near) <= 8

    deadline = START_TIME + TIME_LIMIT - 0.70

    try:
        if time_left() > 1.2:
            rot = best_global_rotation(best_layout, coarse=96, fine=30)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
    except Exception:
        pass

    if near_square and n >= 4 and n <= 700 and time_left() > 2.35:
        try:
            stag_deadline = min(deadline - 1.80, time.time() + 1.30)
            base_R = math.isqrt(n)
            modes = [(0, 0), (3, 0), (1, 1), (4, -1), (2, 0), (5, 1), (0, -1), (3, 1)]
            for mi, (mode, roff) in enumerate(modes):
                if time_left() < 2.0 or time.time() > stag_deadline:
                    break
                shrink = 0.004 if mi < 3 else 0.012
                target = best_side * (1.0 - shrink)
                if target <= 1e-9:
                    continue
                R = base_R + roff
                got = staggered_repack(n, rng, target_side=target, mode=mode,
                                       maxiter=105 if n <= 320 else 75, R=R)
                if got is None:
                    continue
                arr, sd = got
                res = certify_candidate(n, arr)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    blocks = []
    if time_left() > 2.0:
        try:
            blocks = collect_blocks(n, layouts)
        except Exception:
            blocks = []

    if blocks and time_left() > 2.1:
        try:
            local_deadline = min(deadline - 1.15, time.time() + 2.05)
            tries = 0
            deltas = [0.0, 0.002, -0.01, 0.005, 0.012,
                      0.022, 0.035, 0.050, -0.020, 0.075]
            while (time_left() > 1.85 and time.time() < local_deadline and
                   tries < 14):
                tries += 1
                if tries <= len(deltas):
                    delta = deltas[tries - 1]
                else:
                    delta = float(rng.uniform(-0.02, 0.08))
                S = max(math.sqrt(n) * 1.0001, best_side * (1.0 + delta))
                if S <= 1e-9:
                    continue
                restarts = 9 if n <= 650 else 5
                got = guillotine_pack(n, S, blocks, rng,
                                      local_deadline, restarts=restarts)
                if got is None:
                    continue
                arr, sd = got
                res = certify_candidate(n, arr)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    if time_left() > 1.7:
                        comp = compress_layout(
                            best_layout, best_side, n, rng,
                            min(local_deadline, time.time() + 0.55),
                            trials=2
                        )
                        if comp is not None:
                            res2 = certify_candidate(n, comp[0])
                            if (res2 is not None and
                                    res2[1] < best_side - 1e-12):
                                best_layout, best_side = res2[0], res2[1]
        except Exception:
            pass

    if time_left() > 1.55:
        try:
            dl = min(deadline - 0.95, time.time() + 1.15)
            for mode in range(5):
                if time_left() < 1.45 or time.time() > dl:
                    break
                target = best_side * (0.998 if mode < 3 else 0.990)
                got = deflate_repack(n, rng, target_side=target,
                                     mode=mode,
                                     maxiter=110 if n <= 500 else 80)
                if got is None:
                    continue
                arr, sd = got
                if not is_overlap_free(arr):
                    continue
                res = certify_candidate(n, arr)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    break
        except Exception:
            pass

    if time_left() > 1.0:
        try:
            comp = compress_layout(best_layout, best_side, n, rng,
                                   deadline - 0.55, trials=10)
            if comp is not None:
                res = certify_candidate(n, comp[0])
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    if time_left() > 0.50:
        try:
            best_layout, best_side = local_search(
                n, best_layout, best_side, rng, deadline - 0.45, layouts
            )
        except Exception:
            pass

    if near_square and n >= 4 and n <= 700 and time_left() > 0.55:
        try:
            mode = int(rng.integers(0, 6))
            base_R = math.isqrt(n)
            R = base_R + int(rng.integers(-1, 2))
            got = staggered_repack(n, rng, target_side=best_side * 0.993,
                                   mode=mode, maxiter=70, R=R)
            if got is not None:
                arr, sd = got
                res = certify_candidate(n, arr)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    final = center_layout(np.asarray(best_layout, dtype=float))
    try:
        if time_left() > 0.40:
            rot = best_global_rotation(final, coarse=150, fine=52)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    final = center_layout(res[0])
                    best_side = res[1]
    except Exception:
        pass

    res = certify_candidate(n, final)
    if res is None:
        res = certify_candidate(n, best_layout)
    if res is None:
        final = center_layout(grid_layout(n))
    else:
        final = center_layout(res[0])

    write_output(n, final)


if __name__ == "__main__":
    main()
