import json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, minimize, minimize_scalar
from scipy.sparse import coo_matrix, vstack
from scipy.spatial import cKDTree
from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
BLOCKS_FILE = Path(__file__).with_name("blocks.json")
TIME_LIMIT = 8.00
START_TIME = time.time()
CHECK_RADIUS = 1.55
LP_RADIUS = 2.10
OPT_RADIUS = 2.80
EXTRA_BLOCKS = {}


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


def bounds(a):
    xy, th = a[:, :2], a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (float(np.min(xy[:, 0] - h)), float(np.max(xy[:, 0] + h)),
            float(np.min(xy[:, 1] - h)), float(np.max(xy[:, 1] + h)))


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


def best_global_rotation(layout, coarse=64, fine=18):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    imin = int(order[0])
    minima = [i for i in range(cnum)
              if sides[i] <= sides[(i - 1) % cnum] + 1e-12 and
              sides[i] <= sides[(i + 1) % cnum] + 1e-12]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_side = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 8)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span), method="bounded",
                options={"xatol": 1e-13, "maxiter": 40})
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_side - 1e-13:
                best_side, best_angle = s_test, a_test
    for a_test in np.linspace(best_angle - span, best_angle + span,
                              max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_side - 1e-13:
            best_side, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0]
                    for i in range(n)], dtype=float)
    return center_layout(arr)


def neighbor_pairs(layout, radius=CHECK_RADIUS, max_pairs=300000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        e = np.array([], dtype=int)
        return e, e
    if n <= 24:
        return np.triu_indices(n, 1)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray")
    except Exception:
        e = np.array([], dtype=int)
        return e, e
    if pairs is None or len(pairs) == 0:
        e = np.array([], dtype=int)
        return e, e
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return (np.ascontiguousarray(pairs[:, 0]),
            np.ascontiguousarray(pairs[:, 1]))


def pair_data(a, first, second):
    P = len(first)
    if P == 0:
        z = np.zeros((0, 4), dtype=float)
        return z, np.zeros((0, 4, 2), dtype=float), z, z
    x, y, th = a[:, 0], a[:, 1], a[:, 2]
    c, s = np.cos(th), np.sin(th)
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
    if n <= 300:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=CHECK_RADIUS,
                                       max_pairs=300000)
    if len(first) == 0:
        return -1.0
    sep, _, _, _ = pair_data(a, first, second)
    overlap = np.maximum(0.0, -np.max(sep, axis=1))
    return float(np.max(overlap)) if len(overlap) else -1.0


def is_overlap_free(layout, tol=1e-7):
    return max_overlap_layout(layout) <= tol


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or
            not np.all(np.isfinite(arr))):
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


def pair_terms_overlap(x, y, c, s, first, second):
    P = len(first)
    if P == 0:
        return (np.zeros((0, 4, 2)), np.zeros((0, 2)),
                np.zeros((0, 4)), np.zeros((0, 4)),
                np.zeros((0, 4)), np.zeros((0, 4)),
                np.zeros((0, 4)), np.zeros((0, 4)),
                np.zeros((0, 4)), np.zeros((0, 4)))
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


def max_overlap_overlap(layout, first, second):
    arr = np.asarray(layout, dtype=float)
    if len(arr) <= 1 or len(first) == 0:
        return -1.0
    th = arr[:, 2]
    sep = pair_terms_overlap(arr[:, 0], arr[:, 1], np.cos(th), np.sin(th),
                             first, second)[-1]
    if len(sep) == 0:
        return -1.0
    return float(np.max(np.min(sep, axis=1)))


def _add_overlap_grad(gx, gy, gth, x, y, cos, sin, first, second, penalty, energy):
    axes, delta, dui, dvi, duj, dvj, _, _, dot_d, sep = pair_terms_overlap(
        x, y, cos, sin, first, second)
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
                  cf * 0.5 * (np.sign(duj_i) * dvj_i - np.sign(dvj_i) * duj_i))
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
                  cf * 0.5 * (np.sign(du_i) * dv_i - np.sign(dv_i) * du_i))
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
                     "maxls": 35, "maxcor": 20})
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
    wx = float(xmax[ixmax] - xmin[ixmin])
    wy = float(ymax[iymax] - ymin[iymin])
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
    limit = max(5.0, math.sqrt(n) * 1.8 + 2.0)
    x0 = arr.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -limit, limit)
    x0[1::3] = np.clip(x0[1::3], -limit, limit)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            direct_energy_grad, x0,
            args=(n, first, second, float(penalty)),
            method="L-BFGS-B", jac=True,
            bounds=[(-limit, limit), (-limit, limit),
                    (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10,
                     "maxls": 40, "maxcor": 20})
        out = wrap_angles(center_layout(
            np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def pbd_repair(layout, target_side, n, first, second, rng=None,
               iters=120, damp=0.72, shake=0.003):
    if n <= 1 or target_side <= 1e-9:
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
    for _ in range(iters):
        th = arr[:, 2]
        c, s = np.cos(th), np.sin(th)
        h = 0.5 * (np.abs(c) + np.abs(s))
        lo, hi = -half + h, half - h
        if np.any(lo > hi + 1e-12):
            return None
        arr[:, 0] = np.clip(arr[:, 0], lo, hi)
        arr[:, 1] = np.clip(arr[:, 1], lo, hi)
        if len(first) == 0:
            break
        axes, delta, _, _, _, _, _, _, dot_d, sep = pair_terms_overlap(
            arr[:, 0], arr[:, 1], c, s, first, second)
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
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    lo, hi = -half + h, half - h
    if np.any(lo > hi + 1e-12):
        return None
    arr[:, 0] = np.clip(arr[:, 0], lo, hi)
    arr[:, 1] = np.clip(arr[:, 1], lo, hi)
    arr = wrap_angles(center_layout(arr))
    if max_overlap_overlap(arr, first, second) <= 2e-8:
        side = layout_side(arr)
        if side <= target_side + 1e-6:
            return arr, side
    return None


def lbfgs_repair_attempt(n, base, target, rng, maxiter=80, max_pairs=60000):
    f, s = neighbor_pairs(base, radius=OPT_RADIUS, max_pairs=max_pairs)
    out, _ = relax_energy(base, target, n, f, s, maxiter=maxiter)
    out = center_layout(wrap_angles(out))
    f2, s2 = neighbor_pairs(out, radius=OPT_RADIUS, max_pairs=max_pairs)
    cand = pbd_repair(out, target, n, f2, s2, rng,
                      iters=(110 if n <= 300 else 75))
    if cand is not None:
        return cand[0]
    return None


def direct_repair_attempt(n, base, rng, target, penalty=100.0, maxiter=100):
    f, s = neighbor_pairs(base, radius=OPT_RADIUS, max_pairs=60000)
    out, side, ov = direct_relax(base, n, f, s, penalty=penalty,
                                 maxiter=maxiter)
    out = center_layout(wrap_angles(out))
    if ov <= 1e-8 and is_overlap_free(out, tol=5e-7):
        return out
    f2, s2 = neighbor_pairs(out, radius=OPT_RADIUS, max_pairs=60000)
    cand = pbd_repair(out, target, n, f2, s2, rng,
                      iters=(120 if n <= 300 else 80))
    if cand is not None:
        return cand[0]
    f3, s3 = neighbor_pairs(base, radius=OPT_RADIUS, max_pairs=60000)
    cand = pbd_repair(base, target, n, f3, s3, rng,
                      iters=(100 if n <= 300 else 70))
    if cand is not None:
        return cand[0]
    return None


def lp_solve(arr, n, rng, randomize=0.0, all_pairs=None):
    if time_left() < 0.08:
        return None
    a = np.asarray(arr, dtype=float)
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return center_layout(a), layout_side(a)
    if all_pairs is None:
        all_pairs = (n <= 180)
    if all_pairs:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=LP_RADIUS, max_pairs=250000)
        if len(first) == 0:
            if n <= 350:
                first, second = np.triu_indices(n, 1)
            else:
                return None
    P = len(first)
    if P == 0:
        return center_layout(a), layout_side(a)

    sep, axes, dot_d, H = pair_data(a, first, second)
    valid = sep >= -1e-7
    if randomize > 0.0 and rng is not None and rng.random() < randomize:
        scores = rng.random(sep.shape)
        scores[~valid] = -1.0e9
        k = np.argmax(scores, axis=1)
        all_invalid = ~np.any(valid, axis=1)
        if np.any(all_invalid):
            k[all_invalid] = np.argmax(sep[all_invalid], axis=1)
    else:
        k = np.argmin(np.where(valid, sep, np.inf), axis=1)
        all_invalid = ~np.any(valid, axis=1)
        if np.any(all_invalid):
            k[all_invalid] = np.argmax(sep[all_invalid], axis=1)

    idx = np.arange(P)
    a_sel, H_sel, d_sel = axes[idx, k], H[idx, k], dot_d[idx, k]
    sgn = np.where(d_sel >= 0.0, 1.0, -1.0)
    data = np.concatenate([-sgn * a_sel[:, 0], -sgn * a_sel[:, 1],
                           sgn * a_sel[:, 0], sgn * a_sel[:, 1]])
    row_idx = np.tile(np.arange(P), 4)
    col_idx = np.concatenate([first, first + n, second, second + n])
    A_pair = coo_matrix((data, (row_idx, col_idx)), shape=(P, 2 * n + 1))
    b_pair = -(H_sel + 1e-8)

    th = a[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    C = 4 * n
    data_c = np.tile(np.array([2.0, -1.0, -2.0, -1.0,
                               2.0, -1.0, -2.0, -1.0]), n)
    row_c = np.repeat(np.arange(C), 2)
    col_c = np.empty(2 * C, dtype=int)
    cxy = np.empty(4 * n, dtype=int)
    ids = np.arange(n)
    cxy[0::4], cxy[1::4] = ids, ids
    cxy[2::4], cxy[3::4] = n + ids, n + ids
    col_c[0::2], col_c[1::2] = cxy, 2 * n
    b_c = np.repeat(-2.0 * h, 4)
    A_cont = coo_matrix((data_c, (row_c, col_c)), shape=(C, 2 * n + 1))
    A = vstack([A_pair, A_cont]).tocsr()
    b = np.concatenate([b_pair, b_c])
    c_obj = np.zeros(2 * n + 1)
    c_obj[2 * n] = 1.0
    tl = time_left()
    if tl < 0.12:
        return None
    opts = {"presolve": True,
            "time_limit": max(0.02, min(0.90, tl - 0.10))}
    try:
        res = linprog(c_obj, A_ub=A, b_ub=b,
                      bounds=[(None, None)] * (2 * n) + [(0.0, None)],
                      method="highs", options=opts)
    except Exception:
        try:
            res = linprog(c_obj, A_ub=A, b_ub=b,
                          bounds=[(None, None)] * (2 * n) + [(0.0, None)],
                          method="highs")
        except Exception:
            return None
    if not res.success:
        return None
    new_arr = a.copy()
    new_arr[:, 0], new_arr[:, 1] = res.x[:n], res.x[n:2 * n]
    new_arr = center_layout(wrap_angles(new_arr))
    return new_arr, layout_side(new_arr)


def lp_compact(arr, n, rng, randomize=0.0, max_outer=2):
    cur = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
    if len(cur) != n or not np.all(np.isfinite(cur)):
        return None
    last = None
    for _ in range(max_outer):
        if time_left() < 0.12:
            break
        res = lp_solve(cur, n, rng, randomize=randomize,
                       all_pairs=(n <= 180))
        if res is None:
            break
        new, side = res
        if is_overlap_free(new, tol=1e-7):
            return new, layout_side(new)
        cur = new
        last = new
    if last is not None and is_overlap_free(last, tol=1e-6):
        return last, layout_side(last)
    return None


def select_gaps(count, limit, rng, mode=0):
    if count <= 0 or limit <= 0:
        return []
    count = min(int(count), int(limit))
    if count >= limit:
        return list(range(limit))
    if mode == 1:
        vals = list(range(limit))
        rng.shuffle(vals)
        return sorted(vals[:count])
    arr = np.floor((np.arange(count) + 0.5) * limit / count).astype(int)
    res = []
    for v in arr:
        v = int(min(max(v, 0), limit - 1))
        if v not in res:
            res.append(v)
    while len(res) < count:
        cand = [i for i in range(limit) if i not in res]
        if not cand:
            break
        res.append(int(rng.choice(cand)))
    return sorted(res)


def make_gap_seed(n, m, r, a, b, gx, gy, extra_angle, rng,
                  mode=0, neighbor_alpha=0.0):
    limit = m - 1
    if m < 2 or limit < 1:
        return None
    a = max(1, min(int(a), limit))
    b = max(1, min(int(b), limit))
    if a * b < r:
        return None
    col_gaps = select_gaps(a, limit, rng, mode=mode)
    row_gaps = select_gaps(b, limit, rng, mode=mode)

    col_starts, x = [], 0.0
    for j in range(m):
        col_starts.append(x)
        x += 1.0
        if j in col_gaps:
            x += gx
    row_starts, y = [], 0.0
    for k in range(m):
        row_starts.append(y)
        y += 1.0
        if k in row_gaps:
            y += gy

    pts = []
    for j in range(m):
        for k in range(m):
            ang = 0.0
            if neighbor_alpha > 0.0:
                adj_col = (j in col_gaps) or ((j - 1) in col_gaps)
                adj_row = (k in row_gaps) or ((k - 1) in row_gaps)
                if adj_col and adj_row:
                    ang = (neighbor_alpha if ((j + k) & 1) == 0
                           else -neighbor_alpha)
            pts.append([col_starts[j] + 0.5, row_starts[k] + 0.5, ang])

    intersections = []
    for j in col_gaps:
        xc = col_starts[j] + 1.0 + gx / 2.0
        for k in row_gaps:
            intersections.append([xc, row_starts[k] + 1.0 + gy / 2.0])
    rng.shuffle(intersections)
    for i in range(min(r, len(intersections))):
        xc, yc = intersections[i]
        pts.append([xc, yc, extra_angle])
    if len(pts) < n:
        span = max(x, y) + 1.0
        while len(pts) < n:
            pts.append([rng.uniform(0.0, span), rng.uniform(0.0, span),
                        rng.choice([0.0, math.pi / 4.0])])
    return center_layout(wrap_angles(np.array(pts[:n], dtype=float)))


def gap_counts(r, m):
    if r <= 0 or m < 2:
        return []
    limit = m - 1
    cand = set()

    def add(a):
        a = int(a)
        if a < 1:
            return
        b = int(math.ceil(r / float(a)))
        if 1 <= a <= limit and 1 <= b <= limit:
            cand.add((a, b))

    seeds_a = [1, 2, 3, 4, 5, 6, 8, 10, r,
               (r + 1) // 2, int(math.ceil(r / float(limit)))]
    for a in seeds_a:
        add(a)
    for b in seeds_a:
        a = int(math.ceil(r / float(max(1, b))))
        if 1 <= a <= limit and 1 <= b <= limit:
            cand.add((a, b))
    for a in range(1, min(limit, max(2, int(math.isqrt(r)) + 2)) + 1):
        add(a)

    def score(ab):
        a, b = ab
        return (1.50 / (1.0 / a + 1.0 / b), max(a, b), abs(a - b))

    return sorted(cand, key=score)[:12]


def clamp_to_square(a, L):
    a = np.asarray(a, dtype=float).copy()
    if len(a) == 0:
        return a
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    half = 0.5 * float(L)
    if np.any(h > half + 1e-12):
        return None
    lo, hi = -half + h, half - h
    np.clip(a[:, 0], lo, hi, out=a[:, 0])
    np.clip(a[:, 1], lo, hi, out=a[:, 1])
    return a


def shrink_relax(base, target, rng, max_iter=80, heat=0.0):
    a = center_layout(np.asarray(base, dtype=float))
    if len(a) == 0:
        return None
    cur = layout_side(a)
    if cur <= 1e-15 or target <= 0.0:
        return None
    if target < cur - 1e-13:
        a[:, :2] *= target / cur
        a = center_layout(a)

    for it in range(max_iter):
        if time_left() < 0.03:
            return None
        a = clamp_to_square(a, target)
        if a is None:
            return None
        if heat > 0.0 and it % 4 == 0:
            k = min(max(1, len(a) // 20), len(a))
            idx = rng.choice(len(a), size=k, replace=False)
            decay = max(0.0, 1.0 - it / float(max_iter))
            a[idx, 2] += rng.normal(0.0, heat * decay, size=len(idx))
            a = wrap_angles(a)

        first, second = neighbor_pairs(a, radius=CHECK_RADIUS,
                                       max_pairs=250000)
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
        sgn = np.where(dot_d[ids, kaxis[ids]] >= 0.0, 1.0, -1.0)
        v = axis * sgn[:, None]
        delta = np.minimum(-max_sep[ids], 1.5)
        f1, f2 = first[ids], second[ids]
        disp = np.zeros((len(a), 2), dtype=float)
        for d in range(2):
            disp[:, d] = (
                np.bincount(f1, weights=0.5 * delta * v[:, d],
                            minlength=len(a)) -
                np.bincount(f2, weights=0.5 * delta * v[:, d],
                            minlength=len(a)))
        deg = (np.bincount(f1, minlength=len(a)) +
               np.bincount(f2, minlength=len(a)))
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


def random_seed_in_side(n, side, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    cells = [(r, c) for r in range(w) for c in range(w)]
    rng.shuffle(cells)
    spacing = float(side) / float(w)
    arr = np.zeros((n, 3), dtype=float)
    for i, (r, c) in enumerate(cells[:n]):
        arr[i, 0] = (c + 0.5) * spacing - 0.5 * side
        arr[i, 1] = (r + 0.5) * spacing - 0.5 * side
        if rng.random() < 0.70:
            arr[i, 2] = 0.0 if rng.random() < 0.5 else math.pi / 4.0
        else:
            arr[i, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0)
    return center_layout(wrap_angles(arr))


def random_orientation_seed(n, side, rng):
    a = random_seed_in_side(n, side, rng)
    if len(a) == 0:
        return a
    m = rng.random(len(a))
    a[m < 0.22, 2] = 0.0
    m2 = (m >= 0.22) & (m < 0.46)
    a[m2, 2] = math.pi / 4.0
    m3 = (m >= 0.46) & (m < 0.66)
    a[m3, 2] = -math.pi / 4.0
    m4 = (m >= 0.66) & (m < 0.86)
    a[m4, 2] += rng.normal(0.0, 0.22, size=int(np.sum(m4)))
    m5 = m >= 0.86
    a[m5, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0,
                           size=int(np.sum(m5)))
    return center_layout(wrap_angles(a))


def field_angles(xn, yn, field=0):
    xn = np.asarray(xn, dtype=float)
    yn = np.asarray(yn, dtype=float)
    r = np.sqrt(xn * xn + yn * yn) + 1e-12
    th = np.arctan2(yn, xn)
    if field == 0:
        ang = 0.55 * th + 0.30 * np.sin(2.2 * np.pi * r)
    elif field == 1:
        ang = 0.42 * (xn + 0.7 * yn) + 0.18 * np.sin(3.1 * (xn - yn))
    elif field == 2:
        ang = 0.60 * np.cos(2.6 * np.pi * r) + 0.20 * np.sin(3.0 * th)
    elif field == 3:
        s = np.sin(2.7 * np.pi * xn) * np.sin(2.7 * np.pi * yn)
        ang = 0.65 * np.tanh(1.8 * s)
    else:
        ang = 0.45 * th + 1.4 * r
    return np.clip(ang, -math.pi / 2.0, math.pi / 2.0)


def orientation_field_seed(n, side, rng, field=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    side = max(float(side), 1.0)
    a = random_seed_in_side(n, side, rng)
    if len(a) == 0:
        return a
    half = max(0.5 * side, 1e-9)
    a[:, 2] = field_angles(a[:, 0] / half, a[:, 1] / half, field)
    a[:, 2] += rng.normal(0.0, 0.035, size=len(a))
    return center_layout(wrap_angles(a))


def morph_orientation_field(layout, rng, field=0, strength=0.35):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n <= 1:
        return a
    half = max(0.5 * max(1.0, layout_side(a)), 1e-9)
    fang = field_angles(a[:, 0] / half, a[:, 1] / half, field)
    k = max(1, min(n, int(round(strength * n))))
    idx = rng.choice(n, size=k, replace=False)
    blend = 0.55 + 0.30 * rng.random()
    a[idx, 2] = (1.0 - blend) * a[idx, 2] + blend * fang[idx]
    a[:, 2] += rng.normal(0.0, 0.018, size=n)
    return center_layout(wrap_angles(a))


def row_pattern_seed(n, side, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    side = max(float(side), 1.0)
    root = int(math.isqrt(n))
    lo, hi = max(2, root - 1), min(n, root + 4)
    if hi < lo:
        hi = lo
    k = max(1, min(int(rng.integers(lo, hi + 1)), n))
    counts = np.ones(k, dtype=int)
    for _ in range(n - k):
        counts[int(rng.integers(k))] += 1
    rng.shuffle(counts)

    a = np.zeros((n, 3), dtype=float)
    idx = 0
    for r, cnt in enumerate(counts):
        y = side * ((r + 0.5) / float(k) - 0.5)
        if cnt > 0:
            y += rng.normal(0.0, 0.008 * side / float(k))
        for j in range(int(cnt)):
            x = side * ((j + 0.5) / float(cnt) - 0.5)
            if cnt > 1:
                x += rng.normal(0.0, 0.010 * side / float(cnt))
            u = rng.random()
            if u < 0.66:
                ang = 0.0
            elif u < 0.80:
                ang = math.pi / 4.0
            elif u < 0.91:
                ang = -math.pi / 4.0
            else:
                ang = rng.uniform(-math.pi / 4.0, math.pi / 4.0)
            a[idx] = x, y, ang
            idx += 1
    return center_layout(wrap_angles(a))


def contact_scores(a):
    n = len(a)
    if n <= 1:
        return np.zeros(n), np.zeros(n, dtype=int)
    first, second = neighbor_pairs(a, radius=1.75, max_pairs=80000)
    if len(first) == 0:
        return np.ones(n), np.zeros(n, dtype=int)
    sep, _, _, _ = pair_data(a, first, second)
    gap = np.max(sep, axis=1)
    score = np.full(n, 2.0, dtype=float)
    np.minimum.at(score, first, gap)
    np.minimum.at(score, second, gap)
    count = (np.bincount(first, minlength=n) +
             np.bincount(second, minlength=n))
    return score, count


def greedy_angle_polish(n, base, rng, accept, stop_margin=0.90,
                        max_calls=12):
    if n <= 1 or time_left() < stop_margin + 0.10:
        return False
    try:
        cur = center_layout(wrap_angles(np.asarray(base, dtype=float))).copy()
    except Exception:
        return False
    if len(cur) != n or not np.all(np.isfinite(cur)):
        return False
    cur_side = layout_side(cur)
    if cur_side <= 1e-15:
        return False
    try:
        score, count = contact_scores(cur)
    except Exception:
        return False
    order = np.lexsort((score, -count))
    pool_size = max(6, min(n, int(0.34 * n) + 4))
    pool = list(map(int, order[:pool_size]))
    edge = np.maximum(np.abs(cur[:, 0]), np.abs(cur[:, 1]))
    edge_count = max(3, min(n, int(0.12 * n) + 3))
    for idx in np.argsort(-edge)[:edge_count]:
        ii = int(idx)
        if ii not in pool:
            pool.append(ii)
    rng.shuffle(pool)
    calls = 0
    improved_any = False
    for i in pool:
        if calls >= max_calls or time_left() < stop_margin + 0.05:
            break
        ang0 = float(cur[i, 2])
        cands = [0.0, math.pi / 4.0, -math.pi / 4.0,
                 ang0 + 0.10, ang0 - 0.10,
                 ang0 + 0.28, ang0 - 0.28]
        seen = []
        for ang in cands:
            aa = ((float(ang) + math.pi / 4.0) %
                  (math.pi / 2.0) - math.pi / 4.0)
            if all(abs(aa - s) > 1e-7 for s in seen):
                seen.append(aa)
        rng.shuffle(seen)
        for ang in seen:
            if calls >= max_calls or time_left() < stop_margin + 0.05:
                break
            trial = cur.copy()
            trial[i, 2] = ang
            trial = center_layout(wrap_angles(trial))
            calls += 1
            res = lp_solve(trial, n, rng, randomize=0.0,
                           all_pairs=(n <= 180))
            if res is None:
                continue
            cand = center_layout(wrap_angles(res[0]))
            if not is_overlap_free(cand, tol=5e-7):
                continue
            sd = layout_side(cand)
            if sd < cur_side - 1e-10:
                if accept(cand):
                    cur, cur_side = cand.copy(), sd
                    improved_any = True
                    break
    return improved_any


def perturb_angles_contact(layout, rng, mode=0):
    b = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(b)
    if n <= 1:
        return b
    if mode == 0:
        score, count = contact_scores(b)
        order = np.lexsort((score, -count))
        pool = order[:min(n, max(2, int(0.16 * n) + 2))]
        kk = max(1, min(len(pool),
                        1 + int(rng.integers(0, max(2, n // 12 + 2)))))
        idx = rng.choice(pool, size=kk, replace=False)
    elif mode == 1:
        kk = max(1, min(n, 1 + int(rng.integers(0, max(2, n // 10 + 2)))))
        idx = rng.choice(n, size=kk, replace=False)
    elif mode == 2:
        idx = np.arange(n)
    elif mode == 3:
        xy = b[:, :2]
        edge = np.maximum(np.abs(xy[:, 0]), np.abs(xy[:, 1]))
        order = np.argsort(-edge)
        pool = order[:min(n, max(2, int(0.20 * n) + 3))]
        kk = max(1, min(len(pool),
                        1 + int(rng.integers(0, max(2, n // 14 + 2)))))
        idx = rng.choice(pool, size=kk, replace=False)
    else:
        kk = max(1, min(n, max(2, n // 18 + 1)))
        idx = rng.choice(n, size=kk, replace=False)

    for i in idx:
        t = rng.random()
        if t < 0.24:
            b[i, 2] = 0.0
        elif t < 0.47:
            b[i, 2] = math.pi / 4.0
        elif t < 0.66:
            b[i, 2] = -math.pi / 4.0
        elif t < 0.84:
            b[i, 2] += rng.normal(0.0, 0.20)
        else:
            b[i, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0)
    if len(idx):
        b[idx, 0] += rng.normal(0.0, 0.012, size=len(idx))
        b[idx, 1] += rng.normal(0.0, 0.012, size=len(idx))
    return wrap_angles(center_layout(b))


def angle_lp_search(n, seed, rng, accept, rounds, stop_margin):
    cur = center_layout(wrap_angles(np.asarray(seed, dtype=float))).copy()
    cur_side = layout_side(cur)
    best_seen = cur_side
    if len(cur) != n:
        return
    for it in range(int(max(0, rounds))):
        if time_left() < stop_margin:
            break
        trial = perturb_angles_contact(cur, rng, it % 7)
        if it % 9 == 3:
            trial = row_pattern_seed(
                n, max(1.0, max(cur_side, best_seen) * 1.006), rng)
        elif it % 11 == 5:
            trial = random_orientation_seed(
                n, max(1.0, max(cur_side, best_seen) * 1.006), rng)
        elif it % 13 == 7:
            trial = perturb_layout(cur, rng, 0.09 + 0.12 * rng.random())

        rnd = 0.28 if (it % 3 == 0) else 0.0
        outer = 2 if n <= 320 else 1
        res = lp_compact(trial, n, rng, randomize=rnd, max_outer=outer)
        if res is None and time_left() > stop_margin + 0.25:
            target = cur_side * (0.985 + 0.010 * rng.random())
            rep = shrink_relax(trial, target, rng,
                               max_iter=(70 if n < 360 else 42),
                               heat=0.004 if (it % 2 == 0) else 0.0)
            if rep is not None:
                res = (rep, layout_side(rep))
        if res is not None:
            cand = center_layout(wrap_angles(res[0]))
            if is_overlap_free(cand, tol=5e-7):
                sd = layout_side(cand)
                if sd < best_seen - 1e-10 and accept(cand):
                    best_seen = min(best_seen, sd)
                if sd < cur_side - 1e-12:
                    cur, cur_side = cand.copy(), sd
                elif sd < cur_side + 0.012 and rng.random() < 0.055:
                    cur, cur_side = cand.copy(), sd
        if time_left() < stop_margin:
            break


def get_cached(m, layouts):
    key = str(m)
    for pool in (layouts, EXTRA_BLOCKS):
        if key in pool and isinstance(pool[key], (list, np.ndarray)):
            try:
                arr = np.asarray(pool[key], dtype=float)
            except Exception:
                continue
            if (arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m
                    and np.all(np.isfinite(arr))):
                return center_layout(wrap_angles(arr))
    return None


def compose_corner(n, b, block_layout, corner=0, mirror_x=False, mirror_y=False):
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0:
        return None
    m = b * b + r
    blk = center_layout(np.asarray(block_layout, dtype=float)).copy()
    if b < 1 or b >= k or len(blk) != m or not np.all(np.isfinite(blk)):
        return None
    if mirror_x:
        blk[:, 0] *= -1.0
        blk[:, 2] *= -1.0
    if mirror_y:
        blk[:, 1] *= -1.0
        blk[:, 2] *= -1.0
    try:
        blk = best_global_rotation(wrap_angles(center_layout(blk)),
                                   coarse=40, fine=12)
    except Exception:
        blk = wrap_angles(center_layout(blk))
    minx, maxx, miny, maxy = bounds(blk)
    x0 = 0 if corner in (0, 2) else k - b
    y0 = 0 if corner in (0, 1) else k - b
    if x0 == 0:
        blk[:, 0] += b - maxx
    else:
        blk[:, 0] += (k - b) - minx
    if y0 == 0:
        blk[:, 1] += b - maxy
    else:
        blk[:, 1] += (k - b) - miny
    rest = []
    for row in range(k):
        for col in range(k):
            if x0 <= col < x0 + b and y0 <= row < y0 + b:
                continue
            rest.append([col + 0.5, row + 0.5, 0.0])
    if rest:
        arr = np.vstack([blk, np.asarray(rest, dtype=float)])
    else:
        arr = blk
    return wrap_angles(center_layout(arr))


def build_composition_seeds(n, layouts, rng, deadline, budget=24):
    seeds = []
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or k < 3 or n > 1800:
        return seeds
    b_candidates = []
    for b in range(k - 1, max(1, k - 7), -1):
        b_candidates.append(b)
    for b in (2, 3, 4, 5, 6, 7, 8):
        if b < k:
            b_candidates.append(b)
    seen_b = set()
    for b in b_candidates:
        if b in seen_b or b < 2 or b >= k:
            continue
        seen_b.add(b)
        m = b * b + r
        if m <= 0 or m >= n:
            continue
        blk = get_cached(m, layouts)
        if blk is None or len(blk) != m:
            continue
        for mx in (False, True):
            for my in (False, True):
                for corner in range(4):
                    if budget <= 0:
                        return seeds
                    if time_left() < 2.0 or time.time() > deadline:
                        return seeds
                    cand = compose_corner(n, b, blk, corner=corner,
                                          mirror_x=mx, mirror_y=my)
                    if cand is not None and len(cand) == n and np.all(np.isfinite(cand)):
                        seeds.append(center_layout(wrap_angles(cand)))
                        budget -= 1
    base = get_cached(n - 1, layouts) if n > 1 else None
    if base is not None and len(base) == n - 1 and budget > 0:
        arr = center_layout(base)
        minx, maxx, miny, maxy = bounds(arr)
        for kk in range(8):
            if time_left() < 2.0 or budget <= 0:
                break
            if kk < 4:
                x = rng.uniform(minx - 0.3, maxx + 0.3)
                y = rng.uniform(miny - 0.3, maxy + 0.3)
            else:
                side_id, u, off = kk % 4, rng.uniform(miny, maxy), 0.55
                if side_id == 0:
                    x, y = maxx + off, u
                elif side_id == 1:
                    x, y = minx - off, u
                elif side_id == 2:
                    x, y = rng.uniform(minx, maxx), maxy + off
                else:
                    x, y = rng.uniform(minx, maxx), miny - off
            theta = float(rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0]))
            theta += rng.normal(0.0, 0.02)
            cand = np.vstack([arr, [x, y, theta]])
            seeds.append(wrap_angles(center_layout(cand)))
            budget -= 1
    return seeds


def write_output(nv, layout):
    key = str(nv)
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        arr = center_layout(grid_layout(nv))
    res = certify_candidate(nv, arr)
    if res is None:
        res = certify_candidate(nv, center_layout(grid_layout(nv)))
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
    EXTRA_BLOCKS.clear()
    if BLOCKS_FILE.exists():
        try:
            extra = json.loads(BLOCKS_FILE.read_text())
            if isinstance(extra, dict):
                EXTRA_BLOCKS.update(extra)
        except Exception:
            pass

    rng = np.random.default_rng()
    best_layout, best_side = None, float("inf")
    if key in cached:
        res = certify_candidate(n, cached[key])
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
        if res is not None:
            best_layout, best_side = res[0], res[1]
        write_output(n, best_layout)
        return

    LP_ENABLE = (n <= 900)

    def accept(cand):
        nonlocal best_layout, best_side
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if len(arr) != n or not np.all(np.isfinite(arr)):
            return False
        if not is_overlap_free(arr, tol=1e-7):
            return False
        sd = layout_side(arr)
        if sd >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            return True
        return False

    try:
        if time_left() > 0.8:
            rot = best_global_rotation(
                best_layout, coarse=64 if n <= 400 else 48,
                fine=18 if n <= 400 else 12)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception:
        pass

    m = math.isqrt(n)
    r = n - m * m
    if r > 0 and m >= 2 and time_left() > 0.45:
        for (a, b) in gap_counts(r, m)[:8]:
            if time_left() < 0.40:
                break
            T = 1.46 / (1.0 / a + 1.0 / b)
            if m + T >= best_side - 1e-6:
                continue
            seed = make_gap_seed(n, m, r, a, b, T / a, T / b,
                                 math.pi / 4.0, rng, mode=0,
                                 neighbor_alpha=0.0)
            if seed is not None and is_overlap_free(seed, tol=5e-7):
                accept(seed)

    if n >= 6 and time_left() > 2.5:
        try:
            seeds = build_composition_seeds(
                n, cached, rng, START_TIME + TIME_LIMIT - 0.75, budget=24)
        except Exception:
            seeds = []
        clean = []
        for s in seeds:
            try:
                arr = np.asarray(s, dtype=float)
            except Exception:
                continue
            if (arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == n
                    and np.all(np.isfinite(arr))):
                clean.append(center_layout(arr))
        clean.sort(key=layout_side)
        for idx, seed in enumerate(clean[:16]):
            if time_left() < 1.2:
                break
            if layout_side(seed) >= best_side - 1e-9:
                continue
            if idx < 4:
                try:
                    rot = best_global_rotation(seed, coarse=56, fine=16)
                    if layout_side(rot) < layout_side(seed):
                        seed = rot
                except Exception:
                    pass
            accept(seed)
        if LP_ENABLE and n <= 600 and time_left() > 1.5:
            for seed in clean[:2]:
                if time_left() < 1.2:
                    break
                res = lp_compact(seed, n, rng, randomize=0.0, max_outer=2)
                if res is not None:
                    accept(res[0])

    if LP_ENABLE and time_left() > 1.2 and r > 0 and m >= 2:
        budget = 30 if n <= 120 else 22 if n <= 300 else 12 if n <= 600 else 8
        calls = 0
        for (a, b) in gap_counts(r, m):
            if calls >= budget or time_left() < 0.75:
                break
            for S in (1.45, 1.15, 0.95, 0.82):
                if calls >= budget or time_left() < 0.75:
                    break
                T = S / (1.0 / a + 1.0 / b)
                extra_angles = [math.pi / 4.0] + ([0.0] if S <= 1.0 else [])
                for ea in extra_angles:
                    if calls >= budget or time_left() < 0.70:
                        break
                    seed = make_gap_seed(
                        n, m, r, a, b, T / a, T / b, ea, rng,
                        mode=0 if (calls % 3) != 2 else 1,
                        neighbor_alpha=0.10 if S < 1.10 and (calls % 2) == 0
                        else 0.0)
                    if seed is None:
                        continue
                    calls += 1
                    if (is_overlap_free(seed, tol=5e-7) and
                            layout_side(seed) < best_side - 1e-8):
                        accept(seed)
                    res = lp_compact(seed, n, rng, randomize=0.35,
                                     max_outer=2)
                    if res is not None:
                        accept(res[0])

    if LP_ENABLE and time_left() > 0.8:
        res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=2)
        if res is not None:
            accept(res[0])

    if LP_ENABLE and n <= 420 and time_left() > 2.4:
        try:
            greedy_angle_polish(
                n, best_layout, rng, accept, stop_margin=2.10,
                max_calls=(18 if n <= 100 else
                           12 if n <= 200 else 8))
        except Exception:
            pass

    if n <= 820 and time_left() > 3.2:
        rounds = 92 if n <= 120 else 58 if n <= 300 else 30 if n <= 520 else 15
        angle_lp_search(n, best_layout, rng, accept,
                        rounds=rounds, stop_margin=2.45)

    if LP_ENABLE and time_left() > 2.90 and n <= 520:
        for trial_id in range(4):
            if time_left() < 2.70:
                break
            seed = (row_pattern_seed(n, max(1.0, best_side * 1.01), rng)
                    if trial_id % 2 == 0 else
                    random_orientation_seed(n, max(1.0, best_side * 1.01), rng))
            res = lp_compact(seed, n, rng, randomize=0.30, max_outer=2)
            if res is not None:
                accept(res[0])

    if LP_ENABLE and n <= 400 and time_left() > 2.0:
        try:
            for f in range(3):
                if time_left() < 1.50:
                    break
                seed = orientation_field_seed(
                    n, max(1.0, best_side * (1.010 + 0.015 * rng.random())),
                    rng, f)
                res = lp_compact(seed, n, rng, randomize=0.35, max_outer=2)
                if res is not None:
                    accept(res[0])
                else:
                    target = best_side * (0.985 + 0.010 * rng.random())
                    cand = shrink_relax(seed, target, rng,
                                        max_iter=(70 if n < 360 else 42),
                                        heat=0.004 if (f % 2) == 0 else 0.0)
                    if cand is not None:
                        accept(cand)
        except Exception:
            pass

    attempt = 0
    fracs = [0.06, 0.12, 0.20, 0.28, 0.36, 0.44, 0.52,
             0.62, 0.72, 0.82, 0.90]
    energy_budget = 4 if n <= 320 else 2 if n <= 520 else 1 if n <= 750 else 0
    energy_done = 0
    while time_left() > 0.70 and attempt < 240:
        attempt += 1
        if (attempt % 13 == 4 and LP_ENABLE and n <= 420 and
                time_left() > 1.30):
            try:
                greedy_angle_polish(
                    n, best_layout, rng, accept, stop_margin=0.95,
                    max_calls=(6 if n <= 120 else
                               4 if n <= 220 else 2))
            except Exception:
                pass

        if (energy_done < energy_budget and attempt % 6 == 0 and
                time_left() > 1.50):
            energy_done += 1
            try:
                target_e = max(math.sqrt(n) * 1.0005,
                               best_side * (0.991 + 0.006 * rng.random()))
                if rng.random() < 0.55:
                    base_e = (perturb_layout(best_layout, rng,
                                             0.010 + 0.035 * rng.random())
                              if attempt % 2 == 0 else best_layout)
                    cand_e = direct_repair_attempt(
                        n, base_e, rng, target_e,
                        penalty=90.0 + 60.0 * rng.random(),
                        maxiter=90 if n <= 200 else 70)
                else:
                    cand_e = lbfgs_repair_attempt(
                        n, best_layout, target_e, rng,
                        maxiter=80 if n <= 200 else 60)
                if cand_e is not None:
                    accept(cand_e)
            except Exception:
                pass

        low = math.sqrt(n) * 1.0001
        gap_total = max(0.0, best_side - low)
        target = best_side - gap_total * fracs[attempt % len(fracs)]
        if target <= low:
            target = low + 1e-7
        if target >= best_side - 1e-10:
            target = best_side * 0.9998

        new_base = 0
        if attempt % 13 == 5:
            base = orientation_field_seed(
                n, max(1.0, best_side * (1.005 + 0.018 * rng.random())),
                rng, (attempt // 13) % 5)
            new_base = 1
        elif attempt % 17 == 8:
            base = morph_orientation_field(
                best_layout, rng, (attempt // 17) % 5,
                strength=0.18 + 0.32 * rng.random())
            new_base = 2
        elif attempt % 7 == 3:
            base = morph_orientation_field(
                best_layout, rng, (attempt // 7) % 5,
                strength=0.25 + 0.25 * rng.random())
            new_base = 2
        elif attempt % 9 == 0:
            base = (random_orientation_seed(n, best_side, rng)
                    if attempt % 18 == 0 else
                    row_pattern_seed(n, best_side, rng))
        elif attempt % 3 == 0:
            base = perturb_layout(best_layout, rng,
                                  0.06 + 0.08 * rng.random())
        else:
            base = best_layout.copy()

        if new_base and LP_ENABLE and n <= 520 and time_left() > 1.0:
            try:
                res0 = lp_compact(base, n, rng, randomize=0.30,
                                  max_outer=2)
                if res0 is not None:
                    cand0 = center_layout(wrap_angles(res0[0]))
                    if is_overlap_free(cand0, tol=5e-7):
                        sd0 = layout_side(cand0)
                        if sd0 < best_side - 1e-8:
                            accept(cand0)
                        base = cand0
            except Exception:
                pass

        heat = 0.006 if (attempt % 2) == 0 else 0.0
        iters = 100 if n <= 250 else 72 if n <= 800 else 48
        cand = shrink_relax(base, target, rng, max_iter=iters, heat=heat)
        if cand is not None and is_overlap_free(cand, tol=5e-7):
            if layout_side(cand) < best_side - 1e-8:
                accept(cand)
            if LP_ENABLE and time_left() > 0.85:
                res = lp_compact(cand, n, rng, randomize=0.25, max_outer=2)
                if res is not None:
                    accept(res[0])
        elif cand is None and n <= 800 and time_left() > 1.0 and attempt % 3 == 0:
            try:
                f2, s2 = neighbor_pairs(base, radius=OPT_RADIUS,
                                        max_pairs=60000)
                if len(f2):
                    pbd = pbd_repair(base, target, n, f2, s2, rng,
                                     iters=(100 if n <= 300 else 70))
                    if pbd is not None:
                        pcand = center_layout(wrap_angles(pbd[0]))
                        if is_overlap_free(pcand, tol=5e-7):
                            if layout_side(pcand) < best_side - 1e-8:
                                accept(pcand)
                            if LP_ENABLE and time_left() > 0.85:
                                res = lp_compact(pcand, n, rng,
                                                 randomize=0.25,
                                                 max_outer=2)
                                if res is not None:
                                    accept(res[0])
            except Exception:
                pass

        if attempt % 4 == 0 and LP_ENABLE and time_left() > 1.0 and n <= 600:
            res = lp_compact(perturb_layout(best_layout, rng, 0.12),
                             n, rng, randomize=0.5, max_outer=2)
            if res is not None:
                accept(res[0])
        if attempt % 5 == 0 and LP_ENABLE and time_left() > 1.0 and n <= 520:
            try:
                seed = orientation_field_seed(
                    n, max(1.0, best_side * (1.01 + 0.02 * rng.random())),
                    rng, (attempt // 5) % 5)
                res = lp_compact(seed, n, rng, randomize=0.45, max_outer=2)
                if res is not None:
                    accept(res[0])
            except Exception:
                pass
        if time_left() < 0.55:
            break

    try:
        if time_left() > 0.40:
            rot = best_global_rotation(
                best_layout, coarse=128 if n <= 300 else 64,
                fine=32 if n <= 300 else 16)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception:
        pass

    if LP_ENABLE and time_left() > 0.65:
        res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=2)
        if res is not None:
            accept(res[0])

    final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    res = certify_candidate(n, final)
    if res is None:
        res = certify_candidate(n, best_layout)
    final = center_layout(grid_layout(n)) if res is None else center_layout(res[0])
    write_output(n, final)


if __name__ == "__main__":
    main()
