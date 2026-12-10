import json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree
from evaluator import evaluate_layout

ROOT = Path(__file__).resolve().parents[1]
INCUMBENTS = Path(__file__).with_name("incumbents.json")
BLOCKS_FILE = Path(__file__).with_name("blocks.json")
RESULT = Path(__file__).with_name("result.json")

TIME_LIMIT = 7.7
START_TIME = time.time()
EXTRA_BLOCKS = {}
SMALL_CACHE = {}

LOCAL_N_MAX = 360
CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


def bounds(arr):
    xy = arr[:, :2]
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (
        float(np.min(xy[:, 0] - h)), float(np.max(xy[:, 0] + h)),
        float(np.min(xy[:, 1] - h)), float(np.max(xy[:, 1] + h)),
    )


def layout_side(layout):
    arr = np.asarray(layout, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) == 0:
        return 0.0
    minx, maxx, miny, maxy = bounds(arr)
    return float(max(maxx - minx, maxy - miny))


def center_layout(layout):
    arr = np.asarray(layout, dtype=float).copy()
    if arr.ndim != 2 or len(arr) == 0:
        return arr
    minx, maxx, miny, maxy = bounds(arr)
    arr[:, 0] -= 0.5 * (minx + maxx)
    arr[:, 1] -= 0.5 * (miny + maxy)
    return arr


def wrap_angles(layout):
    arr = np.asarray(layout, dtype=float).copy()
    if len(arr):
        arr[:, 2] = (arr[:, 2] + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0
    return arr


def rotate_layout(layout, angle):
    arr = np.asarray(layout, dtype=float).copy()
    if len(arr) and abs(angle) > 1e-15:
        c = math.cos(angle)
        s = math.sin(angle)
        x = arr[:, 0].copy()
        y = arr[:, 1].copy()
        arr[:, 0] = c * x - s * y
        arr[:, 1] = s * x + c * y
        arr[:, 2] += angle
    return wrap_angles(center_layout(arr))


def rotated_side(arr, angle):
    c = math.cos(angle)
    s = math.sin(angle)
    xr = c * arr[:, 0] - s * arr[:, 1]
    yr = s * arr[:, 0] + c * arr[:, 1]
    th = arr[:, 2] + angle
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return float(max(
        np.max(xr + h) - np.min(xr - h),
        np.max(yr + h) - np.min(yr - h),
    ))


def best_global_rotation(layout, coarse=96, fine=24):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    minima = []
    for idx in range(cnum):
        if sides[idx] <= sides[(idx - 1) % cnum] + 1e-12 and sides[idx] <= sides[(idx + 1) % cnum] + 1e-12:
            minima.append(idx)
    minima = sorted(minima or [int(order[0])], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle = float(angles[int(order[0])])
    best_side = float(sides[int(order[0])])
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
    for a in np.linspace(best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True):
        s = rotated_side(arr, float(a))
        if s < best_side - 1e-13:
            best_side, best_angle = s, float(a)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
    return center_layout(arr)


def neighbor_pairs(layout, radius=OPT_RADIUS, max_pairs=40000):
    arr = np.asarray(layout, dtype=float)
    n = len(arr)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 24:
        return np.triu_indices(n, 1)
    try:
        tree = cKDTree(np.ascontiguousarray(arr[:, :2]))
        pairs = tree.query_pairs(r=float(radius), output_type="ndarray")
    except Exception:
        return np.array([], dtype=int), np.array([], dtype=int)
    if pairs is None or len(pairs) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = arr[pairs[:, 0], :2] - arr[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        keep = np.argsort(dd)[:max_pairs]
        pairs = pairs[keep]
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
    arr = np.asarray(layout, dtype=float)
    if len(arr) <= 1 or len(first) == 0:
        return -1.0
    th = arr[:, 2]
    sep = _pair_terms(arr[:, 0], arr[:, 1], np.cos(th), np.sin(th), first, second)[-1]
    return float(np.max(np.min(sep, axis=1)))


def is_overlap_free(layout, radius=CHECK_RADIUS, tol=1e-7):
    arr = np.asarray(layout, dtype=float)
    n = len(arr)
    if n <= 1:
        return True
    f, s = neighbor_pairs(arr, radius=radius, max_pairs=90000)
    if len(f) == 0:
        return True
    return bool(max_overlap(arr, f, s) <= tol)


def perturb_layout(layout, rng, pos_sigma, ang_sigma, rotate_prob=0.0):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    arr[:, :2] += rng.normal(0.0, pos_sigma, (n, 2))
    arr[:, 2] += rng.normal(0.0, ang_sigma, n)
    if rotate_prob > 0.0 and n:
        mask = rng.random(n) < rotate_prob
        if np.any(mask):
            arr[mask, 2] += rng.choice([-np.pi / 2.0, -np.pi / 4.0, np.pi / 4.0, np.pi / 2.0],
                                       size=int(np.sum(mask)))
    return wrap_angles(center_layout(arr))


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
        axes, delta, _, _, _, _, _, _, dot_d, sep = _pair_terms(arr[:, 0], arr[:, 1], c, s, first, second)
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
    if max_overlap(arr, first, second) <= 2e-8:
        arr = center_layout(arr)
        side = layout_side(arr)
        if side <= target_side + 1e-6:
            return arr, side
    return None


def _add_overlap_grad(gx, gy, gth, x, y, cos, sin, first, second, penalty, energy):
    axes, delta, dui, dvi, duj, dvj, _, _, dot_d, sep = _pair_terms(x, y, cos, sin, first, second)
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
        np.add.at(gth, second[ii], cf * 0.5 * (np.sign(duj_i) * dvj_i - np.sign(dvj_i) * duj_i))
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
        np.add.at(gth, first[jj], cf * 0.5 * (np.sign(du_i) * dv_i - np.sign(dv_i) * du_i))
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
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s, first, second, 1.0, energy)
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
            energy_grad, x0, args=(n, first, second, half), method="L-BFGS-B", jac=True,
            bounds=[(-half, half), (-half, half), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-10, "maxls": 35, "maxcor": 20},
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
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s, first, second, penalty, energy)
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
            direct_energy_grad, x0, args=(n, first, second, float(penalty)),
            method="L-BFGS-B", jac=True,
            bounds=[(-limit, limit), (-limit, limit), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10, "maxls": 40, "maxcor": 20},
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def get_cached(m, layouts):
    key = str(m)
    for pool in (layouts, EXTRA_BLOCKS):
        if key in pool and isinstance(pool[key], (list, np.ndarray)) and len(pool[key]) == m:
            try:
                arr = np.asarray(pool[key], dtype=float)
            except Exception:
                continue
            if arr.ndim == 2 and arr.shape[1] == 3 and np.all(np.isfinite(arr)):
                return center_layout(wrap_angles(arr))
    try:
        mi = int(m)
        if mi in SMALL_CACHE:
            arr = np.asarray(SMALL_CACHE[mi], dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == mi and np.all(np.isfinite(arr)):
                return center_layout(wrap_angles(arr))
    except Exception:
        pass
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
        blk = best_global_rotation(wrap_angles(center_layout(blk)), coarse=40, fine=12)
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


def build_composition_seeds(n, layouts, rng, deadline, budget=56, allow_compose=True):
    seeds = []
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or k < 3 or n > 1800:
        return seeds
    if allow_compose:
        b_candidates = []
        for b in range(k - 1, max(1, k - 7), -1):
            b_candidates.append(b)
        for b in (2, 3, 4, 5, 6, 7, 8):
            if b < k:
                b_candidates.append(b)
        seen_b = set()
        stop = False
        for b in b_candidates:
            if stop:
                break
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
                            stop = True
                            break
                        if time_left() < 2.0 or time.time() > deadline:
                            stop = True
                            break
                        cand = compose_corner(n, b, blk, corner=corner, mirror_x=mx, mirror_y=my)
                        if cand is not None and len(cand) == n and np.all(np.isfinite(cand)):
                            seeds.append(cand)
                            budget -= 1
                    if stop:
                        break
                if stop:
                    break
    base = get_cached(n - 1, layouts) if n > 1 else None
    if base is not None and len(base) == n - 1 and budget > 0:
        arr = center_layout(base)
        minx, maxx, miny, maxy = bounds(arr)
        for kk in range(8):
            if time_left() < 2.0:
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
            theta = float(rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0])) + rng.normal(0.0, 0.02)
            cand = np.vstack([arr, [x, y, theta]])
            seeds.append(wrap_angles(center_layout(cand)))
    return seeds


def sym_spec(n):
    if n % 4 == 1:
        return "c4", (n - 1) // 4, 1
    if n % 4 == 0:
        return "c4", n // 4, 0
    return "c2", n // 2, n % 2


def _expand_raw(z, n, kind, m, c):
    arr = np.zeros((n, 3), dtype=float)
    pos = 0
    if c:
        arr[0, 2] = float(z[3 * m])
        pos = 1
    if kind == "c4":
        for k in range(m):
            x, y, th = float(z[3 * k]), float(z[3 * k + 1]), float(z[3 * k + 2])
            arr[pos] = [x, y, th]
            arr[pos + 1] = [-y, x, th]
            arr[pos + 2] = [-x, -y, th]
            arr[pos + 3] = [y, -x, th]
            pos += 4
    else:
        for k in range(m):
            x, y, th = float(z[3 * k]), float(z[3 * k + 1]), float(z[3 * k + 2])
            arr[pos] = [x, y, th]
            arr[pos + 1] = [-x, -y, th]
            pos += 2
    return arr


def make_sym_layout(z, n, kind, m, c):
    return center_layout(wrap_angles(_expand_raw(z, n, kind, m, c)))


def sym_energy_grad(z, n, kind, m, c, half_side, first, second):
    arr = _expand_raw(z, n, kind, m, c)
    energy, grad = energy_grad(arr.ravel().copy(), n, first, second, half_side)
    g = np.asarray(grad, dtype=float).reshape(n, 3)
    gz = np.zeros_like(z)
    pos = 0
    if c:
        gz[3 * m] = g[0, 2]
        pos = 1
    if kind == "c4":
        for k in range(m):
            g0, g1, g2, g3 = g[pos + 4 * k:pos + 4 * k + 4]
            gz[3 * k] = g0[0] + g1[1] - g2[0] - g3[1]
            gz[3 * k + 1] = g0[1] - g1[0] - g2[1] + g3[0]
            gz[3 * k + 2] = g0[2] + g1[2] + g2[2] + g3[2]
    else:
        for k in range(m):
            g0, g1 = g[pos + 2 * k], g[pos + 2 * k + 1]
            gz[3 * k] = g0[0] - g1[0]
            gz[3 * k + 1] = g0[1] - g1[1]
            gz[3 * k + 2] = g0[2] + g1[2]
    return float(energy), gz


def init_sym(n, kind, m, c, target, rng):
    z = np.zeros(3 * m + (1 if c else 0), dtype=float)
    if c:
        z[-1] = float(rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0]))
    if m <= 0:
        return z
    if kind == "c4":
        half_target = max(1.0, 0.5 * target)
        cols = max(1, int(math.ceil(math.sqrt(m))))
        rows = max(1, int(math.ceil(m / cols)))
        for k in range(m):
            col, row = k % cols, k // cols
            x = (col + 0.5) * half_target / cols + rng.normal(0.0, 0.06)
            y = (row + 0.5) * half_target / rows + rng.normal(0.0, 0.06)
            th = float(rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0])) + rng.normal(0.0, 0.025)
            z[3 * k] = max(0.06, x)
            z[3 * k + 1] = max(0.06, y)
            z[3 * k + 2] = th
    else:
        cols = max(1, int(math.ceil(math.sqrt(2 * m))))
        rows = max(1, int(math.ceil(m / cols)))
        for k in range(m):
            col, row = k % cols, k // cols
            x = ((col + 0.5) / cols - 0.5) * target + rng.normal(0.0, 0.08)
            y = (row + 0.5) * (0.5 * target) / rows + rng.normal(0.0, 0.08)
            th = float(rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0])) + rng.normal(0.0, 0.025)
            z[3 * k] = x
            z[3 * k + 1] = max(0.06, y)
            z[3 * k + 2] = th
    return z


def optimize_sym(z0, n, kind, m, c, half_side, first, second, limit, maxiter=60):
    bounds_list = [(-limit, limit), (-limit, limit), (-np.pi / 4.0, np.pi / 4.0)] * m
    if c:
        bounds_list.append((-np.pi / 4.0, np.pi / 4.0))
    try:
        res = minimize(
            sym_energy_grad, np.asarray(z0, dtype=float),
            args=(n, kind, m, c, half_side, first, second),
            method="L-BFGS-B", jac=True, bounds=bounds_list,
            options={"maxiter": int(maxiter), "ftol": 1e-13, "gtol": 1e-8, "maxls": 30, "maxcor": 20},
        )
        return np.asarray(res.x, dtype=float)
    except Exception:
        return np.asarray(z0, dtype=float)


def symmetry_search(n, best_layout, best_side, rng, deadline):
    if n < 4 or n > 132 or time_left() < 2.0:
        return None
    kind, m, c = sym_spec(n)
    if m <= 0:
        return None
    first, second = np.triu_indices(n, 1)
    limit = max(3.0, 0.8 * best_side + 1.0)
    attempts = 7 if n <= 28 else 5 if n <= 60 else 3 if n <= 100 else 2
    best_cand = None
    best_s = float(best_side)
    for att in range(attempts):
        if time_left() < 1.35 or time.time() > deadline:
            break
        target = float(best_side) * (1.0 - (0.006 + 0.008 * ((att % 3) + 1)))
        if target <= 0.5:
            target = 0.995 * best_side
        z0 = init_sym(n, kind, m, c, target, rng)
        zopt = optimize_sym(z0, n, kind, m, c, 0.5 * target, first, second,
                            limit, maxiter=70 if att == 0 else 52)
        arr = make_sym_layout(zopt, n, kind, m, c)
        try:
            if time_left() > 1.6:
                rot = best_global_rotation(arr, coarse=36, fine=10)
                if layout_side(rot) < layout_side(arr):
                    arr = rot
        except Exception:
            pass
        if is_overlap_free(arr):
            s_arr = layout_side(arr)
            if s_arr < best_s - 1e-12:
                best_cand, best_s = arr, s_arr
        for tgt in (target, min(best_s * 0.998, layout_side(arr) * 0.999)):
            if time_left() < 1.2:
                break
            f, s2 = neighbor_pairs(arr, radius=OPT_RADIUS)
            rep = pbd_repair(arr, tgt, n, f, s2, rng, iters=105)
            if rep is not None:
                cand = center_layout(rep[0])
                if is_overlap_free(cand):
                    sc = layout_side(cand)
                    if sc < best_s - 1e-12:
                        best_cand, best_s = cand, sc
        if time_left() > 1.3:
            f, s2 = neighbor_pairs(arr, radius=OPT_RADIUS)
            out, s3, ov = direct_relax(arr, n, f, s2, penalty=120.0, maxiter=80)
            if ov <= 1e-8 and is_overlap_free(out):
                sc = layout_side(out)
                if sc < best_s - 1e-12:
                    best_cand, best_s = out, sc
    return best_cand


def random_layout_target(n, target, rng):
    arr = np.zeros((n, 3), dtype=float)
    if n <= 0:
        return arr
    half = 0.5 * float(max(target, 1.0))
    theta = rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0, np.pi / 2.0], size=n)
    theta = theta + rng.normal(0.0, 0.055, n)
    h = 0.5 * (np.abs(np.cos(theta)) + np.abs(np.sin(theta)))
    lo = -half + h
    hi = half - h
    bad = lo > hi
    if np.any(bad):
        mid = 0.5 * (lo[bad] + hi[bad])
        lo[bad] = mid
        hi[bad] = mid
    arr[:, 0] = rng.uniform(lo, hi)
    arr[:, 1] = rng.uniform(lo, hi)
    arr[:, 2] = theta
    return wrap_angles(center_layout(arr))


def symmetry_search_v2(n, best_layout, best_side, rng, deadline, max_total=8):
    if n < 3 or n > 240 or time_left() < 0.8:
        return center_layout(np.asarray(best_layout, dtype=float)), float(best_side)
    kind, m, c = sym_spec(n)
    if m <= 0:
        return center_layout(np.asarray(best_layout, dtype=float)), float(best_side)
    if n <= 150:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(best_layout, radius=3.25, max_pairs=80000)
    if n > 1 and len(first) == 0:
        first, second = np.triu_indices(n, 1)
    lower = math.sqrt(max(1.0, n))
    best_cand = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_s = float(best_side)
    limit = max(3.0, 0.78 * best_s + 1.0)
    span = max(1e-7, best_s - lower)
    fractions = [0.02, 0.07, 0.14, 0.24, 0.38, 0.55, 0.74, 0.90]
    targets = []
    for f in fractions:
        t = lower + span * f
        if lower * 0.9995 <= t < best_s * 0.999:
            targets.append(float(t))
    targets = sorted(set(round(t, 12) for t in targets))
    it = 0
    while it < int(max_total) and time.time() < deadline and time_left() > 0.75:
        if it < len(targets):
            target = targets[it]
        else:
            target = lower + span * (0.04 + 0.92 * rng.random())
        it += 1
        target = max(lower * 1.0002, min(float(target), best_s * 0.998))
        if target <= 0.0:
            continue
        z0 = init_sym(n, kind, m, c, target, rng)
        maxiter = 90 if n <= 50 else 75 if n <= 110 else 58
        zopt = optimize_sym(z0, n, kind, m, c, 0.5 * target, first, second, limit, maxiter=maxiter)
        arr = make_sym_layout(zopt, n, kind, m, c)
        if is_overlap_free(arr):
            s = layout_side(arr)
            if s < best_s - 1e-12:
                best_cand, best_s = arr, s
        f, sn = neighbor_pairs(arr, radius=OPT_RADIUS)
        for tgt in (target, max(lower * 1.0002, min(best_s * 0.9965, target))):
            if time.time() > deadline or time_left() < 0.7:
                break
            rep = pbd_repair(arr, tgt, n, f, sn, rng, iters=95)
            if rep is not None and is_overlap_free(rep[0]):
                s = layout_side(rep[0])
                if s < best_s - 1e-12:
                    best_cand, best_s = center_layout(rep[0]), s
        if time.time() < deadline and time_left() > 0.9:
            out, sout, ov = direct_relax(arr, n, f, sn, penalty=105.0, maxiter=82)
            if ov <= 1e-8 and is_overlap_free(out):
                s = layout_side(out)
                if s < best_s - 1e-12:
                    best_cand, best_s = center_layout(out), s
    return best_cand, best_s


def optimize_small(m, base, rng, deadline, depth=0):
    m = int(m)
    if m <= 0:
        return None, float("inf")
    key = m
    if key in SMALL_CACHE:
        cached = center_layout(SMALL_CACHE[key])
        if base is not None and len(base) == m and np.all(np.isfinite(base)):
            b = center_layout(wrap_angles(np.asarray(base, dtype=float)))
            if layout_side(b) < layout_side(cached) - 1e-12:
                cached = b
                SMALL_CACHE[key] = cached
        return cached.copy(), layout_side(cached)
    if base is not None:
        try:
            arr0 = np.asarray(base, dtype=float)
        except Exception:
            arr0 = None
    else:
        arr0 = None
    if arr0 is not None and arr0.ndim == 2 and arr0.shape[1] == 3 and len(arr0) == m and np.all(np.isfinite(arr0)):
        best = center_layout(wrap_angles(arr0))
    else:
        best = center_layout(grid_layout(m))
    best_side = layout_side(best)
    if m <= 1 or depth > 2 or time.time() >= deadline or time_left() < 0.5:
        SMALL_CACHE[key] = center_layout(best)
        return SMALL_CACHE[key].copy(), best_side

    try:
        max_total = 8 if m <= 32 else 5 if m <= 80 else 3
        best, best_side = symmetry_search_v2(m, best, best_side, rng, deadline, max_total=max_total)
    except Exception:
        pass

    k = math.isqrt(m)
    r = m - k * k
    if depth < 2 and r > 0 and r <= 8 and k >= 3 and time.time() < deadline and time_left() > 0.8:
        for b in range(2, min(k - 1, 5) + 1):
            sub_m = b * b + r
            if sub_m <= 1 or sub_m >= m:
                continue
            if time.time() >= deadline or time_left() < 0.65:
                break
            if sub_m in SMALL_CACHE:
                blk = SMALL_CACHE[sub_m]
            else:
                sub_dead = min(deadline, time.time() + max(0.035, (deadline - time.time()) * 0.42))
                blk, _ = optimize_small(sub_m, grid_layout(sub_m), rng, sub_dead, depth + 1)
            if blk is None or len(blk) != sub_m:
                continue
            cand = compose_corner(m, b, blk, corner=0)
            if cand is None or len(cand) != m or not np.all(np.isfinite(cand)):
                continue
            if not is_overlap_free(cand):
                continue
            s = layout_side(cand)
            if s < best_side - 1e-12:
                best, best_side = center_layout(cand), s

    if m > 1 and time.time() < deadline and time_left() > 0.55:
        first, second = np.triu_indices(m, 1)
        lower = math.sqrt(m)
        attempts = 0
        while time.time() < deadline and attempts < 18 and time_left() > 0.55:
            attempts += 1
            span = max(1e-7, best_side - lower)
            target = lower + span * (0.035 + 0.94 * rng.random())
            target = max(lower * 1.0002, min(target, best_side * 0.998))
            mode = attempts % 5
            if mode == 0:
                seed = random_layout_target(m, target, rng)
            elif mode == 1:
                seed = perturb_layout(best, rng, 0.045, 0.095)
            elif mode == 2:
                seed = perturb_layout(grid_layout(m), rng, 0.035, 0.14)
            elif mode == 3:
                kind, mm, c = sym_spec(m)
                z = init_sym(m, kind, mm, c, target, rng)
                seed = make_sym_layout(z, m, kind, mm, c)
            else:
                seed = rotate_layout(best, float(rng.normal(0.0, 0.22)))
            try:
                rel, _ = relax_energy(seed, target, m, first, second, maxiter=105)
                if is_overlap_free(rel):
                    s = layout_side(rel)
                    if s < best_side - 1e-12:
                        best, best_side = center_layout(rel), s
            except Exception:
                pass
            try:
                rep = pbd_repair(seed, target, m, first, second, rng, iters=120)
                if rep is not None:
                    cand = center_layout(rep[0])
                    if is_overlap_free(cand):
                        s = layout_side(cand)
                        if s < best_side - 1e-12:
                            best, best_side = cand, s
            except Exception:
                pass
            try:
                out, sout, ov = direct_relax(seed, m, first, second, penalty=90.0, maxiter=85)
                if ov <= 1e-8 and is_overlap_free(out):
                    s = layout_side(out)
                    if s < best_side - 1e-12:
                        best, best_side = center_layout(out), s
            except Exception:
                pass

    SMALL_CACHE[key] = center_layout(best)
    return SMALL_CACHE[key].copy(), layout_side(SMALL_CACHE[key])


def excess_search(n, layouts, rng, deadline, init_layout, init_side):
    k = math.isqrt(n)
    r = n - k * k
    best = center_layout(np.asarray(init_layout, dtype=float)).copy()
    best_side = float(init_side)
    if r < 1 or r > 12 or k < 3:
        return best, best_side

    def obtain_block(m, b, base_hint, budget):
        blk = get_cached(m, layouts)
        if blk is None and base_hint is not None:
            try:
                arr = np.asarray(base_hint, dtype=float)
                if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
                    blk = center_layout(wrap_angles(arr))
            except Exception:
                pass
        need = blk is None
        if blk is not None:
            try:
                if layout_side(blk) > math.sqrt(float(m)) + 0.10 and m <= 90:
                    need = True
            except Exception:
                need = True
        if need and budget > 0.02 and time.time() < deadline and time_left() > 1.35:
            sub_dead = min(deadline, time.time() + float(budget))
            if sub_dead > time.time() + 0.015:
                base = blk if blk is not None else grid_layout(m)
                try:
                    cand_blk, _ = optimize_small(m, base, rng, sub_dead, 0)
                except Exception:
                    cand_blk = None
                if cand_blk is not None and len(cand_blk) == m and np.all(np.isfinite(cand_blk)):
                    cand_blk = center_layout(wrap_angles(np.asarray(cand_blk, dtype=float)))
                    if blk is None or layout_side(cand_blk) < layout_side(blk) - 1e-12:
                        blk = cand_blk
                        SMALL_CACHE[int(m)] = center_layout(blk)
        return blk

    candidates = []
    seen_b = set()

    for b in range(k - 1, 1, -1):
        m = b * b + r
        if m <= 1 or m >= n:
            continue
        blk = get_cached(m, layouts)
        if blk is not None and len(blk) == m:
            pred = (k - b) + layout_side(blk)
            if pred < best_side + 0.60:
                candidates.append((pred, b, m, blk))
                seen_b.add(b)

    for b in (3, 4, 2, 5, 6, 7, 8, 9, 10):
        if b >= k:
            continue
        m = b * b + r
        if m <= 1 or m >= n:
            continue
        if b in seen_b:
            continue
        pred = (k - b) + max(1.0, math.sqrt(float(m)) + 0.22)
        candidates.append((pred, b, m, None))
        seen_b.add(b)

    for b in range(11, min(k - 1, 14) + 1):
        m = b * b + r
        if m <= 1 or m >= n:
            continue
        blk = get_cached(m, layouts)
        if blk is not None and len(blk) == m:
            pred = (k - b) + layout_side(blk)
            if pred < best_side + 0.55:
                candidates.append((pred, b, m, blk))
                seen_b.add(b)

    def cand_key(item):
        pred, b, m, blk = item
        if b == 3:
            return (0, pred)
        if b == 4:
            return (1, pred)
        if b == 2:
            return (2, pred)
        if b <= 6:
            return (3, pred)
        return (4, pred)

    candidates.sort(key=cand_key)

    inspected = 0
    compacted = 0
    for pred, b, m, blk in candidates:
        if inspected >= 18:
            break
        inspected += 1
        if time.time() > deadline or time_left() < 1.35:
            break

        budget = 0.85 if b <= 3 else 0.70 if b == 4 else 0.50 if b <= 6 else 0.32
        remaining = max(0.0, deadline - time.time())
        budget = min(budget, max(0.0, remaining * 0.62))
        blk = obtain_block(m, b, blk, budget)
        if blk is None or len(blk) != m or not np.all(np.isfinite(blk)):
            continue

        variants = [blk]
        try:
            s0 = layout_side(blk)
            if time_left() > 1.55 and b <= 6:
                rot = best_global_rotation(blk, coarse=36, fine=10)
                if layout_side(rot) < s0 - 1e-12:
                    variants.append(rot)
        except Exception:
            pass

        for vblk in variants:
            for corner in (0, 1, 2, 3):
                if time.time() > deadline or time_left() < 1.30:
                    break
                cand = compose_corner(n, b, vblk, corner=corner)
                if cand is None or len(cand) != n or not np.all(np.isfinite(cand)):
                    continue
                if not is_overlap_free(cand):
                    continue
                s = layout_side(cand)

                if (compacted < 7 and time_left() > 1.55 and
                        (s < best_side + 0.10 or s < best_side * 1.015)):
                    try:
                        pf, ps = neighbor_pairs(cand, radius=OPT_RADIUS)
                        cur = cand
                        cur_s = s
                        for shrink in (0.0018, 0.005, 0.011):
                            if time.time() > deadline or time_left() < 1.45:
                                break
                            tgt = cur_s * (1.0 - shrink)
                            if tgt <= 0.0:
                                continue
                            rep = pbd_repair(cur, tgt, n, pf, ps, rng, iters=68)
                            if rep is None:
                                continue
                            c2 = center_layout(rep[0])
                            if not is_overlap_free(c2):
                                continue
                            s2v = layout_side(c2)
                            if s2v < cur_s - 1e-12:
                                cur, cur_s = c2, s2v
                                pf, ps = neighbor_pairs(cur, radius=OPT_RADIUS)
                        if time_left() > 1.60 and cur_s < best_side + 0.08:
                            out, sout, ov = direct_relax(cur, n, pf, ps, penalty=120.0, maxiter=64)
                            if ov <= 1e-8 and is_overlap_free(out):
                                s2v = layout_side(out)
                                if s2v < cur_s - 1e-12:
                                    cur, cur_s = center_layout(out), s2v
                        if cur_s < s - 1e-12:
                            cand, s = cur, cur_s
                    except Exception:
                        pass
                    compacted += 1

                if s < best_side - 1e-12:
                    if time_left() > 1.20:
                        try:
                            crot = best_global_rotation(cand, coarse=54, fine=14)
                            if is_overlap_free(crot) and layout_side(crot) < s:
                                cand = crot
                                s = layout_side(cand)
                        except Exception:
                            pass
                    if s < best_side - 1e-12:
                        best = center_layout(cand)
                        best_side = s

    return best, best_side


def rigid_cluster_move(layout, rng, first, second):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    if n < 3:
        return perturb_layout(arr, rng, 0.006, 0.025)
    adj = [[] for _ in range(n)]
    for a, b in zip(first, second):
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    target_size = int(rng.integers(2, max(3, min(n, n // 2 + 2))))
    seed = int(rng.integers(n))
    cluster = [seed]
    seen = {seed}
    q = [seed]
    while q and len(cluster) < target_size:
        i = q.pop(0)
        neigh = adj[i]
        if not neigh:
            continue
        order = rng.permutation(len(neigh))
        for oi in order:
            j = neigh[int(oi)]
            if j not in seen:
                seen.add(j)
                cluster.append(j)
                q.append(j)
                if len(cluster) >= target_size:
                    break
    if len(cluster) < 2:
        return perturb_layout(arr, rng, 0.008, 0.03)
    idx = np.asarray(cluster, dtype=int)
    ang = float(rng.choice([-np.pi / 2.0, -np.pi / 4.0, np.pi / 4.0, np.pi / 2.0]))
    if rng.random() < 0.25:
        ang *= 0.5
    center = np.mean(arr[idx, :2], axis=0)
    cc, ss = math.cos(ang), math.sin(ang)
    rel = arr[idx, :2] - center
    arr[idx, 0] = center[0] + cc * rel[:, 0] - ss * rel[:, 1]
    arr[idx, 1] = center[1] + ss * rel[:, 0] + cc * rel[:, 1]
    arr[idx, 2] += ang
    shift = rng.normal(0.0, 0.04 + 0.06 / math.sqrt(n), 2)
    arr[idx, :2] += shift
    return wrap_angles(center_layout(arr))


def strip_reflow_candidate(layout, side, n, rng, axis=None, sign=None,
                           band_frac=0.18, target_scale=0.997):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if n <= 2 or len(arr) != n or side <= 1e-12:
        return wrap_angles(arr)
    minx, maxx, miny, maxy = bounds(arr)
    width = maxx - minx
    height = maxy - miny
    if axis is None:
        axis = 0 if width >= height else 1
        if rng.random() < 0.22:
            axis = 1 - axis
    axis = int(axis) % 2
    if sign is None:
        sign = 1 if rng.random() < 0.5 else -1
    sign = 1 if float(sign) >= 0.0 else -1
    th = arr[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    if axis == 0:
        dist = (maxx - (arr[:, 0] + h)) if sign > 0 else ((arr[:, 0] - h) - minx)
        tang = arr[:, 1].copy()
    else:
        dist = (maxy - (arr[:, 1] + h)) if sign > 0 else ((arr[:, 1] - h) - miny)
        tang = arr[:, 0].copy()
    band = max(0.30, float(band_frac) * max(1.0, float(side)))
    sel = np.where(dist < band)[0]
    max_sel = max(2, int(0.55 * n))
    if len(sel) < 2 or len(sel) > max_sel:
        order = np.argsort(dist)
        take = min(n, max(2, int(0.16 * n) + 2)) if len(sel) < 2 else max_sel
        sel = order[:take]
    sel = np.asarray(sel, dtype=int)
    if len(sel) < 2:
        return wrap_angles(arr)
    sel = sel[np.argsort(tang[sel])]
    ksel = int(len(sel))
    half = 0.5 * max(1.0, float(side) * float(target_scale))
    patterns = np.array([0.0, np.pi / 4.0, -np.pi / 4.0], dtype=float)
    start = int(rng.integers(0, len(patterns)))
    new_th = np.array([patterns[(start + i % len(patterns))] for i in range(ksel)], dtype=float)
    new_th += rng.normal(0.0, 0.018, ksel)
    nh = 0.5 * (np.abs(np.cos(new_th)) + np.abs(np.sin(new_th)))
    valid = nh <= half * 0.995
    if not np.all(valid):
        new_th[~valid] = 0.0
        nh[~valid] = 0.5
    lo_t = -half + nh
    hi_t = half - nh
    if np.any(lo_t > hi_t + 1e-12):
        new_th[:] = 0.0
        nh[:] = 0.5
        lo_t = -half + nh
        hi_t = half - nh
    if ksel == 1:
        pos_t = np.array([rng.uniform(-0.25 * half, 0.25 * half)])
    else:
        centers = np.linspace(-0.42 * half, 0.42 * half, ksel)
        pos_t = centers + rng.normal(0.0, 0.008 * max(1.0, float(side)), ksel)
        pos_t = np.clip(pos_t, lo_t, hi_t)
    layer = (np.arange(ksel) % 2).astype(float)
    off = 0.002 + 0.020 * layer
    side_coord = sign * (half - nh - off)
    lo_s = -half + nh
    hi_s = half - nh
    if np.any(lo_s > hi_s + 1e-12):
        side_coord = np.zeros(ksel)
    else:
        side_coord = np.clip(side_coord, lo_s, hi_s)
    side_coord += rng.normal(0.0, 0.003, ksel)
    if axis == 0:
        arr[sel, 0] = side_coord
        arr[sel, 1] = pos_t
    else:
        arr[sel, 1] = side_coord
        arr[sel, 0] = pos_t
    arr[sel, 2] = new_th
    return wrap_angles(center_layout(arr))


def strip_reflow_search(n, layout, side, rng, deadline):
    best = center_layout(np.asarray(layout, dtype=float)).copy()
    best_s = float(side)
    if n <= 2 or best_s <= 1e-12 or time_left() < 0.55:
        return best, best_s
    trials = 5 if n <= 64 else 4 if n <= 160 else 3 if n <= LOCAL_N_MAX else 2
    for trial in range(trials):
        if time.time() >= deadline or time_left() < 0.55:
            break
        axis = trial % 2
        sign = -1 if (trial // 2) % 2 else 1
        band_frac = 0.15 + 0.035 * (trial % 3)
        target_scale = 1.0 - (0.0012 + 0.0018 * (1 + trial % 4))
        target = max(1e-6, best_s * target_scale)
        try:
            start = strip_reflow_candidate(best, best_s, n, rng, axis=axis, sign=sign,
                                           band_frac=band_frac, target_scale=target_scale)
        except Exception:
            continue
        if start is None or len(start) != n or not np.all(np.isfinite(start)):
            continue
        f, s2 = neighbor_pairs(start, radius=OPT_RADIUS, max_pairs=50000)
        cands = []
        try:
            if n <= LOCAL_N_MAX:
                rel, _ = relax_energy(start, target, n, f, s2, maxiter=80 if n <= 120 else 58)
                if rel is not None and len(rel) == n and np.all(np.isfinite(rel)):
                    cands.append(rel)
                fr, sr = neighbor_pairs(rel, radius=OPT_RADIUS, max_pairs=50000)
                rep = pbd_repair(rel, target, n, fr, sr, rng, iters=118)
                if rep is not None:
                    cands.append(rep[0])
                if time_left() > 0.85 and time.time() < deadline:
                    out, _, ov = direct_relax(start, n, f, s2, penalty=112.0,
                                              maxiter=72 if n <= 140 else 52)
                    if ov <= 1e-8 and out is not None and len(out) == n:
                        cands.append(out)
            else:
                rep = pbd_repair(start, target, n, f, s2, rng, iters=70)
                if rep is not None:
                    cands.append(rep[0])
        except Exception:
            pass
        for cand in cands:
            try:
                cc = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
            except Exception:
                continue
            if cc.ndim != 2 or cc.shape[1] != 3 or len(cc) != n or not np.all(np.isfinite(cc)):
                continue
            if not is_overlap_free(cc):
                continue
            sn = layout_side(cc)
            if sn < best_s - 1e-12:
                best, best_s = cc, sn
    return center_layout(best), float(best_s)


def select_cavity_indices(layout, rng, size=None):
    arr = np.asarray(layout, dtype=float)
    n = len(arr)
    if n <= 1:
        return np.arange(n, dtype=int)
    if n == 2:
        return np.arange(2, dtype=int)
    if size is None:
        max_size = min(n - 1, 11)
        size = int(rng.integers(2, max(3, max_size + 1)))
    size = int(max(2, min(n - 1, int(size))))
    xy = arr[:, :2]
    cen = np.mean(xy, axis=0)
    rad = np.sum((xy - cen) ** 2, axis=1) + 1e-12
    if rng.random() < 0.70:
        prob = 0.15 + rad
        prob /= np.sum(prob)
        seed = int(rng.choice(n, p=prob))
    else:
        seed = int(rng.integers(n))
    d2 = np.sum((xy - xy[seed]) ** 2, axis=1)
    order = np.argsort(d2)
    pool = order[:min(n, size + 6)]
    if len(pool) > size:
        pool = rng.choice(pool, size=size, replace=False)
    return np.asarray(pool, dtype=int)


def cavity_penalty(x, y, th, others, half_side=None, center=None):
    c = math.cos(float(th))
    s = math.sin(float(th))
    h = 0.5 * (abs(c) + abs(s))
    score = 0.0
    mx = 0.0
    if others is not None and len(others) > 0:
        dx = float(x) - others[:, 0]
        dy = float(y) - others[:, 1]
        cj = np.cos(others[:, 2])
        sj = np.sin(others[:, 2])
        hj = 0.5 * (np.abs(cj) + np.abs(sj))
        ax = h + hj
        du_c = ax - np.abs(c * dx + s * dy)
        dv_c = ax - np.abs(-s * dx + c * dy)
        du_j = ax - np.abs(cj * dx + sj * dy)
        dv_j = ax - np.abs(-sj * dx + cj * dy)
        ov = np.minimum(np.minimum(du_c, dv_c), np.minimum(du_j, dv_j))
        pos = np.maximum(ov, 0.0)
        if len(pos):
            mx = float(np.max(pos))
            score = 900.0 * float(np.sum(pos * pos)) + 60.0 * mx
    if half_side is not None and half_side > 0.0:
        bx = max(abs(float(x)) + h - half_side, 0.0)
        by = max(abs(float(y)) + h - half_side, 0.0)
        score += 1600.0 * (bx * bx + by * by)
    if center is not None:
        score += 0.012 * ((float(x) - center[0]) ** 2 + (float(y) - center[1]) ** 2)
    return score, mx


def greedy_cavity_retile(layout, side, n, rng, remove_idx=None, target=None, samples=54):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if n <= 2 or len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    if remove_idx is None:
        remove_idx = select_cavity_indices(arr, rng)
    remove_idx = np.asarray(remove_idx, dtype=int)
    remove_idx = remove_idx[(remove_idx >= 0) & (remove_idx < n)]
    if len(remove_idx) < 1 or len(remove_idx) >= n:
        return None
    keep = np.setdiff1d(np.arange(n), remove_idx, assume_unique=False)
    fixed = arr[keep].copy()
    if len(fixed) == 0:
        return None
    old = arr[remove_idx].copy()
    m = len(remove_idx)
    cav_center = np.mean(old[:, :2], axis=0)
    th_old = old[:, 2]
    h_old = 0.5 * (np.abs(np.cos(th_old)) + np.abs(np.sin(th_old)))
    minx = float(np.min(old[:, 0] - h_old))
    maxx = float(np.max(old[:, 0] + h_old))
    miny = float(np.min(old[:, 1] - h_old))
    maxy = float(np.max(old[:, 1] + h_old))
    spanx = max(0.65, maxx - minx)
    spany = max(0.65, maxy - miny)
    margin = 0.55 + 0.20 * max(spanx, spany)
    bound_half = None
    if target is not None and float(target) > 1e-9:
        bound_half = 0.5 * float(target)
    others = fixed.copy()
    placed = []
    angle_pool = [0.0, np.pi / 4.0, -np.pi / 4.0]
    for slot in range(m):
        pts = []
        base_i = slot % len(old)
        ox, oy = old[base_i, :2]
        for _ in range(max(6, samples // 6)):
            pts.append([ox + rng.normal(0.0, 0.10), oy + rng.normal(0.0, 0.10)])
        for _ in range(max(6, samples // 6)):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            rr = rng.uniform(0.0, 0.75 * max(spanx, spany))
            pts.append([cav_center[0] + rr * math.cos(ang), cav_center[1] + rr * math.sin(ang)])
        for _ in range(max(8, samples // 2)):
            pts.append([rng.uniform(minx - margin, maxx + margin),
                        rng.uniform(miny - margin, maxy + margin)])
        if bound_half is not None:
            for _ in range(max(6, samples // 3)):
                pts.append([rng.uniform(-bound_half, bound_half),
                            rng.uniform(-bound_half, bound_half)])
        for k in range(min(m, len(old))):
            pts.append([old[k, 0] + rng.normal(0.0, 0.035),
                        old[k, 1] + rng.normal(0.0, 0.035)])
        angles = [float(old[base_i, 2]), angle_pool[int(rng.integers(0, 3))],
                  float(rng.uniform(-np.pi / 4.0, np.pi / 4.0))]
        best = None
        for xx, yy in pts:
            for th2 in angles:
                hc = 0.5 * (abs(math.cos(float(th2))) + abs(math.sin(float(th2))))
                if bound_half is not None and (abs(xx) + hc > bound_half + 0.08 or
                                               abs(yy) + hc > bound_half + 0.08):
                    continue
                score, _ = cavity_penalty(xx, yy, th2, others, bound_half, cav_center)
                if best is None or score < best[0]:
                    best = (score, float(xx), float(yy), float(th2))
        if best is None:
            best = (0.0, float(ox), float(oy), float(old[base_i, 2]))
        _, xx, yy, th2 = best
        placed.append([xx, yy, th2])
        others = np.vstack([others, np.asarray([[xx, yy, th2]], dtype=float)])
    out = arr.copy()
    out[remove_idx, :] = np.asarray(placed, dtype=float)
    return wrap_angles(center_layout(out))


def cavity_relax(layout, target_side, n, rng, remove_idx=None, maxiter=58):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if n <= 2 or len(arr) != n or target_side <= 1e-9 or not np.all(np.isfinite(arr)):
        return None
    if remove_idx is None:
        remove_idx = select_cavity_indices(arr, rng)
    remove_idx = np.asarray(remove_idx, dtype=int)
    remove_idx = remove_idx[(remove_idx >= 0) & (remove_idx < n)]
    if len(remove_idx) < 1 or len(remove_idx) >= n:
        return None
    m = len(remove_idx)
    half = 0.5 * float(target_side)
    if half <= 1e-9:
        return None
    if n <= 150:
        first, second = np.triu_indices(n, 1)
    else:
        f, s = neighbor_pairs(arr, radius=3.4, max_pairs=65000)
        extra = []
        for i in remove_idx:
            js = np.arange(n, dtype=int)
            js = js[js != int(i)]
            extra.append(np.column_stack((
                np.full(len(js), int(i), dtype=int),
                js,
            )))
        if extra:
            f = np.concatenate([np.asarray(f, dtype=int)] + [e[:, 0] for e in extra])
            s = np.concatenate([np.asarray(s, dtype=int)] + [e[:, 1] for e in extra])
        pairs = np.column_stack((np.asarray(f, dtype=int), np.asarray(s, dtype=int)))
        if len(pairs):
            pairs = np.sort(pairs, axis=1)
            pairs = pairs[pairs[:, 0] != pairs[:, 1]]
            pairs = np.unique(pairs, axis=0)
            first, second = pairs[:, 0].copy(), pairs[:, 1].copy()
        else:
            first, second = np.array([], dtype=int), np.array([], dtype=int)
    th_sel = arr[remove_idx, 2]
    h_sel = 0.5 * (np.abs(np.cos(th_sel)) + np.abs(np.sin(th_sel)))
    vxmin = float(np.min(arr[remove_idx, 0] - h_sel))
    vxmax = float(np.max(arr[remove_idx, 0] + h_sel))
    vymin = float(np.min(arr[remove_idx, 1] - h_sel))
    vymax = float(np.max(arr[remove_idx, 1] + h_sel))
    spanx = max(0.65, vxmax - vxmin)
    spany = max(0.65, vymax - vymin)
    margin = 0.60 + 0.16 * max(spanx, spany)
    lo_x = max(-half, vxmin - margin)
    hi_x = min(half, vxmax + margin)
    lo_y = max(-half, vymin - margin)
    hi_y = min(half, vymax + margin)
    if hi_x <= lo_x + 0.08:
        lo_x, hi_x = -half, half
    if hi_y <= lo_y + 0.08:
        lo_y, hi_y = -half, half
    bounds_list = [(lo_x, hi_x), (lo_y, hi_y), (-np.pi / 4.0, np.pi / 4.0)] * m
    base = arr.copy()
    z0 = np.empty(3 * m, dtype=float)
    for k, i in enumerate(remove_idx):
        z0[3 * k] = np.clip(base[i, 0], lo_x, hi_x)
        z0[3 * k + 1] = np.clip(base[i, 1], lo_y, hi_y)
        z0[3 * k + 2] = np.clip(base[i, 2], -np.pi / 4.0, np.pi / 4.0)

    def fun(z):
        arr2 = base.copy()
        arr2[remove_idx] = np.asarray(z, dtype=float).reshape(m, 3)
        energy, grad = energy_grad(arr2.ravel().copy(), n, first, second, half)
        g = np.asarray(grad, dtype=float).reshape(n, 3)
        return float(energy), g[remove_idx].reshape(-1).copy()

    try:
        res = minimize(
            fun, z0, method="L-BFGS-B", jac=True, bounds=bounds_list,
            options={"maxiter": int(maxiter), "ftol": 1e-14, "gtol": 1e-8,
                     "maxls": 28, "maxcor": 16},
        )
        out = base.copy()
        out[remove_idx] = np.asarray(res.x, dtype=float).reshape(m, 3)
        out = wrap_angles(center_layout(out))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return None


def cavity_reflow_search(n, layout, side, rng, deadline, tries=4):
    best = center_layout(np.asarray(layout, dtype=float)).copy()
    best_s = float(side)
    if n <= 3 or best_s <= 1e-12 or time_left() < 0.55 or not np.all(np.isfinite(best)):
        return best, best_s
    lower = math.sqrt(float(n))
    max_tries = int(max(1, tries))
    for trial in range(max_tries):
        if time.time() >= deadline or time_left() < 0.55:
            break
        if n <= 8:
            m = n - 1
        elif n <= 20:
            m = max(3, min(n - 1, 4 + trial))
        else:
            m = int(rng.integers(4, min(n - 1, 11) + 1))
        sel = select_cavity_indices(best, rng, size=m)
        if len(sel) < 2 or len(sel) >= n:
            continue
        shrink_seq = (0.0014, 0.0038, 0.0072, 0.0115, 0.0170)
        shrink = shrink_seq[trial % len(shrink_seq)]
        target = max(lower * 1.00015, best_s * (1.0 - shrink))
        if target >= best_s - 1e-9:
            target = max(lower * 1.0002, best_s * 0.998)
        starts = [best.copy()]
        try:
            g = greedy_cavity_retile(best, best_s, n, rng, remove_idx=sel, target=target)
            if g is not None and len(g) == n and np.all(np.isfinite(g)):
                starts.append(g)
        except Exception:
            pass
        for src in starts:
            if time.time() >= deadline or time_left() < 0.60:
                break
            try:
                cr = cavity_relax(src, target, n, rng, remove_idx=sel,
                                  maxiter=58 if trial < 3 else 44)
            except Exception:
                cr = None
            if cr is None:
                continue
            cand = cr[0]
            if cand is None or len(cand) != n or not np.all(np.isfinite(cand)):
                continue
            if not is_overlap_free(cand):
                if time_left() < 0.60:
                    continue
                try:
                    f, s2 = neighbor_pairs(cand, radius=OPT_RADIUS, max_pairs=50000)
                    rep = pbd_repair(cand, target, n, f, s2, rng, iters=78)
                except Exception:
                    rep = None
                if rep is None:
                    continue
                cand = center_layout(rep[0])
            if not is_overlap_free(cand):
                continue
            if time.time() < deadline and time_left() > 0.85:
                try:
                    f, s2 = neighbor_pairs(cand, radius=OPT_RADIUS, max_pairs=50000)
                    out, _, ov = direct_relax(cand, n, f, s2, penalty=112.0, maxiter=48)
                    if ov <= 1e-8 and is_overlap_free(out):
                        cand = center_layout(out)
                except Exception:
                    pass
            if not is_overlap_free(cand):
                continue
            sc = layout_side(cand)
            if sc < best_s - 1e-12:
                best = center_layout(cand)
                best_s = sc
    return center_layout(best), float(best_s)


def make_defect_seed(n, k, r, rng, target=None, mode=0):
    m = int(k) * int(k)
    if n != m + int(r) or k < 2 or r <= 0 or r > 12:
        return None
    arr = np.empty((m, 3), dtype=float)
    pos = 0
    for row in range(int(k)):
        for col in range(int(k)):
            arr[pos, 0] = col + 0.5 - 0.5 * k
            arr[pos, 1] = row + 0.5 - 0.5 * k
            arr[pos, 2] = 0.0
            pos += 1
    arr[:, 0] += rng.normal(0.0, 0.008, m)
    arr[:, 1] += rng.normal(0.0, 0.008, m)
    angle_choices = [0.0, np.pi / 4.0, -np.pi / 4.0]
    extras = []
    md = int(mode) % 5
    if md == 0:
        for _ in range(r):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            rad = rng.uniform(0.02, max(0.18, 0.62 * math.sqrt(float(r))))
            extras.append([
                rad * math.cos(ang),
                rad * math.sin(ang),
                float(angle_choices[int(rng.integers(0, 3))]),
            ])
    elif md == 1:
        for t in range(r):
            u = (t - 0.5 * (r - 1)) * 0.38
            extras.append([
                u + rng.normal(0.0, 0.06),
                rng.normal(0.0, 0.16),
                float(angle_choices[int(rng.integers(0, 3))]),
            ])
    elif md == 2:
        for t in range(r):
            u = (t - 0.5 * (r - 1)) * 0.34
            extras.append([
                u + rng.normal(0.0, 0.04),
                u + rng.normal(0.0, 0.04),
                float(angle_choices[int(rng.integers(0, 3))]),
            ])
    elif md == 3:
        for t in range(r):
            extras.append([
                0.5 * k - 0.42 - 0.24 * (t % 3),
                0.5 * k - 0.42 - 0.24 * (t // 3),
                float(angle_choices[int(rng.integers(0, 3))]),
            ])
    else:
        span = max(0.5, 0.5 * k - 0.25)
        for _ in range(r):
            extras.append([
                rng.uniform(-span, span),
                rng.uniform(-span, span),
                float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)),
            ])
    strength = 0.40 + 0.22 * rng.random()
    lam = 1.05 + 0.40 * rng.random()
    for ex, ey, eth in extras:
        dx = arr[:, 0] - ex
        dy = arr[:, 1] - ey
        d = np.sqrt(dx * dx + dy * dy) + 1e-9
        w = strength * np.exp(-d / lam) / (1.0 + 0.12 * d)
        arr[:, 0] += w * dx / d
        arr[:, 1] += w * dy / d
        mask = ((arr[:, 0] - ex) ** 2 + (arr[:, 1] - ey) ** 2) < (1.12 ** 2)
        if np.any(mask):
            arr[mask, 2] += rng.normal(0.0, 0.085, int(mask.sum()))
    if extras:
        arr = np.vstack([arr, np.asarray(extras, dtype=float)])
    arr = wrap_angles(center_layout(arr))
    if target is not None and float(target) > 0.0:
        s = layout_side(arr)
        if s > float(target) * 1.025:
            f = min(1.0, float(target) / max(s, 1e-9) * 1.015)
            arr[:, 0] *= f
            arr[:, 1] *= f
            arr = wrap_angles(center_layout(arr))
    return arr


def defect_search(n, best_layout, best_side, rng, deadline, tries=12):
    best = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_s = float(best_side)
    k = math.isqrt(int(n))
    r = int(n) - k * k
    if n < 9 or r <= 0 or r > 12 or k < 3 or not np.all(np.isfinite(best)):
        return best, best_s
    lower = math.sqrt(float(n))
    max_tries = int(max(1, tries))
    for trial in range(max_tries):
        if time.time() >= deadline or time_left() < 0.75:
            break
        target_guess = best_s * (1.0 - (0.002 + 0.004 * (trial % 3)))
        target_guess = max(lower * 1.0002, min(target_guess, best_s * 0.997))
        seed = make_defect_seed(n, k, r, rng, target_guess, mode=trial)
        if seed is None or len(seed) != n or not np.all(np.isfinite(seed)):
            continue
        if n <= 420:
            first, second = np.triu_indices(n, 1)
        else:
            first, second = neighbor_pairs(seed, radius=3.25, max_pairs=90000)
            if n > 1 and len(first) == 0:
                continue
        cands = []
        out = None
        if time.time() < deadline and time_left() > 0.80:
            out, sout, ov = direct_relax(
                seed, n, first, second,
                penalty=155.0,
                maxiter=95 if n <= 140 else 72,
            )
            if out is not None and ov <= 1e-8 and is_overlap_free(out):
                cands.append(out)
        if time.time() < deadline:
            rep = pbd_repair(seed, target_guess, n, first, second, rng, iters=118)
            if rep is not None:
                cands.append(rep[0])
        if out is not None and time.time() < deadline:
            f2, s2 = neighbor_pairs(out, radius=OPT_RADIUS, max_pairs=70000)
            rep = pbd_repair(out, target_guess, n, f2, s2, rng, iters=94)
            if rep is not None:
                cands.append(rep[0])
        for cc in cands:
            if time.time() >= deadline or time_left() < 0.70:
                break
            try:
                cc = center_layout(wrap_angles(np.asarray(cc, dtype=float)))
            except Exception:
                continue
            if cc.ndim != 2 or cc.shape[1] != 3 or len(cc) != n or not np.all(np.isfinite(cc)):
                continue
            if not is_overlap_free(cc):
                f2, s2 = neighbor_pairs(cc, radius=3.2, max_pairs=70000)
                rep = pbd_repair(cc, target_guess, n, f2, s2, rng, iters=92)
                if rep is None:
                    continue
                cc = center_layout(rep[0])
            if not is_overlap_free(cc):
                continue
            cur = cc
            cur_s = layout_side(cur)
            if time_left() > 0.90:
                try:
                    rot = best_global_rotation(cur, coarse=38, fine=11)
                    if is_overlap_free(rot) and layout_side(rot) < cur_s - 1e-12:
                        cur = center_layout(rot)
                        cur_s = layout_side(cur)
                except Exception:
                    pass
            f2, s2 = neighbor_pairs(cur, radius=OPT_RADIUS, max_pairs=70000)
            for shrink in (0.0015, 0.0040, 0.0085, 0.0150, 0.0240):
                if time.time() >= deadline or time_left() < 0.65:
                    break
                tgt = max(lower * 1.00015, cur_s * (1.0 - shrink))
                if tgt >= cur_s - 1e-12:
                    continue
                rep = pbd_repair(cur, tgt, n, f2, s2, rng, iters=92)
                if rep is None:
                    continue
                c2 = center_layout(rep[0])
                if not is_overlap_free(c2):
                    continue
                s2v = layout_side(c2)
                if s2v < cur_s - 1e-12:
                    cur, cur_s = c2, s2v
                    f2, s2 = neighbor_pairs(cur, radius=OPT_RADIUS, max_pairs=70000)
            if time.time() < deadline and time_left() > 0.80:
                try:
                    out2, _, ov2 = direct_relax(
                        cur, n, f2, s2,
                        penalty=132.0,
                        maxiter=54 if n <= 180 else 40,
                    )
                    if ov2 <= 1e-8 and is_overlap_free(out2):
                        s2v = layout_side(out2)
                        if s2v < cur_s - 1e-12:
                            cur = center_layout(out2)
                            cur_s = s2v
                except Exception:
                    pass
            if cur_s < best_s - 1e-12 and is_overlap_free(cur):
                best = center_layout(cur)
                best_s = cur_s
    return center_layout(best), float(best_s)


def tight_multistart(n, best_layout, best_side, rng, deadline, tries=14, penalty=130.0):
    best = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_s = float(best_side)
    if n <= 2 or not np.all(np.isfinite(best)):
        return best, best_s
    lower = math.sqrt(float(n))
    if best_s <= lower + 1e-9:
        return best, best_s
    fracs = (0.02, 0.06, 0.12, 0.22, 0.35, 0.52, 0.72, 0.90)
    for t in range(int(tries)):
        if time.time() >= deadline or time_left() < 1.0:
            break
        span = best_s - lower
        frac = fracs[t % len(fracs)] if t < len(fracs) else float(rng.random())
        target = max(lower * 1.0003, min(lower + span * frac, best_s * 0.9975))
        mode = t % 6
        try:
            if mode == 0:
                seed = random_layout_target(n, target, rng)
            elif mode == 1:
                seed = perturb_layout(best, rng, 0.02 + 0.04 * rng.random(),
                                      0.05 + 0.09 * rng.random(), rotate_prob=0.03)
            elif mode == 2:
                seed = perturb_layout(best, rng, 0.010 + 0.020 * rng.random(),
                                      0.020 + 0.040 * rng.random())
            elif mode == 3:
                seed = rotate_layout(best, float(rng.normal(0.0, 0.12)))
            elif mode == 4:
                seed = strip_reflow_candidate(
                    best, best_s, n, rng,
                    axis=t % 2, sign=1 if rng.random() < 0.5 else -1,
                    band_frac=0.13 + 0.06 * rng.random(),
                    target_scale=max(0.90, target / max(best_s, 1e-9)))
            else:
                sel = select_cavity_indices(best, rng)
                seed = greedy_cavity_retile(best, best_s, n, rng,
                                            remove_idx=sel, target=target)
        except Exception:
            continue
        if seed is None:
            continue
        try:
            arr = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
        except Exception:
            continue
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
            continue
        try:
            f, s2 = neighbor_pairs(arr, radius=OPT_RADIUS, max_pairs=50000)
        except Exception:
            continue
        if time.time() < deadline and time_left() > 0.9:
            try:
                rep = pbd_repair(arr, target, n, f, s2, rng, iters=120)
            except Exception:
                rep = None
            if rep is not None:
                cc = center_layout(np.asarray(rep[0], dtype=float))
                if len(cc) == n and np.all(np.isfinite(cc)) and is_overlap_free(cc):
                    sc = layout_side(cc)
                    if sc < best_s - 1e-12:
                        best, best_s = cc, sc
        if time.time() < deadline and time_left() > 0.9:
            try:
                out, sout, ov = direct_relax(arr, n, f, s2, penalty=penalty,
                                             maxiter=110 if n <= 90 else 78)
            except Exception:
                out, ov = None, 1.0
            if out is not None and ov <= 1e-8 and len(out) == n and np.all(np.isfinite(out)):
                cc = center_layout(out)
                if is_overlap_free(cc):
                    sc = layout_side(cc)
                    if sc < best_s - 1e-12:
                        best, best_s = cc, sc
    return center_layout(best), float(best_s)


def improve_local(n, layout, side, rng, deadline):
    if n <= 1:
        return center_layout(np.asarray(layout, dtype=float)), float(side)
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)

    def attempt(cand):
        nonlocal best_layout, best_side
        try:
            cand = center_layout(np.asarray(cand, dtype=float))
        except Exception:
            return False
        if len(cand) != n or not np.all(np.isfinite(cand)):
            return False
        if layout_side(cand) >= best_side - 1e-12:
            return False
        if not is_overlap_free(cand):
            return False
        try:
            er = evaluate_layout(n, cand.tolist())
        except Exception:
            return False
        if not er.valid:
            return False
        es = float(er.side_length)
        if es >= best_side - 1e-12:
            return False
        best_layout = cand
        best_side = es
        return True

    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)

    try:
        rot = best_global_rotation(best_layout, coarse=96, fine=30)
        if attempt(rot):
            first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
    except Exception:
        pass

    delta = 0.003
    fails = 0
    it = 0
    while time.time() < deadline and time_left() > 0.5 and it < 300:
        it += 1
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        improved = False
        move = int(rng.integers(0, 100))
        try:
            if move < 28:
                cand = pbd_repair(best_layout, target, n, first, second, rng, iters=150)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 52:
                out, s, ov = direct_relax(best_layout, n, first, second, penalty=110.0, maxiter=110)
                if ov <= 1e-8:
                    improved = attempt(out)
                    if not improved and s < best_side - 1e-9 and time_left() > 0.9:
                        cand = pbd_repair(out, min(s, target), n, first, second, rng, iters=120)
                        if cand is not None:
                            improved = attempt(cand[0])
            elif move < 72:
                sigma = 0.003 + 0.012 / math.sqrt(n)
                start = perturb_layout(best_layout, rng, sigma * (1.0 + rng.random()),
                                       0.02 + 0.05 * rng.random(), rotate_prob=0.04)
                rel, _ = relax_energy(start, target, n, first, second, maxiter=110)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=130)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 82:
                rel, _ = relax_energy(best_layout, target, n, first, second, maxiter=120)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=130)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 90:
                start = rigid_cluster_move(best_layout, rng, first, second)
                rel, _ = relax_energy(start, target, n, first, second, maxiter=105)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=125)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 97:
                ang = float(rng.normal(0.0, 0.03))
                start = rotate_layout(best_layout, ang)
                rel, _ = relax_energy(start, target, n, first, second, maxiter=100)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=120)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 99:
                sel = select_cavity_indices(best_layout, rng)
                tgt = max(math.sqrt(n) * 1.0002, min(target, best_side * 0.998))
                starts = [best_layout.copy()]
                g = greedy_cavity_retile(best_layout, best_side, n, rng,
                                         remove_idx=sel, target=tgt)
                if g is not None and len(g) == n and np.all(np.isfinite(g)):
                    starts.append(g)
                for src in starts:
                    if time_left() < 0.60:
                        break
                    cr = cavity_relax(src, tgt, n, rng, remove_idx=sel, maxiter=48)
                    if cr is None:
                        continue
                    cc = cr[0]
                    if cc is None or len(cc) != n or not np.all(np.isfinite(cc)):
                        continue
                    if not is_overlap_free(cc):
                        if time_left() < 0.60:
                            continue
                        sf, ss2 = neighbor_pairs(cc, radius=OPT_RADIUS)
                        rep = pbd_repair(cc, tgt, n, sf, ss2, rng, iters=95)
                        if rep is None:
                            continue
                        cc = center_layout(rep[0])
                    if is_overlap_free(cc) and attempt(cc):
                        improved = True
                        break
                if not improved and is_overlap_free(best_layout):
                    pass
            else:
                start = strip_reflow_candidate(
                    best_layout, best_side, n, rng,
                    axis=int(rng.integers(0, 2)),
                    sign=1 if rng.random() < 0.5 else -1,
                    band_frac=0.15 + 0.05 * rng.random(),
                    target_scale=max(0.90, target / max(best_side, 1e-9)),
                )
                sf, ss2 = neighbor_pairs(start, radius=OPT_RADIUS)
                rel, _ = relax_energy(start, target, n, sf, ss2, maxiter=100)
                sf2, ss3 = neighbor_pairs(rel, radius=OPT_RADIUS)
                cand = pbd_repair(rel, target, n, sf2, ss3, rng, iters=120)
                if cand is not None:
                    improved = attempt(cand[0])
                if not improved and is_overlap_free(rel):
                    improved = attempt(rel)
        except Exception:
            improved = False
        if improved:
            fails = 0
            delta = min(0.05, delta * 1.5)
            first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
        else:
            fails += 1
            delta *= 0.72
            if delta < 2e-6:
                delta = 0.003
            if fails > 45:
                break
    return best_layout, best_side


def main():
    puzzles = json.loads((ROOT / "puzzles.json").read_text())
    requested = int(sys.argv[1]) if len(sys.argv) > 1 else None
    cached = {}
    if INCUMBENTS.exists():
        try:
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                cached = loaded
        except Exception:
            cached = {}
    if BLOCKS_FILE.exists():
        try:
            extra = json.loads(BLOCKS_FILE.read_text())
            if isinstance(extra, dict):
                for kk, val in extra.items():
                    if isinstance(val, list):
                        EXTRA_BLOCKS[kk] = val
        except Exception:
            pass

    layouts = {kk: val for kk, val in cached.items() if isinstance(val, list)}
    rng = np.random.default_rng()

    def write_output(key, layout):
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        merged = dict(cached)
        merged[key] = arr.tolist()
        try:
            INCUMBENTS.write_text(json.dumps(merged))
        except Exception:
            pass
        out = {key: merged[key]}
        try:
            RESULT.write_text(json.dumps(out))
        except Exception:
            pass

    if requested is None:
        out = {}
        for n in puzzles:
            key = str(n)
            layout = layouts.get(key)
            if layout is None:
                layout = grid_layout(n).tolist()
            else:
                try:
                    er = evaluate_layout(n, layout)
                    if not er.valid:
                        layout = grid_layout(n).tolist()
                except Exception:
                    layout = grid_layout(n).tolist()
            out[key] = center_layout(np.asarray(layout, dtype=float)).tolist()
        merged = dict(cached)
        merged.update(out)
        try:
            INCUMBENTS.write_text(json.dumps(merged))
        except Exception:
            pass
        try:
            RESULT.write_text(json.dumps(out))
        except Exception:
            pass
        return

    n = requested
    key = str(n)

    best_layout = None
    best_side = float("inf")
    best_result = None
    layout = layouts.get(key)
    if layout is not None:
        try:
            arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
            if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == n and np.all(np.isfinite(arr)):
                er = evaluate_layout(n, arr.tolist())
                if er.valid:
                    best_layout, best_side, best_result = arr, float(er.side_length), er
        except Exception:
            best_layout = None
    if best_layout is None:
        g = center_layout(grid_layout(n))
        try:
            er = evaluate_layout(n, g.tolist())
            if er.valid:
                best_layout, best_side, best_result = g, float(er.side_length), er
            else:
                best_layout, best_side = g, layout_side(g)
        except Exception:
            best_layout, best_side = g, layout_side(g)

    if n <= 1:
        write_output(key, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        target = float(root)
        if best_side > target + 1e-9:
            g = center_layout(grid_layout(n))
            try:
                er = evaluate_layout(n, g.tolist())
                if er.valid and float(er.side_length) < best_side - 1e-12:
                    best_layout, best_side, best_result = g, float(er.side_length), er
            except Exception:
                pass
        write_output(key, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.7

    def certify(cand):
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return None
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
            return None
        if not is_overlap_free(arr):
            return None
        try:
            er = evaluate_layout(n, arr.tolist())
        except Exception:
            return None
        if not er.valid:
            return None
        return arr, float(er.side_length), er

    try:
        if time_left() > 1.2:
            rot = best_global_rotation(best_layout, coarse=96, fine=30)
            if layout_side(rot) < best_side - 1e-12:
                res = certify(rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
    except Exception:
        pass

    if n >= 9 and n <= 900 and time_left() > 2.8:
        try:
            rr = n - math.isqrt(n) * math.isqrt(n)
            if 1 <= rr <= 12:
                ex_budget = 1.85 if n <= 200 else 1.25 if n <= 500 else 0.85
                ex_dead = min(deadline, time.time() + min(ex_budget, max(0.25, time_left() - 2.15)))
                if ex_dead > time.time() + 0.02:
                    cand, s_new = defect_search(
                        n, best_layout, best_side, rng, ex_dead,
                        tries=14 if n <= 150 else 9 if n <= 400 else 5,
                    )
                    if s_new < best_side - 1e-12:
                        res = certify(cand)
                        if res is not None and res[1] < best_side - 1e-12:
                            best_layout, best_side, best_result = res
        except Exception:
            pass

    if n >= 4 and n <= 520 and time_left() > 3.0:
        try:
            rr = n - math.isqrt(n) * math.isqrt(n)
            if 1 <= rr <= 4:
                ex_budget = 1.55
                ex_dead = min(deadline, time.time() + min(ex_budget, max(0.25, time_left() - 2.20)))
                if ex_dead > time.time():
                    cand, s_new = tight_multistart(n, best_layout, best_side, rng, ex_dead,
                                                   tries=15 if n <= 160 else 9, penalty=125.0)
                    if s_new < best_side - 1e-12:
                        res = certify(cand)
                        if res is not None and res[1] < best_side - 1e-12:
                            best_layout, best_side, best_result = res
        except Exception:
            pass

    seeds = []
    if n >= 6 and time_left() > 2.6:
        try:
            rr0 = n - math.isqrt(n) * math.isqrt(n)
            if not (1 <= rr0 <= 4):
                seeds = build_composition_seeds(n, layouts, rng, deadline)
        except Exception:
            seeds = []
    clean = []
    for s in seeds:
        try:
            arr = np.asarray(s, dtype=float)
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == n and np.all(np.isfinite(arr)):
            clean.append(center_layout(arr))
    clean.sort(key=layout_side)
    seeds = clean[:36]

    for idx, seed in enumerate(seeds[:48]):
        if time_left() < 1.1:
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
        res = certify(seed)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side, best_result = res

    if n > 3 and n <= 220 and time_left() > 2.35:
        try:
            if n <= 32:
                max_total = 14
            elif n <= 80:
                max_total = 10
            elif n <= 150:
                max_total = 6
            else:
                max_total = 4
            sub_deadline = min(deadline, time.time() + max(0.75, min(2.45, time_left() - 1.95)))
            cand, s_new = symmetry_search_v2(n, best_layout, best_side, rng, sub_deadline, max_total=max_total)
            if s_new < best_side - 1e-12:
                res = certify(cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
        except Exception:
            pass

    if n <= 38 and time_left() > 1.75:
        try:
            sub_deadline = min(deadline, time.time() + max(0.45, min(1.35, time_left() - 1.25)))
            cand, s_new = optimize_small(n, best_layout, rng, sub_deadline, 0)
            if s_new < best_side - 1e-12:
                res = certify(cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
        except Exception:
            pass

    if n >= 3 and time_left() > 1.9:
        try:
            budget = 0.95 if n <= 120 else 0.75 if n <= LOCAL_N_MAX else 0.55
            sub_deadline = min(deadline, time.time() + max(0.35, min(budget, time_left() - 1.65)))
            if sub_deadline > time.time() + 0.02:
                cand, s_new = strip_reflow_search(n, best_layout, best_side, rng, sub_deadline)
                if s_new < best_side - 1e-12:
                    res = certify(cand)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side, best_result = res
        except Exception:
            pass

    if n >= 3 and time_left() > 1.55:
        try:
            budget = 0.88 if n <= 120 else 0.68 if n <= LOCAL_N_MAX else 0.48
            sub_deadline = min(deadline, time.time() + max(0.28, min(budget, time_left() - 1.40)))
            if sub_deadline > time.time() + 0.02:
                tries = 4 if n <= 80 else 3 if n <= 200 else 2
                cand, s_new = cavity_reflow_search(n, best_layout, best_side, rng,
                                                   sub_deadline, tries=tries)
                if s_new < best_side - 1e-12:
                    res = certify(cand)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side, best_result = res
        except Exception:
            pass

    start_layout, start_side = best_layout, best_side
    if seeds and time_left() > 2.2:
        seed = seeds[0]
        s_seed = layout_side(seed)
        pick = False
        if s_seed < best_side * 0.998:
            pick = True
        elif s_seed < best_side * 1.05 and rng.random() < 0.35:
            pick = True
        if pick:
            res = certify(seed)
            if res is not None:
                if res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
                    start_layout, start_side = best_layout, best_side
                else:
                    start_layout, start_side = res[0], res[1]

    if n <= LOCAL_N_MAX and time_left() > 1.0:
        if time_left() > 1.4:
            try:
                sl, ss = improve_local(n, start_layout, start_side, rng, deadline)
                if ss < best_side - 1e-12:
                    res = certify(sl)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side, best_result = res
            except Exception:
                pass
    elif n > LOCAL_N_MAX and time_left() > 2.4:
        try:
            f, s2 = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
            for _ in range(4):
                if time_left() < 1.8 or time.time() > deadline:
                    break
                target = best_side * 0.997
                cand = pbd_repair(best_layout, target, n, f, s2, rng, iters=50)
                if cand is None:
                    break
                res = certify(cand[0])
                if res is None or res[1] >= best_side - 1e-12:
                    break
                best_layout, best_side, best_result = res
                f, s2 = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
        except Exception:
            pass

    final = center_layout(np.asarray(best_layout, dtype=float))
    try:
        if time_left() > 0.42:
            rot = best_global_rotation(final, coarse=150, fine=52)
            if layout_side(rot) < best_side - 1e-12:
                er = evaluate_layout(n, rot.tolist())
                if er.valid and float(er.side_length) < best_side - 1e-12:
                    final = center_layout(rot)
                    best_side = float(er.side_length)
                    best_result = er
    except Exception:
        pass

    ok = False
    try:
        er = evaluate_layout(n, final.tolist())
        ok = bool(getattr(er, "valid", False))
    except Exception:
        ok = False
    if not ok:
        if best_result is not None and getattr(best_result, "valid", False):
            final = center_layout(np.asarray(best_layout, dtype=float))
        else:
            final = center_layout(grid_layout(n))
    write_output(key, final)


if __name__ == "__main__":
    main()
