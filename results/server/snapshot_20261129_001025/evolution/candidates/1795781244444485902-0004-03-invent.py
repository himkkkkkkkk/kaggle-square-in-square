import json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree
from evaluator import evaluate_layout

ROOT = Path(__file__).resolve().parents[1]
INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")

TIME_LIMIT = 8.35
START_TIME = time.time()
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


def staggered_grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.zeros((n, 3), dtype=float)
    for i in range(n):
        r = i // w
        c = i % w
        arr[i, 0] = c + 0.5 + (0.5 if (r % 2) else 0.0)
        arr[i, 1] = r + 0.5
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


def certify_candidate(n, cand):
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
    if not getattr(er, "valid", False):
        return None
    return arr, float(er.side_length), er


def random_start_layout(n, target, rng):
    if n <= 1:
        return grid_layout(n)
    if rng.random() < 0.55:
        arr = grid_layout(n).copy()
        w = math.isqrt(n - 1) + 1
        scale = max(1e-6, float(target) / float(w))
        arr[:, :2] *= scale
        arr[:, :2] += rng.normal(0.0, 0.025 * target / math.sqrt(n + 1.0), (n, 2))
    else:
        arr = np.zeros((n, 3), dtype=float)
        rad = max(0.5, 0.45 * target)
        arr[:, 0] = rng.uniform(-rad, rad, n)
        arr[:, 1] = rng.uniform(-rad, rad, n)
    mask = rng.random(n) < 0.45
    if np.any(mask):
        k = int(np.sum(mask))
        arr[mask, 2] = rng.choice([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0], size=k)
        arr[mask, 2] += rng.normal(0.0, 0.03, k)
    rest = ~mask
    if np.any(rest):
        arr[rest, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0, int(np.sum(rest)))
    return wrap_angles(center_layout(arr))


def squeeze_phase(n, best_layout, best_side, rng, deadline, max_rounds=None):
    best_layout = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_side = float(best_side)
    cur_layout = best_layout.copy()
    cur_side = best_side
    shrink = 0.010
    fails = 0
    rounds = 0
    if max_rounds is None:
        max_rounds = 80 if n <= 130 else 40
    floor = math.sqrt(float(n)) * 0.92
    while rounds < max_rounds and time_left() > 1.0 and time.time() < deadline:
        rounds += 1
        if rounds % 5 == 0:
            try:
                f, s = neighbor_pairs(cur_layout, radius=OPT_RADIUS + 0.6, max_pairs=40000)
                out, dside, dov = direct_relax(cur_layout, n, f, s, penalty=140.0, maxiter=90)
                if dov <= 1e-8:
                    res = certify_candidate(n, out)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side = res[0], res[1]
                        cur_layout, cur_side = res[0], res[1]
                        fails = 0
                        shrink = min(0.030, shrink * 1.10)
                        continue
            except Exception:
                pass
        target = cur_side * (1.0 - shrink)
        if target < floor:
            target = floor
        if target >= cur_side - 1e-9:
            break
        f, s = neighbor_pairs(cur_layout, radius=OPT_RADIUS + 0.6, max_pairs=40000)
        rel, _ = relax_energy(cur_layout, target, n, f, s, maxiter=120 if n < 400 else 70)
        if n <= 24:
            f2, s2 = np.triu_indices(n, 1)
        else:
            f2, s2 = neighbor_pairs(rel, radius=OPT_RADIUS + 0.6, max_pairs=40000)
        ov = max_overlap(rel, f2, s2) if len(f2) else -1.0
        rside = layout_side(rel)
        if ov <= 1e-7 and rside <= target + 1e-6:
            res = certify_candidate(n, rel)
            if res is not None and res[1] <= cur_side + 1e-6:
                if res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                cur_layout, cur_side = res[0], res[1]
                fails = 0
                shrink = min(0.040, shrink * 1.12)
                continue
        fails += 1
        if fails >= 5:
            fails = 0
            shrink *= 0.65
        if shrink < 1.5e-4:
            break
        sigma = (0.004 + 0.012 / math.sqrt(n + 1.0)) * (1.0 + rng.random())
        cur_layout = perturb_layout(best_layout, rng, sigma, 0.02 + 0.05 * rng.random(), rotate_prob=0.04)
        cur_side = layout_side(cur_layout)
    return best_layout, best_side, cur_layout, cur_side


def collect_block_specs(n, layouts, limit=48):
    specs = []
    for key, val in layouts.items():
        try:
            m = int(key)
        except Exception:
            continue
        if m < 1 or m >= n or not isinstance(val, list):
            continue
        try:
            arr = np.asarray(val, dtype=float)
        except Exception:
            continue
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != m or not np.all(np.isfinite(arr)):
            continue
        arr = center_layout(wrap_angles(arr))
        s = layout_side(arr)
        if s <= 1e-9:
            continue
        specs.append((m, arr, s, "c" + key))
    for m in range(1, min(40, n)):
        arr = grid_layout(m)
        s = layout_side(arr)
        specs.append((m, arr, s, "g" + str(m)))
    best = {}
    for item in specs:
        m = item[0]
        if m not in best or item[2] < best[m][2] - 1e-9:
            best[m] = item
    specs = list(best.values())
    specs.sort(key=lambda it: (-(it[0] / max(it[2] * it[2], 1e-9)), -it[0]))
    if len(specs) > limit:
        top = specs[:limit]
        ids = set(it[3] for it in top)
        extra = sorted(specs, key=lambda it: -it[0])[:min(12, len(specs))]
        for it in extra:
            if it[3] not in ids:
                top.append(it)
                ids.add(it[3])
        specs = top
    return [{"m": m, "arr": arr, "side": s, "id": sid} for m, arr, s, sid in specs]


def make_motif_library(n, layouts):
    specs = collect_block_specs(n, layouts, limit=36)
    existing = set()
    for sp in specs:
        existing.add((int(sp["m"]), round(float(sp["side"]), 7)))
    maxm = min(max(2, n - 1), 30)
    for m in range(2, maxm + 1):
        variants = [
            ("sg", staggered_grid_layout(m)),
            ("sgr", rotate_layout(staggered_grid_layout(m), math.pi / 4.0)),
        ]
        for tag, arr in variants:
            if len(arr) != m:
                continue
            arr = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
            s = layout_side(arr)
            if s <= 1e-9:
                continue
            key = (m, round(s, 7))
            if key in existing:
                continue
            existing.add(key)
            specs.append({"m": m, "arr": arr, "side": s, "id": tag + str(m)})
    specs.sort(key=lambda sp: (-(sp["m"] / max(sp["side"] * sp["side"], 1e-9)), -sp["m"]))
    return specs[:72]


def _distance_to_box(points, box):
    x0, x1, y0, y1 = box
    dx = np.maximum(np.maximum(x0 - points[:, 0], 0.0), points[:, 0] - x1)
    dy = np.maximum(np.maximum(y0 - points[:, 1], 0.0), points[:, 1] - y1)
    return dx * dx + dy * dy


def cavity_substitute(n, layout, motifs, rng):
    """Global-to-local primitive: carve a corner cavity from an incumbent and
    reinsert a structurally different cached/synthetic motif there.  This is
    not a perturbation of individual squares; it changes the local packing
    grammar by moving an entire saved sub-packing into a new contact context."""
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if n <= 2 or not motifs:
        return None
    choices = [sp for sp in motifs if 2 <= int(sp["m"]) < n]
    if not choices:
        return None
    sp = choices[int(rng.integers(0, len(choices)))]
    motif = np.asarray(sp["arr"], dtype=float).copy()
    r = rng.random()
    if r < 0.50:
        ang = 0.0
    elif r < 0.75:
        ang = math.pi / 2.0
    elif r < 0.90:
        ang = math.pi
    else:
        ang = float(rng.choice([math.pi / 4.0, -math.pi / 4.0]))
    motif = rotate_layout(motif, ang)
    m = len(motif)
    if m < 2 or m >= n:
        return None
    minx, maxx, miny, maxy = bounds(arr)
    cur_side = max(maxx - minx, maxy - miny)
    bminx, bmaxx, bminy, bmaxy = bounds(motif)
    motif_side = max(bmaxx - bminx, bmaxy - bminy)
    if motif_side > cur_side + 0.75 and rng.random() < 0.80:
        return None
    corner = int(rng.integers(0, 4))
    if corner in (0, 2):
        dx = minx - bminx
    else:
        dx = maxx - bmaxx
    if corner in (0, 1):
        dy = miny - bminy
    else:
        dy = maxy - bmaxy
    motif[:, 0] += dx
    motif[:, 1] += dy
    mb = (bminx + dx, bmaxx + dx, bminy + dy, bmaxy + dy)
    dist = _distance_to_box(arr[:, :2], mb)
    near = np.argsort(dist)
    remove = near[:m]
    keep = np.ones(n, dtype=bool)
    keep[remove] = False
    out = np.vstack((arr[keep], motif))
    if len(out) != n or not np.all(np.isfinite(out)):
        return None
    return wrap_angles(center_layout(out))


def cluster_rotate_layout(layout, rng, max_size=7):
    """Contact-cluster neighborhood: take a connected rigid group of touching
    squares and rotate that group as a body before repair.  It preserves local
    contacts while changing the global packing grammar."""
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    if n <= 1:
        return None
    try:
        f, s = neighbor_pairs(arr, radius=1.30, max_pairs=30000)
    except Exception:
        return None
    if len(f) == 0:
        return None
    adj = {}
    for a, b in zip(f.tolist(), s.tolist()):
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    start = int(rng.integers(0, n))
    comp = [start]
    seen = {start}
    frontier = [start]
    limit = min(max_size, n)
    while frontier and len(comp) < limit:
        v = frontier.pop(0)
        neigh = adj.get(v, [])
        if len(neigh) > 1:
            neigh = [neigh[int(i)] for i in rng.permutation(len(neigh))]
        for w in neigh:
            if w not in seen:
                seen.add(w)
                comp.append(w)
                frontier.append(w)
                if len(comp) >= limit:
                    break
    if len(comp) < 2:
        return None
    ang = float(rng.normal(0.0, 0.11))
    if rng.random() < 0.18:
        ang += float(rng.choice([math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0]))
    pts = arr[comp, :2]
    cen = np.mean(pts, axis=0)
    c, s = math.cos(ang), math.sin(ang)
    rel = pts - cen
    arr[comp, 0] = cen[0] + c * rel[:, 0] - s * rel[:, 1]
    arr[comp, 1] = cen[1] + s * rel[:, 0] + c * rel[:, 1]
    arr[comp, 2] += ang
    return wrap_angles(center_layout(arr))


def cavity_improve(n, best_layout, best_side, motifs, rng, deadline):
    best_layout = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_side = float(best_side)
    if n <= 2 or not motifs:
        return best_layout, best_side
    trials = 11 if n <= 190 else 5
    for _ in range(trials):
        if time_left() < 0.75 or time.time() > deadline:
            break
        cand = cavity_substitute(n, best_layout, motifs, rng)
        if cand is None:
            continue
        try:
            f, s = neighbor_pairs(cand, radius=OPT_RADIUS + 0.7, max_pairs=45000)
            target = best_side * (1.0 - (0.0015 + 0.013 * rng.random()))
            out = pbd_repair(cand, target, n, f, s, rng, iters=130 if n < 400 else 75)
            if out is not None:
                res = certify_candidate(n, out[0])
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    continue
            out, _, ov = direct_relax(cand, n, f, s, penalty=145.0, maxiter=105)
            if ov <= 1e-8:
                res = certify_candidate(n, out)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass
    return best_layout, best_side


def pack_set_S(n, items, maxK=None):
    if not items:
        return None
    sum_m = sum(sp["m"] for sp, corner in items)
    g = n - sum_m
    if g < 0:
        return None
    max_s = max(sp["side"] for sp, corner in items)
    baseK = int(math.ceil(math.sqrt(max(1, n)))) + 8
    if maxK is None:
        maxK = max(baseK, int(math.ceil(max_s)) + 2)
    for K in range(0, maxK + 1):
        S = max(float(K), max_s)
        placed = place_items(items, S)
        ok = True
        for a in range(len(placed)):
            _, _, ax0, ay0, ax1, ay1 = placed[a]
            for b in range(a + 1, len(placed)):
                _, _, bx0, by0, bx1, by1 = placed[b]
                if min(ax1, bx1) - max(ax0, bx0) > 1e-9 and min(ay1, by1) - max(ay0, by0) > 1e-9:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        if g == 0:
            return S, K, placed
        cnt, _ = free_cells_for(K, placed, need=g, collect=False)
        if cnt >= g:
            return S, K, placed
    return None


def place_items(items, S):
    out = []
    for sp, corner in items:
        s = sp["side"]
        if corner == 0:
            x0, y0 = 0.0, 0.0
        elif corner == 1:
            x0, y0 = S - s, 0.0
        elif corner == 2:
            x0, y0 = 0.0, S - s
        else:
            x0, y0 = S - s, S - s
        out.append((sp, corner, float(x0), float(y0), float(x0 + s), float(y0 + s)))
    return out


def free_cells_for(K, placed, need=None, collect=False):
    count = 0
    free = []
    for i in range(K):
        cx0, cx1 = float(i), float(i + 1)
        for j in range(K):
            cy0, cy1 = float(j), float(j + 1)
            blocked = False
            for _, _, x0, y0, x1, y1 in placed:
                if x0 < cx1 - 1e-12 and x1 > cx0 + 1e-12 and y0 < cy1 - 1e-12 and y1 > cy0 + 1e-12:
                    blocked = True
                    break
            if not blocked:
                count += 1
                if collect:
                    free.append((i, j))
                if need is not None and count >= need and not collect:
                    return count, free
    return count, free


def build_mosaic(n, items, rng=None):
    res = pack_set_S(n, items)
    if res is None:
        return None
    S, K, placed = res
    sum_m = sum(sp["m"] for sp, corner in items)
    g = n - sum_m
    if g < 0:
        return None
    free = []
    if g > 0:
        _, free = free_cells_for(K, placed, collect=True)
        if len(free) < g:
            return None
        cx = cy = 0.5 * K
        free.sort(key=lambda ij: ((ij[0] + 0.5 - cx) ** 2 + (ij[1] + 0.5 - cy) ** 2))
        free = free[:g]
    parts = []
    for sp, corner, x0, y0, x1, y1 in placed:
        arr = np.asarray(sp["arr"], dtype=float).copy()
        minx, maxx, miny, maxy = bounds(arr)
        arr[:, 0] += x0 - minx
        arr[:, 1] += y0 - miny
        parts.append(arr)
    if g > 0:
        grid = np.array([[i + 0.5, j + 0.5, 0.0] for i, j in free], dtype=float)
        parts.append(grid)
    if not parts:
        return None
    arr = np.vstack(parts)
    if len(arr) != n:
        return None
    return wrap_angles(center_layout(arr))


def mosaic_candidates(n, layouts, rng, deadline, max_candidates=24, beam=8):
    specs = collect_block_specs(n, layouts, limit=48)
    if not specs:
        return []
    corners = [0, 1, 2, 3]
    states = [((), 0)]
    results = []
    built_keys = set()
    cache = {}
    for layer in range(4):
        if time.time() > deadline:
            break
        new = list(states)
        for items, sum_m in states:
            if time.time() > deadline:
                break
            used = set(sp["id"] for sp, _ in items)
            for sp in specs:
                if sp["id"] in used:
                    continue
                nm = sum_m + sp["m"]
                if nm > n:
                    continue
                new.append((items + ((sp, corners[layer]),), nm))
        seen = set()
        evals = []
        for items, sum_m in new:
            if time.time() > deadline:
                break
            key = tuple((sp["id"], c) for sp, c in items)
            if key in seen:
                continue
            seen.add(key)
            if key in cache:
                S = cache[key]
            else:
                if not items:
                    S = float(math.ceil(math.sqrt(n)))
                else:
                    res = pack_set_S(n, items)
                    S = float(res[0]) if res is not None else float("inf")
                cache[key] = S
            if S < float("inf"):
                evals.append((S, -float(sum_m), items, sum_m))
        if not evals:
            break
        evals.sort(key=lambda t: (t[0], t[1]))
        for S, neg, items, sum_m in evals[:6]:
            if not items:
                continue
            key = tuple((sp["id"], c) for sp, c in items)
            if key in built_keys:
                continue
            built_keys.add(key)
            arr = build_mosaic(n, items, rng)
            if arr is not None and len(arr) == n and np.all(np.isfinite(arr)):
                results.append(arr)
        states = [(items, sum_m) for S, neg, items, sum_m in evals[:beam]]
        if time.time() > deadline:
            break
    uniq = []
    seen_sides = []
    for arr in sorted(results, key=layout_side):
        side = layout_side(arr)
        if all(abs(side - s) > 1e-8 for s in seen_sides):
            seen_sides.append(side)
            uniq.append(arr)
            if len(uniq) >= max_candidates:
                break
    return uniq


def search_hybrid(n, best_layout, best_side, seeds, rng, deadline, motifs=None):
    best_layout = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_side = float(best_side)

    for idx, seed in enumerate(seeds[:40]):
        if time_left() < 0.8 or time.time() > deadline:
            break
        try:
            cand = center_layout(np.asarray(seed, dtype=float))
        except Exception:
            continue
        if idx < 4 and n < 360:
            try:
                rot = best_global_rotation(cand, coarse=48, fine=14)
                if layout_side(rot) < layout_side(cand):
                    cand = rot
            except Exception:
                pass
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]

    heavy = n <= 260

    if heavy and n > 1 and time_left() > 1.4 and time.time() < deadline:
        try:
            bl, bs, _, _ = squeeze_phase(n, best_layout, best_side, rng, deadline)
            if bs < best_side - 1e-12:
                res = certify_candidate(n, bl)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    current_layout = best_layout.copy()
    current_side = best_side
    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
    delta = 0.004
    fails = 0
    it = 0

    def pairs_for(arr):
        if n <= 24:
            return np.triu_indices(n, 1)
        return neighbor_pairs(arr, radius=OPT_RADIUS + 0.6, max_pairs=40000)

    while time_left() > 0.55 and time.time() < deadline:
        it += 1
        if best_side < current_side - 1e-9 or fails > 12:
            current_layout = best_layout.copy()
            current_side = best_side
        target = current_side * (1.0 - delta)
        if target < 1e-9:
            break
        move = int(rng.integers(0, 112))
        cand_arr = None
        try:
            if move >= 108 and motifs is not None:
                start = cavity_substitute(n, current_layout, motifs, rng)
                if start is not None:
                    f2, s2 = pairs_for(start)
                    out = pbd_repair(start, target, n, f2, s2, rng,
                                     iters=125 if n < 400 else 72)
                    if out is not None:
                        cand_arr = out[0]
            elif move >= 100:
                start = cluster_rotate_layout(current_layout, rng)
                if start is not None:
                    f2, s2 = pairs_for(start)
                    out = pbd_repair(start, target, n, f2, s2, rng,
                                     iters=110 if n < 400 else 65)
                    if out is not None:
                        cand_arr = out[0]
            elif move < 20:
                out = pbd_repair(current_layout, target, n, first, second, rng,
                                 iters=140 if n < 400 else 80)
                if out is not None:
                    cand_arr = out[0]
            elif move < 36 and heavy:
                out, s, ov = direct_relax(current_layout, n, first, second, penalty=110.0, maxiter=90)
                if ov <= 1e-8:
                    cand_arr = out
            elif move < 52:
                sigma = 0.003 + 0.012 / math.sqrt(n + 1.0)
                start = perturb_layout(current_layout, rng, sigma * (1.0 + rng.random()),
                                       0.02 + 0.05 * rng.random(), rotate_prob=0.04)
                if heavy:
                    rel, _ = relax_energy(start, target, n, first, second, maxiter=80)
                    start = rel
                f2, s2 = (first, second) if not heavy else pairs_for(start)
                out = pbd_repair(start, target, n, f2, s2, rng,
                                 iters=120 if n < 400 else 70)
                if out is not None:
                    cand_arr = out[0]
            elif move < 68:
                if seeds and rng.random() < 0.55:
                    start = center_layout(np.asarray(seeds[int(rng.integers(0, len(seeds)))], dtype=float)).copy()
                else:
                    start = random_start_layout(n, min(current_side * 1.02, target * 1.05), rng)
                if heavy:
                    rel, _ = relax_energy(start, target, n, first, second, maxiter=70)
                    start = rel
                f2, s2 = pairs_for(start)
                out = pbd_repair(start, target, n, f2, s2, rng,
                                 iters=110 if n < 400 else 65)
                if out is not None:
                    cand_arr = out[0]
            elif move < 84:
                start = random_start_layout(n, target * 1.05, rng)
                f2, s2 = pairs_for(start)
                out = pbd_repair(start, target, n, f2, s2, rng,
                                 iters=130 if n < 400 else 70)
                if out is not None:
                    cand_arr = out[0]
            elif move < 94 and heavy:
                rel, _ = relax_energy(current_layout, target, n, first, second, maxiter=90)
                out = pbd_repair(rel, target, n, first, second, rng, iters=110)
                if out is not None:
                    cand_arr = out[0]
            else:
                ang = float(rng.normal(0.0, 0.025))
                start = rotate_layout(current_layout, ang)
                if heavy:
                    rel, _ = relax_energy(start, target, n, first, second, maxiter=70)
                    start = rel
                f2, s2 = (first, second) if not heavy else pairs_for(start)
                out = pbd_repair(start, target, n, f2, s2, rng,
                                 iters=90 if n < 400 else 55)
                if out is not None:
                    cand_arr = out[0]
            if cand_arr is not None:
                res = certify_candidate(n, cand_arr)
                if res is not None:
                    s = res[1]
                    improved = False
                    if s < best_side - 1e-12:
                        best_layout, best_side = res[0], res[1]
                        first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
                        current_layout, current_side = best_layout.copy(), best_side
                        fails = 0
                        delta = min(0.06, delta * 1.6)
                        improved = True
                    if not improved:
                        if s <= current_side * (1.0 + 0.003) and s < best_side * 1.04:
                            current_layout, current_side = res[0], s
                        fails += 1
                        delta *= 0.82
                        if delta < 2e-6:
                            delta = 0.004
                else:
                    fails += 1
                    delta *= 0.8
            else:
                fails += 1
                delta *= 0.8
        except Exception:
            fails += 1
            delta *= 0.8
        if fails > 55:
            if seeds and rng.random() < 0.6:
                current_layout = center_layout(np.asarray(seeds[int(rng.integers(0, len(seeds)))], dtype=float)).copy()
                current_side = layout_side(current_layout)
            else:
                current_layout = best_layout.copy()
                current_side = best_side
            delta = 0.003 + 0.012 * rng.random()
            fails = 0
            if time_left() < 0.9:
                break
        if it > 520 and time_left() < 1.0:
            break

    if heavy and n > 1 and time_left() > 1.2 and time.time() < deadline:
        try:
            bl, bs, _, _ = squeeze_phase(n, best_layout, best_side, rng, deadline, max_rounds=30)
            if bs < best_side - 1e-12:
                res = certify_candidate(n, bl)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    try:
        if time_left() > 0.35:
            rot = best_global_rotation(best_layout, coarse=120, fine=40)
            res = certify_candidate(n, rot)
            if res is not None and res[1] < best_side - 1e-12:
                best_layout, best_side = res[0], res[1]
    except Exception:
        pass
    return best_layout, best_side


def main():
    puzzles = []
    try:
        loaded_puzzles = json.loads((ROOT / "puzzles.json").read_text())
        if isinstance(loaded_puzzles, list):
            puzzles = loaded_puzzles
    except Exception:
        puzzles = []

    requested = int(sys.argv[1]) if len(sys.argv) > 1 else None

    cached = {}
    if INCUMBENTS.exists():
        try:
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                cached = loaded
        except Exception:
            cached = {}

    layouts = {kk: val for kk, val in cached.items() if isinstance(val, list)}
    rng = np.random.default_rng()

    if requested is None:
        out = {}
        merged = dict(cached)
        keys = puzzles if puzzles else sorted(layouts.keys(), key=lambda x: int(x) if str(x).isdigit() else 0)
        for n in keys:
            key = str(n)
            arr = None
            if key in layouts:
                res = certify_candidate(int(n), layouts[key])
                if res is not None:
                    arr = res[0]
            if arr is None:
                arr = center_layout(grid_layout(int(n)))
            out[key] = arr.tolist()
            if key not in merged:
                merged[key] = out[key]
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
    if key in layouts:
        res = certify_candidate(n, layouts[key])
        if res is not None:
            best_layout, best_side, best_result = res

    if best_layout is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side, best_result = res
        else:
            best_layout, best_side = g, layout_side(g)

    def write_output(kk, layout):
        key_str = str(kk)
        n_val = int(key_str)
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        valid_new = False
        new_side = layout_side(arr)
        try:
            er = evaluate_layout(n_val, arr.tolist())
            valid_new = bool(getattr(er, "valid", False))
            if valid_new:
                new_side = float(er.side_length)
        except Exception:
            valid_new = False
        merged = dict(cached)
        if valid_new:
            old = merged.get(key_str)
            if old is not None:
                try:
                    old_arr = np.asarray(old, dtype=float)
                    old_side = layout_side(old_arr)
                    if new_side <= old_side + 1e-9:
                        merged[key_str] = arr.tolist()
                except Exception:
                    merged[key_str] = arr.tolist()
            else:
                merged[key_str] = arr.tolist()
        else:
            if key_str in merged:
                try:
                    arr = center_layout(wrap_angles(np.asarray(merged[key_str], dtype=float)))
                except Exception:
                    pass
        try:
            INCUMBENTS.write_text(json.dumps(merged))
        except Exception:
            pass
        out = {key_str: merged.get(key_str, arr.tolist())}
        try:
            RESULT.write_text(json.dumps(out))
        except Exception:
            pass

    if n <= 1:
        write_output(key, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side, best_result = res
        write_output(key, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.75

    try:
        if time_left() > 1.2:
            rot = best_global_rotation(best_layout, coarse=96, fine=30)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
    except Exception:
        pass

    seeds = []
    if n >= 5 and time_left() > 1.5:
        try:
            mosaic_deadline = min(deadline, time.time() + 2.1)
            seeds = mosaic_candidates(n, layouts, rng, mosaic_deadline, max_candidates=28, beam=8)
        except Exception:
            seeds = []

    try:
        if n >= 4:
            seeds.append(staggered_grid_layout(n))
            seeds.append(rotate_layout(staggered_grid_layout(n), math.pi / 4.0))
    except Exception:
        pass

    motifs = []
    if n >= 4 and time_left() > 1.2:
        try:
            motifs = make_motif_library(n, layouts)
            if motifs and time_left() > 1.0:
                cav_deadline = min(deadline, time.time() + (1.45 if n <= 190 else 0.95))
                bl, bs = cavity_improve(n, best_layout, best_side, motifs, rng, cav_deadline)
                if bs < best_side - 1e-12:
                    res = certify_candidate(n, bl)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side, best_result = res
        except Exception:
            motifs = []

    if time_left() > 1.0:
        try:
            sl, ss = search_hybrid(n, best_layout, best_side, seeds, rng, deadline, motifs=motifs)
            if ss < best_side - 1e-12:
                res = certify_candidate(n, sl)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
        except Exception:
            pass

    final = center_layout(np.asarray(best_layout, dtype=float))
    try:
        if time_left() > 0.35:
            rot = best_global_rotation(final, coarse=150, fine=52)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    final = center_layout(res[0])
                    best_side = res[1]
                    best_result = res[2]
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
