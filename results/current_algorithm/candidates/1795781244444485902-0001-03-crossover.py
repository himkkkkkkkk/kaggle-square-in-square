import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INCUMBENTS = HERE / "incumbents.json"
BLOCKS_FILE = HERE / "blocks.json"
RESULT = HERE / "result.json"

TIME_LIMIT = 8.1
START_TIME = time.time()

LOCAL_N_MAX = 360
CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8

EXTRA_BLOCKS = {}


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


def half_box(theta):
    """Half of the axis-aligned extent of a unit square rotated by theta."""
    return 0.5 * (np.abs(np.cos(theta)) + np.abs(np.sin(theta)))


def bounds(arr):
    h = half_box(arr[:, 2])
    return (float(np.min(arr[:, 0] - h)), float(np.max(arr[:, 0] + h)),
            float(np.min(arr[:, 1] - h)), float(np.max(arr[:, 1] + h)))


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
        c, s = math.cos(angle), math.sin(angle)
        x = arr[:, 0].copy()
        y = arr[:, 1].copy()
        arr[:, 0] = c * x - s * y
        arr[:, 1] = s * x + c * y
        arr[:, 2] += angle
    return wrap_angles(center_layout(arr))


def rotated_side(arr, angle):
    c, s = math.cos(angle), math.sin(angle)
    xr = c * arr[:, 0] - s * arr[:, 1]
    yr = s * arr[:, 0] + c * arr[:, 1]
    h = half_box(arr[:, 2] + angle)
    return float(max(np.max(xr + h) - np.min(xr - h),
                     np.max(yr + h) - np.min(yr - h)))


def best_global_rotation(layout, coarse=96, fine=24):
    """Cheap 1-D scan over global rotations followed by bounded refinement."""
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    minima = [i for i in range(cnum)
              if sides[i] <= sides[(i - 1) % cnum] + 1e-12
              and sides[i] <= sides[(i + 1) % cnum] + 1e-12]
    minima = sorted(minima or [int(order[0])], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle = float(angles[int(order[0])])
    best_side = float(sides[int(order[0])])
    keep = 8 if cnum >= 64 else 3
    for idx in minima[:min(len(minima), keep)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(lambda a: rotated_side(arr, float(a)),
                                  bounds=(a0 - span, a0 + span),
                                  method="bounded",
                                  options={"xatol": 1e-13, "maxiter": 48})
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
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
    return center_layout(arr)


# ---------------------------------------------------------------------------
# overlap kernel
# ---------------------------------------------------------------------------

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
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1])


def _pair_terms(x, y, c, s, first, second):
    """Separating-axis separation for every (first, second) pair."""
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


def certify_layout(n, cand):
    """Full geometric + evaluator certification of a candidate layout."""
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


# ---------------------------------------------------------------------------
# repair / relaxation engines
# ---------------------------------------------------------------------------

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
    """Position-based shrink: clip inside the box, then push overlapping pairs apart."""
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
        c, s = np.cos(arr[:, 2]), np.sin(arr[:, 2])
        h = 0.5 * (np.abs(c) + np.abs(s))
        lo, hi = -half + h, half - h
        if np.any(lo > hi + 1e-12):
            return None
        arr[:, 0] = np.clip(arr[:, 0], lo, hi)
        arr[:, 1] = np.clip(arr[:, 1], lo, hi)
        if len(first) == 0:
            break
        axes, delta, _, _, _, _, _, _, dot_d, sep = _pair_terms(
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
    h = half_box(arr[:, 2])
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
    axes, delta, dui, dvi, duj, dvj, _, _, dot_d, sep = _pair_terms(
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
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s, first, second, 1.0, energy)
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def relax_energy(layout, side, n, first, second, maxiter=90):
    """L-BFGS-B inside a fixed box of the requested side."""
    layout = center_layout(np.asarray(layout, dtype=float))
    half = side / 2.0
    x0 = layout.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -half, half)
    x0[1::3] = np.clip(x0[1::3], -half, half)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(energy_grad, x0, args=(n, first, second, half),
                       method="L-BFGS-B", jac=True,
                       bounds=[(-half, half), (-half, half),
                               (-np.pi / 4.0, np.pi / 4.0)] * n,
                       options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10,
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
    """Unconstrained-box relaxation that minimises the current bounding side."""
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
        res = minimize(direct_energy_grad, x0, args=(n, first, second, float(penalty)),
                       method="L-BFGS-B", jac=True,
                       bounds=[(-limit, limit), (-limit, limit),
                               (-np.pi / 4.0, np.pi / 4.0)] * n,
                       options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10,
                                "maxls": 40, "maxcor": 20})
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


# ---------------------------------------------------------------------------
# symmetry reduction (construction) -- c4 and c2 orbit parametrisations
# ---------------------------------------------------------------------------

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
    bounds_list = [(-limit, limit), (-limit, limit),
                   (-np.pi / 4.0, np.pi / 4.0)] * m
    if c:
        bounds_list.append((-np.pi / 4.0, np.pi / 4.0))
    try:
        res = minimize(sym_energy_grad, np.asarray(z0, dtype=float),
                       args=(n, kind, m, c, half_side, first, second),
                       method="L-BFGS-B", jac=True, bounds=bounds_list,
                       options={"maxiter": int(maxiter), "ftol": 1e-13, "gtol": 1e-8,
                                "maxls": 30, "maxcor": 20})
        return np.asarray(res.x, dtype=float)
    except Exception:
        return np.asarray(z0, dtype=float)


def symmetry_attempt(n, target_side, rng, tries=2):
    """Build a fully symmetric candidate that fits inside `target_side`."""
    kind, m, c = sym_spec(n)
    if m <= 0 or target_side <= 1e-9:
        return None
    first, second = np.triu_indices(n, 1)
    limit = max(3.0, 0.9 * target_side + 1.5)
    best, best_s = None, float("inf")
    for att in range(max(1, int(tries))):
        if time_left() < 0.8:
            break
        tz = max(0.55, target_side * (1.0 - 0.004 * (att + 1)))
        z0 = init_sym(n, kind, m, c, tz, rng)
        z = optimize_sym(z0, n, kind, m, c, 0.5 * tz, first, second, limit,
                         maxiter=56 if att == 0 else 42)
        arr = make_sym_layout(z, n, kind, m, c)
        try:
            rot = best_global_rotation(arr, coarse=32, fine=8)
            if layout_side(rot) < layout_side(arr):
                arr = rot
        except Exception:
            pass
        got = pbd_repair(arr, tz, n, first, second, rng, iters=90)
        if got is not None and is_overlap_free(got[0]):
            s = layout_side(got[0])
            if s < best_s:
                best, best_s = got[0], s
    return best


# ---------------------------------------------------------------------------
# randomised box exploration (used as a move and as a small-n construction)
# ---------------------------------------------------------------------------

def random_box_attempt(n, target_side, rng, tries=3):
    if target_side <= 1e-9 or n > 60:
        return None
    half = 0.5 * target_side
    first, second = np.triu_indices(n, 1)
    best, best_s = None, float("inf")
    for _ in range(max(1, int(tries))):
        if time_left() < 0.6:
            break
        ang = np.where(rng.random(n) < 0.3,
                       rng.choice([np.pi / 4.0, -np.pi / 4.0], size=n), 0.0)
        ext = half_box(ang)
        lim = np.maximum(half - ext, 1e-3)
        arr = np.stack([rng.uniform(-1.0, 1.0, n) * lim,
                        rng.uniform(-1.0, 1.0, n) * lim, ang], axis=1)
        rel, _ = relax_energy(arr, target_side, n, first, second, maxiter=80)
        got = pbd_repair(rel, target_side, n, first, second, rng, iters=80)
        if got is not None and is_overlap_free(got[0]):
            s = layout_side(got[0])
            if s < best_s:
                best, best_s = got[0], s
    return best


# ---------------------------------------------------------------------------
# composition construction: reuse a cached m-square block in a grid corner
# ---------------------------------------------------------------------------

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
    arr = np.vstack([blk, np.asarray(rest, dtype=float)]) if rest else blk
    return wrap_angles(center_layout(arr))


def build_composition_seeds(n, layouts, rng, deadline, budget=56):
    seeds = []
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or k < 3 or n > 1800:
        return seeds
    b_candidates = list(range(k - 1, max(1, k - 7), -1))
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
                        seeds.append(cand)
                        budget -= 1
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
            seeds.append(wrap_angles(center_layout(np.vstack([arr, [x, y, theta]]))))
    return seeds


# ---------------------------------------------------------------------------
# local search moves
# ---------------------------------------------------------------------------

def rigid_cluster_move(layout, rng, first, second):
    """Rotate a connected cluster of touching squares as a rigid body."""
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
    cluster, seen, q = [seed], {seed}, [seed]
    while q and len(cluster) < target_size:
        i = q.pop(0)
        neigh = adj[i]
        if not neigh:
            continue
        for oi in rng.permutation(len(neigh)):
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
    arr[idx, :2] += rng.normal(0.0, 0.04 + 0.06 / math.sqrt(n), 2)
    return wrap_angles(center_layout(arr))


def portfolio_search(n, incumbent, inc_side, alternates, rng, deadline):
    """Adaptive shrink / shake / relax portfolio driven by observed successes."""
    best_layout = center_layout(np.asarray(incumbent, dtype=float)).copy()
    best_side = float(inc_side)
    work_layout = best_layout.copy()
    work_side = best_side
    first, second = neighbor_pairs(work_layout, radius=OPT_RADIUS)

    moves = ["shrink", "direct", "shake", "clip", "cluster", "rotate"]
    if n <= 48:
        moves.append("random")
    kind, m, c = sym_spec(n)
    if 4 <= n <= 160 and m > 0:
        moves.append("sym")
    weights = np.ones(len(moves), dtype=float)
    delta = 0.004
    fails = 0
    it = 0
    alt_pos = 0

    def adopt(arr):
        nonlocal best_layout, best_side, work_layout, work_side
        res = certify_layout(n, arr)
        if res is None:
            return False
        arr2, s2, _ = res
        gain = False
        if s2 < work_side - 1e-12:
            work_layout, work_side = arr2, s2
            gain = True
        if s2 < best_side - 1e-12:
            best_layout, best_side = arr2, s2
        return gain

    while time.time() < deadline and time_left() > 0.5 and it < 600:
        it += 1
        base = min(work_side, best_side * 1.01)
        target = base * (1.0 - delta)
        if target <= 1e-9:
            break
        sel = int(rng.choice(len(moves), p=weights / weights.sum()))
        name = moves[sel]
        improved = False
        try:
            if name == "shrink":
                got = pbd_repair(work_layout, target, n, first, second, rng, iters=150)
                if got is not None:
                    improved = adopt(got[0])
            elif name == "direct":
                mi = 110 if n <= 120 else 70
                out, s_out, ov = direct_relax(work_layout, n, first, second,
                                              penalty=110.0, maxiter=mi)
                if ov <= 1e-8:
                    improved = adopt(out)
                if not improved and time_left() > 0.9:
                    got = pbd_repair(out, min(s_out, target), n, first, second,
                                     rng, iters=110)
                    if got is not None and adopt(got[0]):
                        improved = True
            elif name == "shake":
                sigma = 0.003 + 0.012 / math.sqrt(n)
                start = perturb_layout(work_layout, rng, sigma * (1.0 + rng.random()),
                                       0.02 + 0.05 * rng.random(), rotate_prob=0.04)
                rel, _ = relax_energy(start, target, n, first, second, maxiter=110)
                got = pbd_repair(rel, target, n, first, second, rng, iters=130)
                if got is not None:
                    improved = adopt(got[0])
            elif name == "clip":
                rel, _ = relax_energy(work_layout, target, n, first, second, maxiter=120)
                got = pbd_repair(rel, target, n, first, second, rng, iters=130)
                if got is not None:
                    improved = adopt(got[0])
            elif name == "cluster":
                start = rigid_cluster_move(work_layout, rng, first, second)
                rel, _ = relax_energy(start, target, n, first, second, maxiter=105)
                got = pbd_repair(rel, target, n, first, second, rng, iters=125)
                if got is not None:
                    improved = adopt(got[0])
            elif name == "rotate":
                start = rotate_layout(work_layout, float(rng.normal(0.0, 0.03)))
                rel, _ = relax_energy(start, target, n, first, second, maxiter=100)
                got = pbd_repair(rel, target, n, first, second, rng, iters=120)
                if got is not None:
                    improved = adopt(got[0])
            elif name == "random":
                got = random_box_attempt(n, target, rng, tries=3)
                if got is not None:
                    improved = adopt(got)
            elif name == "sym":
                got = symmetry_attempt(n, target, rng, tries=1)
                if got is not None:
                    improved = adopt(got)
        except Exception:
            improved = False

        if improved:
            fails = 0
            weights[sel] = min(20.0, weights[sel] * 1.25)
            delta = min(0.05, delta * 1.5)
            first, second = neighbor_pairs(work_layout, radius=OPT_RADIUS)
        else:
            fails += 1
            weights[sel] = max(0.05, weights[sel] * 0.93)
            delta *= 0.75
            if delta < 2e-6:
                delta = 0.004
            if fails >= 18:
                fails = 0
                if alt_pos < len(alternates):
                    work_layout = center_layout(
                        np.asarray(alternates[alt_pos], dtype=float)).copy()
                    work_side = layout_side(work_layout)
                    alt_pos += 1
                else:
                    work_layout = best_layout.copy()
                    work_side = best_side
                first, second = neighbor_pairs(work_layout, radius=OPT_RADIUS)
    return best_layout, best_side


def large_n_squeeze(n, layout, side, rng, deadline):
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    for _ in range(6):
        if time_left() < 1.3 or time.time() > deadline:
            break
        f, s2 = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
        target = best_side * 0.997
        got = pbd_repair(best_layout, target, n, f, s2, rng, iters=60)
        if got is None:
            break
        res = certify_layout(n, got[0])
        if res is None or res[1] >= best_side - 1e-12:
            break
        best_layout, best_side = res[0], res[1]
    return best_layout, best_side


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def main():
    try:
        puzzles = json.loads((ROOT / "puzzles.json").read_text())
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
    if BLOCKS_FILE.exists():
        try:
            extra = json.loads(BLOCKS_FILE.read_text())
            if isinstance(extra, dict):
                for kk, val in extra.items():
                    if isinstance(val, list):
                        EXTRA_BLOCKS[kk] = val
        except Exception:
            pass

    layouts = {k: v for k, v in cached.items() if isinstance(v, list)}
    rng = np.random.default_rng()

    def write_output(key, layout):
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        merged = dict(cached)
        merged[key] = arr.tolist()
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
        out[key] = merged[key]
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
                    if not evaluate_layout(n, layout).valid:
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
        except Exception:
            arr = None
        if (arr is not None and arr.ndim == 2 and arr.shape[1] == 3
                and len(arr) == n and np.all(np.isfinite(arr))):
            try:
                er = evaluate_layout(n, arr.tolist())
            except Exception:
                er = None
            if er is not None and getattr(er, "valid", False):
                best_layout, best_side, best_result = arr, float(er.side_length), er

    if best_layout is None:
        g = center_layout(grid_layout(n))
        try:
            er = evaluate_layout(n, g.tolist())
            if getattr(er, "valid", False):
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
                if getattr(er, "valid", False) and float(er.side_length) < best_side - 1e-12:
                    best_layout, best_side, best_result = g, float(er.side_length), er
            except Exception:
                pass
        write_output(key, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.7

    # 1. cheap global-rotation polish of the incumbent
    try:
        if time_left() > 1.2:
            rot = best_global_rotation(best_layout, coarse=96, fine=30)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_layout(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
    except Exception:
        pass

    # 2. construction phase: composition blocks, insertion, symmetry orbits
    seeds = []
    if n >= 6 and time_left() > 2.6:
        try:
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

    alternates = []
    for idx, seed in enumerate(seeds[:16]):
        if time_left() < 1.1:
            break
        s_seed = layout_side(seed)
        if s_seed >= best_side - 1e-9:
            continue
        if idx < 4:
            try:
                rot = best_global_rotation(seed, coarse=56, fine=16)
                if layout_side(rot) < layout_side(seed):
                    seed = rot
            except Exception:
                pass
        res = certify_layout(n, seed)
        if res is None:
            continue
        if res[1] < best_side - 1e-12:
            best_layout, best_side, best_result = res
        elif res[1] < best_side * 1.06:
            alternates.append(res[0])

    # symmetry orbits are both an acceptance path and a diverse restart state
    if 4 <= n <= 160 and time_left() > 2.2:
        try:
            budget = max(0.7, min(2.1, time_left() - 1.9))
            sym_deadline = min(deadline, time.time() + budget)
            symcand = symmetry_attempt(n, best_side * 0.992, rng, tries=4)
            while (symcand is not None and time.time() < sym_deadline
                   and time_left() > 1.4):
                res = certify_layout(n, symcand)
                if res is None:
                    break
                if res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
                    break
                if res[1] < best_side * 1.06:
                    alternates.append(res[0])
                break
        except Exception:
            pass

    if len(alternates) > 6:
        alternates.sort(key=layout_side)
        alternates = alternates[:6]

    # 3. search phase
    if n <= LOCAL_N_MAX and time_left() > 1.0:
        try:
            start_layout = best_layout
            start_side = best_side
            if alternates and layout_side(alternates[0]) < best_side * 0.998:
                res = certify_layout(n, alternates[0])
                if res is not None:
                    start_layout, start_side = res[0], res[1]
            sl, ss = portfolio_search(n, start_layout, start_side, alternates,
                                      rng, deadline)
            if ss < best_side - 1e-12:
                res = certify_layout(n, sl)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
        except Exception:
            pass
    elif n > LOCAL_N_MAX and time_left() > 2.0:
        try:
            sl, ss = large_n_squeeze(n, best_layout, best_side, rng, deadline)
            if ss < best_side - 1e-12:
                res = certify_layout(n, sl)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
        except Exception:
            pass

    # 4. final certification + write
    final = center_layout(np.asarray(best_layout, dtype=float))
    try:
        if time_left() > 0.42:
            rot = best_global_rotation(final, coarse=150, fine=52)
            if layout_side(rot) < best_side - 1e-12:
                er = evaluate_layout(n, rot.tolist())
                if getattr(er, "valid", False) and float(er.side_length) < best_side - 1e-12:
                    final = center_layout(rot)
                    best_side = float(er.side_length)
                    best_result = er
    except Exception:
        pass

    ok = False
    try:
        ok = bool(getattr(evaluate_layout(n, final.tolist()), "valid", False))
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
