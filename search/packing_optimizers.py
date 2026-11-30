"""Continuous, combinatorial and incumbent-transfer search primitives."""
import math, os, time
import numpy as np
from scipy.optimize import minimize, linprog
from scipy.sparse import coo_matrix, vstack
from packing_core import *

def pair_list(a, n, radius=1.90, max_pairs=120000):
    if n <= 70:
        return np.triu_indices(n, 1)
    f, s = neighbor_pairs(a, radius=radius, max_pairs=max_pairs)
    if len(f) == 0 and n <= 160:
        return np.triu_indices(n, 1)
    return f, s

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
        dui = np.stack([np.ones(P), np.zeros(P), cij, sij], axis=1)
        dvi = np.stack([np.zeros(P), np.ones(P), -sij, cij], axis=1)
        duj = np.stack([cij, -sij, np.ones(P), np.zeros(P)], axis=1)
        dvj = np.stack([sij, cij, np.zeros(P), np.ones(P)], axis=1)
        pr = np.stack([pr0, pr1, pr2, pr3], axis=1)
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
        dproj_dth_i = np.where(kmax == 0, dx * vix + dy * viy,
                               np.where(kmax == 1, -(dx * uix + dy * uiy), 0.0))
        dproj_dth_j = np.where(kmax == 2, dx * vjx + dy * vjy,
                               np.where(kmax == 3, -(dx * ujx + dy * ujy), 0.0))
        G = 0.5 * (np.sign(sij) * cij - np.sign(cij) * sij)
        gthi = coeff * (spm * dproj_dth_i - G)
        gthj = coeff * (spm * dproj_dth_j + G)
        F += rho_ov * float(np.sum(e * e))
        gx = gx + np.bincount(first, weights=gxi, minlength=n) + np.bincount(second, weights=-gxi, minlength=n)
        gy = gy + np.bincount(first, weights=gyi, minlength=n) + np.bincount(second, weights=-gyi, minlength=n)
        gth = gth + np.bincount(first, weights=gthi, minlength=n) + np.bincount(second, weights=gthj, minlength=n)
    g = np.empty_like(z)
    g[0:3 * n:3] = gx
    g[1:3 * n:3] = gy
    g[2:3 * n:3] = gth
    return F, g

def energy_grad(flat, n, first, second, half_side):
    """Compatibility wrapper for the original public search-agent interface."""
    return pack_penalty_grad(np.asarray(flat, dtype=float), n, first, second,
                             1.0, 1.0, 2.0 * float(half_side))

def relax_energy(layout, side, n, first, second, maxiter=90):
    """Compatibility L-BFGS-B relaxation used by the repository unit tests."""
    layout = center_layout(np.asarray(layout, dtype=float))
    half = float(side) / 2.0
    x0 = layout.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -half, half)
    x0[1::3] = np.clip(x0[1::3], -half, half)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(energy_grad, x0, args=(n, first, second, half),
                       method="L-BFGS-B", jac=True,
                       bounds=[(-half, half), (-half, half),
                               (-np.pi / 4.0, np.pi / 4.0)] * n,
                       options={"maxiter": maxiter, "ftol": 1e-15,
                                "gtol": 1e-10, "maxls": 35, "maxcor": 20})
        return center_layout(np.asarray(res.x).reshape(n, 3)), res
    except Exception as error:
        record_exception("relax_energy", error)
        return layout, None

def disk_penalty_grad(z, n, first, second, rho_fit, rho_ov, L):
    """Orientation-free inscribed-disk potential for soft-to-square search."""
    x, y = z[0::3], z[1::3]
    half = 0.5 * L
    vx = np.maximum(0.0, np.abs(x) + 0.5 - half)
    vy = np.maximum(0.0, np.abs(y) + 0.5 - half)
    F = rho_fit * float(np.sum(vx * vx + vy * vy))
    gx = 2.0 * rho_fit * vx * np.sign(x)
    gy = 2.0 * rho_fit * vy * np.sign(y)
    if len(first):
        dx, dy = x[first] - x[second], y[first] - y[second]
        dist = np.sqrt(dx * dx + dy * dy + 1e-20)
        e = np.maximum(0.0, 1.0 - dist)
        F += rho_ov * float(np.sum(e * e))
        coeff = -2.0 * rho_ov * e / dist
        cx, cy = coeff * dx, coeff * dy
        gx += (np.bincount(first, weights=cx, minlength=n)
               + np.bincount(second, weights=-cx, minlength=n))
        gy += (np.bincount(first, weights=cy, minlength=n)
               + np.bincount(second, weights=-cy, minlength=n))
    g = np.zeros(3 * n)
    g[0::3], g[1::3] = gx, gy
    return F, g

def soft_square_grad(z, n, first, second, rho_fit, rho_ov, L, alpha):
    """Homotopy from disk overlap (alpha=0) to exact SAT overlap (alpha=1)."""
    Fs, gs = pack_penalty_grad(z, n, first, second, rho_fit, rho_ov, L)
    if alpha >= 1.0:
        return Fs, gs
    Fd, gd = disk_penalty_grad(z, n, first, second, rho_fit, rho_ov, L)
    return alpha * Fs + (1.0 - alpha) * Fd, alpha * gs + (1.0 - alpha) * gd

@tracked_phase("soft_to_square")
def soft_to_square_search(seed, n, seed_value, deadline, max_restarts=4):
    """Anneal a soft disk model into squares with Adam, then certify via SAT.

    Noise lets contact networks reconnect while the shape is still soft. The
    final penalty_compact call is deliberately the original hard-square model;
    a soft candidate is never accepted directly.
    """
    base = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if n < 4 or n > 60 or base.shape != (n, 3):
        return None
    base_side = layout_side(base)
    best, best_side = None, base_side
    fractions = (1.0, 0.997, 0.994, 0.990)
    first, second = pair_list(base, n)
    for trial, frac in enumerate(fractions[:max_restarts]):
        if time.time() > deadline or time_left() < 0.45:
            break
        rng = np.random.default_rng(4 * int(seed_value) + trial)
        target = base_side * frac
        arr = base.copy()
        if base_side > target:
            arr[:, :2] *= target / base_side
        z = arr.ravel().copy()
        m = np.zeros_like(z)
        v = np.zeros_like(z)
        step = 0
        for alpha in (0.0, 0.15, 0.30, 0.50, 0.70, 0.85):
            for _ in range(100):
                step += 1
                _, grad = soft_square_grad(z, n, first, second,
                                           30.0, 300.0, target, alpha)
                grad = grad / max(1, n)
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * grad * grad
                z -= 0.025 * (m / (1.0 - 0.9 ** step)) / (
                    np.sqrt(v / (1.0 - 0.999 ** step)) + 1e-8)
                z += rng.normal(0.0, 0.006 * (1.0 - alpha), len(z))
                z[0::3] = np.clip(z[0::3], -0.5 * target, 0.5 * target)
                z[1::3] = np.clip(z[1::3], -0.5 * target, 0.5 * target)
                z[2::3] = (z[2::3] + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
            if time.time() > deadline:
                break
        arr = np.column_stack([z[0::3], z[1::3], z[2::3]])
        cand = penalty_compact(arr, n, rng, target, max_iter=80,
                               stop_at=min(deadline + 0.25, time.time() + 0.30))
        if cand is not None:
            side = layout_side(cand)
            if side < best_side - 1e-9 and is_overlap_free(cand, tol=1e-7):
                best, best_side = cand, side
    return best

@tracked_phase("penalty_compact")
def penalty_compact(seed, n, rng, target, max_iter=36, stop_at=None):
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
        a[:, :2] *= float(target) / cur_side
        a = center_layout(wrap_angles(a))
        hvec = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
        if np.any(hvec > 0.5 * target + 1e-9):
            return None
    first, second = pair_list(a, n)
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
    for rho in (60.0, 600.0, 6000.0):
        if time_left() < 0.05 or (stop_at is not None and time.time() > stop_at):
            return None
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(12, iters // 2)
        try:
            res = minimize(pack_penalty_grad, z, args=(n, first, second, 18.0 * rho, rho, float(target)),
                           method="L-BFGS-B", jac=True, bounds=bounds_list,
                           options={"maxiter": iters, "maxfun": 3 * iters, "ftol": 1e-12, "gtol": 1e-8})
            z = res.x
        except Exception as error:
            record_exception("penalty_lbfgs", error)
            return None
    new = np.empty((n, 3), dtype=float)
    new[:, 0] = z[0::3]
    new[:, 1] = z[1::3]
    new[:, 2] = z[2::3]
    new = center_layout(wrap_angles(new))
    if not np.all(np.isfinite(new)) or max_overlap_layout(new) > 5e-7 or layout_side(new) > float(target) + 2e-4:
        return None
    return new

@tracked_phase("lbfgsb_search")
def lbfgsb_search(seed, n, rng, stop_at=None):
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    best = None
    best_side = float("inf")
    if is_overlap_free(a, tol=1e-6):
        best = a.copy()
        best_side = layout_side(a)
    cur = a.copy()
    cur_side = best_side if best is not None else layout_side(a)
    n_outer = 3 if n <= 60 else 2 if n <= 150 else 1
    for _ in range(n_outer):
        if time_left() < 0.50 or (stop_at is not None and time.time() > stop_at):
            break
        found = False
        if n <= 60:
            fracs = (0.90, 0.94, 0.97, 0.985, 0.993, 0.997)
        elif n <= 150:
            fracs = (0.95, 0.975, 0.988, 0.995, 0.998)
        else:
            fracs = (0.975, 0.990, 0.996)
        for frac in fracs:
            if time_left() < 0.45 or (stop_at is not None and time.time() > stop_at):
                break
            target = cur_side * frac
            cand = penalty_compact(cur, n, rng, target,
                                   max_iter=(60 if n <= 60 else 44 if n <= 150 else 30), stop_at=stop_at)
            if cand is None:
                continue
            sd = layout_side(cand)
            if sd < cur_side - 1e-9 and is_overlap_free(cand, tol=5e-7):
                cur = cand
                cur_side = sd
                if sd < best_side - 1e-9:
                    best = cand.copy()
                    best_side = sd
                found = True
                break
        if not found:
            break
    return best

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

def lp_solve(arr, n, rng, randomize=0.0, all_pairs=None):
    a = np.asarray(arr, dtype=float)
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return center_layout(a), layout_side(a)
    if all_pairs is None:
        all_pairs = n <= 140
    if all_pairs:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=2.10, max_pairs=250000)
        if len(first) == 0:
            if n <= 250:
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
        sep_valid = np.where(valid, sep, np.inf)
        k = np.argmin(sep_valid, axis=1)
        all_invalid = ~np.any(valid, axis=1)
        if np.any(all_invalid):
            k[all_invalid] = np.argmax(sep[all_invalid], axis=1)
    idx = np.arange(P)
    a_sel = axes[idx, k]
    H_sel = H[idx, k]
    sgn = np.where(dot_d[idx, k] >= 0.0, 1.0, -1.0)
    data = np.concatenate([-sgn * a_sel[:, 0], -sgn * a_sel[:, 1], sgn * a_sel[:, 0], sgn * a_sel[:, 1]])
    row_idx = np.tile(np.arange(P), 4)
    col_idx = np.concatenate([first, first + n, second, second + n])
    A_pair = coo_matrix((data, (row_idx, col_idx)), shape=(P, 2 * n + 1))
    b_pair = -(H_sel + 1e-8)
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    C = 4 * n
    data_c = np.empty(2 * C, dtype=float)
    row_c = np.repeat(np.arange(C), 2)
    col_c = np.empty(2 * C, dtype=int)
    b_c = np.empty(C, dtype=float)
    for i in range(n):
        hi = h[i]
        base = 4 * i
        data_c[base * 2] = 2.0
        col_c[base * 2] = i
        data_c[base * 2 + 1] = -1.0
        col_c[base * 2 + 1] = 2 * n
        b_c[base] = -2.0 * hi
        data_c[(base + 1) * 2] = -2.0
        col_c[(base + 1) * 2] = i
        data_c[(base + 1) * 2 + 1] = -1.0
        col_c[(base + 1) * 2 + 1] = 2 * n
        b_c[base + 1] = -2.0 * hi
        data_c[(base + 2) * 2] = 2.0
        col_c[(base + 2) * 2] = n + i
        data_c[(base + 2) * 2 + 1] = -1.0
        col_c[(base + 2) * 2 + 1] = 2 * n
        b_c[base + 2] = -2.0 * hi
        data_c[(base + 3) * 2] = -2.0
        col_c[(base + 3) * 2] = n + i
        data_c[(base + 3) * 2 + 1] = -1.0
        col_c[(base + 3) * 2 + 1] = 2 * n
        b_c[base + 3] = -2.0 * hi
    A_cont = coo_matrix((data_c, (row_c, col_c)), shape=(C, 2 * n + 1))
    A = vstack([A_pair, A_cont]).tocsr()
    b = np.concatenate([b_pair, b_c])
    c_obj = np.zeros(2 * n + 1)
    c_obj[2 * n] = 1.0
    bounds_list = [(None, None)] * (2 * n) + [(0.0, None)]
    try:
        res = linprog(c_obj, A_ub=A, b_ub=b, bounds=bounds_list, method="highs")
    except Exception as error:
        record_exception("lp_solve", error)
        return None
    if not res.success:
        return None
    new_arr = a.copy()
    new_arr[:, 0] = res.x[:n]
    new_arr[:, 1] = res.x[n:2 * n]
    new_arr = center_layout(wrap_angles(new_arr))
    return new_arr, layout_side(new_arr)

@tracked_phase("lp_compact")
def lp_compact(arr, n, rng, randomize=0.0, max_outer=2):
    cur = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
    if len(cur) != n or not np.all(np.isfinite(cur)):
        return None
    last = None
    for _ in range(max_outer):
        if time_left() < 0.12:
            break
        res = lp_solve(cur, n, rng, randomize=randomize, all_pairs=n <= 140)
        if res is None:
            break
        new, _ = res
        if is_overlap_free(new, tol=1e-7):
            return new, layout_side(new)
        cur = new
        last = new
    if last is not None and is_overlap_free(last, tol=1e-6):
        return last, layout_side(last)
    return None

@tracked_phase("angle_lp_search")
def angle_lp_search(n, rng, seed_layout, seed_side, deadline, max_trials=160):
    if n < 2 or time.time() > deadline:
        return None
    try:
        best = center_layout(wrap_angles(np.asarray(seed_layout, dtype=float)))
    except Exception:
        return None
    if best.ndim != 2 or best.shape != (n, 3) or not np.all(np.isfinite(best)):
        return None
    best_side = float(seed_side)
    if not np.isfinite(best_side) or best_side <= 1e-12:
        return None
    base_pos = best[:, :2].copy()
    base_th = best[:, 2].copy()
    choices = np.array([0.0, math.pi / 4.0, -math.pi / 4.0,
                        math.pi / 8.0, -math.pi / 8.0], dtype=float)
    all_pairs = n <= 140
    trial = 0
    same = 0
    while trial < int(max_trials) and time.time() < deadline:
        trial += 1
        u = float(rng.random())
        if u < 0.58:
            th = base_th.copy()
            if n <= 20:
                k = max(1, int(0.20 * n))
            elif n <= 80:
                k = max(1, int(0.10 * n))
            else:
                k = max(1, int(0.04 * n))
            k = min(k, n)
            idx = rng.choice(n, size=k, replace=False)
            sigma = 0.025 + 0.22 * float(rng.random())
            th[idx] += rng.normal(0.0, sigma, size=k)
            pos = base_pos.copy()
            if rng.random() < 0.55:
                target = best_side * (1.0 - 0.012 * float(rng.random()))
                scale = target / max(best_side, 1e-12)
                pos *= scale
            pos += rng.normal(0.0, 0.0025 * best_side, size=pos.shape)
        elif u < 0.82:
            th = base_th.copy()
            k = max(1, int(0.30 * n) if n <= 30 else int(0.12 * n))
            k = min(k, n)
            idx = rng.choice(n, size=k, replace=False)
            if rng.random() < 0.55:
                th[idx] = rng.choice(choices, size=k)
            else:
                th[idx] = rng.uniform(-math.pi / 4.0, math.pi / 4.0, size=k)
            pos = base_pos + rng.normal(0.0, 0.045 * best_side, size=base_pos.shape)
        else:
            if rng.random() < 0.30:
                th = np.zeros(n, dtype=float)
            elif rng.random() < 0.50:
                th = rng.choice(choices, size=n)
            else:
                th = rng.uniform(-math.pi / 4.0, math.pi / 4.0, size=n)
            L0 = best_side * (0.90 + 0.22 * float(rng.random()))
            pos = rng.uniform(-0.5 * L0, 0.5 * L0, size=(n, 2))
        th = (th + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
        pos = np.asarray(pos, dtype=float)
        if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(th)):
            continue
        arr = np.column_stack([pos, th])
        rnd = 0.20 if (trial % 11 == 0) else 0.0
        try:
            res = lp_solve(arr, n, rng, randomize=rnd, all_pairs=all_pairs)
        except Exception as error:
            record_exception("angle_lp_solve", error)
            res = None
        if res is None:
            same += 1
            continue
        new, sd = res
        if new is None or sd is None:
            same += 1
            continue
        try:
            new = center_layout(wrap_angles(np.asarray(new, dtype=float)))
        except Exception:
            same += 1
            continue
        if new.shape != (n, 3) or not np.all(np.isfinite(new)):
            same += 1
            continue
        if float(sd) < best_side - 1e-9 and is_overlap_free(new, tol=1e-7):
            best = new
            best_side = float(sd)
            base_pos = best[:, :2].copy()
            base_th = best[:, 2].copy()
            same = 0
        else:
            same += 1
        if same > max(40, int(0.55 * max_trials)) and n > 140:
            break
    return best, best_side

@tracked_phase("snap_repair")
def snap_grid_repair(layout, n, rng):
    if n < 3 or time_left() < 1.35:
        return None
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    b = a.copy()
    b[:, 2] = np.round(b[:, 2] / (math.pi / 4.0)) * (math.pi / 4.0)
    b = wrap_angles(center_layout(b))
    res = lp_solve(b, n, rng, randomize=0.0, all_pairs=n <= 140)
    if res is None:
        return None
    new, _ = res
    if not is_overlap_free(new, tol=1e-7):
        return None
    return new

@tracked_phase("incumbent_subset_transfer")
def incumbent_subset_seeds(n, cache):
    """Reuse larger self-generated incumbents; every subset remains feasible.

    Greedily delete the square giving the smallest resulting bounding box.
    This transfers newly discovered frames/chains to nearby unsolved sizes.
    """
    out = []
    for m in range(n + 1, min(200, n + 4) + 1):
        raw = cache.get(str(m))
        if not isinstance(raw, list) or len(raw) != m:
            continue
        try:
            arr = center_layout(wrap_angles(np.asarray(raw, dtype=float)))
            if arr.shape != (m, 3) or not np.all(np.isfinite(arr)):
                continue
            while len(arr) > n:
                sides = [layout_side(np.delete(arr, i, axis=0))
                         for i in range(len(arr))]
                arr = np.delete(arr, int(np.argmin(sides)), axis=0)
            out.append(center_layout(arr))
        except Exception as error:
            record_exception("incumbent_subset_transfer_item", error)
    return out
