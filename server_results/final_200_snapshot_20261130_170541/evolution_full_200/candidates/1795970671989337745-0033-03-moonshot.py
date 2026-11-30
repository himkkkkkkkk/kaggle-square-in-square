import json, math, os, signal, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree
from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")

STATS = {"phases": {}, "exceptions": [], "valid_seeds": 0, "accepted_improvements": 0}
PROCESS_START = time.time()
WALL_BUDGET = 7.20
HARD_BUDGET = 8.80

def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)

def phase_stat(name):
    return STATS["phases"].setdefault(name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0})

def record_exception(phase, error):
    if len(STATS["exceptions"]) < 60:
        STATS["exceptions"].append({
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error)[:240]
        })

def geo_bounds(a):
    xy = a[:, :2]; th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (float(np.min(xy[:, 0] - h)), float(np.max(xy[:, 0] + h)),
            float(np.min(xy[:, 1] - h)), float(np.max(xy[:, 1] + h)))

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
              if sides[i] <= sides[(i - 1) % cnum] + 1e-12
              and sides[i] <= sides[(i + 1) % cnum] + 1e-12]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 8)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(lambda aa: rotated_side(arr, float(aa)),
                                  bounds=(a0 - span, a0 + span),
                                  method="bounded",
                                  options={"xatol": 1e-13, "maxiter": 40})
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, a_test
    for a_test in np.linspace(best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)

def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    return center_layout(np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float))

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
    t1 = np.abs(dx * uix + dy * uiy) - (0.5 + 0.5 * (np.abs(ujx * uix + ujy * uiy) + np.abs(vjx * uix + vjy * uiy)))
    t2 = np.abs(dx * vix + dy * viy) - (0.5 + 0.5 * (np.abs(ujx * vix + ujy * viy) + np.abs(vjx * vix + vjy * viy)))
    t3 = np.abs(dx * ujx + dy * ujy) - (0.5 + 0.5 * (np.abs(uix * ujx + uiy * ujy) + np.abs(vix * ujx + viy * ujy)))
    t4 = np.abs(dx * vjx + dy * vjy) - (0.5 + 0.5 * (np.abs(uix * vjx + uiy * vjy) + np.abs(vix * vjx + viy * vjy)))
    return np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))

def pair_data(a, first, second):
    P = len(first)
    if P == 0:
        return (np.zeros((0, 4), dtype=float), np.zeros((0, 4, 2), dtype=float),
                np.zeros((0, 4), dtype=float), np.zeros((0, 4), dtype=float))
    x, y, th = a[:, 0], a[:, 1], a[:, 2]
    c = np.cos(th); s = np.sin(th)
    axes = np.empty((P, 4, 2), dtype=float)
    axes[:, 0, 0] = c[first]; axes[:, 0, 1] = s[first]
    axes[:, 1, 0] = -s[first]; axes[:, 1, 1] = c[first]
    axes[:, 2, 0] = c[second]; axes[:, 2, 1] = s[second]
    axes[:, 3, 0] = -s[second]; axes[:, 3, 1] = c[second]
    dui = axes[:, :, 0] * c[first, None] + axes[:, :, 1] * s[first, None]
    dvi = axes[:, :, 0] * (-s[first, None]) + axes[:, :, 1] * c[first, None]
    duj = axes[:, :, 0] * c[second, None] + axes[:, :, 1] * s[second, None]
    dvj = axes[:, :, 0] * (-s[second, None]) + axes[:, :, 1] * c[second, None]
    H = 0.5 * (np.abs(dui) + np.abs(dvi) + np.abs(duj) + np.abs(dvj))
    delta = np.stack((x[first] - x[second], y[first] - y[second]), axis=1)
    dot_d = np.sum(axes * delta[:, None, :], axis=2)
    return np.abs(dot_d) - H, axes, dot_d, H

def neighbor_pairs(layout, radius=1.55, max_pairs=250000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(r=float(radius), output_type="ndarray")
    except Exception:
        pairs = None
    if pairs is None or len(pairs) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1])

def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
    if n <= 260:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=1.75, max_pairs=300000)
        if len(first) == 0:
            first, second = np.triu_indices(n, 1)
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
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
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

def pair_list(a, n, radius=1.90, max_pairs=120000):
    if n <= 70:
        return np.triu_indices(n, 1)
    f, s = neighbor_pairs(a, radius=radius, max_pairs=max_pairs)
    if len(f) == 0 and n <= 160:
        return np.triu_indices(n, 1)
    return f, s

def pack_penalty_grad(z, n, first, second, rho_fit, rho_ov, L):
    x = z[0:3 * n:3]; y = z[1:3 * n:3]; th = z[2:3 * n:3]
    c = np.cos(th); s = np.sin(th)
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
        ci = c[first]; si = s[first]; cj = c[second]; sj = s[second]
        dx = x[first] - x[second]; dy = y[first] - y[second]
        uix, uiy = ci, si; vix, viy = -si, ci
        ujx, ujy = cj, sj; vjx, vjy = -sj, cj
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
        uk_x = ax_x[row, kmax]; uk_y = ax_y[row, kmax]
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
    z[0::3] = a[:, 0]; z[1::3] = a[:, 1]; z[2::3] = a[:, 2]
    lb = np.full(3 * n, -float(target) / 2.0)
    ub = np.full(3 * n, float(target) / 2.0)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds_list = list(zip(lb, ub))
    for rho in (60.0, 600.0, 6000.0):
        if time_left() < 0.05:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(12, iters // 2)
        try:
            z = minimize(pack_penalty_grad, z,
                         args=(n, first, second, 18.0 * rho, rho, float(target)),
                         method="L-BFGS-B", jac=True, bounds=bounds_list,
                         options={"maxiter": iters, "maxfun": 3 * iters,
                                  "ftol": 1e-12, "gtol": 1e-8}).x
        except Exception as error:
            record_exception("penalty_lbfgs", error)
            return None
    new = np.empty((n, 3), dtype=float)
    new[:, 0] = z[0::3]; new[:, 1] = z[1::3]; new[:, 2] = z[2::3]
    new = center_layout(wrap_angles(new))
    if not np.all(np.isfinite(new)):
        return None
    if max_overlap_layout(new) > 5e-7:
        return None
    if layout_side(new) > float(target) + 2e-4:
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

def shrink_relax(base, target, rng, max_iter=80, heat=0.0, stop_at=None):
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
        if time_left() < 0.04:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        a = clamp_to_square(a, target)
        if a is None:
            return None
        if heat > 0.0 and it % 4 == 0:
            k = max(1, min(len(a) // 20, len(a)))
            idx = rng.choice(len(a), size=k, replace=False)
            decay = max(0.0, 1.0 - it / float(max_iter))
            a[idx, 2] += rng.normal(0.0, heat * decay, size=len(idx))
            a = wrap_angles(a)
        first, second = neighbor_pairs(a, radius=1.55, max_pairs=250000)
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
        dot = dot_d[ids, kaxis[ids]]
        sgn = np.where(dot >= 0.0, 1.0, -1.0)
        v = axis * sgn[:, None]
        delta = np.minimum(-max_sep[ids], 1.5)
        f1 = first[ids]; f2 = second[ids]
        disp = np.zeros((len(a), 2), dtype=float)
        for d in range(2):
            disp[:, d] = (np.bincount(f1, weights=0.5 * delta * v[:, d], minlength=len(a)) -
                          np.bincount(f2, weights=0.5 * delta * v[:, d], minlength=len(a)))
        deg = np.bincount(f1, minlength=len(a)) + np.bincount(f2, minlength=len(a))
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

# --- new constructive primitive: corner staircases + central rotated lattice ---

SIGNS = [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)]

def central_cells(r, s, theta):
    if r <= 0 or s <= 0:
        return np.zeros((0, 3), dtype=float)
    c = math.cos(theta); st = math.sin(theta)
    e1x, e1y = c, st
    e2x, e2y = -st, c
    pts = []
    for i in range(r):
        for j in range(s):
            a = i - (r - 1) / 2.0
            b = j - (s - 1) / 2.0
            x = a * e1x + b * e2x
            y = a * e1y + b * e2y
            pts.append([x, y, theta])
    return np.array(pts, dtype=float)

def capacity(S, central, corner_order, max_depth, target_corner, build=False):
    q = 0 if central is None else len(central)
    if q > 0:
        h = 0.5 * (np.abs(np.cos(central[:, 2])) + np.abs(np.sin(central[:, 2])))
        if (np.any(np.abs(central[:, 0]) + h > S / 2 + 1e-9) or
                np.any(np.abs(central[:, 1]) + h > S / 2 + 1e-9)):
            return 0, None
    max_idx = min(max_depth, int(math.floor(S - 1 + 1e-9)))
    if max_idx < 0:
        max_idx = 0
    corners_data = []
    for cid in corner_order:
        sx, sy = SIGNS[cid]
        ii, jj = np.meshgrid(np.arange(max_idx + 1), np.arange(max_idx + 1), indexing='ij')
        ii = ii.ravel(); jj = jj.ravel()
        x = sx * (S / 2 - 0.5 - ii)
        y = sy * (S / 2 - 0.5 - jj)
        if q > 0:
            sep = _batch_sep(x, y, np.zeros_like(x), central)
            keep = np.min(sep, axis=1) >= -1e-7
            ii = ii[keep]; jj = jj[keep]; x = x[keep]; y = y[keep]
        order = np.lexsort((jj, ii, ii + jj))
        ii = ii[order]; jj = jj[order]; x = x[order]; y = y[order]
        corners_data.append((ii, jj, x, y))
    sel_x = np.zeros(0, dtype=float)
    sel_y = np.zeros(0, dtype=float)
    ptrs = [0] * len(corners_data)
    total_corner = 0
    target = target_corner
    while total_corner < target:
        progress = False
        for k, (ii, jj, x, y) in enumerate(corners_data):
            if ptrs[k] >= len(x):
                continue
            while ptrs[k] < len(x):
                xi = x[ptrs[k]]; yi = y[ptrs[k]]; ptrs[k] += 1
                if sel_x.size:
                    dx = np.abs(sel_x - xi)
                    dy = np.abs(sel_y - yi)
                    if np.any((dx < 1.0 - 1e-9) & (dy < 1.0 - 1e-9)):
                        continue
                sel_x = np.append(sel_x, xi)
                sel_y = np.append(sel_y, yi)
                total_corner += 1
                progress = True
                break
        if not progress:
            break
    total = q + total_corner
    if build:
        arr_c = central.copy() if q > 0 else np.zeros((0, 3), dtype=float)
        if total_corner > 0:
            arr_corn = np.column_stack([sel_x, sel_y, np.zeros(total_corner)])
            arr = np.vstack([arr_c, arr_corn]) if len(arr_c) else arr_corn
        else:
            arr = arr_c
        return total, arr
    return total, None

def build_template(n, r, s, theta, corner_order, rng, deadline, max_depth=11):
    q = r * s
    if q > n:
        return None
    central = central_cells(r, s, theta) if q > 0 else np.zeros((0, 3), dtype=float)
    if len(central) != q:
        return None
    target_corner = n - q
    if target_corner < 0:
        return None
    if target_corner == 0:
        arr = center_layout(wrap_angles(central))
        if len(arr) == n and is_overlap_free(arr, tol=1e-6):
            return arr
        return None
    lb = math.sqrt(n)
    if q > 0:
        h = 0.5 * (np.abs(np.cos(central[:, 2])) + np.abs(np.sin(central[:, 2])))
        half_ext = max(np.max(np.abs(central[:, 0]) + h), np.max(np.abs(central[:, 1]) + h))
        lb = max(lb, 2 * half_ext)
    hi = max(lb * 1.5, 2 * math.sqrt(n) + 4, 12.0)
    for _ in range(4):
        cap, _ = capacity(hi, central, corner_order, max_depth, target_corner)
        if cap >= n:
            break
        hi *= 1.5
    else:
        return None
    lo = lb
    for _ in range(18):
        if deadline is not None and time.time() > deadline:
            return None
        mid = 0.5 * (lo + hi)
        cap, _ = capacity(mid, central, corner_order, max_depth, target_corner)
        if cap >= n:
            hi = mid
        else:
            lo = mid
    S = hi * 1.000002
    cap, arr = capacity(S, central, corner_order, max_depth, target_corner, build=True)
    if cap < n or arr is None or len(arr) != n:
        S2 = hi * 1.01
        cap, arr = capacity(S2, central, corner_order, max_depth, target_corner, build=True)
        if cap < n or arr is None or len(arr) != n:
            return None
    arr = center_layout(wrap_angles(arr))
    if not is_overlap_free(arr, tol=1e-6):
        return None
    return arr

def generate_templates(n, rng):
    templates = [(0, 0, 0.0)]
    qset = set()
    for frac in (1 / 5, 1 / 4, 1 / 3, 2 / 5, 1 / 2):
        q = max(1, int(n * frac))
        if 1 <= q <= n:
            qset.add(q)
    for k in range(2, 13):
        q = k * k
        if q <= n:
            qset.add(q)
    for q in qset:
        for r in range(1, min(13, q + 1)):
            if q % r == 0:
                s = q // r
                if s <= 12:
                    if r == s:
                        angles = [math.pi / 4, 0.436, 0.0, -math.pi / 4]
                    else:
                        angles = [math.pi / 4, 0.436, 0.0, -0.436]
                    for th in angles:
                        templates.append((r, s, th))
    for _ in range(40):
        r = int(rng.integers(1, 11))
        s = int(rng.integers(1, 11))
        if r * s <= n and r * s >= max(1, n // 6):
            th = float(rng.choice([math.pi / 4, -math.pi / 4, 0.436, -0.436, 0.0, 0.35, -0.35]))
            templates.append((r, s, th))
    seen = set(); uniq = []
    for r, s, th in templates:
        key = (r, s, round(th, 6))
        if key not in seen:
            seen.add(key)
            uniq.append((r, s, th))
    def score(t):
        r, s, th = t
        q = r * s
        return abs(q - n * 0.3) + 0.2 * abs(r - s)
    uniq.sort(key=score)
    return uniq[:30]

def pick_orders(rng, n, q):
    target = n - q
    orders = []
    if target > 30:
        orders.extend([[0, 1, 2, 3], [0, 2, 1, 3], [1, 3, 0, 2]])
    elif target > 10:
        orders.extend([[0, 2, 1, 3], [0, 1, 2, 3], [0, 2]])
    else:
        orders.extend([[0, 2], [0], [0, 1]])
    perm = [0, 1, 2, 3]
    rng.shuffle(perm)
    orders.append(perm)
    seen = set(); res = []
    for o in orders:
        key = tuple(o)
        if key not in seen:
            seen.add(key)
            res.append(o)
    return res[:3]

# --- persistence ---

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
    res = certify_candidate(nv, layout)
    if res is None:
        old = cache.get(key)
        old_res = certify_candidate(nv, old) if isinstance(old, list) else None
        if old_res is not None:
            out = center_layout(old_res[0]).tolist()
        else:
            g = center_layout(grid_layout(nv))
            gr = certify_candidate(nv, g)
            out = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            if gr is not None:
                cache[key] = out
    else:
        arr, side, _ = res
        old = cache.get(key)
        old_res = certify_candidate(nv, old) if isinstance(old, list) else None
        if old_res is not None and old_res[1] <= side + 1e-12:
            out = center_layout(old_res[0]).tolist()
        else:
            out = center_layout(arr).tolist()
            cache[key] = out
    _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: out})
    try:
        best = layout_side(out) if out else None
    except Exception:
        best = None
    STATS.update({
        "n": nv,
        "seed": int(os.environ.get("SEARCH_SEED", "0")),
        "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
        "best_side": best,
        "final_best_side": best,
        "valid_seeds": int(STATS.get("valid_seeds", 0)),
        "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
        "elapsed": time.time() - PROCESS_START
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

    STATS["n"] = n
    STATS["valid_seeds"] = 0
    STATS["accepted_improvements"] = 0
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
        write_state(n, best_layout if len(best_layout) == n else grid_layout(n), cache)
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side:
            best_layout, best_side = res[0], res[1]
        write_state(n, best_layout, cache)
        return

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            write_state(n, best_layout if best_layout is not None else grid_layout(n), cache)
        except Exception as error:
            record_exception("watchdog", error)
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, _watchdog)
        remaining = HARD_BUDGET - (time.time() - PROCESS_START)
        if remaining > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(remaining))
    except Exception as error:
        record_exception("set_alarm", error)

    def accept(cand, phase):
        nonlocal best_layout, best_side
        stat = phase_stat(phase)
        stat["calls"] += 1
        if cand is None:
            return False
        res = certify_candidate(n, cand)
        if res is None:
            return False
        arr, side, _ = res
        if side < best_side - 1e-9:
            best_layout = arr
            best_side = side
            stat["accepted"] += 1
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
            return True
        return False

    # --- new primitive constructive search ---
    construct_deadline = PROCESS_START + 0.40 * WALL_BUDGET
    templates = generate_templates(n, rng)
    for r, s, theta in templates:
        if time.time() > construct_deadline:
            break
        orders = pick_orders(rng, n, r * s)
        for order in orders:
            if time.time() > construct_deadline:
                break
            stat = phase_stat("construct")
            stat["calls"] += 1
            t0 = time.time()
            arr = build_template(n, r, s, theta, order, rng, construct_deadline)
            stat["seconds"] += time.time() - t0
            if arr is not None:
                stat["valid"] += 1
                STATS["valid_seeds"] = int(STATS.get("valid_seeds", 0)) + 1
                accept(arr, "construct")

    # --- legacy local search on the best seed ---
    if time_left() > 1.0:
        try:
            rot = best_global_rotation(best_layout, coarse=64, fine=18)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot, "rotation")
        except Exception as error:
            record_exception("initial_rotation", error)

    attempt = 0
    max_attempts = 30
    while time_left() > 0.70 and attempt < max_attempts:
        attempt += 1
        low = math.sqrt(n) * 1.0001
        gap = max(0.0, best_side - low)
        frac = min(0.90, 0.02 + 0.08 * attempt)
        target = best_side - gap * frac
        if target <= low:
            target = low + 1e-6
        if target >= best_side - 1e-9:
            target = best_side * 0.999
        base = best_layout.copy()
        if attempt % 3 == 0:
            base = perturb_layout(base, rng, 0.02 + 0.05 * rng.random())
        stop_at = time.time() + max(0.15, min(0.40, time_left() * 0.30))
        stat = phase_stat("shrink")
        stat["calls"] += 1
        t0 = time.time()
        cand = shrink_relax(base, target, rng, max_iter=40, heat=0.0, stop_at=stop_at)
        stat["seconds"] += time.time() - t0
        if cand is not None:
            stat["valid"] += 1
            accept(cand, "shrink")
        if time_left() < 1.0:
            break

    if time_left() > 1.0:
        target = max(math.sqrt(n) * 1.0001, best_side * 0.995)
        stat = phase_stat("penalty")
        stat["calls"] += 1
        t0 = time.time()
        cand = penalty_compact(best_layout, n, rng, target, max_iter=40,
                               stop_at=time.time() + min(1.0, time_left() - 0.5))
        stat["seconds"] += time.time() - t0
        if cand is not None:
            stat["valid"] += 1
            accept(cand, "penalty")

    if time_left() > 0.30:
        try:
            rot = best_global_rotation(best_layout, coarse=128, fine=32)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot, "final_rotation")
        except Exception as error:
            record_exception("final_rotation", error)

    try:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
    except Exception:
        pass

    final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    res = certify_candidate(n, final)
    if res is None:
        res = certify_candidate(n, best_layout)
    if res is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        final = center_layout(res[0]) if res is not None else g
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
            key = str(n)
            old = cache.get(key)
            old_res = certify_candidate(n, old) if isinstance(old, list) else None
            if old_res is not None:
                final = center_layout(old_res[0])
            else:
                g = center_layout(grid_layout(n))
                gr = certify_candidate(n, g)
                final = center_layout(gr[0]) if gr is not None else g
            write_state(n, final, cache)
        except Exception as error2:
            record_exception("main_fallback", error2)

if __name__ == "__main__":
    main()
