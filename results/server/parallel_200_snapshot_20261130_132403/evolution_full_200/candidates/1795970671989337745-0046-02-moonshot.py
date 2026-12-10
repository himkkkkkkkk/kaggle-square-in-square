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
WALL_BUDGET = 7.35
HARD_BUDGET = 8.85


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0})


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


def rotated_side(a, angle):
    c, s = math.cos(angle), math.sin(angle)
    xr = c * a[:, 0] - s * a[:, 1]
    yr = s * a[:, 0] + c * a[:, 1]
    th = a[:, 2] + angle
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return float(max(np.max(xr + h) - np.min(xr - h), np.max(yr + h) - np.min(yr - h)))


def rotate_layout(layout, angle):
    a = np.asarray(layout, dtype=float).copy()
    if len(a) and abs(angle) > 1e-15:
        c, s = math.cos(angle), math.sin(angle)
        x, y = a[:, 0].copy(), a[:, 1].copy()
        a[:, 0] = c * x - s * y
        a[:, 1] = s * x + c * y
        a[:, 2] += angle
    return wrap_angles(center_layout(a))


@tracked_phase("best_global_rotation")
def best_global_rotation(layout, coarse=48, fine=12):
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
    for idx in minima[:min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 32},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, a_test
    for a_test in np.linspace(best_angle - span, best_angle + span, max(4, int(fine))):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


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


def self_sep(x, y, th):
    c = np.cos(th)
    s = np.sin(th)
    dx = 2.0 * x
    dy = 2.0 * y
    du = dx * c + dy * s
    dv = -dx * s + dy * c
    return np.maximum(np.abs(du) - 1.0, np.abs(dv) - 1.0)


def generate_candidates(S, angles, rng, offsets=None):
    half = 0.5 * float(S)
    if offsets is None:
        offsets = [
            (float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.5, 0.5)))
            for _ in range(2)
        ]
    M = int(math.ceil(S + 2.0))
    ii, jj = np.meshgrid(
        np.arange(-M, M + 1, dtype=float),
        np.arange(-M, M + 1, dtype=float),
        indexing="ij",
    )
    ii = ii.ravel()
    jj = jj.ravel()
    xs, ys, ts = [], [], []
    for th in angles:
        ct = math.cos(th)
        st = math.sin(th)
        h = 0.5 * (abs(ct) + abs(st))
        ux, uy = ct, st
        vx, vy = -st, ct
        for ox, oy in offsets:
            x = ox + ii * ux + jj * vx
            y = oy + ii * uy + jj * vy
            mask = (
                (x >= -half + h - 1e-9)
                & (x <= half - h + 1e-9)
                & (y >= -half + h - 1e-9)
                & (y <= half - h + 1e-9)
            )
            if not np.any(mask):
                continue
            xs.append(x[mask])
            ys.append(y[mask])
            ts.append(np.full(int(mask.sum()), th))
    if not xs:
        return np.zeros((0, 3), dtype=float)
    arr = np.column_stack([np.concatenate(xs), np.concatenate(ys), np.concatenate(ts)])
    rounded = np.round(arr, 6)
    _, idx = np.unique(rounded, axis=0, return_index=True)
    arr = arr[idx]
    if len(arr) > 8000:
        arr = arr[rng.choice(len(arr), size=8000, replace=False)]
    return arr


def greedy_select_symmetric(cx, cy, cth, h, rng, max_runs=3):
    C = len(cx)
    if C < h or h <= 0:
        return None
    base_valid = self_sep(cx, cy, cth) >= -1e-7
    for _ in range(max_runs):
        valid = base_valid.copy()
        selected = []
        ok = True
        for _step in range(h):
            idx = np.nonzero(valid)[0]
            if len(idx) == 0:
                ok = False
                break
            score = rng.random(len(idx))
            pick = int(idx[int(np.argmax(score))])
            selected.append(pick)
            valid[pick] = False
            px, py, pth = cx[pick], cy[pick], cth[pick]
            sep_p = _batch_sep(cx, cy, cth, np.array([[px, py, pth]], dtype=float))[:, 0]
            sep_m = _batch_sep(cx, cy, cth, np.array([[-px, -py, pth]], dtype=float))[:, 0]
            valid &= (sep_p >= -1e-7) & (sep_m >= -1e-7)
        if ok and len(selected) == h:
            return np.column_stack([cx[selected], cy[selected], cth[selected]])
    return None


def add_extra_square(full, n, S, rng, angles, offsets):
    cand = generate_candidates(S, angles, rng, offsets)
    if len(cand) == 0:
        return None
    sep = _batch_sep(cand[:, 0], cand[:, 1], cand[:, 2], full)
    feasible = np.min(sep, axis=1) >= -1e-6
    if not np.any(feasible):
        return None
    mnx, mxx, mny, mxy = geo_bounds(full)
    idx = np.nonzero(feasible)[0]
    hc = 0.5 * (np.abs(np.cos(cand[idx, 2])) + np.abs(np.sin(cand[idx, 2])))
    nmnx = np.minimum(mnx, cand[idx, 0] - hc)
    nmxx = np.maximum(mxx, cand[idx, 0] + hc)
    nmny = np.minimum(mny, cand[idx, 1] - hc)
    nmxy = np.maximum(mxy, cand[idx, 1] + hc)
    side_new = np.maximum(nmxx - nmnx, nmxy - nmny)
    pick = int(idx[int(np.argmin(side_new))])
    return np.vstack([full, cand[pick]])


def build_symmetric_seed(n, S, angles, offsets, rng):
    if n <= 1:
        return grid_layout(n)
    h = n // 2
    target_h = h
    if target_h <= 0:
        return None
    cand = generate_candidates(S, angles, rng, offsets)
    if len(cand) < target_h:
        return None
    sel = greedy_select_symmetric(cand[:, 0], cand[:, 1], cand[:, 2], target_h, rng, max_runs=2)
    if sel is None:
        return None
    copy = sel.copy()
    copy[:, 0] *= -1.0
    copy[:, 1] *= -1.0
    full = np.vstack([sel, copy])
    if n % 2 == 1:
        full = add_extra_square(full, n, S, rng, angles, offsets)
        if full is None:
            return None
    if len(full) != n:
        return None
    full = center_layout(wrap_angles(full))
    if not is_overlap_free(full, tol=1e-7):
        return None
    if layout_side(full) > S + 1e-6:
        return None
    return full


def pair_list(a, n):
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    return np.triu_indices(n, 1)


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
        dproj_dth_i = np.where(kmax == 0, dx * vix + dy * viy, np.where(kmax == 1, -(dx * uix + dy * uiy), 0.0))
        dproj_dth_j = np.where(kmax == 2, dx * vjx + dy * vjy, np.where(kmax == 3, -(dx * ujx + dy * ujy), 0.0))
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
        if time_left() < 0.05:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(10, iters // 2)
        try:
            z = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 18.0 * rho, rho, float(target)),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_list,
                options={"maxiter": iters, "maxfun": 3 * iters, "ftol": 1e-12, "gtol": 1e-8},
            ).x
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
    if max_overlap_layout(new) > 5e-7:
        return None
    if layout_side(new) > float(target) + 2e-4:
        return None
    return new


@tracked_phase("small_multistart")
def small_multistart(n, best_layout, best_side, rng, deadline):
    if n > 18:
        return best_layout, best_side
    LB = math.sqrt(n)
    attempts = 0
    angle_choices = np.array([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 8.0, -math.pi / 8.0, 0.2, -0.2, 0.4, -0.4])
    while time.time() < deadline and time_left() > 0.20 and attempts < 28:
        attempts += 1
        lo = LB * 1.0001
        hi = min(best_side * 0.995, LB * 1.35)
        if hi <= lo:
            hi = best_side * 0.995
        if hi <= lo:
            break
        target = lo + rng.random() * (hi - lo)
        angs = rng.choice(angle_choices, size=n)
        xy = rng.uniform(-target / 2.0, target / 2.0, size=(n, 2))
        seed = center_layout(wrap_angles(np.column_stack([xy, angs])))
        stop_at = min(deadline, time.time() + max(0.18, min(0.55, (deadline - time.time()) * 0.45)))
        cand = penalty_compact(seed, n, rng, target, max_iter=44, stop_at=stop_at)
        if cand is None:
            continue
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-9:
            best_layout, best_side = res[0], res[1]
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
    return best_layout, best_side


@tracked_phase("structural_symmetric")
def structural_phase(n, best_layout, best_side, rng, deadline):
    if n <= 1:
        return best_layout, best_side
    LB = math.sqrt(n)
    angle_sets = [
        [0.0],
        [math.pi / 4.0, -math.pi / 4.0],
        [0.0, math.pi / 4.0, -math.pi / 4.0],
        [0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 8.0, -math.pi / 8.0, 0.2, -0.2],
    ]
    attempts = 0
    max_attempts = 150 if n <= 60 else 110 if n <= 140 else 80
    while time.time() < deadline and attempts < max_attempts and time_left() > 0.12:
        attempts += 1
        mode = attempts % 6
        if mode == 0:
            S = LB * (1.01 + 0.06 * rng.random())
        elif mode == 1:
            S = best_side * (0.985 - 0.020 * rng.random())
        elif mode == 2:
            S = LB * (1.06 + 0.08 * rng.random())
        elif mode == 3:
            S = LB * (1.12 + 0.10 * rng.random())
        elif mode == 4:
            S = best_side * (0.995 - 0.012 * rng.random())
        else:
            S = LB * (1.02 + 0.16 * rng.random())
        S = max(LB * 1.0001, min(S, best_side * 1.02, LB * 1.45))
        aset = list(angle_sets[int(rng.integers(len(angle_sets)))])
        if rng.random() < 0.35:
            for _ in range(2):
                aset.append(float(rng.uniform(-math.pi / 4.0, math.pi / 4.0)))
        offsets = [
            (float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.5, 0.5)))
            for _ in range(2)
        ]
        cand = build_symmetric_seed(n, S, aset, offsets, rng)
        if cand is None:
            continue
        sd = layout_side(cand)
        if sd >= best_side - 1e-9:
            continue
        if not is_overlap_free(cand, tol=1e-7):
            continue
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-9:
            best_layout, best_side = res[0], res[1]
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
    return best_layout, best_side


@tracked_phase("legacy_refine")
def legacy_refine(n, best_layout, best_side, rng, deadline):
    if time.time() > deadline - 0.08:
        return best_layout, best_side
    LB = math.sqrt(n)
    try:
        rot = best_global_rotation(best_layout, coarse=48 if n <= 160 else 32, fine=12 if n <= 160 else 8)
        if rot is not None and layout_side(rot) < best_side - 1e-10:
            res = certify_candidate(n, rot)
            if res is not None:
                best_layout, best_side = res[0], res[1]
                STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
    except Exception as error:
        record_exception("legacy_rotation", error)
    fracs = (0.035, 0.07, 0.11, 0.16, 0.23, 0.32, 0.44, 0.58)
    for frac in fracs:
        if time.time() > deadline - 0.05 or time_left() < 0.10:
            break
        target = max(LB * 1.0001, best_side - (best_side - LB) * frac)
        if target >= best_side - 1e-10:
            target = best_side * 0.998
        stop_at = min(deadline, time.time() + max(0.16, min(0.52, (deadline - time.time()) * 0.50)))
        cand = penalty_compact(
            best_layout,
            n,
            rng,
            target,
            max_iter=34 if n <= 120 else 24,
            stop_at=stop_at,
        )
        if cand is None:
            continue
        if not is_overlap_free(cand, tol=1e-7):
            continue
        sd = layout_side(cand)
        if sd >= best_side - 1e-9:
            continue
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-9:
            best_layout, best_side = res[0], res[1]
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
    return best_layout, best_side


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
        old_res = certify_candidate(nv, old) if isinstance(old, list) else None
        if old_res is not None and old_res[1] <= side + 1e-12:
            out_val = old
        else:
            out_val = center_layout(arr).tolist()
            cache[key] = out_val
            changed = True
    else:
        old = cache.get(key)
        old_res = certify_candidate(nv, old) if isinstance(old, list) else None
        if old_res is not None:
            out_val = center_layout(old_res[0]).tolist()
        else:
            try:
                g = center_layout(grid_layout(nv))
                gr = certify_candidate(nv, g)
                out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            except Exception as error:
                record_exception("write_state_grid", error)
                out_val = []
            cache[key] = out_val
            changed = True
    if changed:
        _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: out_val})
    try:
        best = layout_side(out_val) if out_val else None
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
        if res is not None:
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

    structural_deadline = PROCESS_START + 0.42 * WALL_BUDGET
    out = structural_phase(n, best_layout, best_side, rng, structural_deadline)
    if out is not None:
        best_layout, best_side = out

    if n <= 18 and time.time() < structural_deadline:
        out = small_multistart(n, best_layout, best_side, rng, structural_deadline)
        if out is not None:
            best_layout, best_side = out

    legacy_deadline = PROCESS_START + WALL_BUDGET
    if time.time() < legacy_deadline:
        out = legacy_refine(n, best_layout, best_side, rng, legacy_deadline)
        if out is not None:
            best_layout, best_side = out

    try:
        if time_left() > 0.25:
            rot = best_global_rotation(best_layout, coarse=96 if n <= 180 else 48, fine=20 if n <= 180 else 10)
            if rot is not None and layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None:
                    best_layout, best_side = res[0], res[1]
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
