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
WALL_BUDGET = 8.6
HARD_BUDGET = 9.5

STATS = {
    "phases": {},
    "exceptions": [],
    "valid_seeds": 0,
    "accepted": 0,
}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 80:
        STATS["exceptions"].append(
            {
                "phase": phase,
                "type": type(error).__name__,
                "message": str(error)[:240],
            }
        )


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
    if a.ndim == 2 and len(a):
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
    return float(
        max(
            np.max(xr + h) - np.min(xr - h),
            np.max(yr + h) - np.min(yr - h),
        )
    )


@tracked_phase("best_global_rotation")
def best_global_rotation(layout, coarse=48, fine=12):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    imin = int(np.argmin(sides))
    minima = [
        i
        for i in range(cnum)
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12
        and sides[i] <= sides[(i + 1) % cnum] + 1e-12
    ]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[: min(len(minima), 8)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 50},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception as error:
            record_exception("rotation_scalar", error)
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


def rect_grid(n, w, ox=0.0, oy=0.0):
    w = max(1, int(w))
    arr = np.array(
        [[i % w + 0.5 + ox, i // w + 0.5 + oy, 0.0] for i in range(n)],
        dtype=float,
    )
    return center_layout(wrap_angles(arr))


def grid_side(n):
    if n <= 0:
        return 0
    best = n
    top = int(math.isqrt(n)) + 4
    for w in range(1, top + 1):
        h = (n + w - 1) // w
        best = min(best, max(w, h))
    return best


def pair_constants(a):
    n = len(a)
    if n <= 1:
        return (
            np.array([], dtype=int),
            np.array([], dtype=int),
            np.zeros((0, 4, 2), dtype=float),
            np.zeros((0, 4), dtype=float),
        )
    first, second = np.triu_indices(n, 1)
    c = np.cos(a[:, 2])
    s = np.sin(a[:, 2])
    axes = np.empty((len(first), 4, 2), dtype=float)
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
    return first, second, axes, H


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    if a.ndim != 2 or a.shape[1] < 3 or len(a) <= 1:
        return -1.0
    first, second, axes, H = pair_constants(a[:, :3])
    if len(first) == 0:
        return -1.0
    dx = a[first, 0] - a[second, 0]
    dy = a[first, 1] - a[second, 1]
    proj = dx[:, None] * axes[:, :, 0] + dy[:, None] * axes[:, :, 1]
    sep = np.abs(proj) - H
    smax = np.max(sep, axis=1)
    ov = np.maximum(0.0, -smax)
    return float(np.max(ov)) if len(ov) else -1.0


def is_overlap_free(layout, tol=1e-7):
    return max_overlap_layout(layout) <= tol


def certify_candidate(n, cand):
    if cand is None:
        return None
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except (TypeError, ValueError) as error:
        record_exception("certify_prepare", error)
        return None
    if (
        arr.ndim != 2
        or arr.shape != (n, 3)
        or not np.all(np.isfinite(arr))
    ):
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


def _batch_sep(cx, cy, cth, squares):
    if len(squares) == 0:
        return np.zeros((len(cx), 0), dtype=float)
    cj = np.cos(squares[:, 2])[None, :]
    sj = np.sin(squares[:, 2])[None, :]
    ujx, ujy = cj, sj
    vjx, vjy = -sj, cj

    ci = np.cos(cth)[:, None]
    si = np.sin(cth)[:, None]
    uix, uiy = ci, si
    vix, viy = -si, ci

    dx = cx[:, None] - squares[None, :, 0]
    dy = cy[:, None] - squares[None, :, 1]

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


def _make_patch(theta, P, Q, fx, fy, H):
    P = int(P)
    Q = int(Q)
    if P <= 0 or Q <= 0:
        return None
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)
    pts = []
    for i in range(P):
        for j in range(Q):
            pts.append([i * ux + j * vx, i * uy + j * vy, theta])
    rel = np.asarray(pts, dtype=float)
    rel[:, 0] -= 0.5 * ((P - 1) * ux + (Q - 1) * vx)
    rel[:, 1] -= 0.5 * ((P - 1) * uy + (Q - 1) * vy)
    rel[:, 0] += float(fx) * H
    rel[:, 1] += float(fy) * H
    return rel


@tracked_phase("patch_build")
def build_patch_at_H(n, H, patches, ox, oy, mode):
    if H <= 0.5:
        return None
    rots_list = []
    for theta, P, Q, fx, fy in patches:
        arr = _make_patch(theta, P, Q, fx, fy, H)
        if arr is None or len(arr) == 0:
            continue
        h = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
        if np.any(np.abs(arr[:, 0]) + h > 0.5 * H + 1e-8):
            return None
        if np.any(np.abs(arr[:, 1]) + h > 0.5 * H + 1e-8):
            return None
        if rots_list:
            prev = np.vstack(rots_list) if len(rots_list) > 1 else rots_list[0]
            sep = _batch_sep(arr[:, 0], arr[:, 1], arr[:, 2], prev)
            if sep.size and np.min(sep) < -1e-7:
                return None
        rots_list.append(arr)

    if rots_list:
        rots = np.vstack(rots_list) if len(rots_list) > 1 else rots_list[0]
    else:
        rots = np.zeros((0, 3), dtype=float)
    R = len(rots)
    if R > n:
        return None

    imin = int(math.ceil(-0.5 * H + 0.5 - float(ox) - 1e-12))
    imax = int(math.floor(0.5 * H - 0.5 - float(ox) + 1e-12))
    jmin = int(math.ceil(-0.5 * H + 0.5 - float(oy) - 1e-12))
    jmax = int(math.floor(0.5 * H - 0.5 - float(oy) + 1e-12))
    if imin > imax or jmin > jmax:
        return None

    xs = np.arange(imin, imax + 1, dtype=float) + float(ox)
    ys = np.arange(jmin, jmax + 1, dtype=float) + float(oy)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    axx = X.ravel()
    axy = Y.ravel()

    if R:
        sep = _batch_sep(axx, axy, np.zeros(len(axx)), rots)
        if sep.size:
            keep = np.min(sep, axis=1) >= -1e-7
            axx = axx[keep]
            axy = axy[keep]

    need = n - R
    if need < 0 or len(axx) < need:
        return None

    if need > 0:
        if mode == 0:
            score = -np.maximum(np.abs(axx), np.abs(axy))
        elif mode == 1:
            score = np.maximum(np.abs(axx), np.abs(axy))
        elif mode == 2:
            score = -(np.abs(axx) + np.abs(axy))
        elif mode == 3:
            score = -(axx + axy)
        elif mode == 4:
            score = axx + axy
        elif mode == 5:
            score = -axx
        elif mode == 6:
            score = axy
        else:
            score = axx * axx + axy * axy
        order = np.argsort(score)[:need]
        axis_pts = np.column_stack(
            [axx[order], axy[order], np.zeros(need, dtype=float)]
        )
    else:
        axis_pts = np.zeros((0, 3), dtype=float)

    if R:
        arr = np.vstack([rots, axis_pts]) if len(axis_pts) else rots.copy()
    else:
        arr = axis_pts.copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


@tracked_phase("auto_build")
def auto_build(n, cfg, rng, deadline):
    patches, ox, oy, mode = cfg
    if not patches:
        return None
    hmax = 0.0
    for theta, P, Q, fx, fy in patches:
        if P > 0 and Q > 0:
            hmax = max(hmax, 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta))))
    lo = max(1.0, 2.0 * hmax + 1e-6, 0.78 * math.sqrt(n))
    high = max(lo + 0.8, grid_side(n) + 0.8, math.sqrt(n) + 2.8)

    best = None
    for extra in (0.0, 1.0, 2.5):
        H = high + extra
        cand = build_patch_at_H(n, H, patches, ox, oy, mode)
        if cand is not None:
            high = H
            best = cand
            break
    if best is None:
        return None

    for _ in range(9):
        if time.time() > deadline:
            break
        mid = 0.5 * (lo + high)
        if mid <= lo + 1e-4:
            break
        cand = build_patch_at_H(n, mid, patches, ox, oy, mode)
        if cand is not None:
            high = mid
            best = cand
        else:
            lo = mid

    cand = build_patch_at_H(n, high, patches, ox, oy, mode)
    if cand is not None:
        best = cand
    return best


def make_config_pool(n):
    angles = [
        0.0,
        0.14,
        -0.14,
        0.28,
        -0.28,
        0.42,
        -0.42,
        0.56,
        -0.56,
        0.68,
        -0.68,
        math.pi / 4.0,
        -math.pi / 4.0,
    ]
    centers = [
        (0.0, 0.0),
        (0.18, 0.18),
        (-0.18, -0.18),
        (0.24, -0.16),
        (-0.24, 0.16),
        (0.30, 0.0),
        (-0.30, 0.0),
        (0.0, 0.30),
        (0.0, -0.30),
        (0.12, 0.28),
        (-0.12, -0.28),
    ]
    pool = []
    for theta in angles:
        for q in (1, 2, 3, 4):
            for rf in (0.40, 0.55, 0.70, 0.85):
                R = max(2, int(float(rf) * n))
                pmax = max(1, (n - 2) // max(1, q))
                p = max(1, min(pmax, R // max(1, q)))
                if p * q < 2 or p * q > n - 2:
                    continue
                for c in centers[:7]:
                    pool.append(
                        (((theta, p, q, c[0], c[1]),), 0.0, 0.0, 0)
                    )

    for th1 in angles[::2]:
        for th2 in angles[1::2]:
            if abs(th1 - th2) < 0.08:
                continue
            for rf in (0.25, 0.35, 0.45, 0.55):
                R = max(3, int(float(rf) * n))
                q1 = 2 if n >= 10 else 1
                q2 = 2 if n >= 10 else 1
                p1 = max(1, (R // 2) // q1)
                p2 = max(1, (R // 2) // q2)
                total = p1 * q1 + p2 * q2
                if total > n - 1:
                    continue
                pool.append(
                    (
                        (
                            (th1, p1, q1, -0.18, -0.18),
                            (th2, p2, q2, 0.18, 0.18),
                        ),
                        0.0,
                        0.0,
                        0,
                    )
                )
                pool.append(
                    (
                        (
                            (th1, p1, q1, -0.22, 0.10),
                            (th2, p2, q2, 0.16, -0.18),
                        ),
                        0.5,
                        0.5,
                        2,
                    )
                )
    return pool


def _overlap_fun_maker(n, first, second, axes, H):
    P = len(first)

    def fun(z):
        x = z[:n]
        y = z[n:]
        if P == 0:
            return 0.0, np.zeros_like(z)
        dx = x[first] - x[second]
        dy = y[first] - y[second]
        proj = dx[:, None] * axes[:, :, 0] + dy[:, None] * axes[:, :, 1]
        sep = np.abs(proj) - H
        kmax = np.argmax(sep, axis=1)
        row = np.arange(P)
        smax = sep[row, kmax]
        e = np.maximum(0.0, -smax)
        F = float(np.sum(e * e))

        coeff = -2.0 * e
        spm = np.sign(proj[row, kmax])
        axx = axes[row, kmax, 0]
        axy = axes[row, kmax, 1]
        fx = coeff * spm * axx
        fy = coeff * spm * axy

        gx = np.bincount(first, weights=fx, minlength=n) - np.bincount(
            second, weights=fx, minlength=n
        )
        gy = np.bincount(first, weights=fy, minlength=n) - np.bincount(
            second, weights=fy, minlength=n
        )
        g = np.empty_like(z)
        g[:n] = gx
        g[n:] = gy
        return F, g

    return fun


@tracked_phase("compact_fixed_L")
def compact_fixed_L(base, L, rng, constants=None, maxiter=40):
    a = center_layout(wrap_angles(np.asarray(base, dtype=float)))
    n = len(a)
    if n == 0 or a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    L = float(L)
    if L <= 1e-9:
        return None

    h = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    if np.any(2.0 * h > L + 1e-9):
        return None

    cur = layout_side(a)
    if cur <= L + 1e-7 and is_overlap_free(a, tol=1e-7):
        return a

    if constants is None:
        constants = pair_constants(a)
    first, second, axes, H = constants

    lo_x = -0.5 * L + h
    hi_x = 0.5 * L - h
    lo_y = -0.5 * L + h
    hi_y = 0.5 * L - h
    if np.any(lo_x > hi_x + 1e-12) or np.any(lo_y > hi_y + 1e-12):
        return None

    scale = min(1.0, L / cur) if cur > 1e-15 else 1.0
    x = a[:, 0] * scale
    y = a[:, 1] * scale
    x = np.clip(x, lo_x, hi_x)
    y = np.clip(y, lo_y, hi_y)
    z = np.concatenate([x, y])

    bounds = np.empty((2 * n, 2), dtype=float)
    bounds[:n, 0] = lo_x
    bounds[:n, 1] = hi_x
    bounds[n:, 0] = lo_y
    bounds[n:, 1] = hi_y
    bounds_list = [(float(b[0]), float(b[1])) for b in bounds]

    fun = _overlap_fun_maker(n, first, second, axes, H)
    try:
        res = minimize(
            fun,
            z,
            jac=True,
            bounds=bounds_list,
            method="L-BFGS-B",
            options={
                "maxiter": int(maxiter),
                "maxfun": max(20, 4 * int(maxiter)),
                "ftol": 1e-13,
                "gtol": 1e-9,
            },
        )
    except Exception as error:
        record_exception("lbfgs_fixed_L", error)
        return None

    new = a.copy()
    new[:, 0] = np.clip(res.x[:n], lo_x, hi_x)
    new[:, 1] = np.clip(res.x[n:], lo_y, hi_y)
    new = center_layout(wrap_angles(new))
    if max_overlap_layout(new) > 1e-7:
        return None
    if layout_side(new) > L + 2e-5:
        return None
    return new


@tracked_phase("shrink_to_target")
def shrink_to_target(base, target, rng, deadline, max_stages=6, maxiter=40):
    a = center_layout(wrap_angles(np.asarray(base, dtype=float)))
    n = len(a)
    if n == 0 or a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if not is_overlap_free(a, tol=1e-7):
        return None
    cur = layout_side(a)
    if cur <= float(target) + 1e-7:
        return None

    const = pair_constants(a)
    improved = False
    for stage in range(int(max_stages)):
        if time.time() > deadline or time_left() < 0.06:
            break
        rem = cur - float(target)
        if rem <= 1e-6:
            break
        step = max(0.004, rem * 0.48)
        if stage == 0:
            step = max(step, 0.010)
        L = max(float(target), cur - step)
        cand = compact_fixed_L(a, L, rng, constants=const, maxiter=maxiter)
        if cand is None:
            L = max(float(target), cur - max(0.002, rem * 0.15))
            if L >= cur - 1e-9:
                break
            cand = compact_fixed_L(a, L, rng, constants=const, maxiter=maxiter)
        if cand is None:
            break
        ns = layout_side(cand)
        if ns >= cur - 1e-8:
            break
        if not is_overlap_free(cand, tol=1e-7):
            break
        a = cand
        cur = ns
        improved = True
        if cur <= float(target) + 1e-6:
            break

    if improved and is_overlap_free(a, tol=1e-7):
        return center_layout(wrap_angles(a))
    return None


def perturb_layout(layout, rng, strength=0.04):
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
        a[idx2, 0] += rng.normal(0.0, strength * 0.04, size=len(idx2))
        a[idx2, 1] += rng.normal(0.0, strength * 0.04, size=len(idx2))
    return wrap_angles(center_layout(a))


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
    old = cache.get(key)
    res = None
    if layout is not None:
        try:
            arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        except (TypeError, ValueError) as error:
            record_exception("write_state_prepare", error)
            arr = None
        if arr is not None:
            res = certify_candidate(nv, arr)

    if res is not None:
        arr, side, _ = res
        old_res = certify_candidate(nv, old) if isinstance(old, list) else None
        if old_res is None or side < old_res[1] - 1e-12:
            out_val = center_layout(arr).tolist()
            cache[key] = out_val
        else:
            out_val = old
    else:
        old_res = certify_candidate(nv, old) if isinstance(old, list) else None
        if old_res is not None:
            out_val = old
        else:
            g = center_layout(grid_layout(nv))
            gr = certify_candidate(nv, g)
            if gr is not None:
                out_val = center_layout(gr[0]).tolist()
            else:
                out_val = g.tolist()
            cache[key] = out_val

    if out_val is None:
        out_val = center_layout(grid_layout(nv)).tolist()
        cache[key] = out_val

    _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: out_val})

    STATS.update(
        {
            "n": nv,
            "seed": int(os.environ.get("SEARCH_SEED", "0")),
            "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
            "elapsed": time.time() - PROCESS_START,
            "best_side": layout_side(out_val) if out_val else None,
            "accepted_improvements": STATS.get("accepted", 0),
            "valid_seeds": STATS.get("valid_seeds", 0),
        }
    )
    _dump_json(STATS_PATH, STATS)


def run_algorithm():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)
    cache = load_incumbents()
    rng = np.random.default_rng(int(os.environ.get("SEARCH_SEED", "0")))
    cold = os.environ.get("SEARCH_COLD_START") == "1"

    cached_res = None
    if key in cache:
        cached_res = certify_candidate(n, cache[key])

    best_layout = None
    best_side = float("inf")
    if (not cold) and cached_res is not None:
        best_layout, best_side = cached_res[0], cached_res[1]
    else:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        else:
            best_layout, best_side = g, layout_side(g)

    STATS["n"] = n
    STATS["seed"] = int(os.environ.get("SEARCH_SEED", "0"))
    STATS["cold_start"] = cold
    STATS["valid_seeds"] = 0
    STATS["accepted"] = 0

    if n <= 1:
        write_state(n, best_layout, cache)
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and (best_layout is None or cold):
            best_layout, best_side = res[0], res[1]
        write_state(n, best_layout, cache)
        return

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("watchdog_cancel", error)
        try:
            write_state(n, best_layout, cache)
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

    def consider(cand, phase_name="accept"):
        nonlocal best_layout, best_side
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except (TypeError, ValueError) as error:
            record_exception("consider_prepare", error)
            return False
        if (
            arr.ndim != 2
            or arr.shape != (n, 3)
            or not np.all(np.isfinite(arr))
        ):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        if not is_overlap_free(arr, tol=1e-7):
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            STATS["accepted"] = STATS.get("accepted", 0) + 1
            stat = phase_stats("accept")
            stat["calls"] += 1
            stat["valid"] += 1
            stat["accepted"] += 1
            return True
        return False

    seeds = []
    diverse = []
    reserve_end = PROCESS_START + max(2.5, 0.36 * WALL_BUDGET)

    approx = int(math.sqrt(n))
    for w in range(max(1, approx - 2), approx + 4):
        arr = rect_grid(n, w)
        res = certify_candidate(n, arr)
        if res is not None:
            arr = res[0]
            s = res[1]
            seeds.append((s, arr, "grid"))
            if s < best_side - 1e-9:
                consider(arr, "grid_seed")

    pool = make_config_pool(n)
    if pool:
        order = rng.permutation(len(pool))
        max_configs = min(len(pool), 95 if n <= 120 else 65)
        for oi in order[:max_configs]:
            if time.time() > reserve_end - 0.25 or time_left() < 0.8:
                break
            cfg = pool[int(oi)]
            arr = auto_build(n, cfg, rng, min(reserve_end, time.time() + 0.18))
            if arr is not None:
                STATS["valid_seeds"] = STATS.get("valid_seeds", 0) + 1
                s = layout_side(arr)
                if is_overlap_free(arr, tol=1e-6):
                    seeds.append((s, arr, "patch"))
                    if s < best_side - 1e-9:
                        consider(arr, "patch_seed")

    seeds.sort(key=lambda item: item[0])
    new_phase_end = PROCESS_START + max(3.2, 0.52 * WALL_BUDGET)

    for s, arr, kind in seeds[:8]:
        if time.time() > new_phase_end - 0.15 or time_left() < 0.5:
            break
        if len(diverse) < 12:
            diverse.append(arr.copy())
        cur = arr
        cur_side = layout_side(cur)

        if time_left() > 0.7:
            rot = best_global_rotation(
                cur, coarse=24 if n > 80 else 32, fine=6
            )
            if (
                rot is not None
                and layout_side(rot) < cur_side - 1e-9
                and is_overlap_free(rot, tol=1e-7)
            ):
                cur = rot
                cur_side = layout_side(cur)
                consider(cur, "seed_rotation")

        low = math.sqrt(n)
        gap = max(0.0, cur_side - low)
        if gap > 0.01:
            target = max(low + 1e-6, cur_side - 0.55 * gap)
        else:
            target = max(low + 1e-6, cur_side * 0.998)

        stop = min(
            new_phase_end,
            time.time()
            + max(0.35, min(0.90, (new_phase_end - time.time()) * 0.45)),
        )
        cand = shrink_to_target(
            cur,
            target,
            rng,
            stop,
            max_stages=5,
            maxiter=46 if n <= 120 else 34,
        )
        if cand is not None:
            if layout_side(cand) < layout_side(cur) - 1e-8:
                cur = cand
                cur_side = layout_side(cur)
            if len(diverse) < 16:
                diverse.append(cand.copy())
            consider(cand, "new_compact")

        if time.time() < new_phase_end - 0.15 and time_left() > 0.6:
            gap2 = max(0.0, cur_side - low)
            target2 = max(low + 1e-6, cur_side - max(0.004, 0.55 * gap2))
            stop2 = min(
                new_phase_end,
                time.time()
                + max(0.30, min(0.70, (new_phase_end - time.time()) * 0.50)),
            )
            cand2 = shrink_to_target(
                cur,
                target2,
                rng,
                stop2,
                max_stages=4,
                maxiter=42 if n <= 120 else 32,
            )
            if cand2 is not None:
                if len(diverse) < 18:
                    diverse.append(cand2.copy())
                consider(cand2, "new_compact2")

    if best_layout is not None and len(diverse) < 20:
        diverse.append(best_layout.copy())

    if time_left() > 0.6:
        rot = best_global_rotation(
            best_layout, coarse=44 if n <= 180 else 32, fine=12
        )
        if rot is not None:
            consider(rot, "post_new_rotation")

    attempt = 0
    local_end = PROCESS_START + WALL_BUDGET
    fracs = [0.02, 0.04, 0.07, 0.11, 0.16, 0.23, 0.32, 0.44, 0.58, 0.74, 0.90]

    while (
        time.time() < local_end - 0.35
        and time_left() > 0.45
        and attempt < 32
    ):
        attempt += 1
        low = math.sqrt(n)
        if best_side <= low + 1e-7:
            break
        gap = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        target = max(low + 1e-6, best_side - max(0.004, gap * frac))
        if target >= best_side - 1e-9:
            target = best_side * 0.999

        if diverse and attempt % 5 == 0:
            base = diverse[int(rng.integers(len(diverse)))].copy()
        elif attempt % 3 == 0:
            base = perturb_layout(best_layout, rng, 0.01 + 0.05 * rng.random())
        else:
            base = best_layout.copy()

        if not is_overlap_free(base, tol=1e-7):
            l0 = layout_side(base)
            const0 = pair_constants(base)
            base = compact_fixed_L(
                base, l0 + 0.12, rng, constants=const0, maxiter=30
            )
            if base is None:
                continue

        stop = min(
            local_end,
            time.time() + max(0.28, min(0.85, time_left() * 0.28)),
        )
        cand = shrink_to_target(
            base,
            target,
            rng,
            stop,
            max_stages=4,
            maxiter=44 if n <= 130 else 32,
        )
        if cand is not None:
            if layout_side(cand) < best_side - 1e-9:
                consider(cand, "local")
            if len(diverse) < 24:
                diverse.append(cand.copy())

        if attempt % 4 == 0 and time_left() > 0.7:
            rot = best_global_rotation(
                best_layout,
                coarse=42 if n <= 160 else 30,
                fine=12 if n <= 160 else 8,
            )
            if rot is not None:
                consider(rot, "local_rotation")

    if time_left() > 0.25:
        rot = best_global_rotation(
            best_layout,
            coarse=64 if n <= 200 else 40,
            fine=16 if n <= 200 else 10,
        )
        if rot is not None:
            consider(rot, "final_rotation")

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("cancel_alarm", error)

    final = None
    if best_layout is not None:
        try:
            final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
        except (TypeError, ValueError) as error:
            record_exception("final_prepare", error)
    res = certify_candidate(n, final) if final is not None else None
    if res is None:
        g = center_layout(grid_layout(n))
        gr = certify_candidate(n, g)
        final = center_layout(gr[0]) if gr is not None else g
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
