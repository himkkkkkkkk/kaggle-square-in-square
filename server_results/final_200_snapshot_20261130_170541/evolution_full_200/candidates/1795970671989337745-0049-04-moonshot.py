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
WALL_BUDGET = 7.0
HARD_BUDGET = 8.5

STATS = {
    "phases": {},
    "exceptions": [],
    "accepted_improvements": 0,
    "valid_seeds": 0,
}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 50:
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
                raise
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
    order = np.argsort(sides)
    imin = int(order[0])
    minima = [
        i
        for i in range(cnum)
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12
        and sides[i] <= sides[(i + 1) % cnum] + 1e-12
    ]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[: min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 40},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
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


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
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
    except Exception:
        return None
    if not getattr(er, "valid", False):
        return None
    return arr, float(er.side_length), er


@tracked_phase("staircase_build")
def build_staircase_seed(n, m, q, phi):
    if m < 1 or n <= 0:
        return None
    T = m * (m + 1) // 2
    base = 2 * T + 2
    if base > n:
        return None
    k = n - base
    if k < 0:
        return None

    patch = []
    hpatch_size = 0.0
    if k > 0:
        qq = max(1, min(int(q), int(k)))
        p = int((k + qq - 1) // qq)
        cphi = math.cos(float(phi))
        sphi = math.sin(float(phi))
        local = []
        idx = 0
        for i in range(p):
            for j in range(qq):
                if idx >= k:
                    break
                u = (i - 0.5 * (p - 1)) * 1.0005
                v = (j - 0.5 * (qq - 1)) * 1.0005
                x = u * cphi - v * sphi
                y = u * sphi + v * cphi
                local.append((x, y, float(phi)))
                idx += 1
            if idx >= k:
                break
        if len(local) != k:
            return None
        lx = np.array([p[0] for p in local])
        ly = np.array([p[1] for p in local])
        mx = 0.5 * (float(np.min(lx)) + float(np.max(lx)))
        my = 0.5 * (float(np.min(ly)) + float(np.max(ly)))
        patch = [[x - mx, y - my, th] for x, y, th in local]
        lx = lx - mx
        ly = ly - my
        h = 0.5 * (abs(cphi) + abs(sphi))
        hpatch_size = max(
            float(np.max(lx) - np.min(lx)),
            float(np.max(ly) - np.min(ly)),
        ) + 2.0 * h

    H = max(
        float(m) + 2.0 + 0.60 * min(max(1, int(q)), 4),
        hpatch_size + 2.2,
        1.5,
    )

    arr = None
    for _ in range(4):
        axis = []
        for j in range(m):
            length = m - j
            y = 0.5 * H - 0.5 - j
            x0 = -0.5 * H + 0.5
            for i in range(length):
                axis.append([x0 + i, y, 0.0])
        for j in range(m):
            length = m - j
            y = -0.5 * H + 0.5 + j
            x0 = 0.5 * H - 0.5
            for i in range(length):
                axis.append([x0 - i, y, 0.0])
        axis.append([-0.5 * H + 0.5, -0.5 * H + 0.5, 0.0])
        axis.append([0.5 * H - 0.5, 0.5 * H - 0.5, 0.0])

        arr = np.asarray(axis + patch, dtype=float)
        if len(arr) != n:
            return None
        arr = center_layout(wrap_angles(arr))
        if max_overlap_layout(arr) <= 1e-6:
            return arr
        H *= 1.15

    return center_layout(wrap_angles(arr))


def generate_staircase_seeds(n, rng, deadline):
    if n < 4:
        return []
    mvals = []
    m = 1
    while 2 * (m * (m + 1) // 2) + 2 <= n:
        mvals.append(m)
        m += 1
    if not mvals:
        return []
    if len(mvals) > 8:
        mvals = mvals[-6:]
    specs = []
    for m in mvals:
        base = 2 * (m * (m + 1) // 2) + 2
        k = n - base
        if k <= 0:
            qvals = [1]
            phis = [0.0]
        else:
            qmax = max(1, min(5, k))
            qvals = sorted(
                set(
                    [
                        1,
                        2,
                        3,
                        4,
                        5,
                        max(1, min(qmax, int(round(math.sqrt(k))))),
                    ]
                )
            )
            qvals = [q for q in qvals if 1 <= q <= k][:5]
            phis = [
                math.pi / 4.0,
                -math.pi / 4.0,
                0.0,
                0.44,
                -0.44,
                0.68,
                -0.68,
                0.24,
                -0.24,
            ]
        for q in qvals:
            for phi in phis:
                if time.time() > deadline:
                    break
                arr = build_staircase_seed(n, m, q, phi)
                if arr is not None:
                    specs.append((layout_side(arr), arr, (m, q, phi)))
            if time.time() > deadline:
                break
        if time.time() > deadline:
            break
    specs.sort(key=lambda item: item[0])
    if len(specs) > 18:
        specs = specs[:18]
    if specs:
        STATS["valid_seeds"] += len(specs)
    return specs


@tracked_phase("project_repair")
def project_repair(seed, target, rng, max_iter=48, stop_at=None):
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    n = len(a)
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if target <= 0.0:
        return None
    cur = layout_side(a)
    if cur <= 1e-15:
        return None
    if target < cur - 1e-13:
        a[:, :2] *= float(target) / cur
        a = center_layout(a)
    hvec = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    if np.any(hvec > 0.5 * target + 1e-9):
        return None
    first, second = np.triu_indices(n, 1)
    for it in range(int(max_iter)):
        if stop_at is not None and time.time() > stop_at:
            return None
        if time_left() < 0.03:
            return None
        a = clamp_to_square(a, target)
        if a is None:
            return None
        sep, axes, dot_d, _ = pair_data(a, first, second)
        max_sep = np.max(sep, axis=1)
        ov = max_sep < -1e-7
        if not np.any(ov):
            if is_overlap_free(a, tol=5e-7):
                return center_layout(wrap_angles(a))
        ids = np.nonzero(ov)[0]
        if len(ids):
            kaxis = np.argmax(sep[ids], axis=1)
            axis = axes[ids, kaxis]
            dot = dot_d[ids, kaxis]
            sgn = np.where(dot >= 0.0, 1.0, -1.0)
            v = axis * sgn[:, None]
            delta = np.minimum(-max_sep[ids], 1.2)
            f1 = first[ids]
            f2 = second[ids]
            disp = np.zeros((n, 2), dtype=float)
            for d in range(2):
                disp[:, d] = (
                    np.bincount(
                        f1, weights=0.5 * delta * v[:, d], minlength=n
                    )
                    - np.bincount(
                        f2, weights=0.5 * delta * v[:, d], minlength=n
                    )
                )
            deg = np.bincount(f1, minlength=n) + np.bincount(
                f2, minlength=n
            )
            disp /= np.maximum(deg, 1)[:, None]
            step = 0.92 if it < 6 else 0.70
            a[:, :2] += step * disp
        if it % 4 == 3:
            kk = max(1, min(n, n // 10))
            idx = rng.choice(n, size=kk, replace=False)
            a[idx, 2] += rng.normal(0.0, 0.002, size=kk)
            a = wrap_angles(a)
    a = clamp_to_square(a, target)
    if a is not None and is_overlap_free(a, tol=5e-7):
        return center_layout(wrap_angles(a))
    return None


def pack_penalty_grad(z, n, first, second, rho_fit, rho_ov, L):
    x = z[0 : 3 * n : 3]
    y = z[1 : 3 * n : 3]
    th = z[2 : 3 * n : 3]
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
    g[0 : 3 * n : 3] = gx
    g[1 : 3 * n : 3] = gy
    g[2 : 3 * n : 3] = gth
    return F, g


@tracked_phase("penalty_compact")
def penalty_compact(seed, n, target, max_iter=24, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    if time_left() < 0.05:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if target < 1.0:
        return None
    cur = layout_side(a)
    if cur <= 1e-15:
        return None
    if cur > target:
        a[:, :2] *= float(target) / cur
        a = center_layout(a)
    hvec = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    if np.any(hvec > 0.5 * target + 1e-9):
        return None

    first, second = np.triu_indices(n, 1)
    z = np.empty(3 * n, dtype=float)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]

    bounds_list = []
    half = 0.5 * float(target)
    for i in range(n):
        bounds_list.append((-half, half))
        bounds_list.append((-half, half))
        bounds_list.append((-math.pi / 4.0, math.pi / 4.0))

    stages = (50.0, 800.0, 7000.0)
    for rho in stages:
        if time_left() < 0.04:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(10, iters // 2)
        try:
            res = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 18.0 * rho, rho, float(target)),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_list,
                options={
                    "maxiter": iters,
                    "maxfun": 3 * iters,
                    "ftol": 1e-12,
                    "gtol": 1e-8,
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
    if max_overlap_layout(new) > 5e-7:
        return None
    if layout_side(new) > float(target) + 2e-4:
        return None
    return new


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
    out_val = cache.get(key)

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
    STATS.update(
        {
            "n": nv,
            "seed": int(os.environ.get("SEARCH_SEED", "0")),
            "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
            "best_side": layout_side(out_val) if out_val else None,
            "elapsed": time.time() - PROCESS_START,
            "valid_seeds": STATS.get("valid_seeds", 0),
            "accepted_improvements": STATS.get("accepted_improvements", 0),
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

    best_layout = None
    best_side = float("inf")

    cold = os.environ.get("SEARCH_COLD_START") == "1"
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

    if n <= 3:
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

    def accept(cand):
        nonlocal best_layout, best_side
        stat = phase_stats("accept")
        stat["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            stat["accepted"] += 1
            STATS["accepted_improvements"] = STATS.get("accepted_improvements", 0) + 1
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
            STATS.update(
                {
                    "n": n,
                    "seed": int(os.environ.get("SEARCH_SEED", "0")),
                    "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
                    "best_side": layout_side(val) if val else None,
                    "elapsed": time.time() - PROCESS_START,
                    "watchdog": True,
                }
            )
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
            best_layout, coarse=48 if n <= 220 else 32, fine=12
        )
        if layout_side(rot) < best_side - 1e-12:
            accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    new_end = PROCESS_START + max(2.4, 0.42 * WALL_BUDGET)

    seeds = generate_staircase_seeds(n, rng, new_end)
    diverse = [arr.copy() for _, arr, _ in seeds[:8]]
    processed = 0

    while time.time() < new_end and time_left() > 1.0:
        if processed < len(seeds):
            base_side, arr, _params = seeds[processed]
        else:
            try:
                mvals = []
                m = 1
                while 2 * (m * (m + 1) // 2) + 2 <= n:
                    mvals.append(m)
                    m += 1
                if not mvals:
                    break
                m = int(rng.choice(mvals[-6:]))
                base = 2 * (m * (m + 1) // 2) + 2
                k = n - base
                if k <= 0:
                    q = 1
                    phi = 0.0
                else:
                    q = int(rng.integers(1, min(5, k) + 1))
                    phi = float(rng.uniform(-0.78, 0.78))
                arr = build_staircase_seed(n, m, q, phi)
                if arr is None:
                    break
                base_side = layout_side(arr)
            except Exception as error:
                record_exception("random_staircase", error)
                break

        processed += 1
        S = layout_side(arr)
        if S < best_side - 1e-10:
            accept(arr)
            if len(diverse) < 12:
                diverse.append(arr.copy())

        gap0 = max(0.0, best_side - math.sqrt(n))
        for frac in (0.02, 0.05, 0.10, 0.16, 0.24, 0.35):
            if time.time() >= new_end or time_left() < 1.0:
                break
            target = best_side - max(0.002, gap0 * frac)
            low = math.sqrt(n) + 1e-5
            if target <= low:
                target = low
            if target >= min(S, best_side) - 1e-6:
                continue
            stop = min(new_end, time.time() + 0.16)
            try:
                cand = project_repair(
                    arr, target, rng, max_iter=42, stop_at=stop
                )
            except Exception as error:
                record_exception("seed_project", error)
                cand = None
            if cand is not None:
                accept(cand)
                if len(diverse) < 12:
                    diverse.append(cand.copy())

        if processed <= 6 and time.time() < new_end - 0.10 and time_left() > 1.0:
            gap = max(0.0, best_side - math.sqrt(n))
            target = best_side - max(0.005, gap * 0.12)
            low = math.sqrt(n) + 1e-5
            if target <= low:
                target = low
            stop = min(new_end, time.time() + 0.55)
            try:
                cand = penalty_compact(
                    arr,
                    n,
                    target,
                    max_iter=34 if n <= 80 else 22,
                    stop_at=stop,
                )
            except Exception as error:
                record_exception("seed_compact", error)
                cand = None
            if cand is not None:
                accept(cand)
                if len(diverse) < 12:
                    diverse.append(cand.copy())

        if processed > 30:
            break

    attempt = 0
    max_attempts = 70 if n <= 180 else 45
    fracs = [0.02, 0.04, 0.07, 0.11, 0.16, 0.22, 0.30, 0.40, 0.53, 0.67, 0.80]
    while time_left() > 0.78 and attempt < max_attempts:
        attempt += 1
        low = math.sqrt(n)
        gap = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        target = best_side - max(0.002, gap * frac)
        if target <= low + 1e-5:
            target = low + 1e-5
        if target >= best_side - 1e-10:
            target = best_side * 0.9995

        if attempt % 4 == 0 and diverse:
            base = diverse[int(rng.integers(len(diverse)))].copy()
        elif attempt % 3 == 0:
            base = perturb_layout(best_layout, rng, 0.035 + 0.10 * rng.random())
        else:
            base = best_layout.copy()

        stop = min(
            PROCESS_START + WALL_BUDGET,
            time.time() + max(0.18, min(0.50, time_left() * 0.34)),
        )
        try:
            cand = project_repair(
                base,
                target,
                rng,
                max_iter=(90 if n <= 120 else 60),
                stop_at=stop,
            )
        except Exception as error:
            record_exception("local_project", error)
            cand = None
        if cand is None and time_left() > 1.0 and attempt % 2 == 0:
            try:
                cand = penalty_compact(
                    base,
                    n,
                    target,
                    max_iter=30 if n <= 90 else 20,
                    stop_at=min(stop + 0.12, time.time() + 0.42),
                )
            except Exception as error:
                record_exception("local_compact", error)
                cand = None
        if cand is not None:
            accept(cand)

        if attempt % 5 == 0 and time_left() > 0.9:
            try:
                rot = best_global_rotation(
                    best_layout,
                    coarse=32 if n <= 120 else 24,
                    fine=8,
                )
                if layout_side(rot) < best_side - 1e-12:
                    accept(rot)
            except Exception as error:
                record_exception("local_rotation", error)

    try:
        if time_left() > 0.40:
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 200 else 64,
                fine=24 if n <= 200 else 14,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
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
        res = certify_candidate(n, best_layout)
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
