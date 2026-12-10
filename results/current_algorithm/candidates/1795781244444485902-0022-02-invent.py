import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize_scalar, minimize
from scipy.sparse import coo_matrix, vstack
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")

TIME_LIMIT = 8.40
START_TIME = time.time()

CHECK_RADIUS = 2.05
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


def neighbor_pairs(layout, radius=CHECK_RADIUS, max_pairs=150000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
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


def pair_sep(x, y, th, first, second):
    P = len(first)
    if P == 0:
        return np.zeros((0, 4), dtype=float)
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
    return np.abs(dot_d) - H


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
    first, second = neighbor_pairs(a, radius=CHECK_RADIUS, max_pairs=150000)
    if len(first) == 0:
        return -1.0
    sep = pair_sep(a[:, 0], a[:, 1], a[:, 2], first, second)
    if sep.size == 0:
        return -1.0
    return float(np.max(-np.min(sep, axis=1)))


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
    if not is_overlap_free(arr):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception:
        return None
    if not getattr(er, "valid", False):
        return None
    return arr, float(er.side_length), er


def lp_solve(arr, n, rng, randomize=0.0, all_pairs=None):
    a = np.asarray(arr, dtype=float)
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return center_layout(a), layout_side(a)
    if all_pairs is None:
        all_pairs = (n <= 320)
    if all_pairs:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=CHECK_RADIUS, max_pairs=150000)
        if len(first) == 0 and n > 1:
            if n <= 700:
                first, second = np.triu_indices(n, 1)
            else:
                return None
    P = len(first)
    if P == 0:
        return center_layout(a), layout_side(a)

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
    sep = np.abs(dot_d) - H
    valid = sep >= -1e-7

    if randomize > 0.0 and rng is not None and rng.random() < randomize:
        scores = rng.random(sep.shape)
        scores[~valid] = -1e9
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
    d_sel = dot_d[idx, k]
    sgn = np.where(d_sel >= 0.0, 1.0, -1.0)

    data = np.concatenate([
        -sgn * a_sel[:, 0],
        -sgn * a_sel[:, 1],
        sgn * a_sel[:, 0],
        sgn * a_sel[:, 1],
    ])
    row_idx = np.tile(np.arange(P), 4)
    col_idx = np.concatenate([first, first + n, second, second + n])
    A_pair = coo_matrix((data, (row_idx, col_idx)), shape=(P, 2 * n + 1))
    b_pair = -(H_sel + 1e-8)

    h = 0.5 * (np.abs(c) + np.abs(s))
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
    except Exception:
        return None
    if not res.success:
        return None

    new_x = res.x[:n]
    new_y = res.x[n:2 * n]
    new_arr = a.copy()
    new_arr[:, 0] = new_x
    new_arr[:, 1] = new_y
    new_arr = center_layout(wrap_angles(new_arr))
    return new_arr, layout_side(new_arr)


def lp_compact(arr, n, rng, randomize=0.0, max_outer=2):
    cur = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
    if len(cur) != n or not np.all(np.isfinite(cur)):
        return None
    last_valid = None
    for _ in range(max_outer):
        if time_left() < 0.05:
            break
        res = lp_solve(cur, n, rng, randomize=randomize, all_pairs=(n <= 320))
        if res is None:
            break
        new, side = res
        if is_overlap_free(new, tol=1e-7):
            return new, side
        cur = new
        last_valid = new
    if last_valid is not None and is_overlap_free(last_valid, tol=1e-7):
        return last_valid, layout_side(last_valid)
    return None


def target_box_relax(layout, n, target_side, maxiter=45,
                     weight=5.0e4, angle_bound=1.25):
    """Joint position-angle penalty relaxation toward a smaller centered box.

    This is a reusable global-to-local operator: it uses smooth SAT overlap
    violations and box violations, with analytic gradients, then hands the
    relaxed geometry back to the exact LP compactor.
    """
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    if (a.ndim != 2 or a.shape[1] != 3 or len(a) != n or
            not np.all(np.isfinite(a))):
        return None
    if not np.isfinite(target_side) or target_side <= 1e-9:
        return None
    if n <= 1:
        return a

    x0 = a[:, 0].copy()
    y0 = a[:, 1].copy()
    th0 = a[:, 2].copy()

    if n <= 320:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=3.0, max_pairs=180000)
    first = np.ascontiguousarray(first, dtype=int)
    second = np.ascontiguousarray(second, dtype=int)
    P = len(first)

    half = 0.5 * float(target_side)
    W = float(weight)
    lcx = np.array([-0.5, 0.5, -0.5, 0.5], dtype=float)
    lcy = np.array([-0.5, -0.5, 0.5, 0.5], dtype=float)

    z0 = np.concatenate([x0, y0, th0, [0.0, 0.0]])

    def fun_jac(z):
        x = z[:n]
        y = z[n:2 * n]
        th = z[2 * n:3 * n]
        tx = z[3 * n]
        ty = z[3 * n + 1]
        c = np.cos(th)
        s = np.sin(th)
        g = np.zeros(3 * n + 2, dtype=float)
        obj = 0.0

        if P:
            i1 = first
            i2 = second
            xi = x[i1]
            xj = x[i2]
            yi = y[i1]
            yj = y[i2]
            si = s[i1]
            ci = c[i1]
            sj = s[i2]
            cj = c[i2]

            ux = np.empty((P, 4), dtype=float)
            uy = np.empty((P, 4), dtype=float)
            ux[:, 0] = ci
            uy[:, 0] = si
            ux[:, 1] = -si
            uy[:, 1] = ci
            ux[:, 2] = cj
            uy[:, 2] = sj
            ux[:, 3] = -sj
            uy[:, 3] = cj

            dui = ux * ci[:, None] + uy * si[:, None]
            dvi = ux * (-si[:, None]) + uy * ci[:, None]
            duj = ux * cj[:, None] + uy * sj[:, None]
            dvj = ux * (-sj[:, None]) + uy * cj[:, None]
            H = 0.5 * (np.abs(dui) + np.abs(dvi) +
                       np.abs(duj) + np.abs(dvj))

            sdui = np.sign(dui)
            sdvi = np.sign(dvi)
            sduj = np.sign(duj)
            sdvj = np.sign(dvj)
            dHi = 0.5 * (sdui * dvi - sdvi * dui)
            dHj = 0.5 * (sduj * dvj - sdvj * duj)

            dx = xi - xj
            dy = yi - yj
            dot = ux * dx[:, None] + uy * dy[:, None]
            vals = H - np.abs(dot)
            mx = np.max(vals, axis=1)
            sel = np.nonzero(mx > 0.0)[0]
            if sel.size:
                v = mx[sel]
                obj += W * float(np.dot(v, v))
                kk = np.argmax(vals[sel], axis=1)
                ridx = np.arange(sel.size)
                ux_sel = ux[sel, kk]
                uy_sel = uy[sel, kk]
                dot_sel = dot[sel, kk]
                sgn = np.where(dot_sel >= 0.0, 1.0, -1.0)

                dux_i = np.zeros((P, 4), dtype=float)
                duy_i = np.zeros((P, 4), dtype=float)
                dux_i[:, 0] = -si
                duy_i[:, 0] = ci
                dux_i[:, 1] = -ci
                duy_i[:, 1] = -si
                dux_j = np.zeros((P, 4), dtype=float)
                duy_j = np.zeros((P, 4), dtype=float)
                dux_j[:, 2] = -sj
                duy_j[:, 2] = cj
                dux_j[:, 3] = -cj
                duy_j[:, 3] = -sj

                ddot_i = dux_i * dx[:, None] + duy_i * dy[:, None]
                ddot_j = dux_j * dx[:, None] + duy_j * dy[:, None]

                dHi_sel = dHi[sel, kk]
                dHj_sel = dHj[sel, kk]
                ddot_i_sel = ddot_i[sel, kk]
                ddot_j_sel = ddot_j[sel, kk]

                dval_i = dHi_sel - sgn * ddot_i_sel
                dval_j = dHj_sel - sgn * ddot_j_sel
                gv = 2.0 * W * v

                np.add.at(g, 2 * n + i1[sel], gv * dval_i)
                np.add.at(g, 2 * n + i2[sel], gv * dval_j)

                gdx = -sgn * ux_sel * gv
                gdy = -sgn * uy_sel * gv
                np.add.at(g, i1[sel], gdx)
                np.add.at(g, n + i1[sel], gdy)
                np.add.at(g, i2[sel], -gdx)
                np.add.at(g, n + i2[sel], -gdy)

        X = x[:, None] + tx + c[:, None] * lcx[None, :] - s[:, None] * lcy[None, :]
        Y = y[:, None] + ty + s[:, None] * lcx[None, :] + c[:, None] * lcy[None, :]
        vx = np.abs(X) - half
        vy = np.abs(Y) - half
        bx = vx > 0.0
        by = vy > 0.0

        if np.any(bx) or np.any(by):
            if np.any(bx):
                obj += W * float(np.sum(vx[bx] * vx[bx]))
            if np.any(by):
                obj += W * float(np.sum(vy[by] * vy[by]))

            coeffx = np.zeros_like(X)
            coeffy = np.zeros_like(Y)
            if np.any(bx):
                coeffx[bx] = 2.0 * W * vx[bx] * np.sign(X[bx])
            if np.any(by):
                coeffy[by] = 2.0 * W * vy[by] * np.sign(Y[by])

            g[:n] += np.sum(coeffx, axis=1)
            g[n:2 * n] += np.sum(coeffy, axis=1)
            g[3 * n] += float(np.sum(coeffx))
            g[3 * n + 1] += float(np.sum(coeffy))

            dX_dth = (-s[:, None] * lcx[None, :] -
                      c[:, None] * lcy[None, :])
            dY_dth = (c[:, None] * lcx[None, :] -
                      s[:, None] * lcy[None, :])
            g[2 * n:3 * n] += (np.sum(coeffx * dX_dth, axis=1) +
                               np.sum(coeffy * dY_dth, axis=1))

        return obj, g

    side0 = layout_side(a)
    pos_radius = max(2.0, 2.5 * side0 + 2.0)
    bnds = [(-pos_radius, pos_radius)] * (2 * n)
    bnds += [(float(th0[i] - angle_bound),
              float(th0[i] + angle_bound)) for i in range(n)]
    bnds += [(-pos_radius, pos_radius), (-pos_radius, pos_radius)]

    try:
        res = minimize(
            fun_jac, z0, jac=True, method="L-BFGS-B", bounds=bnds,
            options={
                "maxiter": int(max(8, maxiter)),
                "maxls": 25,
                "maxcor": 20,
                "ftol": 1e-12,
                "gtol": 1e-8,
            },
        )
    except Exception:
        return None

    z = np.asarray(res.x, dtype=float)
    if not np.all(np.isfinite(z)):
        return None
    new = np.column_stack((
        z[:n] + z[3 * n],
        z[n:2 * n] + z[3 * n + 1],
        z[2 * n:3 * n],
    ))
    if not np.all(np.isfinite(new)):
        return None
    return center_layout(wrap_angles(new))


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


def choose_gap_counts(r, max_gaps):
    best = None
    best_max = 10 ** 9
    for a in range(1, max_gaps + 1):
        b = max(1, (r + a - 1) // a)
        if b <= max_gaps:
            mx = max(a, b)
            if mx < best_max:
                best_max = mx
                best = (a, b)
    return best


def make_grid_gap_seed(n, a, b, g, extra_angle, rng):
    m = math.isqrt(n)
    r = n - m * m
    if r <= 0 or m < 2:
        return None
    if a < 1 or b < 1 or a > m - 1 or b > m - 1:
        return None
    if a * b < r:
        return None

    def select_gaps(count):
        gaps = []
        for i in range(count):
            idx = int(round((i + 0.5) * (m - 1) / count))
            idx = min(max(idx, 0), m - 2)
            gaps.append(idx)
        gaps = sorted(set(gaps))
        while len(gaps) < count:
            candidates = [x for x in range(m - 1) if x not in gaps]
            if not candidates:
                break
            gaps.append(int(rng.choice(candidates)))
            gaps = sorted(set(gaps))
        return gaps[:count]

    col_gaps = select_gaps(a)
    row_gaps = select_gaps(b)
    if len(col_gaps) < a or len(row_gaps) < b:
        return None

    col_starts = []
    x = 0.0
    for j in range(m):
        col_starts.append(x)
        x += 1.0
        if j in col_gaps:
            x += g
    row_starts = []
    y = 0.0
    for j in range(m):
        row_starts.append(y)
        y += 1.0
        if j in row_gaps:
            y += g

    pts = []
    for j in range(m):
        for k in range(m):
            pts.append([col_starts[j] + 0.5, row_starts[k] + 0.5, 0.0])

    intersections = []
    for j in col_gaps:
        for k in row_gaps:
            xc = col_starts[j] + 1.0 + g / 2.0
            yc = row_starts[k] + 1.0 + g / 2.0
            intersections.append((xc, yc))
    rng.shuffle(intersections)
    for i in range(min(r, len(intersections))):
        xc, yc = intersections[i]
        ang = extra_angle
        if rng.random() < 0.5:
            ang = -ang
        pts.append([xc, yc, ang])

    if len(pts) < n:
        span = max(x, y) + 1.0
        while len(pts) < n:
            pts.append([rng.uniform(0, span), rng.uniform(0, span),
                        rng.choice([0.0, math.pi / 4, -math.pi / 4])])

    arr = np.array(pts[:n], dtype=float)
    return center_layout(wrap_angles(arr))


def make_boundary_seed(n, rng):
    m = math.isqrt(n)
    r = n - m * m
    if r <= 0 or m < 2:
        return None
    pts = []
    for j in range(m):
        for k in range(m):
            pts.append([j + 0.5, k + 0.5, 0.0])
    positions = []
    for j in range(m):
        positions.append([j + 0.5, m + 0.5, math.pi / 4])
    for j in range(m):
        positions.append([j + 0.5, -0.5, math.pi / 4])
    for k in range(m):
        positions.append([-0.5, k + 0.5, math.pi / 4])
    for k in range(m):
        positions.append([m + 0.5, k + 0.5, math.pi / 4])
    rng.shuffle(positions)
    for i in range(min(r, len(positions))):
        pts.append(positions[i])
    if len(pts) < n:
        span = m + 1.0
        while len(pts) < n:
            pts.append([rng.uniform(-0.5, span), rng.uniform(-0.5, span),
                        rng.choice([0.0, math.pi / 4, -math.pi / 4])])
    return center_layout(wrap_angles(np.array(pts[:n], dtype=float)))


def make_checkerboard_seed(n, spacing, rng):
    w = math.isqrt(n - 1) + 1
    cells = [(r, c) for r in range(w) for c in range(w)]
    rng.shuffle(cells)
    chosen = cells[:n]
    arr = np.zeros((n, 3), dtype=float)
    for i, (r, c) in enumerate(chosen):
        arr[i, 0] = c * spacing
        arr[i, 1] = r * spacing
        if (r + c) % 2 == 0:
            arr[i, 2] = 0.0
        else:
            arr[i, 2] = math.pi / 4
    return center_layout(wrap_angles(arr))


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

    rng = np.random.default_rng()

    best_layout = None
    best_side = float("inf")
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
        if res is not None and (not np.isfinite(best_side) or
                                res[1] < best_side - 1e-12):
            best_layout, best_side = res[0], res[1]
        write_output(n, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.65

    def accept(cand):
        nonlocal best_layout, best_side
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            return True
        return False

    def contact_shrink(levels, maxiter):
        nonlocal best_layout, best_side
        if n > 650 or time_left() < 1.15:
            return
        for frac in levels:
            if time_left() < 1.0:
                break
            target = float(best_side) * (1.0 - float(frac))
            if target <= 1e-9:
                break
            raw = target_box_relax(
                best_layout, n, target,
                maxiter=maxiter,
                weight=5.0e4,
                angle_bound=1.25,
            )
            if raw is None:
                continue
            res = lp_compact(raw, n, rng, randomize=0.0,
                             max_outer=(2 if n <= 380 else 1))
            if res is not None and is_overlap_free(res[0]):
                accept(res[0])

    try:
        if time_left() > 1.0:
            rot = best_global_rotation(best_layout, coarse=96, fine=30)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception:
        pass

    if n <= 800 and time_left() > 1.0:
        res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=2)
        if res is not None and is_overlap_free(res[0]):
            accept(res[0])

    # Constructive global seeds.
    if n <= 600 and time_left() > 2.0:
        m = math.isqrt(n)
        r = n - m * m
        if r > 0 and m >= 3:
            max_gaps = m - 1
            counts = choose_gap_counts(r, max_gaps)
            if counts is not None:
                a, b = counts
                g_values = [math.sqrt(2.0) - 1.0 + 0.02,
                            math.sqrt(2.0) - 1.0 + 0.10,
                            0.50, 0.60]
                if n > 200:
                    g_values = g_values[:2]
                extra_angles = [math.pi / 4, -math.pi / 4]
                for g in g_values:
                    for ea in extra_angles:
                        if time_left() < 1.0:
                            break
                        seed = make_grid_gap_seed(n, a, b, g, ea, rng)
                        if seed is not None:
                            res = lp_compact(seed, n, rng, randomize=0.0,
                                             max_outer=2)
                            if res is not None and is_overlap_free(res[0]):
                                accept(res[0])
                    if time_left() < 1.0:
                        break

        if time_left() > 1.0:
            reps = 2 if n <= 200 else 1
            for _ in range(reps):
                if time_left() < 0.8:
                    break
                seed = make_boundary_seed(n, rng)
                if seed is not None:
                    res = lp_compact(seed, n, rng, randomize=0.0, max_outer=2)
                    if res is not None and is_overlap_free(res[0]):
                        accept(res[0])

        if time_left() > 1.0:
            spacings = [1.0, 1.15, 1.30, 1.50]
            if n > 300:
                spacings = spacings[:2]
            for spacing in spacings:
                if time_left() < 0.8:
                    break
                seed = make_checkerboard_seed(n, spacing, rng)
                if seed is not None:
                    res = lp_compact(seed, n, rng, randomize=0.0, max_outer=1)
                    if res is not None and is_overlap_free(res[0]):
                        accept(res[0])

    if time_left() > 1.5:
        contact_shrink((0.015, 0.008, 0.004),
                       42 if n <= 300 else 28)

    iter_count = 0
    max_iter = 220 if n <= 300 else (120 if n <= 500 else 40)
    while time_left() > 0.65 and time.time() < deadline and iter_count < max_iter:
        iter_count += 1

        if rng.random() < 0.35:
            m = math.isqrt(n - 1) + 1
            spacing = 1.60
            cells = [(r, c) for r in range(m) for c in range(m)]
            rng.shuffle(cells)
            chosen = cells[:n]
            seed = np.zeros((n, 3), dtype=float)
            for i, (r, c) in enumerate(chosen):
                seed[i, 0] = c * spacing
                seed[i, 1] = r * spacing
                if rng.random() < 0.55:
                    seed[i, 2] = rng.choice(
                        [0.0, math.pi / 4, -math.pi / 4,
                         math.pi / 2, -math.pi / 2]
                    )
                else:
                    seed[i, 2] = rng.uniform(-math.pi / 4, math.pi / 4)
            seed = center_layout(wrap_angles(seed))
        else:
            seed = best_layout.copy()
            k = int(rng.integers(1, min(n, 14) + 1))
            idx = rng.choice(n, size=k, replace=False)
            for i in idx:
                if rng.random() < 0.65:
                    seed[i, 2] += rng.normal(0.0, 0.18)
                else:
                    seed[i, 2] = rng.choice(
                        [0.0, math.pi / 4, -math.pi / 4,
                         math.pi / 2, -math.pi / 2]
                    ) + rng.normal(0.0, 0.06)
            seed = wrap_angles(center_layout(seed))

        randomize = 0.55 if rng.random() < 0.55 else 0.0
        max_outer = 3 if n > 320 else 1
        res = lp_compact(seed, n, rng, randomize=randomize,
                         max_outer=max_outer)
        if res is not None:
            cand, sd = res
            if is_overlap_free(cand) and sd < best_side - 1e-10:
                accept(cand)

        if iter_count % 12 == 0 and time_left() > 0.9:
            res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=2)
            if res is not None and is_overlap_free(res[0]):
                accept(res[0])

        if iter_count % 20 == 0 and time_left() > 1.5:
            contact_shrink((0.006, 0.003),
                           24 if n <= 300 else 16)

    if time_left() > 1.0:
        contact_shrink((0.004, 0.002),
                       30 if n <= 300 else 18)

    try:
        if time_left() > 0.45:
            rot = best_global_rotation(best_layout, coarse=180, fine=60)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception:
        pass

    final = center_layout(np.asarray(best_layout, dtype=float))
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
