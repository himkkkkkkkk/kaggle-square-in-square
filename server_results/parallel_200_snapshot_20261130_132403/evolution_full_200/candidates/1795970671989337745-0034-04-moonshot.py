import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")

PROCESS_START = time.time()
WALL_BUDGET = 7.15
HARD_BUDGET = 9.15

STATS = {"phases": {}, "exceptions": []}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def bump_phase(name, calls=1, valid=0, accepted=0, seconds=0.0):
    st = phase_stats(name)
    st["calls"] += int(calls)
    st["valid"] += int(valid)
    st["accepted"] += int(accepted)
    st["seconds"] += float(seconds)


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 60:
        STATS["exceptions"].append(
            {
                "phase": phase,
                "type": type(error).__name__,
                "message": str(error)[:240],
            }
        )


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
    try:
        a = np.asarray(layout, dtype=float)
    except Exception:
        return 0.0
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
    return float(
        max(
            np.max(xr + h) - np.min(xr - h),
            np.max(yr + h) - np.min(yr - h),
        )
    )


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
                options={"xatol": 1e-12, "maxiter": 36},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception as error:
            record_exception("rotation_scalar", error)
            a_ref, s_ref = a0, float(sides[idx])
        if s_ref < best_val - 1e-13:
            best_val, best_angle = s_ref, a_ref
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


def neighbor_pairs(layout, radius=1.75, max_pairs=300000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 260:
        return np.triu_indices(n, 1)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception as error:
        record_exception("kdtree_pairs", error)
        return np.triu_indices(n, 1)
    if pairs is None or len(pairs) == 0:
        return np.triu_indices(n, 1)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1])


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
    first, second = neighbor_pairs(a, radius=1.75, max_pairs=250000)
    if len(first) == 0:
        return -1.0
    sep, _, _, _ = pair_data(a, first, second)
    max_sep = np.max(sep, axis=1)
    overlap = np.maximum(0.0, -max_sep)
    return float(np.max(overlap)) if len(overlap) else -1.0


def is_overlap_free(layout, tol=1e-7):
    return max_overlap_layout(layout) <= tol


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception as error:
        record_exception("certify_prepare", error)
        return None
    if (
        arr.ndim != 2
        or arr.shape[1] != 3
        or len(arr) != n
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


def _rot_candidates(H, theta, ou, ov, mode):
    c = math.cos(theta)
    s = math.sin(theta)
    h = 0.5 * (abs(c) + abs(s))
    if H + 1e-12 < h:
        return np.zeros((0, 2), dtype=float)
    M = int(2.25 * H) + 7
    aa, bb = np.meshgrid(
        np.arange(-M, M + 1, dtype=float),
        np.arange(-M, M + 1, dtype=float),
        indexing="ij",
    )
    x = (aa + float(ou)) * c - (bb + float(ov)) * s
    y = (aa + float(ou)) * s + (bb + float(ov)) * c
    mask = (np.abs(x) + h <= H + 1e-9) & (np.abs(y) + h <= H + 1e-9)
    if not np.any(mask):
        return np.zeros((0, 2), dtype=float)
    x = x[mask]
    y = y[mask]
    if mode == 0:
        score = np.abs(x) + np.abs(y)
    elif mode == 1:
        score = np.maximum(np.abs(x), np.abs(y))
    else:
        score = x * x + y * y
    order = np.argsort(score, kind="stable")
    return np.column_stack([x[order], y[order]])


def _axis_candidates(H, kind, mode, inset):
    if H <= 0.5 - 1e-12:
        return np.zeros((0, 2), dtype=float)
    maxi = int(2.2 * H) + 4
    pts = []
    if kind in (0, 1):
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                bx = sx * (H - 0.5 - float(inset))
                by = sy * (H - 0.5 - float(inset))
                if abs(bx) + 0.5 > H + 1e-9 or abs(by) + 0.5 > H + 1e-9:
                    continue
                xs = bx - sx * np.arange(maxi, dtype=float)
                ys = by - sy * np.arange(maxi, dtype=float)
                xs = xs[np.abs(xs) + 0.5 <= H + 1e-9]
                ys = ys[np.abs(ys) + 0.5 <= H + 1e-9]
                if len(xs) == 0 or len(ys) == 0:
                    continue
                X, Y = np.meshgrid(xs, ys, indexing="ij")
                x = X.ravel()
                y = Y.ravel()
                if kind == 1:
                    keep = (sx * x >= 0.5 - 1e-9) & (sy * y >= 0.5 - 1e-9)
                    x = x[keep]
                    y = y[keep]
                if len(x):
                    pts.append(np.column_stack([x, y]))
    else:
        bx = -H + 0.5 + float(inset)
        by = -H + 0.5 + float(inset)
        xs = bx + np.arange(maxi, dtype=float)
        ys = by + np.arange(maxi, dtype=float)
        xs = xs[np.abs(xs) + 0.5 <= H + 1e-9]
        ys = ys[np.abs(ys) + 0.5 <= H + 1e-9]
        if len(xs) and len(ys):
            X, Y = np.meshgrid(xs, ys, indexing="ij")
            pts.append(np.column_stack([X.ravel(), Y.ravel()]))
    if not pts:
        return np.zeros((0, 2), dtype=float)
    P = np.vstack(pts)
    if len(P) == 0:
        return P
    rounded = np.round(P, 10)
    _, keep_idx = np.unique(rounded, axis=0, return_index=True)
    P = P[keep_idx]
    mask = (
        (np.abs(P[:, 0]) + 0.5 <= H + 1e-9)
        & (np.abs(P[:, 1]) + 0.5 <= H + 1e-9)
    )
    P = P[mask]
    if len(P) == 0:
        return P
    if mode == 0:
        score = np.abs(P[:, 0]) + np.abs(P[:, 1])
    elif mode == 1:
        score = np.maximum(np.abs(P[:, 0]), np.abs(P[:, 1]))
    elif mode == 2:
        score = -(np.abs(P[:, 0]) + np.abs(P[:, 1]))
    else:
        score = np.abs(P[:, 0]) + np.abs(P[:, 1])
    order = np.argsort(-score, kind="stable")
    return P[order]


def _make_templates(n):
    t = []
    q = math.pi / 4.0

    def add(th, ak, am, rm, ou, ov, ins):
        t.append(
            {
                "th": float(th),
                "ak": int(ak),
                "am": int(am),
                "rm": int(rm),
                "ou": float(ou),
                "ov": float(ov),
                "ins": float(ins),
            }
        )

    add(q, 0, 0, 0, 0.0, 0.0, 0.0)
    add(q, 1, 0, 0, 0.0, 0.0, 0.0)
    add(q, 0, 1, 0, 0.0, 0.0, 0.0)
    add(q, 0, 0, 1, 0.0, 0.0, 0.0)
    add(q, 0, 0, 2, 0.0, 0.0, 0.0)
    add(0.78, 0, 0, 0, 0.0, 0.0, 0.0)
    add(0.82, 0, 0, 0, 0.0, 0.0, 0.0)
    add(0.70, 0, 0, 0, 0.0, 0.0, 0.0)
    add(q, 0, 0, 0, 0.5, 0.5, 0.0)
    add(q, 0, 0, 0, 0.5, 0.0, 0.0)
    add(q, 0, 0, 0, 0.0, 0.5, 0.0)
    add(q, 0, 0, 0, 0.0, 0.0, 0.5)
    add(q, 1, 0, 0, 0.0, 0.0, 0.5)
    add(q, 0, 1, 0, 0.0, 0.0, 0.5)
    add(0.78, 0, 0, 0, 0.5, 0.5, 0.0)
    add(0.76, 0, 0, 2, 0.0, 0.0, 0.0)
    return t


def _r_value_set(n):
    vals = {0, n}
    for div in (10, 8, 7, 6, 5, 4, 3):
        vals.add((n * div) // 10)
    vals.add(n // 8)
    vals.add(n // 6)
    vals.add(n // 5)
    vals.add(n // 4)
    vals.add(n // 3)
    vals.add((3 * n) // 8)
    vals.add(n // 2)
    vals.add((5 * n) // 8)
    vals.add((2 * n) // 3)
    vals.add((3 * n) // 4)
    vals.add((7 * n) // 8)
    for p in range(1, 16):
        for q in range(1, 16):
            v = p * q
            if v <= n:
                vals.add(v)
            v = p * p
            if v <= n:
                vals.add(v)
    return sorted(v for v in vals if 0 <= v <= n)


def _mixed_state(n, H, tmpl, R_values, greedy, max_layouts):
    rot = _rot_candidates(H, tmpl["th"], tmpl["ou"], tmpl["ov"], tmpl["rm"])
    axis = _axis_candidates(H, tmpl["ak"], tmpl["am"], tmpl["ins"])
    A = len(axis)
    maxR = min(n, len(rot))
    Rs = sorted(set(int(r) for r in R_values if 0 <= int(r) <= maxR and int(r) <= n))
    if n <= maxR and n not in Rs:
        Rs.append(n)
    if 0 not in Rs:
        Rs.append(0)
    Rs = sorted(set(Rs))
    cum = None
    if maxR > 0 and A > 0:
        rot3 = np.column_stack(
            [rot[:maxR], np.full(maxR, float(tmpl["th"]), dtype=float)]
        )
        sep = _batch_sep(
            np.ascontiguousarray(axis[:, 0]),
            np.ascontiguousarray(axis[:, 1]),
            np.zeros(A, dtype=float),
            rot3,
        )
        cum = np.minimum.accumulate(sep, axis=1)
    feasible = []
    counts = {}
    for R in Rs:
        need = n - R
        if need < 0:
            continue
        if R == 0:
            count = A
        else:
            if cum is None or R > cum.shape[1]:
                count = 0
            else:
                count = int(np.count_nonzero(cum[:, R - 1] >= -1e-8))
        counts[R] = count
        if count >= need:
            feasible.append(R)
    if not feasible:
        return False, []
    if max_layouts == 0:
        return True, []
    pref = sorted(feasible, key=lambda r: (abs(r - 0.25 * n), r))
    chosen = []
    for r in pref:
        if r not in chosen:
            chosen.append(r)
        if len(chosen) >= max_layouts:
            break
    for r in (min(feasible), max(feasible)):
        if r not in chosen and len(chosen) < max_layouts + 2:
            chosen.append(r)
    layouts = []
    for R in chosen:
        need = n - R
        if R > 0:
            if cum is None or R > cum.shape[1]:
                continue
            idx = np.nonzero(cum[:, R - 1] >= -1e-8)[0]
        else:
            idx = np.arange(A)
        if len(idx) < need:
            continue
        if greedy:
            sel = []
            xs = []
            ys = []
            for ii in idx:
                x = float(axis[ii, 0])
                y = float(axis[ii, 1])
                ok = True
                for j in range(len(sel)):
                    if (
                        abs(x - xs[j]) < 1.0 - 1e-7
                        and abs(y - ys[j]) < 1.0 - 1e-7
                    ):
                        ok = False
                        break
                if ok:
                    sel.append(int(ii))
                    xs.append(x)
                    ys.append(y)
                    if len(sel) == need:
                        break
            if len(sel) < need:
                continue
            ax_sel = axis[np.asarray(sel, dtype=int)]
        else:
            ax_sel = axis[idx[:need]]
        parts = []
        if R > 0:
            parts.append(rot[:R])
        if need > 0:
            parts.append(ax_sel)
        if not parts:
            continue
        arr = np.vstack(parts)
        if len(arr) != n or not np.all(np.isfinite(arr)):
            continue
        arr = center_layout(wrap_angles(arr))
        if max_overlap_layout(arr) > 5e-7:
            continue
        layouts.append(arr)
    if not layouts:
        return False, []
    return True, layouts


def _optimize_template(n, tmpl, R_values, deadline):
    lo = 0.5 * math.sqrt(n) - 1e-9
    hi = 0.5 * (math.ceil(math.sqrt(n)) + 2.7)
    ok = False
    for _ in range(4):
        ok, _ = _mixed_state(n, hi, tmpl, R_values, False, 0)
        if ok:
            break
        hi += 0.45
    if not ok:
        return []
    for _ in range(9):
        if time.time() > deadline:
            break
        mid = 0.5 * (lo + hi)
        ok, _ = _mixed_state(n, mid, tmpl, R_values, False, 0)
        if ok:
            hi = mid
        else:
            lo = mid
    H = hi
    best = None
    best_s = float("inf")
    for attempt in range(6):
        if time.time() > deadline:
            break
        ok, arrs = _mixed_state(n, H, tmpl, R_values, True, 6)
        if ok and arrs:
            for arr in arrs:
                s = layout_side(arr)
                if s < best_s - 1e-12:
                    best_s = s
                    best = arr
            if best is not None:
                break
        H += max(0.012, 0.008 * H)
    if best is None:
        return []
    try:
        if time_left() > 0.75:
            rot = best_global_rotation(
                best, coarse=36 if n <= 220 else 18, fine=9 if n <= 220 else 5
            )
            if layout_side(rot) < best_s - 1e-12:
                best = rot
                best_s = layout_side(best)
    except Exception as error:
        record_exception("template_rotation", error)
    return [best]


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
                out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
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

    best_layout = None
    best_side = float("inf")

    if (not cold) and key in cache:
        res = certify_candidate(n, cache[key])
        if res is not None:
            best_layout, best_side = res[0], res[1]

    g = center_layout(grid_layout(n))
    res = certify_candidate(n, g)
    if res is not None:
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
    elif best_layout is None:
        best_layout = g
        best_side = layout_side(g)

    if n <= 1:
        write_state(n, best_layout, cache)
        return

    root = math.isqrt(n)
    if root * root == n:
        write_state(n, g, cache)
        return

    def accept(cand, phase):
        nonlocal best_layout, best_side
        st = phase_stats("accept")
        st["calls"] += 1
        if cand is None:
            return False
        res = certify_candidate(n, cand)
        if res is None:
            bump_phase(phase, valid=0)
            return False
        bump_phase(phase, valid=1)
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            st["accepted"] += 1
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
            if arr.ndim == 2 and arr.shape == (n, 3) and np.all(np.isfinite(arr)):
                val = arr.tolist()
            else:
                val = center_layout(grid_layout(n)).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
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

    R_values = _r_value_set(n)
    templates = _make_templates(n)
    deadline = PROCESS_START + WALL_BUDGET

    for tmpl in templates:
        if time.time() > deadline or time_left() < 0.55:
            break
        started = time.time()
        try:
            layouts = _optimize_template(n, tmpl, R_values, deadline)
            sec = time.time() - started
            bump_phase("mixed_lattice_template", valid=len(layouts), seconds=sec)
            for arr in layouts:
                accept(arr, "mixed_lattice_accept")
        except Exception as error:
            record_exception("mixed_lattice_template", error)
            bump_phase("mixed_lattice_template", calls=1, seconds=time.time() - started)

    if best_layout is not None and time_left() > 0.45:
        started = time.time()
        try:
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 220 else 48,
                fine=24 if n <= 220 else 10,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot, "final_rotation")
            bump_phase("final_rotation", valid=1, seconds=time.time() - started)
        except Exception as error:
            record_exception("final_rotation", error)
            bump_phase("final_rotation", calls=1, seconds=time.time() - started)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass

    final = None
    if best_layout is not None:
        res = certify_candidate(n, best_layout)
        if res is not None:
            final = center_layout(res[0])
    if final is None:
        final = center_layout(grid_layout(n))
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
