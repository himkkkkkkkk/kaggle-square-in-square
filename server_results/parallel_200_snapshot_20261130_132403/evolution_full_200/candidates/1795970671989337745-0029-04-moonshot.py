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
WALL_BUDGET = 7.2
HARD_BUDGET = 8.8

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
    if len(STATS["exceptions"]) < 60:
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
            st = phase_stats(name)
            st["calls"] += 1
            try:
                out = fn(*args, **kwargs)
                if out is not None:
                    st["valid"] += 1
                return out
            except Exception as error:
                record_exception(name, error)
                raise
            finally:
                st["seconds"] += time.time() - started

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


@tracked_phase("rotation")
def best_global_rotation(layout, coarse=64, fine=18):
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
    for idx in minima[: min(len(minima), 8)]:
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


def neighbor_pairs(layout, radius=1.55, max_pairs=300000):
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
    except Exception:
        pairs = None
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
    first, second = neighbor_pairs(a, radius=1.75, max_pairs=300000)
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
    except Exception:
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
    except Exception:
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


def build_corner_diamond(n, H, theta, P, Q, cx_frac, cy_frac, fill_mode, alpha, order_ranks):
    if H <= 0.5:
        return None
    c = math.cos(theta)
    s = math.sin(theta)
    hth = 0.5 * (abs(c) + abs(s))
    if hth > H + 1e-9:
        return None

    rots = np.zeros((0, 3), dtype=float)
    R = 0
    if P > 0 and Q > 0:
        ii = np.arange(int(P), dtype=float)
        jj = np.arange(int(Q), dtype=float)
        I, J = np.meshgrid(ii, jj, indexing="ij")
        relx = I * c - J * s
        rely = I * s + J * c
        crx = ((P - 1) / 2.0) * c - ((Q - 1) / 2.0) * s
        cry = ((P - 1) / 2.0) * s + ((Q - 1) / 2.0) * c
        cx = float(cx_frac) * H
        cy = float(cy_frac) * H
        bx = cx - crx
        by = cy - cry
        rx = (relx + bx).ravel()
        ry = (rely + by).ravel()
        if np.any(np.abs(rx) + hth > H + 1e-8) or np.any(
            np.abs(ry) + hth > H + 1e-8
        ):
            return None
        R = len(rx)
        if R > n:
            return None
        rots = np.column_stack([rx, ry, np.full(R, theta, dtype=float)])

    need = n - R
    if need == 0:
        return center_layout(wrap_angles(rots))

    maxk = int(math.floor(2.0 * H - 1.0 + 1e-9))
    if maxk < 0:
        return None
    idx = np.arange(maxk + 1, dtype=float)
    vals = H - 0.5 - idx

    xs = []
    ys = []
    cs = []
    Is = []
    Js = []
    signs = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
    for ci, (sx, sy) in enumerate(signs):
        Xg, Yg = np.meshgrid(sx * vals, sy * vals, indexing="ij")
        Ig, Jg = np.meshgrid(idx, idx, indexing="ij")
        xs.append(Xg.ravel())
        ys.append(Yg.ravel())
        cs.append(np.full(Xg.size, float(ci)))
        Is.append(Ig.ravel())
        Js.append(Jg.ravel())
    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    C = np.concatenate(cs)
    II = np.concatenate(Is)
    JJ = np.concatenate(Js)

    if R > 0 and len(X) > 0:
        sep = _batch_sep(X, Y, np.zeros_like(X), rots)
        if sep.size:
            keep = np.min(sep, axis=1) >= -1e-8
            X = X[keep]
            Y = Y[keep]
            C = C[keep]
            II = II[keep]
            JJ = JJ[keep]

    if len(X) < need:
        return None

    ranks = np.asarray(order_ranks, dtype=float)
    prio = ranks[C.astype(int)]
    if fill_mode == 0:
        raw = II + float(alpha) * JJ
    elif fill_mode == 1:
        raw = JJ + float(alpha) * II
    elif fill_mode == 2:
        raw = np.maximum(II, JJ) + float(alpha) * np.minimum(II, JJ)
    else:
        raw = II + JJ + float(alpha) * np.abs(II - JJ)
    if np.all(ranks == ranks[0]):
        raw = raw + 0.001 * C
    score = prio * 1e6 + raw
    order = np.argsort(score, kind="stable")

    sel_x = []
    sel_y = []
    for oi in order:
        if len(sel_x) >= need:
            break
        x = float(X[oi])
        y = float(Y[oi])
        ok = True
        for ax, ay in zip(sel_x, sel_y):
            if abs(ax - x) < 1.0 - 1e-9 and abs(ay - y) < 1.0 - 1e-9:
                ok = False
                break
        if ok:
            sel_x.append(x)
            sel_y.append(y)

    if len(sel_x) < need:
        return None

    axis = np.column_stack(
        [np.asarray(sel_x), np.asarray(sel_y), np.zeros(need, dtype=float)]
    )
    arr = np.vstack([rots, axis]) if R > 0 else axis
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


def try_build(n, H, theta, P, Q, cx, cy, mode, alpha, order):
    st = phase_stats("diamond_build")
    st["calls"] += 1
    started = time.time()
    try:
        arr = build_corner_diamond(n, H, theta, P, Q, cx, cy, mode, alpha, order)
    except Exception as error:
        record_exception("diamond_build", error)
        arr = None
    st["seconds"] += time.time() - started
    if arr is not None:
        st["valid"] += 1
        STATS["valid_seeds"] = STATS.get("valid_seeds", 0) + 1
    return arr


def generate_templates(n, rng, H_limit, limit=650):
    root = max(1.0, math.sqrt(n))
    center = int(round(root))
    pvals = set()
    for d in range(-10, 11):
        pvals.add(max(1, center + d))
    for q in range(1, 7):
        base = max(1, int(round(root / q)))
        for d in (-4, -2, -1, 0, 1, 2, 4):
            pvals.add(max(1, base + d))
    for v in (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32):
        if v <= n:
            pvals.add(v)
    pvals = sorted(p for p in pvals if 1 <= p <= n)

    thetas = [math.pi / 4.0, -math.pi / 4.0]
    templates = []

    # Centered triangular / row / column corner-fill configurations.
    for theta in thetas:
        ct = abs(math.cos(theta))
        st = abs(math.sin(theta))
        hth = 0.5 * (ct + st)
        for P in pvals:
            qmax = min(6, n // P)
            if qmax < 1:
                continue
            for Q in range(1, qmax + 1):
                R = P * Q
                if R > n:
                    continue
                halfx = hth + 0.5 * ((P - 1) * ct + (Q - 1) * st)
                halfy = hth + 0.5 * ((P - 1) * st + (Q - 1) * ct)
                if halfx > H_limit + 0.35 or halfy > H_limit + 0.35:
                    continue
                templates.append((theta, P, Q, 0.0, 0.0, 3, 0.0, [0, 0, 0, 0]))
                templates.append((theta, P, Q, 0.0, 0.0, 3, 0.0, [0, 1, 2, 3]))
                templates.append((theta, P, Q, 0.0, 0.0, 0, 0.01, [0, 0, 0, 0]))
                templates.append((theta, P, Q, 0.0, 0.0, 1, 0.01, [0, 0, 0, 0]))
                templates.append((theta, P, Q, 0.0, 0.0, 3, 0.15, [0, 0, 0, 0]))

    if len(templates) > limit:
        rng.shuffle(templates)
        return templates[:limit]

    modes = [
        (0, 0.01),
        (1, 0.01),
        (2, 0.5),
        (3, 0.0),
        (3, 0.15),
        (0, 0.6),
        (1, 0.6),
    ]
    orders = [
        [0, 0, 0, 0],
        [0, 1, 2, 3],
        [0, 3, 1, 2],
        [0, 2, 1, 3],
        [3, 2, 1, 0],
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [0, 1, 1, 0],
    ]
    extra = []
    for theta in thetas:
        ct = abs(math.cos(theta))
        st = abs(math.sin(theta))
        hth = 0.5 * (ct + st)
        for P in pvals:
            qmax = min(6, n // P)
            if qmax < 1:
                continue
            for Q in range(1, qmax + 1):
                R = P * Q
                if R > n:
                    continue
                halfx = hth + 0.5 * ((P - 1) * ct + (Q - 1) * st)
                halfy = hth + 0.5 * ((P - 1) * st + (Q - 1) * ct)
                if halfx > H_limit + 0.15 or halfy > H_limit + 0.15:
                    continue
                for _ in range(2):
                    cx = (rng.random() - 0.5) * 0.30
                    cy = (rng.random() - 0.5) * 0.30
                    mode, alpha = modes[int(rng.integers(len(modes)))]
                    order = orders[int(rng.integers(len(orders)))]
                    extra.append((theta, P, Q, cx, cy, mode, alpha, order))

    rng.shuffle(extra)
    need = limit - len(templates)
    if need > 0:
        templates.extend(extra[:need])
    return templates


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
    best_arr = None
    best_side = float("inf")

    if isinstance(old, list):
        old_res = certify_candidate(nv, old)
        if old_res is not None:
            best_arr, best_side = old_res[0], old_res[1]

    if layout is not None:
        new_res = certify_candidate(nv, layout)
        if new_res is not None:
            arr, side, _ = new_res
            if best_arr is None or side < best_side - 1e-12:
                best_arr, best_side = arr, side

    if best_arr is None:
        g = center_layout(grid_layout(nv))
        g_res = certify_candidate(nv, g)
        if g_res is not None:
            best_arr, best_side = g_res[0], g_res[1]
        else:
            best_arr, best_side = g, layout_side(g)

    out_val = center_layout(best_arr).tolist()
    cache[key] = out_val

    _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: out_val})

    STATS.update(
        {
            "n": nv,
            "seed": int(os.environ.get("SEARCH_SEED", "0")),
            "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
            "best_side": float(best_side),
            "final_best_side": float(best_side),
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

    if not cold and key in cache:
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

    if n <= 4 or (math.isqrt(n) ** 2 == n):
        write_state(n, best_layout, cache)
        return

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            write_state(n, best_layout, cache)
        except Exception as error:
            record_exception("watchdog", error)
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, _watchdog)
        remaining = HARD_BUDGET - (time.time() - PROCESS_START)
        if remaining > 0.2:
            signal.setitimer(signal.ITIMER_REAL, float(remaining))
            alarm_set = True
    except Exception as error:
        record_exception("set_alarm", error)
        alarm_set = False

    def accept(cand):
        nonlocal best_layout, best_side
        st = phase_stats("accept")
        st["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if (
            arr.ndim != 2
            or arr.shape != (n, 3)
            or not np.all(np.isfinite(arr))
        ):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            st["accepted"] += 1
            STATS["accepted_improvements"] = STATS.get("accepted_improvements", 0) + 1
            return True
        return False

    try:
        if time_left() > 1.0:
            rot = best_global_rotation(
                best_layout,
                coarse=48 if n <= 200 else 32,
                fine=12 if n <= 200 else 8,
            )
            accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    H_low = 0.5 * math.sqrt(n)
    H_cur = 0.5 * best_side
    limit = 700 if n <= 120 else 500
    templates = generate_templates(n, rng, H_cur, limit=limit)

    refined = 0
    for tmpl in templates:
        if time_left() < 0.85:
            break
        H_cur = 0.5 * best_side
        gap = max(0.0, H_cur - H_low)
        eps = max(1e-4, 0.008 * gap)
        H_target = H_cur - eps
        if H_target <= H_low + 1e-9:
            H_target = max(H_low * 1.000001, H_cur * 0.9999)
        if H_target >= H_cur:
            continue

        arr = try_build(n, H_target, *tmpl)
        if arr is None:
            continue
        if layout_side(arr) >= best_side - 1e-10:
            continue
        if not accept(arr):
            continue

        refined += 1
        lo = H_low
        hi = H_target
        for _ in range(7):
            if time_left() < 0.85:
                break
            mid = 0.5 * (lo + hi)
            if mid <= lo + 1e-6 or hi <= mid + 1e-6:
                break
            cand = try_build(n, mid, *tmpl)
            if cand is not None:
                accept(cand)
                hi = mid
            else:
                lo = mid

        if refined >= 26:
            break

    try:
        if time_left() > 0.45:
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 220 else 64,
                fine=24 if n <= 220 else 14,
            )
            accept(rot)
    except Exception as error:
        record_exception("final_rotation", error)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass

    write_state(n, best_layout, cache)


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
