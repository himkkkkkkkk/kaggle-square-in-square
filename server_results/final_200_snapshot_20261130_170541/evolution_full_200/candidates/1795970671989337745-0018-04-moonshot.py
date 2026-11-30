import json, math, os, signal, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar, linprog
from scipy.sparse import coo_matrix, vstack
from scipy.spatial import cKDTree
from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")
STATS = {"phases": {}, "exceptions": [], "valid_seeds": 0, "accepted_improvements": 0}
PROCESS_START = time.time()
WALL_BUDGET = 6.80
HARD_BUDGET = 8.35

def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)

def phase_stats(name):
    return STATS["phases"].setdefault(name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0})

def record_exception(phase, error):
    if len(STATS["exceptions"]) < 60:
        STATS["exceptions"].append({"phase": phase, "type": type(error).__name__, "message": str(error)[:240]})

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
    return float(max(np.max(xr + h) - np.min(xr - h), np.max(yr + h) - np.min(yr - h)))

@tracked_phase("best_global_rotation")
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
              if sides[i] <= sides[(i - 1) % cnum] + 1e-12 and sides[i] <= sides[(i + 1) % cnum] + 1e-12]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 8)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(lambda aa: rotated_side(arr, float(aa)),
                                  bounds=(a0 - span, a0 + span), method="bounded",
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

def pair_data(a, first, second):
    P = len(first)
    if P == 0:
        return (np.zeros((0, 4), dtype=float), np.zeros((0, 4, 2), dtype=float),
                np.zeros((0, 4), dtype=float), np.zeros((0, 4), dtype=float))
    x, y, th = a[:, 0], a[:, 1], a[:, 2]
    c, s = np.cos(th), np.sin(th)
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

def build_templates(n):
    k = math.isqrt(n)
    thetas = [math.pi / 4.0, -math.pi / 4.0, 0.0, 0.4636476, -0.4636476, 0.3926991]
    templates = []
    max_block = max(20, min(n, 80))
    for a in range(1, min(7, n) + 1):
        b_max = min(14, max(2, n // a + 2), k + 4)
        for b in range(1, b_max + 1):
            if a * b > max_block:
                continue
            for th in thetas:
                for ox in (0.0, 0.5, 0.25, 0.75):
                    for oy in (0.0, 0.5, 0.25, 0.75):
                        templates.append((a, b, th, ox, oy))
    return templates

def select_n_center(cand, n, rng):
    m = len(cand)
    if m < n:
        return None
    if m == n:
        return center_layout(wrap_angles(cand))
    h = 0.5 * (np.abs(np.cos(cand[:, 2])) + np.abs(np.sin(cand[:, 2])))
    mnx, mxx, mny, mxy = geo_bounds(cand)
    centers = [(0.0, 0.0), (0.5 * (mnx + mxx), 0.5 * (mny + mxy))]
    for _ in range(2):
        centers.append((rng.uniform(mnx, mxx), rng.uniform(mny, mxy)))
    best_sel = None
    best_side = float("inf")
    for cx, cy in centers:
        for _ in range(3):
            req = 2.0 * np.maximum(np.abs(cand[:, 0] - cx) + h, np.abs(cand[:, 1] - cy) + h)
            order = np.argsort(req)[:n]
            sel = cand[order]
            smnx, smxx, smny, smxy = geo_bounds(sel)
            ncx = 0.5 * (smnx + smxx)
            ncy = 0.5 * (smny + smxy)
            if abs(ncx - cx) < 1e-7 and abs(ncy - cy) < 1e-7:
                break
            cx, cy = ncx, ncy
        sel_centered = center_layout(wrap_angles(sel))
        side = layout_side(sel_centered)
        if side < best_side - 1e-12:
            best_side = side
            best_sel = sel_centered
    return best_sel

@tracked_phase("block_seed_generation")
def generate_block_seeds(n, rng, deadline):
    seeds = []
    if n <= 1:
        return seeds
    templates = build_templates(n)
    rng.shuffle(templates)
    max_t = 400 if n <= 50 else 250 if n <= 120 else 150
    count = 0
    for (a, b, th, ox, oy) in templates:
        if count >= max_t or time.time() > deadline:
            break
        count += 1
        ux, uy = math.cos(th), math.sin(th)
        vx, vy = -uy, ux
        bxs = []
        bys = []
        for i in range(a):
            for j in range(b):
                x = (i - (a - 1) / 2.0) * ux + (j - (b - 1) / 2.0) * vx
                y = (i - (a - 1) / 2.0) * uy + (j - (b - 1) / 2.0) * vy
                bxs.append(x)
                bys.append(y)
        block = np.column_stack([bxs, bys, np.full(a * b, th)])
        R = int(math.ceil(math.sqrt(n))) + 4
        gx = np.arange(-R, R + 1, dtype=float) + ox
        gy = np.arange(-R, R + 1, dtype=float) + oy
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        axx = X.ravel()
        axy = Y.ravel()
        if len(block):
            sep = _batch_sep(axx, axy, np.zeros(len(axx)), block)
            if sep.size:
                keep = np.min(sep, axis=1) >= -1e-7
                axx = axx[keep]
                axy = axy[keep]
        if len(axx):
            axis_arr = np.column_stack([axx, axy, np.zeros(len(axx))])
            cand = np.vstack([block, axis_arr])
        else:
            cand = block
        if len(cand) < n:
            continue
        sel = select_n_center(cand, n, rng)
        if sel is None:
            continue
        if not is_overlap_free(sel, tol=1e-6):
            continue
        side = layout_side(sel)
        seeds.append((side, sel))
    seeds.sort(key=lambda item: item[0])
    return seeds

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
    d_sel = dot_d[idx, k]
    sgn = np.where(d_sel >= 0.0, 1.0, -1.0)
    data = np.concatenate([-sgn * a_sel[:, 0], -sgn * a_sel[:, 1], sgn * a_sel[:, 0], sgn * a_sel[:, 1]])
    row_idx = np.tile(np.arange(P), 4)
    col_idx = np.concatenate([first, first + n, second, second + n])
    A_pair = coo_matrix((data, (row_idx, col_idx)), shape=(P, 2 * n + 1))
    b_pair = -(H_sel + 1e-8)
    th = a[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    C = 4 * n
    data_c = np.empty(2 * C, dtype=float)
    row_c = np.repeat(np.arange(C), 2)
    col_c = np.empty(2 * C, dtype=int)
    b_c = np.empty(C, dtype=float)
    for i in range(n):
        hi = h[i]
        base = 4 * i
        data_c[base * 2] = 2.0; col_c[base * 2] = i
        data_c[base * 2 + 1] = -1.0; col_c[base * 2 + 1] = 2 * n
        b_c[base] = -2.0 * hi
        data_c[(base + 1) * 2] = -2.0; col_c[(base + 1) * 2] = i
        data_c[(base + 1) * 2 + 1] = -1.0; col_c[(base + 1) * 2 + 1] = 2 * n
        b_c[base + 1] = -2.0 * hi
        data_c[(base + 2) * 2] = 2.0; col_c[(base + 2) * 2] = n + i
        data_c[(base + 2) * 2 + 1] = -1.0; col_c[(base + 2) * 2 + 1] = 2 * n
        b_c[base + 2] = -2.0 * hi
        data_c[(base + 3) * 2] = -2.0; col_c[(base + 3) * 2] = n + i
        data_c[(base + 3) * 2 + 1] = -1.0; col_c[(base + 3) * 2 + 1] = 2 * n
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
        new, side = res
        if is_overlap_free(new, tol=1e-7):
            return new, layout_side(new)
        cur = new
        last = new
    if last is not None and is_overlap_free(last, tol=1e-6):
        return last, layout_side(last)
    return None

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

@tracked_phase("shrink_relax")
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
        f1 = first[ids]
        f2 = second[ids]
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
    STATS.update({"n": nv, "seed": int(os.environ.get("SEARCH_SEED", "0")),
                  "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
                  "best_side": best, "final_best_side": best,
                  "valid_seeds": int(STATS.get("valid_seeds", 0)),
                  "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
                  "elapsed": time.time() - PROCESS_START})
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
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
            return True
        return False

    if time_left() > 1.0:
        rot = best_global_rotation(best_layout, coarse=48 if n <= 160 else 32, fine=14 if n <= 160 else 8)
        if layout_side(rot) < best_side - 1e-12:
            accept(rot)

    seed_deadline = PROCESS_START + 0.42 * WALL_BUDGET
    seeds = []
    try:
        seeds = generate_block_seeds(n, rng, min(seed_deadline, time.time() + 2.4))
    except Exception as error:
        record_exception("block_seeds", error)

    try:
        g = center_layout(grid_layout(n))
        if is_overlap_free(g, tol=1e-6):
            seeds.append((layout_side(g), g))
    except Exception:
        pass

    seeds.sort(key=lambda item: item[0])
    STATS["valid_seeds"] = len(seeds)
    for side, arr in seeds[:10]:
        if side < best_side - 1e-10:
            if is_overlap_free(arr, tol=1e-6):
                accept(arr)

    top = seeds[:min(len(seeds), 14 if n <= 80 else 10)]
    lp_count = 0
    for side, arr in top:
        if time_left() < 1.3:
            break
        if lp_count >= 8:
            break
        try:
            res = lp_compact(arr, n, rng, randomize=0.0 if lp_count % 2 == 0 else 0.35, max_outer=2)
        except Exception as error:
            record_exception("lp_compact_seed", error)
            res = None
        if res is not None:
            lp_count += 1
            if accept(res[0]):
                if time_left() > 1.1:
                    try:
                        res2 = lp_compact(best_layout, n, rng, randomize=0.45, max_outer=1)
                    except Exception as error:
                        record_exception("lp_compact_best", error)
                        res2 = None
                    if res2 is not None:
                        accept(res2[0])

    if time_left() > 0.9:
        for frac in (0.998, 0.994, 0.990, 0.986, 0.982):
            if time_left() < 0.7:
                break
            target = best_side * frac
            if n > 1 and target < 1.41421356237:
                continue
            try:
                cand = shrink_relax(best_layout, target, rng,
                                    max_iter=60 if n <= 100 else 40,
                                    heat=0.004 if frac > 0.99 else 0.008,
                                    stop_at=time.time() + 0.45)
            except Exception as error:
                record_exception("shrink_relax", error)
                cand = None
            if cand is not None:
                accept(cand)
                if time_left() > 1.0:
                    try:
                        res = lp_compact(best_layout, n, rng, randomize=0.2, max_outer=1)
                    except Exception as error:
                        record_exception("lp_after_shrink", error)
                        res = None
                    if res is not None:
                        accept(res[0])

    if time_left() > 0.25:
        rot = best_global_rotation(best_layout, coarse=96 if n <= 180 else 48, fine=24 if n <= 180 else 12)
        if layout_side(rot) < best_side - 1e-12:
            accept(rot)

    try:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
    except Exception:
        pass

    final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    res = certify_candidate(n, final)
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
