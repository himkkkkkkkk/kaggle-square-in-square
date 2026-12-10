import json, math, os, signal, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")
STATS = {"phases": {}, "exceptions": [], "valid_seeds": 0, "accepted_improvements": 0}
PROCESS_START = time.time()
WALL_BUDGET = 7.00
HARD_BUDGET = 8.70


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0})


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 80:
        STATS["exceptions"].append({
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error)[:240],
        })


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
    return float(max(np.max(xr + h) - np.min(xr - h), np.max(yr + h) - np.min(yr - h)))


def best_global_rotation(layout, coarse=56, fine=14):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    imin = int(order[0])
    minima = [i for i in range(cnum) if sides[i] <= sides[(i - 1) % cnum] + 1e-12 and sides[i] <= sides[(i + 1) % cnum] + 1e-12]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(lambda aa: rotated_side(arr, float(aa)), bounds=(a0 - span, a0 + span), method="bounded", options={"xatol": 1e-13, "maxiter": 36})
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


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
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


def shrink_relax(base, target, rng, max_iter=64, heat=0.0, stop_at=None):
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
        if time_left() < 0.05:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        a = clamp_to_square(a, target)
        if a is None:
            return None
        if heat > 0.0 and it % 5 == 0:
            k = max(1, min(len(a) // 18, len(a)))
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
        delta = np.minimum(-max_sep[ids], 1.35)
        f1 = first[ids]
        f2 = second[ids]
        disp = np.zeros((len(a), 2), dtype=float)
        for d in range(2):
            disp[:, d] = np.bincount(f1, weights=0.5 * delta * v[:, d], minlength=len(a)) - np.bincount(f2, weights=0.5 * delta * v[:, d], minlength=len(a))
        deg = np.bincount(f1, minlength=len(a)) + np.bincount(f2, minlength=len(a))
        disp /= np.maximum(deg, 1)[:, None]
        step = 0.60 + 0.22 * rng.random()
        a[:, :2] += step * disp
        if it % 11 == 0:
            a[:, 0] += rng.normal(0.0, 0.0012, size=len(a))
            a[:, 1] += rng.normal(0.0, 0.0012, size=len(a))
    a = clamp_to_square(a, target)
    if a is not None and is_overlap_free(a, tol=5e-7):
        return center_layout(wrap_angles(a))
    return None


# ---------------------------------------------------------------------------
# New structural primitive: rotated lattice patch + two complementary
# axis-aligned half-lattices around the patch, with exact constructive
# separation and a side-length capacity search.
# ---------------------------------------------------------------------------

EMPTY_CELLS = np.zeros((0, 3), dtype=float)


def _grid_cells_in_square(H, ox, oy):
    L = 0.5 * float(H)
    lo = -L + 0.5
    hi = L - 0.5
    if hi < lo - 1e-12:
        return None
    imin = int(math.ceil(lo - ox - 1e-12))
    imax = int(math.floor(hi - ox + 1e-12))
    jmin = int(math.ceil(lo - oy - 1e-12))
    jmax = int(math.floor(hi - oy + 1e-12))
    if imin > imax or jmin > jmax:
        return None
    xs = ox + np.arange(imin, imax + 1, dtype=float)
    ys = oy + np.arange(jmin, jmax + 1, dtype=float)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return X.ravel(), Y.ravel()


def _unique_cells(cells):
    if not cells:
        return EMPTY_CELLS
    arr = np.vstack([c for c in cells if len(c)])
    if len(arr) == 0:
        return EMPTY_CELLS
    key = np.round(arr[:, :2], 10)
    _, idx = np.unique(key, axis=0, return_index=True)
    idx = np.sort(idx)
    return arr[idx]


def _make_patch(P, Q, theta):
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)
    coords = []
    for ii in range(int(P)):
        uu = ii - 0.5 * (P - 1)
        for jj in range(int(Q)):
            vv = jj - 0.5 * (Q - 1)
            coords.append([uu * ux + vv * vx, uu * uy + vv * vy, theta])
    if not coords:
        return EMPTY_CELLS
    return center_layout(wrap_angles(np.asarray(coords, dtype=float)))


def _gather_axis_lists(H, P, Q, theta, base_top, base_bot):
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)
    h_axis = 0.5 * (abs(ux) + abs(uy))
    thr = 0.5 * Q + h_axis
    u_end = 0.5 * P + h_axis
    top, bot, low, high = [], [], [], []

    for base, side in ((base_top, -1), (base_bot, 1)):
        data = _grid_cells_in_square(H, float(base[0]), float(base[1]))
        if data is None:
            continue
        X, Y = data
        U = X * ux + Y * uy
        V = X * vx + Y * vy
        if side < 0:
            mask = V <= -thr - 1e-10
            if np.any(mask):
                top.append(np.column_stack((X[mask], Y[mask], np.zeros(int(np.sum(mask)), dtype=float))))
        else:
            mask = V >= thr + 1e-10
            if np.any(mask):
                bot.append(np.column_stack((X[mask], Y[mask], np.zeros(int(np.sum(mask)), dtype=float))))
        ml = (U <= -u_end - 1e-10) & (V > -thr - 1e-10) & (V <= 1e-10)
        if np.any(ml):
            low.append(np.column_stack((X[ml], Y[ml], np.zeros(int(np.sum(ml)), dtype=float))))
        mh = (U >= u_end + 1e-10) & (V >= -1e-10) & (V < thr + 1e-10)
        if np.any(mh):
            high.append(np.column_stack((X[mh], Y[mh], np.zeros(int(np.sum(mh)), dtype=float))))

    return _unique_cells(top), _unique_cells(bot), _unique_cells(low), _unique_cells(high)


def _axis_overlap_any(cell, selected):
    if len(selected) == 0:
        return False
    dx = np.abs(selected[:, 0] - cell[0])
    dy = np.abs(selected[:, 1] - cell[1])
    return bool(np.any((dx < 1.0 - 1e-9) & (dy < 1.0 - 1e-9)))


def _select_closest(cells, k):
    if k <= 0 or len(cells) == 0:
        return EMPTY_CELLS
    if k >= len(cells):
        return cells
    score = np.maximum(np.abs(cells[:, 0]), np.abs(cells[:, 1])) + 0.001 * (np.abs(cells[:, 0]) + np.abs(cells[:, 1]))
    order = np.argsort(score)
    return cells[order[:k]]


def _candidate_splits(nt, nb, A):
    vals = []

    def add(kt, kb):
        kt = max(0, min(int(kt), nt))
        kb = max(0, min(int(kb), nb))
        if kt + kb <= A and (kt, kb) not in vals:
            vals.append((kt, kb))

    for kt in (A // 2, (A + 1) // 2, 0, A, nt, A - nb, int(round(A * nt / max(1, nt + nb)))):
        kb = min(nb, max(0, A - kt))
        add(kt, kb)
    if nt + nb >= A:
        kmin = max(0, A - nb)
        kmax = min(nt, A)
        if kmin <= kmax:
            for kt in np.linspace(kmin, kmax, 5, dtype=int):
                add(int(kt), A - int(kt))
    else:
        add(nt, nb)
    return vals


def _assemble_layout(patch, top, bot, low, high, A):
    if A <= 0:
        return patch.copy()
    if len(top) + len(bot) + len(low) + len(high) < A:
        return None

    extras_all = _unique_cells([low, high])
    extras_variants = []
    if len(extras_all):
        score = np.maximum(np.abs(extras_all[:, 0]), np.abs(extras_all[:, 1])) + 0.001 * (np.abs(extras_all[:, 0]) + np.abs(extras_all[:, 1]))
        extras_variants.append(extras_all[np.argsort(score)])
        extras_variants.append(extras_all[np.argsort(-score)])
        if len(low) and len(high):
            extras_variants.append(np.vstack([low, high]))
            extras_variants.append(np.vstack([high, low]))
        elif len(low):
            extras_variants.append(low)
        elif len(high):
            extras_variants.append(high)
    else:
        extras_variants.append(EMPTY_CELLS)

    for kt, kb in _candidate_splits(len(top), len(bot), A):
        st = _select_closest(top, kt)
        sb = _select_closest(bot, kb)
        base_axis = np.vstack([st, sb]) if (len(st) + len(sb)) else EMPTY_CELLS
        need = A - kt - kb
        if need < 0:
            continue
        for extra in extras_variants:
            selected = base_axis.copy()
            added = 0
            if need > 0:
                for cell in extra:
                    if _axis_overlap_any(cell, selected):
                        continue
                    selected = np.vstack([selected, cell])
                    added += 1
                    if added >= need:
                        break
            if added < need:
                continue
            if len(selected) == A:
                arr = np.vstack([patch, selected]) if len(selected) else patch.copy()
                return center_layout(wrap_angles(arr))
    return None


def build_patch_candidate(n, P, Q, theta, base_top, base_bot, upper_side):
    R = int(P) * int(Q)
    if P <= 0 or Q <= 0 or R > n:
        return None
    patch = _make_patch(P, Q, theta)
    if len(patch) != R:
        return None
    patch_side = layout_side(patch)
    A = n - R
    lowH = max(math.sqrt(max(1, n)) * 0.999, patch_side, 1e-7)
    high = float(upper_side) - 1e-9
    if high < lowH:
        return None
    lists = _gather_axis_lists(high, P, Q, theta, base_top, base_bot)
    if lists is None:
        return None
    top, bot, lowc, highc = lists
    if len(top) + len(bot) + len(lowc) + len(highc) < A:
        return None

    lo = lowH
    for _ in range(13):
        mid = 0.5 * (lo + high)
        lists_mid = _gather_axis_lists(mid, P, Q, theta, base_top, base_bot)
        if lists_mid is not None:
            t0, b0, l0, h0 = lists_mid
            total = len(t0) + len(b0) + len(l0) + len(h0)
        else:
            total = -1
        if total >= A:
            high = mid
        else:
            lo = mid

    for bump in (0.0, 0.002, 0.005, 0.010, 0.020):
        H = high * (1.0 + bump) + 1e-8
        if H >= upper_side:
            continue
        lists2 = _gather_axis_lists(H, P, Q, theta, base_top, base_bot)
        if lists2 is None:
            continue
        top, bot, lowc, highc = lists2
        arr = _assemble_layout(patch, top, bot, lowc, highc, A)
        if arr is not None and len(arr) == n:
            arr = center_layout(wrap_angles(arr))
            if layout_side(arr) < upper_side - 1e-10:
                return arr
    return None


# ---------------------------------------------------------------------------
# Incumbent and file handling
# ---------------------------------------------------------------------------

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
        if res is not None and res[1] <= best_side + 1e-10:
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

    def accept(cand):
        nonlocal best_layout, best_side
        stat = phase_stats("accept")
        stat["calls"] += 1
        if cand is None:
            return False
        res = certify_candidate(n, cand)
        if res is None:
            return False
        if res[1] < best_side - 1e-10:
            best_layout, best_side = res[0], res[1]
            stat["accepted"] += 1
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
            return True
        return False

    try:
        if time_left() > 1.0:
            rot = best_global_rotation(best_layout, coarse=56 if n <= 160 else 36, fine=14 if n <= 160 else 8)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    # -----------------------------------------------------------------------
    # Structural phase: rotated lattice patch + split axis lattices
    # -----------------------------------------------------------------------
    construct_stat = phase_stats("patch_split_lattice")
    construct_start = time.time()
    construct_deadline = min(PROCESS_START + 3.80, PROCESS_START + 0.55 * WALL_BUDGET)
    k = math.isqrt(n)
    p_low = max(1, k - 8)
    p_high = min(n, k + 10)
    q_values = [1]
    if n >= 10:
        q_values.append(2)
    if n >= 54:
        q_values.append(3)

    thetas = [math.pi / 4.0, -math.pi / 4.0]
    offsets = [
        (0.0, 0.0),
        (0.5, 0.5),
        (0.5, 0.0),
        (0.0, 0.5),
        (-0.5, 0.5),
        (0.5, -0.5),
        (0.3535533906, -0.3535533906),
        (-0.3535533906, 0.3535533906),
        (0.25, 0.25),
        (-0.25, -0.25),
    ]

    for Q in q_values:
        for P in range(p_low, p_high + 1):
            R = P * Q
            if R > n:
                continue
            for theta in thetas:
                patch_test = _make_patch(P, Q, theta)
                ps = layout_side(patch_test)
                if ps >= best_side - 1e-10:
                    continue
                for base in offsets:
                    if time.time() > construct_deadline or time_left() < 1.15:
                        break
                    construct_stat["calls"] += 1
                    btop = np.array(base, dtype=float)
                    bbot = -btop
                    try:
                        cand = build_patch_candidate(n, P, Q, theta, btop, bbot, best_side)
                    except Exception as error:
                        record_exception("patch_build", error)
                        cand = None
                    if cand is None:
                        continue
                    res_seed = certify_candidate(n, cand)
                    if res_seed is None:
                        continue
                    construct_stat["valid"] += 1
                    STATS["valid_seeds"] = int(STATS.get("valid_seeds", 0)) + 1
                    if res_seed[1] < best_side - 1e-10:
                        try:
                            rot = best_global_rotation(res_seed[0], coarse=24, fine=6)
                            if layout_side(rot) < layout_side(res_seed[0]) - 1e-12:
                                res_seed = certify_candidate(n, rot) or res_seed
                        except Exception as error:
                            record_exception("patch_rotation", error)
                        if accept(res_seed[0]):
                            construct_stat["accepted"] += 1
                if time.time() > construct_deadline or time_left() < 1.15:
                    break
            if time.time() > construct_deadline or time_left() < 1.15:
                break
        if time.time() > construct_deadline or time_left() < 1.15:
            break
    construct_stat["seconds"] += time.time() - construct_start

    # -----------------------------------------------------------------------
    # Local valid-preserving shrink/relax polishing
    # -----------------------------------------------------------------------
    shrink_stat = phase_stats("shrink_relax")
    attempts = 0
    max_attempts = 8 if n <= 120 else 6
    while time_left() > 0.70 and attempts < max_attempts:
        attempts += 1
        low_bound = math.sqrt(n) * 1.00001
        gap_total = max(0.0, best_side - low_bound)
        fracs = (0.004, 0.009, 0.016, 0.026, 0.040, 0.060)
        frac = fracs[(attempts - 1) % len(fracs)]
        target = best_side - max(1e-5, gap_total * frac)
        if target <= low_bound:
            target = low_bound + 1e-7
        if target >= best_side - 1e-10:
            target = best_side * 0.9995
        per_stop = time.time() + max(0.30, min(0.95, time_left() * 0.30))
        shrink_stat["calls"] += 1
        try:
            cand = shrink_relax(best_layout, target, rng, max_iter=72 if n <= 120 else 54, heat=0.0045 if attempts % 2 else 0.0, stop_at=per_stop)
        except Exception as error:
            record_exception("shrink_relax_call", error)
            cand = None
        if cand is None:
            continue
        res_sh = certify_candidate(n, cand)
        if res_sh is None:
            continue
        shrink_stat["valid"] += 1
        STATS["valid_seeds"] = int(STATS.get("valid_seeds", 0)) + 1
        if accept(res_sh[0]):
            shrink_stat["accepted"] += 1
            try:
                rot = best_global_rotation(best_layout, coarse=28 if n <= 150 else 18, fine=6)
                if layout_side(rot) < best_side - 1e-12:
                    accept(rot)
            except Exception as error:
                record_exception("shrink_rotation", error)

    # Final global orientation pass
    try:
        if time_left() > 0.35:
            rot = best_global_rotation(best_layout, coarse=96 if n <= 180 else 48, fine=24 if n <= 180 else 10)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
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
