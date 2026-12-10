import json, math, os, signal, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar, linprog
from scipy.sparse import coo_matrix, vstack
from scipy.spatial import cKDTree
from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")
PROCESS_START = time.time()
WALL_BUDGET = 8.80
HARD_BUDGET = 9.45

STATS = {
    "phases": {},
    "exceptions": [],
    "valid_seeds": 0,
    "accepted_improvements": 0,
}

def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)

def record_exception(phase, error):
    if len(STATS["exceptions"]) < 80:
        STATS["exceptions"].append({
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error)[:240],
        })

def phase_add(name, seconds=0.0, calls=1, valid=0, accepted=0):
    d = STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )
    d["calls"] += int(calls)
    d["valid"] += int(valid)
    d["accepted"] += int(accepted)
    d["seconds"] += float(seconds)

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
    return float(max(np.max(xr + h) - np.min(xr - h), np.max(yr + h) - np.min(yr - h)))

def best_global_rotation(layout, coarse=48, fine=14):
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
    for idx in minima[: min(len(minima), 7)]:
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
    for a_test in np.linspace(best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)

def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
    return center_layout(arr)

def neighbor_pairs(layout, radius=2.10, max_pairs=250000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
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
    if n <= 240:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=1.80, max_pairs=260000)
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

def _tri(L):
    L = int(max(0, L))
    return L * (L + 1) // 2

def build_axis_stairs(S, LTL, LBR, LTR, LBL):
    H = 0.5 * float(S)
    if H <= 0.0:
        return None
    pts = []
    for i in range(int(LTL)):
        for j in range(int(LTL) - i):
            x = -H + 0.5 + i
            y = H - 0.5 - j
            if abs(x) + 0.5 <= H + 1e-9 and abs(y) + 0.5 <= H + 1e-9:
                pts.append([x, y, 0.0])
    for i in range(int(LBR)):
        for j in range(int(LBR) - i):
            x = H - 0.5 - i
            y = -H + 0.5 + j
            if abs(x) + 0.5 <= H + 1e-9 and abs(y) + 0.5 <= H + 1e-9:
                pts.append([x, y, 0.0])
    for i in range(int(LTR)):
        x = H - 0.5 - i
        y = H - 0.5
        if abs(x) + 0.5 <= H + 1e-9 and abs(y) + 0.5 <= H + 1e-9:
            pts.append([x, y, 0.0])
    for j in range(int(LBL)):
        x = -H + 0.5
        y = -H + 0.5 + j
        if abs(x) + 0.5 <= H + 1e-9 and abs(y) + 0.5 <= H + 1e-9:
            pts.append([x, y, 0.0])
    if not pts:
        return np.zeros((0, 3), dtype=float)
    arr = np.asarray(pts, dtype=float)
    if max_overlap_layout(arr) > 1e-7:
        return None
    return arr

def build_stair_at_S(n, S, LTL, LBR, LTR, LBL, theta, C, shift, p_center, q_center):
    axis = build_axis_stairs(S, LTL, LBR, LTR, LBL)
    if axis is None:
        return None
    A = len(axis)
    if A > n:
        return None
    m = n - A
    if m < 0:
        return None
    if m == 0:
        if A != n:
            return None
        arr = center_layout(wrap_angles(axis))
        if is_overlap_free(arr, tol=1e-7) and layout_side(arr) <= S + 1e-5:
            return arr
        return None
    H = 0.5 * float(S)
    th = float(theta)
    h = 0.5 * (abs(math.cos(th)) + abs(math.sin(th)))
    if h > H + 1e-9:
        return None
    ux, uy = math.cos(th), math.sin(th)
    vx, vy = -math.sin(th), math.cos(th)
    C = max(1, int(C))
    Rlen = int(math.ceil(m / float(max(1, C)))) + 5
    Clen = C + 5
    cx_list = []
    cy_list = []
    pq_list = []
    for ir in range(-Rlen, Rlen + 1):
        q = float(q_center) + float(ir)
        pvals = float(p_center) + np.arange(-Clen, Clen + 1, dtype=float) + float(shift) * float(ir)
        x = pvals * ux + q * vx
        y = pvals * uy + q * vy
        cx_list.append(x)
        cy_list.append(y)
        pq_list.append(np.column_stack([pvals, np.full(len(pvals), q)]))
    cx = np.concatenate(cx_list)
    cy = np.concatenate(cy_list)
    pq = np.vstack(pq_list)
    inside = (np.abs(cx) + h <= H + 1e-9) & (np.abs(cy) + h <= H + 1e-9)
    if not np.any(inside):
        return None
    cx = cx[inside]
    cy = cy[inside]
    pq = pq[inside]
    if len(axis):
        sep = _batch_sep(cx, cy, np.full(len(cx), th, dtype=float), axis)
        fit = np.min(sep, axis=1) >= -1e-7
        cx = cx[fit]
        cy = cy[fit]
        pq = pq[fit]
    if len(cx) < m:
        return None
    score = pq[:, 0] * pq[:, 0] + pq[:, 1] * pq[:, 1]
    order = np.argsort(score)[:m]
    rot = np.column_stack([cx[order], cy[order], np.full(m, th, dtype=float)])
    arr = np.vstack([axis, rot]) if A else rot.copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    arr = center_layout(wrap_angles(arr))
    if layout_side(arr) > S + 2e-4:
        return None
    if max_overlap_layout(arr) > 1e-7:
        return None
    return arr

def find_stair_layout(n, params, rng):
    LTL, LBR, LTR, LBL, C, theta, shift, p_center, q_center = params
    low = max(1.0, math.sqrt(float(n)) - 1e-8)
    high = float(math.ceil(math.sqrt(float(n)))) + 1.25
    if high <= low:
        high = low + 1.0
    def build(S):
        return build_stair_at_S(
            n, float(S), LTL, LBR, LTR, LBL,
            float(theta), int(C), float(shift), float(p_center), float(q_center)
        )
    cand_high = build(high)
    tries = 0
    while cand_high is None and tries < 3:
        high += 1.0
        tries += 1
        cand_high = build(high)
    if cand_high is None:
        return None
    best = cand_high
    for _ in range(13):
        if time.time() > PROCESS_START + WALL_BUDGET - 0.20:
            break
        mid = 0.5 * (low + high)
        cand = build(mid)
        if cand is not None:
            high = mid
            best = cand
        else:
            low = mid
        if high - low < 5e-4:
            break
    return best

def generate_axis_sets(n):
    if n < 2:
        return []
    root = math.sqrt(max(1.0, float(n)))
    base = int(round(math.sqrt(max(1.0, float(n) - 24.0))))
    vals = []
    for d in range(-4, 5):
        L = base + d
        if 0 <= L <= int(math.ceil(root)) + 3:
            vals.append(int(L))
    for L in (0, 1, 2, 3, int(math.floor(root)), int(math.ceil(root))):
        if 0 <= L <= int(math.ceil(root)) + 3:
            vals.append(int(L))
    vals = sorted(set(vals))
    strips = [0, 1, 2, 3, 4]
    target_m = max(4.0, 2.35 * root)
    out = []
    for LTL in vals:
        for LBR in vals:
            for LTR in strips:
                for LBL in strips:
                    A = _tri(LTL) + _tri(LBR) + LTR + LBL
                    if A > n:
                        continue
                    m = n - A
                    if m > 130:
                        continue
                    score = (
                        abs(float(m) - target_m)
                        + 0.55 * abs(LTL - LBR)
                        + 0.20 * (LTR + LBL)
                        + 0.03 * abs(LTL + LBR - 2.0 * root)
                    )
                    out.append((score, LTL, LBR, LTR, LBL))
    out.sort(key=lambda z: z[0])
    return [(LTL, LBR, LTR, LBL) for _, LTL, LBR, LTR, LBL in out[:220]]

def search_stair_band(n, rng, deadline, max_attempts=260):
    if n <= 1:
        return []
    axis_sets = generate_axis_sets(n)
    if not axis_sets:
        return []
    thetas = [
        -math.pi / 8.0, math.pi / 8.0, -0.424, 0.424,
        0.0, -math.pi / 12.0, math.pi / 12.0,
        -math.pi / 4.0, math.pi / 4.0, -0.30, 0.30, -0.55, 0.55,
    ]
    shifts = [0.5, -0.5, 0.0, 0.25, -0.25]
    seeds = []
    attempts = 0
    best_side = float("inf")
    for ai, axis in enumerate(axis_sets):
        if time.time() >= deadline or attempts >= max_attempts:
            break
        LTL, LBR, LTR, LBL = axis
        A = _tri(LTL) + _tri(LBR) + LTR + LBL
        m = n - A
        if m < 0:
            continue
        if m == 0:
            c_candidates = [1]
        else:
            c0 = max(1, min(5, int(round(math.sqrt(max(1.0, m / 5.0))))))
            c1 = max(1, min(5, int(round(math.sqrt(max(1.0, m / 2.0))))))
            c_candidates = sorted(set([c0, c1, 1, 2, 3]))
        theta_pick = [
            thetas[ai % len(thetas)],
            thetas[(ai * 3 + 5) % len(thetas)],
        ]
        for ci, C in enumerate(c_candidates[:2]):
            for tj, theta in enumerate(theta_pick):
                if time.time() >= deadline or attempts >= max_attempts:
                    break
                attempts += 1
                shift = shifts[(ai + ci + tj) % len(shifts)]
                p_center = [0.0, 0.5, -0.5, 1.0, -1.0][(ai + tj) % 5]
                q_center = [0.0, 0.5, -0.5, 1.0, -1.0][(ai * 2 + ci) % 5]
                layout = find_stair_layout(
                    n,
                    (LTL, LBR, LTR, LBL, C, theta, shift, p_center, q_center),
                    rng,
                )
                if layout is None:
                    continue
                side = layout_side(layout)
                if side > best_side + 1e-7 and len(seeds) >= 10:
                    continue
                if is_overlap_free(layout, tol=5e-7):
                    phase_add("stair_candidate", 0.0, 1, 1, 0)
                    seeds.append((side, center_layout(layout)))
                    if side < best_side:
                        best_side = side
    if not seeds:
        return []
    seeds.sort(key=lambda z: z[0])
    out = []
    last = None
    for side, arr in seeds:
        if last is None or side < last - 1e-8:
            out.append(arr)
            last = side
        if len(out) >= 10:
            break
    return out

def pair_list(a, n, radius=2.10, max_pairs=180000):
    if n <= 110:
        return np.triu_indices(n, 1)
    f, s = neighbor_pairs(a, radius=radius, max_pairs=max_pairs)
    if len(f) == 0 and n <= 220:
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

def target_compact(seed, n, rng, target, max_iter=48, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if target <= 1e-9:
        return None
    cur_side = layout_side(a)
    if cur_side <= 1e-15:
        return None
    if cur_side > target:
        a[:, :2] *= float(target) / cur_side
        a = center_layout(wrap_angles(a))
    first, second = pair_list(a, n, radius=2.20)
    if len(first) == 0 and n > 1:
        first, second = np.triu_indices(n, 1)
    z = np.empty(3 * n, dtype=float)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]
    half = 0.5 * float(target)
    lb = np.full(3 * n, -half)
    ub = np.full(3 * n, half)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds_list = list(zip(lb, ub))
    stages = (24.0, 240.0, 2400.0)
    for rho in stages:
        if time_left() < 0.04:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(14, iters // 2)
        try:
            res = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 22.0 * rho, rho, float(target)),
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
            record_exception("target_compact_lbfgs", error)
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

def small_n_search(n, rng, deadline, incumbent):
    best = center_layout(wrap_angles(np.asarray(incumbent, dtype=float)))
    best_side = layout_side(best)
    low = max(1.0, math.sqrt(float(n)) - 1e-8)
    high = float(math.ceil(math.sqrt(float(n))))
    if high < low:
        high = low + 1e-3
    attempts = 0
    while time.time() < deadline and high - low > 0.0025 and attempts < 28:
        attempts += 1
        mid = 0.5 * (low + high)
        found = None
        tries = 10 if n <= 8 else 7 if n <= 14 else 5
        for _ in range(tries):
            if time.time() > deadline:
                break
            angles = rng.uniform(-math.pi / 4.0, math.pi / 4.0, size=n)
            h = 0.5 * (np.abs(np.cos(angles)) + np.abs(np.sin(angles)))
            xs = np.zeros(n, dtype=float)
            ys = np.zeros(n, dtype=float)
            for i in range(n):
                hx = h[i]
                if hx * 2.0 < mid - 1e-9:
                    lo = -0.5 * mid + hx + 1e-5
                    hi = 0.5 * mid - hx - 1e-5
                    if hi > lo:
                        xs[i] = rng.uniform(lo, hi)
                        ys[i] = rng.uniform(lo, hi)
                else:
                    xs[i] = 0.0
                    ys[i] = 0.0
            if rng.random() < 0.45:
                angles[:] = 0.0
            seed = np.column_stack([xs, ys, angles])
            cand = target_compact(seed, n, rng, mid, max_iter=80, stop_at=deadline)
            if cand is not None and layout_side(cand) <= mid + 1e-5:
                found = cand
                break
        if found is not None:
            side = layout_side(found)
            if side < best_side - 1e-9:
                best = found
                best_side = side
            high = min(high, side)
        else:
            low = mid
    return best

def lp_solve(layout, n, rng, randomize=0.0, all_pairs=None):
    a = np.asarray(layout, dtype=float)
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return center_layout(a), layout_side(a)
    if all_pairs is None:
        all_pairs = n <= 115
    if all_pairs:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=2.10, max_pairs=260000)
        if len(first) == 0:
            if n <= 240:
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
    c = np.cos(th)
    s = np.sin(th)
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
    new_arr = a.copy()
    new_arr[:, 0] = res.x[:n]
    new_arr[:, 1] = res.x[n:2 * n]
    new_arr = center_layout(wrap_angles(new_arr))
    return new_arr, layout_side(new_arr)

def lp_compact(arr, n, rng, randomize=0.0, max_outer=2):
    cur = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
    if len(cur) != n or not np.all(np.isfinite(cur)):
        return None
    last = None
    for _ in range(max_outer):
        if time_left() < 0.08:
            break
        res = lp_solve(cur, n, rng, randomize=randomize, all_pairs=n <= 115)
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

def _valid_layout_for_n(n, layout):
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
        return None
    if not is_overlap_free(arr, tol=1e-6):
        return None
    return arr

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
            best_layout, best_side = center_layout(res[0]), res[1]
    if best_layout is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = center_layout(res[0]), res[1]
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
            best_layout, best_side = center_layout(res[0]), res[1]
        write_state(n, best_layout, cache)
        return

    alarm_set = False
    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            arr = _valid_layout_for_n(n, best_layout)
            if arr is None:
                arr = center_layout(grid_layout(n))
            val = center_layout(arr).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS.update({
                "n": n,
                "elapsed": time.time() - PROCESS_START,
                "best_side": layout_side(val) if val else None,
                "final_best_side": layout_side(val) if val else None,
                "valid_seeds": int(STATS.get("valid_seeds", 0)),
                "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
            })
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

    def accept(cand):
        nonlocal best_layout, best_side
        stat = STATS["phases"].setdefault("accept", {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0})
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
            best_layout, best_side = center_layout(res[0]), res[1]
            stat["accepted"] += 1
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
            return True
        return False

    def ingest_seed(cand, novel=True):
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return None
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return None
        if novel:
            st = STATS["phases"].setdefault("novel_seed", {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0})
            st["calls"] += 1
            if is_overlap_free(arr, tol=1e-6):
                st["valid"] += 1
                STATS["valid_seeds"] = int(STATS.get("valid_seeds", 0)) + 1
        if is_overlap_free(arr, tol=1e-6) and layout_side(arr) < best_side - 1e-9:
            accept(arr)
        return arr

    try:
        ingest_seed(best_layout, novel=False)
    except Exception as error:
        record_exception("initial_ingest", error)

    stair_deadline = min(
        PROCESS_START + 4.25,
        PROCESS_START + 0.46 * WALL_BUDGET,
    )
    t0 = time.time()
    try:
        seeds = search_stair_band(n, rng, stair_deadline, max_attempts=240 if n <= 120 else 190)
        for arr in seeds:
            ingest_seed(arr, novel=True)
        phase_add("stair_band_search", time.time() - t0, calls=1, valid=len(seeds))
    except Exception as error:
        record_exception("stair_band_search", error)
        phase_add("stair_band_search", time.time() - t0, calls=1, valid=0)

    try:
        if time_left() > 0.70:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 160 else 42,
                fine=20 if n <= 160 else 12,
            )
            accept(rot)
    except Exception as error:
        record_exception("global_rotation_early", error)

    if n <= 18 and time_left() > 0.85:
        t0 = time.time()
        try:
            deadline = min(time.time() + max(0.45, min(2.2, time_left() - 0.45)), PROCESS_START + HARD_BUDGET - 0.75)
            cand = small_n_search(n, rng, deadline, best_layout)
            if cand is not None:
                accept(cand)
            phase_add("small_n_random", time.time() - t0, calls=1, valid=1 if cand is not None else 0)
        except Exception as error:
            record_exception("small_n_random", error)
            phase_add("small_n_random", time.time() - t0, calls=1, valid=0)

    t0 = time.time()
    try:
        if time_left() > 1.05:
            for _ in range(2):
                if time_left() < 0.55:
                    break
                res = lp_compact(best_layout, n, rng, randomize=0.25 if _ == 0 else 0.0, max_outer=1)
                if res is not None:
                    if accept(res[0]):
                        phase_add("lp_compact", time.time() - t0, calls=1, valid=1, accepted=1)
                    else:
                        phase_add("lp_compact", time.time() - t0, calls=1, valid=1)
                else:
                    phase_add("lp_compact", time.time() - t0, calls=1, valid=0)
                t0 = time.time()
    except Exception as error:
        record_exception("lp_compact_phase", error)
        phase_add("lp_compact", time.time() - t0, calls=1, valid=0)

    local_seeds = [best_layout]
    try:
        if len(seeds) > 0:
            local_seeds.extend(seeds[:3])
    except Exception:
        pass
    useful = []
    for s in local_seeds:
        try:
            arr = center_layout(wrap_angles(np.asarray(s, dtype=float)))
        except Exception:
            continue
        if arr.shape == (n, 3) and np.all(np.isfinite(arr)) and is_overlap_free(arr, tol=1e-6):
            useful.append(arr)
    if not useful:
        useful = [best_layout]

    t0 = time.time()
    accepted_local = 0
    try:
        lower = math.sqrt(float(n))
        fracs = (0.025, 0.050, 0.080, 0.120, 0.170, 0.230)
        for si, seed in enumerate(useful[:3]):
            if time_left() < 0.45:
                break
            for fi, frac in enumerate(fracs):
                if time_left() < 0.32:
                    break
                target = max(lower * 1.0002, best_side * (1.0 - frac))
                if target >= best_side - 1e-6:
                    continue
                stop_at = time.time() + max(0.16, min(0.65, time_left() * 0.26))
                cand = target_compact(
                    seed,
                    n,
                    rng,
                    target,
                    max_iter=54 if n <= 90 else 40 if n <= 160 else 28,
                    stop_at=stop_at,
                )
                if cand is not None:
                    if accept(cand):
                        accepted_local += 1
                        seed = best_layout
                        if time_left() < 0.55:
                            break
        phase_add("target_compact_phase", time.time() - t0, calls=1, valid=len(useful), accepted=accepted_local)
    except Exception as error:
        record_exception("target_compact_phase", error)
        phase_add("target_compact_phase", time.time() - t0, calls=1, valid=0)

    try:
        if time_left() > 0.28:
            rot = best_global_rotation(
                best_layout,
                coarse=128 if n <= 180 else 64,
                fine=32 if n <= 180 else 16,
            )
            accept(rot)
    except Exception as error:
        record_exception("global_rotation_final", error)

    if time_left() > 0.60:
        try:
            res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=1)
            if res is not None:
                accept(res[0])
        except Exception as error:
            record_exception("lp_final", error)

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
