"""Constructive layout families. No private reference data is read here."""
import math, time
import numpy as np
from packing_core import *
from packing_core import _batch_sep, _candidate_fit

def row_stagger_seed(n, rng, variant=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    k = math.isqrt(n)
    if k * k == n:
        return grid_layout(n)
    if variant % 3 == 0:
        W = k + 1
    elif variant % 3 == 1:
        W = max(1, k)
    else:
        W = k + 2
    W = max(1, min(int(W), int(n)))
    H = max(1, (n + W - 1) // W)
    base = n // H
    rem = n - base * H
    counts = [base] * H
    order = list(range(H))
    if variant % 2 == 1:
        rng.shuffle(order)
    else:
        order = sorted(range(H), key=lambda i: (abs(i - (H - 1) / 2.0), i), reverse=True)
    for i in order[:rem]:
        counts[i] += 1
    for i in range(H):
        while counts[i] > W:
            counts[i] -= 1
            j = min(range(H), key=lambda t: counts[t])
            counts[j] += 1
    pts = []
    y = 0.0
    for i, c in enumerate(counts):
        c = max(0, min(int(c), W))
        x0 = 0.5 * (W - c)
        shift = 0.0
        if variant >= 3 and (i % 2 == 1) and c > 0:
            shift = 0.35 if variant % 2 == 0 else -0.35
        for j in range(c):
            pts.append([x0 + j + shift, y + 0.5, 0.0])
        y += 1.0
    arr = np.array(pts, dtype=float)
    if len(arr) != n:
        if len(arr) < n:
            while len(arr) < n:
                arr = np.vstack([arr, [0.5, 0.5, 0.0]])
        else:
            arr = arr[:n]
    arr[:, 0] -= 0.5 * W
    arr[:, 1] -= 0.5 * H
    return center_layout(wrap_angles(arr))

def supergrid_seed(n, rng, variant=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    k = math.isqrt(n)
    if k * k == n:
        return grid_layout(n)
    k += 1
    total = k * k
    q = total - n
    if q <= 0:
        return grid_layout(n)
    cells = [(i, j) for i in range(k) for j in range(k)]
    if variant % 4 == 0:
        order = sorted(cells, key=lambda ij: (-(ij[0] + ij[1]), rng.random()))
    elif variant % 4 == 1:
        order = sorted(cells, key=lambda ij: (min(ij[0], ij[1], k - 1 - ij[0], k - 1 - ij[1]),
                                              -(ij[0] + ij[1]), rng.random()))
    elif variant % 4 == 2:
        order = sorted(cells, key=lambda ij: (min(ij[0] + ij[1], (k - 1 - ij[0]) + ij[1],
                                                     ij[0] + (k - 1 - ij[1]),
                                                     (k - 1 - ij[0]) + (k - 1 - ij[1])),
                                              rng.random()))
    else:
        order = list(cells)
        rng.shuffle(order)
    holes = set(order[:min(q, len(order))])
    pts = []
    for ij in cells:
        if ij in holes:
            continue
        i, j = ij
        pts.append([i + 0.5, j + 0.5, 0.0])
    if len(pts) > n:
        pts = pts[:n]
    while len(pts) < n:
        pts.append([rng.uniform(0.0, k), rng.uniform(0.0, k), 0.0])
    arr = np.array(pts, dtype=float)
    arr[:, 0] -= 0.5 * k
    arr[:, 1] -= 0.5 * k
    return center_layout(wrap_angles(arr))

def pinwheel_seed(n, rng, variant=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    k = int(math.ceil(math.sqrt(n)))
    cx = (k - 1) * 0.5
    cy = (k - 1) * 0.5
    cells = [(i, j) for i in range(k) for j in range(k)]
    if variant % 3 == 0:
        cells.sort(key=lambda ij: (abs(ij[0] - cx) + abs(ij[1] - cy), rng.random()))
    elif variant % 3 == 1:
        cells.sort(key=lambda ij: (-(abs(ij[0] - cx) + abs(ij[1] - cy)), rng.random()))
    else:
        cells.sort(key=lambda ij: (math.atan2(ij[0] - cx, ij[1] - cy), rng.random()))
    pts = []
    for i, j in cells[:n]:
        x = i + 0.5 - 0.5 * k
        y = j + 0.5 - 0.5 * k
        turn = (i - j + variant) % 4
        if turn == 0:
            ang = math.atan2(y, x)
        elif turn == 1:
            ang = math.atan2(y, x) + math.pi / 2.0
        elif turn == 2:
            ang = 0.5 * math.atan2(y, x)
        else:
            ang = 0.0
        pts.append([x, y, (ang + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0])
    return center_layout(wrap_angles(np.array(pts, dtype=float)))

def select_gaps(count, limit, rng, mode=0):
    if count <= 0 or limit <= 0:
        return []
    count = min(int(count), int(limit))
    if count >= limit:
        return list(range(limit))
    if mode == 1:
        vals = list(range(limit))
        rng.shuffle(vals)
        return sorted(vals[:count])
    arr = np.floor((np.arange(count) + 0.5) * limit / count).astype(int)
    res = []
    for v in arr:
        v = int(min(max(v, 0), limit - 1))
        if v not in res:
            res.append(v)
    while len(res) < count:
        cand = [i for i in range(limit) if i not in res]
        if not cand:
            break
        res.append(int(rng.choice(cand)))
    return sorted(res)

def make_gap_seed(n, m, r, a, b, gx, gy, extra_angle, rng, mode=0, neighbor_alpha=0.0):
    limit = m - 1
    if m < 2 or limit < 1:
        return None
    a = max(1, min(int(a), limit))
    b = max(1, min(int(b), limit))
    if a * b < r:
        return None
    col_gaps = select_gaps(a, limit, rng, mode=mode)
    row_gaps = select_gaps(b, limit, rng, mode=mode)
    col_starts = []
    x = 0.0
    for j in range(m):
        col_starts.append(x)
        x += 1.0
        if j in col_gaps:
            x += gx
    row_starts = []
    y = 0.0
    for k in range(m):
        row_starts.append(y)
        y += 1.0
        if k in row_gaps:
            y += gy
    pts = []
    for j in range(m):
        for k in range(m):
            ang = 0.0
            if neighbor_alpha > 0.0:
                adj_col = (j in col_gaps) or ((j - 1) in col_gaps)
                adj_row = (k in row_gaps) or ((k - 1) in row_gaps)
                if adj_col and adj_row:
                    ang = neighbor_alpha if ((j + k) & 1) == 0 else -neighbor_alpha
            pts.append([col_starts[j] + 0.5, row_starts[k] + 0.5, ang])
    intersections = []
    for j in col_gaps:
        xc = col_starts[j] + 1.0 + gx / 2.0
        for k in row_gaps:
            intersections.append([xc, row_starts[k] + 1.0 + gy / 2.0])
    rng.shuffle(intersections)
    for i in range(min(r, len(intersections))):
        xc, yc = intersections[i]
        pts.append([xc, yc, extra_angle])
    if len(pts) < n:
        span = max(x, y) + 1.0
        while len(pts) < n:
            pts.append([rng.uniform(0.0, span), rng.uniform(0.0, span), rng.choice([0.0, math.pi / 4.0])])
    return center_layout(wrap_angles(np.array(pts[:n], dtype=float)))

@tracked_phase("perfect_frame_generation")
def generate_perfect_frame_seeds(n):
    """Closed-form Goebel frames: four triangular corners and a P*P diamond.

    For n = 2*l*(l+1) + P^2, the exact contact side is P/sqrt(2)+l+1.
    Construct just above that boundary, then dilate infinitesimally to make
    all exact contacts strictly feasible for the arbitrary-precision checker.
    """
    out = []
    for l in range(1, min(10, n) + 1):
        rem = n - 2 * l * (l + 1)
        if rem <= 0:
            continue
        P = math.isqrt(rem)
        if P * P != rem:
            continue
        profile = tuple(range(l, 0, -1))
        H = P / math.sqrt(2.0) + l + 1.0
        arr = build_frame_at_H(n, H + 1e-6, (profile,) * 4,
                               P, P, math.pi / 4.0, 0, 0)
        if arr is None or len(arr) != n:
            continue
        arr[:, :2] *= 1.0 + 1e-6
        arr = center_layout(wrap_angles(arr))
        if is_overlap_free(arr, tol=1e-8):
            out.append(arr)
    return out

@tracked_phase("extended_frame_generation")
def generate_extended_frame_seeds(n):
    """One/two-L extensions of a perfect frame, including a shifted core."""
    base_profile = lambda l: tuple(range(l, 0, -1))
    extended = lambda l: (l + 1, l + 1) + tuple(range(l, 1, -1))
    out = []
    for l in range(1, min(10, n) + 1):
        base = base_profile(l)
        wide = extended(l)
        base_count = 2 * l * (l + 1)
        families = [
            # Four equal L extensions add two boundary rows.
            (n - base_count - 4 * (2 * l + 1), (wide,) * 4, 0.0, 0.0, 3.0),
            # One L extension around the core adds one boundary row.
            (n - base_count - (4 * l + 1),
             ((l, l) + tuple(range(l - 1, 0, -1)), wide,
              tuple(range(l + 1, 1, -1)), base), -0.5, -0.5, 2.0),
        ]
        for rem, profiles, dx, dy, height_offset in families:
            if rem <= 0:
                continue
            P = math.isqrt(rem)
            if P * P != rem:
                continue
            H = P / math.sqrt(2.0) + l + height_offset
            arr = build_frame_at_H(n, H + 1e-6, profiles, P, P,
                                   math.pi / 4.0, 0, 0, dx, dy)
            if arr is None or len(arr) != n:
                continue
            arr[:, :2] *= 1.0 + 1e-6
            arr = center_layout(wrap_angles(arr))
            if is_overlap_free(arr, tol=1e-8):
                out.append(arr)
    return out

@tracked_phase("inflated_frame_generation")
def generate_inflated_frame_seeds(n, deadline):
    """Perfect frames with up to 16 grid-filled squares in an expanded box."""
    best, best_side = None, float("inf")
    for l in range(1, 9):
        if time.time() > deadline:
            break
        profile = tuple(range(l, 0, -1))
        for P in range(1, 12):
            base_count = 2 * l * (l + 1) + P * P
            if not (0 < n - base_count <= 16):
                continue
            if time.time() > deadline:
                break
            H0 = P / math.sqrt(2.0) + l + 1.0
            lo, hi = H0 - 1e-5, H0 + 1.5
            best_here = build_frame_at_H(n, hi, (profile,) * 4,
                                         P, P, math.pi / 4.0, 0, 0)
            if best_here is None:
                continue
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                cand = build_frame_at_H(n, mid, (profile,) * 4,
                                        P, P, math.pi / 4.0, 0, 0)
                if cand is None:
                    lo = mid
                else:
                    hi, best_here = mid, cand
            best_here[:, :2] *= 1.0 + 1e-6
            best_here = center_layout(best_here)
            side = layout_side(best_here)
            if side < best_side - 1e-9 and is_overlap_free(best_here, tol=1e-8):
                best, best_side = best_here, side
    return [] if best is None else [best]

@tracked_phase("branched_band_generation")
def generate_branched_band_seeds(n):
    """A 45-degree seven-cell spine, two branches, and staircase profiles.

    This is the structural generalization motivated by the public n=51 band:
    all coordinates come from integer cells and exact radicals. The same band
    also admits one/two grid-filled holes at n=50/51.
    """
    if not 49 <= n <= 51:
        return []
    delta = (11.0 - 7.0 * math.sqrt(2.0)) / 6.0
    v0 = -(7.0 + math.sqrt(2.0)) / 6.0
    cells = [(i - 3, 0) for i in range(7)]
    cells += [(-3 + delta + i, 1) for i in range(3)]
    cells += [(-3 + delta + i, 2) for i in range(2)]
    cells += [(1 - delta + i, 1) for i in range(3)]
    cells += [(1 - delta + i, 2) for i in range(1, 3)]
    uv = np.asarray(cells, dtype=float)
    uv[:, 1] += v0
    c = math.sqrt(0.5)
    rot = np.column_stack([c * (uv[:, 0] + uv[:, 1]),
                           c * (uv[:, 0] - uv[:, 1]),
                           np.full(len(uv), math.pi / 4.0)])
    side = (16.0 + 5.0 * math.sqrt(2.0)) / 3.0
    profiles = ((4, 3, 2, 1), (2, 1), (4, 4, 4, 4), (2, 1))
    chosen = np.zeros((0, 3))
    for profile, (sx, sy) in zip(profiles, ((-1, 1), (1, 1), (1, -1), (-1, -1))):
        corner = _corner_profile_cells(side + 1e-6, profile, sx, sy)
        corner = corner[_candidate_fit(corner, chosen)]
        chosen = np.vstack([chosen, corner]) if len(chosen) else corner
    rot = rot[_candidate_fit(rot, chosen)]
    chosen = np.vstack([chosen, rot]) if len(chosen) else rot
    if len(chosen) > n:
        return []
    fill = _grid_fill_cells(side + 1e-6, 0)
    fill = fill[_candidate_fit(fill, chosen)]
    chosen = np.vstack([chosen, fill[:n - len(chosen)]])
    if len(chosen) != n:
        return []
    chosen[:, :2] *= 1.0 + 1e-6
    chosen = center_layout(wrap_angles(chosen))
    return [chosen] if is_overlap_free(chosen, tol=1e-8) else []

def diagonal_chain_at_H(n, H, d, phase, pad=0.5002):
    """Two axis-aligned grids separated by a tip-touching diagonal diamond chain.

    The grids on opposite sides have a perpendicular 1/sqrt(2) phase shift.
    ``pad`` is container slack: empty boundary rows mean the minimal container
    can be larger than half the resulting geometric bounding-box side.
    """
    if d < 1 or d > n or H <= 0.5:
        return None
    root2 = math.sqrt(2.0)
    H = float(H) + pad
    theta = math.pi / 4.0
    h = root2 / 2.0
    j = np.arange(d, dtype=float) - 0.5 * (d - 1)
    u = j / root2
    chain = np.column_stack([u, u, np.full(d, theta)])
    if np.max(np.abs(chain[:, :2])) + h > H + 1e-9:
        return None
    allpts = []
    for side in (1, -1):
        dx = 0.0 if side == 1 else 1.0 / root2
        dy = 1.0 / root2 if side == 1 else 0.0
        ox, oy = phase + dx, phase + dy
        xs = np.arange(math.ceil(-H + 0.5 - ox - 1e-7),
                       math.floor(H - 0.5 - ox + 1e-7) + 1, dtype=float) + ox
        ys = np.arange(math.ceil(-H + 0.5 - oy - 1e-7),
                       math.floor(H - 0.5 - oy + 1e-7) + 1, dtype=float) + oy
        if len(xs) == 0 or len(ys) == 0:
            continue
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        x, y = X.ravel(), Y.ravel()
        mask = (y - x) * side >= -1e-9 if side == 1 else (y - x) * side > 1e-9
        x, y = x[mask], y[mask]
        if len(x) == 0:
            continue
        sep = _batch_sep(x, y, np.zeros(len(x)), chain)
        keep = np.min(sep, axis=1) >= -1e-8
        if np.any(keep):
            allpts.append(np.column_stack([x[keep], y[keep]]))
    pts = np.vstack(allpts) if allpts else np.zeros((0, 2))
    # Squares on the chain's extension cannot be assigned to either half-plane.
    corners = np.array([[sx * (H - 0.5), sy * (H - 0.5)]
                        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)])
    if len(pts):
        distances = np.linalg.norm(corners[:, None, :] - pts[None, :, :], axis=2)
        corners = corners[np.min(distances, axis=1) > 1e-4]
    pts = np.vstack([pts, corners])
    need = n - d
    if len(pts) < need:
        return None
    order = np.argsort(pts[:, 0] ** 2 + pts[:, 1] ** 2)[:need]
    pts = pts[order]
    arr = np.vstack([chain, np.column_stack([pts, np.zeros(need)])])
    # Open exact tip/edge contacts so the arbitrary-precision verifier does not
    # reject them as undecidable because of decimal round-off.
    arr[:, :2] *= 1.0 + 1e-7
    return center_layout(wrap_angles(arr))

@tracked_phase("diagonal_chain_generation")
def generate_diagonal_chain_seeds(n, deadline):
    if n < 3 or time.time() > deadline:
        return []
    k = math.ceil(math.sqrt(n))
    target = k - 1.0 + 1.0 / math.sqrt(2.0)
    phases = (0.0, 0.5, (2.0 - math.sqrt(2.0)) / 4.0,
              0.25, 1.0 / 6.0, 1.0 / 3.0, 2.0 / 3.0, 5.0 / 6.0)
    best = None
    best_side = float("inf")
    for d in range(1, min(n, 2 * k + 2) + 1):
        if time.time() > deadline:
            break
        for phase in phases:
            for pad in (0.25, 0.38, 0.39, 0.40, 0.5002):
                arr = diagonal_chain_at_H(n, 0.5 * target, d, phase, pad=pad)
                if arr is None or len(arr) != n or not np.all(np.isfinite(arr)):
                    continue
                side = layout_side(arr)
                if side < best_side - 1e-10 and is_overlap_free(arr, tol=1e-8):
                    best, best_side = arr, side
    return [] if best is None else [best]

def gap_counts(r, m):
    if r <= 0 or m < 2:
        return []
    limit = m - 1
    cand = set()
    def add(a):
        a = int(a)
        if a < 1:
            return
        b = int(math.ceil(r / float(a)))
        if 1 <= a <= limit and 1 <= b <= limit:
            cand.add((a, b))
    seeds_a = [1, 2, 3, 4, 5, 6, 8, 10, r, (r + 1) // 2, int(math.ceil(r / float(limit)))]
    for a in seeds_a:
        add(a)
    for b in seeds_a:
        add(int(math.ceil(r / float(max(1, b)))))
    for a in range(1, min(limit, max(2, int(math.isqrt(r)) + 2)) + 1):
        add(a)
    def score(ab):
        a, b = ab
        return (1.50 / (1.0 / a + 1.0 / b), max(a, b), abs(a - b))
    return sorted(cand, key=score)[:12]

def _corner_profile_cells(H, prof, sx, sy):
    half = 0.5 * float(H)
    out = []
    for j, w in enumerate(prof):
        yy = sy * (half - 0.5 - float(j))
        if abs(yy) + 0.5 > half + 1e-9:
            continue
        for i in range(int(w)):
            xx = sx * (half - 0.5 - float(i))
            if abs(xx) + 0.5 > half + 1e-9:
                continue
            out.append([xx, yy, 0.0])
    return np.asarray(out, dtype=float).reshape(-1, 3)

def _rotated_lattice_cells(H, P, Q, theta, order):
    P = int(max(0, P))
    Q = int(max(0, Q))
    if P <= 0 or Q <= 0:
        return np.zeros((0, 3), dtype=float)
    half = 0.5 * float(H)
    cth = math.cos(float(theta))
    sth = math.sin(float(theta))
    ux, uy = cth, sth
    vx, vy = -sth, cth
    h = 0.5 * (abs(cth) + abs(sth))
    raw = []
    for p in range(P):
        for q in range(Q):
            a = float(p) - 0.5 * (P - 1)
            b = float(q) - 0.5 * (Q - 1)
            x = a * ux + b * vx
            y = a * uy + b * vy
            if abs(x) + h <= half + 1e-9 and abs(y) + h <= half + 1e-9:
                raw.append([x, y, float(theta), a * a + b * b])
    if order == 1:
        raw.sort(key=lambda z: z[3])
    elif order == 2:
        raw.sort(key=lambda z: -z[3])
    return np.asarray([[z[0], z[1], z[2]] for z in raw], dtype=float).reshape(-1, 3)

def _grid_fill_cells(H, fill_mode):
    half = 0.5 * float(H)
    base = half - 0.5
    kmax = int(math.floor(H - 1.0 + 1e-9))
    if kmax < 0 or base < -1e-9:
        return np.zeros((0, 3), dtype=float)
    vals = set()
    for i in range(kmax + 1):
        for s in (-1.0, 1.0):
            v = s * (base - float(i))
            if abs(v) + 0.5 <= half + 1e-9:
                vals.add(round(v, 9))
    if not vals:
        return np.zeros((0, 3), dtype=float)
    vals = sorted(vals)
    scored = []
    for x in vals:
        for y in vals:
            if fill_mode == 0:
                s = abs(x) + abs(y)
            elif fill_mode == 1:
                s = -(abs(x) + abs(y))
            elif fill_mode == 2:
                s = x * x + y * y
            else:
                s = -(x * x + y * y)
            scored.append((s, x, y))
    scored.sort(key=lambda z: z[0])
    return np.asarray([[z[1], z[2], 0.0] for z in scored], dtype=float)

def build_frame_at_H(n, H, profiles, P, Q, theta, order, fill_mode,
                     lattice_dx=0.0, lattice_dy=0.0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    if H <= 0.5:
        return None
    signs = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
    chosen = np.zeros((0, 3), dtype=float)
    for prof, (sx, sy) in zip(profiles, signs):
        if not prof or len(chosen) >= n:
            continue
        cells = _corner_profile_cells(H, prof, sx, sy)
        if len(cells) == 0:
            continue
        cells = cells[_candidate_fit(cells, chosen)]
        if len(cells) == 0:
            continue
        chosen = np.vstack([chosen, cells]) if len(chosen) else cells
    if len(chosen) > n:
        chosen = chosen[:n]
    if len(chosen) >= n:
        return center_layout(wrap_angles(chosen.copy()))
    if P > 0 and Q > 0:
        lat = _rotated_lattice_cells(H, P, Q, theta, order)
        if len(lat):
            lat[:, 0] += float(lattice_dx)
            lat[:, 1] += float(lattice_dy)
            lat = lat[_candidate_fit(lat, chosen)]
            if len(lat):
                chosen = np.vstack([chosen, lat]) if len(chosen) else lat
                if len(chosen) > n:
                    chosen = chosen[:n]
                if len(chosen) >= n:
                    return center_layout(wrap_angles(chosen.copy()))
    if len(chosen) < n and H >= 1.0 - 1e-9:
        gc = _grid_fill_cells(H, fill_mode)
        if len(gc):
            # The fill set mixes boundary-aligned grid phases. Filtering only
            # against the previous chosen array misses overlaps *inside* gc.
            # Insert in priority order and certify against accepted fills too.
            for cell in gc:
                if len(chosen) >= n:
                    break
                cell = cell.reshape(1, 3)
                if _candidate_fit(cell, chosen)[0]:
                    chosen = np.vstack([chosen, cell]) if len(chosen) else cell
    if len(chosen) == n:
        arr = center_layout(wrap_angles(chosen.copy()))
        if np.all(np.isfinite(arr)):
            return arr
    return None

@tracked_phase("frame_build")
def auto_frame(n, profiles, P, Q, theta, order, fill_mode):
    root = math.sqrt(max(1.0, float(n)))
    lo = max(0.70, 0.64 * root)
    hi = max(lo + 0.9, root + 4.2)
    best = build_frame_at_H(n, hi, profiles, P, Q, theta, order, fill_mode)
    if best is None:
        hi = max(hi + 2.4, root + 7.2)
        best = build_frame_at_H(n, hi, profiles, P, Q, theta, order, fill_mode)
        if best is None:
            return None
    for _ in range(15):
        if time_left() < 0.06:
            break
        mid = 0.5 * (lo + hi)
        cand = build_frame_at_H(n, mid, profiles, P, Q, theta, order, fill_mode)
        if cand is not None:
            hi = mid
            best = cand
        else:
            lo = mid
        if hi - lo < 2e-4:
            break
    return best

def _frame_profiles(n):
    root = math.sqrt(max(1.0, float(n)))
    lmax = max(1, min(16, int(math.ceil(root)) + 1))
    profs = []
    seen = set()
    def add(p):
        p = tuple(int(max(0, v)) for v in p)
        if len(p) == 0 or sum(p) <= 0 or p in seen:
            return
        if sum(p) > n:
            return
        seen.add(p)
        profs.append(p)
    for l in range(1, lmax + 1):
        add(tuple(range(l, 0, -1)))
        add(tuple([l] * l))
        for t in range(2, min(5, l) + 1):
            add(tuple([l] * t + list(range(l - 1, 0, -1))))
    profs.sort(key=lambda p: abs(sum(p) - 0.35 * n))
    return profs[:28]

def _frame_templates(n):
    profs = _frame_profiles(n)
    combos = []
    seen = set()
    def add(ps):
        key = tuple(ps)
        if key in seen:
            return
        seen.add(key)
        combos.append(key)
    add(((), (), (), ()))
    for p in profs:
        add((p, p, p, p))
        add((p, (), p, ()))
        add(((), p, (), p))
        add((p, (), (), p))
    core = profs[:12]
    for a in core:
        for b in profs[:7]:
            if a == b:
                continue
            add((a, b, a, b))
            add((a, b, b, a))
    return combos

@tracked_phase("frame_generation")
def generate_frame_seeds(n, rng, deadline, max_templates=30):
    if n < 2:
        return []
    combos = _frame_templates(n)
    if not combos:
        return []
    thetas = (math.pi / 4.0, -math.pi / 4.0, 0.0, 0.424, -0.424)
    scored = []
    for combo in combos:
        ccount = sum(sum(p) for p in combo)
        if ccount > n:
            continue
        rem = int(n - ccount)
        pq = set()
        if rem <= 0:
            pq.add((0, 0))
        else:
            p0 = max(1, int(round(math.sqrt(float(rem)))))
            pq.add((p0, p0))
            pq.add((p0, max(1, int(math.ceil(rem / float(p0))))))
            pq.add((max(1, int(math.ceil(rem / float(p0)))), p0))
            if p0 > 1:
                pq.add((p0 - 1, max(1, int(math.ceil(rem / float(p0 - 1))))))
        for P, Q in pq:
            for th in thetas:
                if (P <= 0 or Q <= 0) and abs(th) > 1e-12:
                    continue
                for order in (0, 1):
                    for fill in (0, 1, 2):
                        score = float(abs(ccount + P * Q - n))
                        if ccount == 0:
                            score -= 0.55
                        scored.append((score, combo, int(P), int(Q), float(th), int(order), int(fill)))
    if not scored:
        return []
    scored.sort(key=lambda z: z[0])
    seeds = []
    built = 0
    used = set()
    for item in scored:
        if built >= max_templates or time.time() > deadline:
            break
        _, combo, P, Q, th, order, fill = item
        key = (combo, P, Q, round(th, 3), order, fill)
        if key in used:
            continue
        used.add(key)
        built += 1
        arr = auto_frame(n, combo, P, Q, th, order, fill)
        if arr is not None and len(arr) == n and np.all(np.isfinite(arr)):
            seeds.append((layout_side(arr), arr))
    extra = 0
    top = min(len(scored), 64)
    while time.time() < deadline and extra < 70 and top > 0:
        extra += 1
        _, combo, P, Q, th, order, fill = scored[int(rng.integers(0, top))]
        P2, Q2 = int(P), int(Q)
        if P2 > 0 and Q2 > 0 and rng.random() < 0.6:
            P2 = max(1, P2 + int(rng.integers(-1, 2)))
            Q2 = max(1, Q2 + int(rng.integers(-1, 2)))
        th2 = float(th) + float(rng.normal(0.0, 0.042))
        arr = auto_frame(n, combo, P2, Q2, th2, int(order), int(fill))
        if arr is not None and len(arr) == n and np.all(np.isfinite(arr)):
            seeds.append((layout_side(arr), arr))
    if not seeds:
        return []
    seeds.sort(key=lambda z: z[0])
    out = []
    last = None
    for side, arr in seeds:
        if last is None or side < last - 1e-9:
            out.append(arr)
            last = side
        if len(out) >= 18:
            break
    return out

def build_mix_at_H(n, H, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches):
    if H <= 0.5:
        return None
    hth = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    if H < hth + 0.5 + 1e-12:
        return None
    rots = np.zeros((0, 3), dtype=float)
    if P > 0 and Q > 0:
        ux, uy = math.cos(theta), math.sin(theta)
        vx, vy = -math.sin(theta), math.cos(theta)
        rel = []
        for i in range(int(P)):
            for j in range(int(Q)):
                rel.append([i * ux - j * vx, i * uy - j * vy])
        rel = np.asarray(rel, dtype=float)
        mnx, mny = float(np.min(rel[:, 0])), float(np.min(rel[:, 1]))
        base_x = -H + hth + float(padx) * H - mnx
        base_y = -H + hth + float(pady) * H - mny
        lower = rel + np.array([base_x, base_y], dtype=float)
        if np.any(np.abs(lower[:, 0]) + hth > H + 1e-9) or np.any(np.abs(lower[:, 1]) + hth > H + 1e-9):
            return None
        lower_rot = np.column_stack([lower, np.full(len(lower), theta, dtype=float)])
        rots = lower_rot
        if bool(two_patches):
            upper = lower_rot.copy()
            upper[:, 0] *= -1.0
            upper[:, 1] *= -1.0
            if np.any(np.abs(upper[:, 0]) + hth > H + 1e-9) or np.any(np.abs(upper[:, 1]) + hth > H + 1e-9):
                return None
            sep_cross = _batch_sep(lower[:, 0], lower[:, 1], np.full(len(lower), theta), upper)
            rots = lower_rot if (sep_cross.size and np.min(sep_cross) < -1e-7) else np.vstack([lower_rot, upper])
    R = len(rots)
    if R > n:
        return None
    lo_x = -H + 0.5 - float(ox)
    hi_x = H - 0.5 - float(ox)
    lo_y = -H + 0.5 - float(oy)
    hi_y = H - 0.5 - float(oy)
    imin = int(math.ceil(lo_x - 1e-12))
    imax = int(math.floor(hi_x + 1e-12))
    jmin = int(math.ceil(lo_y - 1e-12))
    jmax = int(math.floor(hi_y + 1e-12))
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
        if sel_mode == 0:
            score = np.maximum(np.abs(axx), np.abs(axy))
        elif sel_mode == 1:
            score = axx * axx + axy * axy
        elif sel_mode == 2:
            score = -axx + axy
        elif sel_mode == 3:
            score = axx - axy
        elif sel_mode == 4:
            score = -np.maximum(np.abs(axx), np.abs(axy))
        else:
            score = axx * axx + axy * axy
        order = np.argsort(score)[:need]
        axis_pts = np.column_stack([axx[order], axy[order], np.zeros(need, dtype=float)])
    else:
        axis_pts = np.zeros((0, 3), dtype=float)
    arr = np.vstack([rots, axis_pts]) if len(axis_pts) else rots.copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))

@tracked_phase("diagonal_mix_build")
def auto_mix(n, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches):
    root = math.sqrt(max(1, n))
    lo = max(0.78, 0.90 * 0.5 * root)
    hi = max(lo + 0.6, 0.5 * (root + 3.4))
    best = build_mix_at_H(n, hi, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches)
    if best is None:
        return None
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        cand = build_mix_at_H(n, mid, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches)
        if cand is None:
            lo = mid
        else:
            hi = mid
            best = cand
        if hi - lo < 1e-4:
            break
    cand = build_mix_at_H(n, hi, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches)
    return cand if cand is not None else best

@tracked_phase("diagonal_mix_generation")
def generate_mix_seeds(n, rng, deadline):
    if n < 2:
        return []
    pvals = [1, 2, 3, 4, 5, 6, 7, 8, 10]
    qvals = [2, 3, 4]
    thetas = [math.pi / 4.0, -math.pi / 4.0, 0.78, -0.78]
    pads = [(0.02, 0.02), (0.10, 0.06), (0.16, 0.10), (0.08, 0.16)]
    offsets = [(0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.0, 0.5)]
    templates = []
    for P in pvals:
        for Q in qvals:
            if 2 * P * Q <= n:
                for th in thetas[:3]:
                    for pad in pads:
                        for off in offsets[:2]:
                            for md in (0, 2, 3):
                                templates.append((th, P, Q, pad[0], pad[1], off[0], off[1], md, True))
    for P in pvals:
        for Q in qvals:
            if P * Q <= n:
                for th in thetas[:2]:
                    templates.append((th, P, Q, 0.12, 0.10, 0.0, 0.0, 0, False))
    templates.append((0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, True))
    if not templates:
        return []
    order = rng.permutation(len(templates))
    limit = min(len(templates), 44 if n <= 120 else 30)
    seeds = []
    for oi in order[:limit]:
        if time.time() > deadline:
            break
        th, P, Q, px, py, ox, oy, md, two = templates[int(oi)]
        arr = auto_mix(n, th, P, Q, px, py, ox, oy, md, two)
        if arr is not None and len(arr) == n and np.all(np.isfinite(arr)):
            seeds.append((layout_side(arr), arr))
    seeds.sort(key=lambda item: item[0])
    return seeds
