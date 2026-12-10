"""Modular square-packing search entry point and strict acceptance policy."""
import json, math, os, signal, sys, time
from pathlib import Path
import numpy as np

# Support both `python search/algorithm.py` and importlib-based unit tests.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import packing_core as _core
from packing_core import *
from packing_constructors import *
from packing_optimizers import *

# Backward-compatible patch point used by the original public tests.
def neighbor_pairs(layout, radius=1.55, max_pairs=250000):
    _core.cKDTree = cKDTree
    return _core.neighbor_pairs(layout, radius=radius, max_pairs=max_pairs)

INCUMBENTS = Path(__file__).with_name("incumbents.json")

RESULT = Path(__file__).with_name("result.json")

STATS_PATH = Path(__file__).with_name("stats.json")

SMALL_GAP_NS = frozenset((2, 3, 5, 6, 10, 11, 12, 17, 18, 19))

ORBIT_NS = frozenset((5, 6, 7, 10, 11, 12, 17, 18, 19, 26))

def rotated_grid_seed(n, rng, mode=0):
    """Generate a valid seed by rotating grid squares and expanding until disjoint."""
    try:
        base = center_layout(grid_layout(n))
    except Exception:
        return None
    if not isinstance(base, np.ndarray):
        base = np.asarray(base, dtype=float)
    if base.ndim != 2 or base.shape != (n, 3) or not np.all(np.isfinite(base)):
        return None
    centers = base[:, :2].copy()
    mean = centers.mean(axis=0)
    rel = centers - mean
    idx = np.arange(n)
    if mode == 0:
        ang = (idx % 2) * (math.pi / 4.0)
    elif mode == 1:
        ang = (idx % 2) * (-math.pi / 4.0)
    elif mode == 2:
        m = max(1, int(math.sqrt(n)))
        ang = ((idx // m) % 2) * (math.pi / 4.0)
    elif mode == 3:
        ang = (idx % 4) * (math.pi / 4.0)
    elif mode == 4:
        ang = (idx % 4) * (-math.pi / 4.0)
    else:
        choices = np.array([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0])
        ang = rng.choice(choices, size=n)
    for f in np.linspace(1.0, 4.0, 25):
        arr = np.column_stack([mean + rel * f, ang])
        try:
            arr = center_layout(wrap_angles(arr))
        except Exception:
            return None
        if is_overlap_free(arr, tol=1e-6):
            return arr
    return None

def row_rotated_seed(n, rng, variant=0):
    """Row-balanced constructor with alternating row shifts and small rotations.

    This is a compact, parameterized seed family for the small-n gaps.  It
    intentionally uses only row/column counts and angle/shift parameters; the
    expansion loop certifies separation before the seed is handed to a local
    optimizer.
    """
    try:
        if n < 4 or n > 28:
            return None
        m = math.isqrt(n)
        candidates = []
        for c in (m, m + 1, m + 2, m - 1):
            c = int(c)
            if 2 <= c <= n and c not in candidates:
                candidates.append(c)
        if not candidates:
            return None
        col_count = candidates[variant % len(candidates)]
        if variant % 2 == 0:
            counts = []
            rem = n
            while rem > 0:
                k = min(col_count, rem)
                counts.append(k)
                rem -= k
        else:
            rows = int(math.ceil(n / float(col_count)))
            base = n // rows
            extra = n % rows
            counts = [base + (1 if r < extra else 0) for r in range(rows)]
            counts = [k for k in counts if k > 0]
        if sum(counts) != n or not counts:
            return None

        theta_base = [math.pi / 12.0, math.pi / 10.0, math.pi / 8.0,
                      math.pi / 6.0, math.pi / 4.0][variant % 5]
        if variant % 2:
            theta_base = -theta_base
        xstep = [1.0, 0.92, 1.06, 0.86, 0.98][variant % 5]
        ystep = [1.0, 0.90, 0.82, 0.94, 0.86][variant % 5]
        shift_base = [0.0, 0.22, 0.35, 0.50, 0.18][variant % 5]
        if variant % 3 == 2:
            shift_base = -shift_base

        centers = []
        row_ids = []
        col_ids = []
        y = 0.0
        for r, k in enumerate(counts):
            if k <= 0:
                continue
            x0 = -0.5 * (k - 1) * xstep
            shift = shift_base if (r % 2) else 0.0
            if variant % 4 == 3:
                shift += 0.12 * ((r % 3) - 1)
            for j in range(k):
                centers.append([x0 + j * xstep + shift, y])
                row_ids.append(r)
                col_ids.append(j)
            y += ystep
        if len(centers) != n:
            return None
        centers = np.asarray(centers, dtype=float)
        centers -= centers.mean(axis=0)
        row_ids = np.asarray(row_ids, dtype=int)
        col_ids = np.asarray(col_ids, dtype=int)
        idx = np.arange(n)

        pattern = variant % 6
        if pattern == 0:
            ang = theta_base * np.where(row_ids % 2 == 0, 1.0, -1.0)
        elif pattern == 1:
            ang = theta_base * np.where(idx % 2 == 0, 1.0, -1.0)
        elif pattern == 2:
            ang = theta_base * np.where(row_ids % 2 == 0, 1.0, 0.0)
        elif pattern == 3:
            ang = theta_base * np.where(col_ids % 2 == 0, -1.0, 1.0)
        elif pattern == 4:
            choices = np.array([-theta_base, 0.0, theta_base])
            ang = rng.choice(choices, size=n)
        else:
            jitter = rng.uniform(-0.035, 0.035, size=n)
            ang = theta_base * np.where((row_ids + col_ids) % 2 == 0, 1.0, -1.0)
            ang = ang + jitter

        for f in np.linspace(0.82, 3.05, 57):
            arr = np.column_stack([centers * f, ang])
            try:
                arr = center_layout(wrap_angles(arr))
            except Exception as error:
                record_exception("row_rotated_seed_prepare", error)
                return None
            if arr.ndim == 2 and arr.shape == (n, 3) and is_overlap_free(arr, tol=1e-6):
                return arr
        return None
    except Exception as error:
        record_exception("row_rotated_seed", error)
        return None

def small_gap_seed(n, rng, variant=0):
    """Narrow row/column-shift seed family for the largest small-n gaps.

    Only active for a fixed tiny set of n.  The family is parameterized by
    integer row counts and a few angle/stagger choices; feasibility is always
    certified by is_overlap_free before the seed can be ingested.
    """
    try:
        if n not in SMALL_GAP_NS:
            return None
        m = math.isqrt(n)
        choices = []
        for c in (m, m + 1, max(1, m - 1), m + 2):
            c = int(c)
            if 1 <= c <= n and c not in choices:
                choices.append(c)
        if not choices:
            return None
        col_count = choices[variant % len(choices)]
        rows = int(math.ceil(n / float(col_count)))
        if variant % 3 == 0:
            counts = []
            rem = n
            while rem > 0:
                k = min(col_count, rem)
                counts.append(k)
                rem -= k
        else:
            base = n // rows
            extra = n % rows
            counts = [base + (1 if r < extra else 0) for r in range(rows)]
            counts = [k for k in counts if k > 0]
        if sum(counts) != n or not counts:
            return None

        theta = [math.pi / 12.0, -math.pi / 12.0,
                 math.pi / 8.0, -math.pi / 8.0,
                 math.pi / 6.0, -math.pi / 6.0,
                 math.pi / 4.0, -math.pi / 4.0][variant % 8]
        xstep = [1.0, 0.96, 1.04, 0.90, 1.08, 0.88][variant % 6]
        ystep = [1.0, 0.94, 1.06, 0.90, 1.08, 0.86][variant % 6]
        shift = [0.0, 0.50 * xstep, -0.50 * xstep,
                 0.35 * xstep, -0.35 * xstep, 0.22 * xstep][variant % 6]
        col_shift = [0.0, 0.18, -0.18, 0.32, -0.32][variant % 5]

        centers = []
        row_ids = []
        col_ids = []
        y = 0.0
        for r, k in enumerate(counts):
            if k <= 0:
                continue
            x0 = -0.5 * (k - 1) * xstep
            dx = shift if (r % 2) else 0.0
            if variant % 4 == 1:
                dx += 0.12 * ((r % 3) - 1)
            for j in range(k):
                x = x0 + j * xstep + dx + col_shift * ((j % 3) - 1)
                yy = y
                if variant % 5 == 2:
                    yy += 0.06 * ((j % 2) - 0.5)
                centers.append([x, yy])
                row_ids.append(r)
                col_ids.append(j)
            y += ystep
        if len(centers) != n:
            return None

        centers = np.asarray(centers, dtype=float)
        centers -= centers.mean(axis=0)
        row_ids = np.asarray(row_ids, dtype=int)
        col_ids = np.asarray(col_ids, dtype=int)
        idx = np.arange(n)

        mode = variant % 7
        if mode == 0:
            ang = theta * np.where(row_ids % 2 == 0, 1.0, -1.0)
        elif mode == 1:
            ang = theta * np.where(col_ids % 2 == 0, 1.0, -1.0)
        elif mode == 2:
            ang = theta * np.where((row_ids + col_ids) % 2 == 0, 1.0, -1.0)
        elif mode == 3:
            ang = theta * np.where(idx % 2 == 0, 1.0, -1.0)
        elif mode == 4:
            ang = theta * np.where(col_ids % 3 == 0, 1.0, -0.5)
        elif mode == 5:
            vals = np.array([-theta, 0.0, theta, 0.5 * theta])
            ang = rng.choice(vals, size=n)
        else:
            jitter = rng.uniform(-0.04, 0.04, size=n)
            ang = theta * np.where(row_ids % 2 == 0, 1.0, -1.0) + jitter

        for f in np.linspace(0.72, 3.20, 63):
            arr = np.column_stack([centers * f, ang])
            try:
                arr = center_layout(wrap_angles(arr))
            except Exception as error:
                record_exception("small_gap_seed_prepare", error)
                return None
            if (arr.ndim == 2 and arr.shape == (n, 3) and
                    np.all(np.isfinite(arr)) and
                    is_overlap_free(arr, tol=1e-6)):
                return arr
        return None
    except Exception as error:
        record_exception("small_gap_seed", error)
        return None

def orbit_ring_seed(n, rng, variant=0):
    """Orbit/ring construction for narrow small-n gap targets.

    The primitive places squares on one ring, optionally with a central
    square, and sweeps a single geometric radius.  It is deliberately
    parameterized by counts and angles only, and every returned layout is
    certified overlap-free before ingestion.
    """
    try:
        if n not in ORBIT_NS or n < 4:
            return None
        use_center = (variant % 2 == 0)
        outer = n - (1 if use_center else 0)
        if outer < 3:
            return None
        phase = (variant * 0.17320508075688773) % (2.0 * math.pi)
        base = 0.5 / max(1e-6, math.sin(math.pi / float(outer)))
        center_angle = [0.0, math.pi / 4.0, -math.pi / 4.0,
                        math.pi / 2.0][(variant // 2) % 4]
        mode = variant % 7
        factors = np.linspace(0.34, 2.35, 29)
        for f in factors:
            radius = base * float(f)
            centers = []
            angles = []
            if use_center:
                centers.append([0.0, 0.0])
                angles.append(center_angle)
            for i in range(outer):
                phi = phase + 2.0 * math.pi * i / float(outer)
                centers.append([radius * math.cos(phi), radius * math.sin(phi)])
                if mode == 0:
                    theta = phi + math.pi / 4.0
                elif mode == 1:
                    theta = phi - math.pi / 4.0
                elif mode == 2:
                    theta = phi
                elif mode == 3:
                    theta = 0.0 if (i % 2 == 0) else math.pi / 4.0
                elif mode == 4:
                    theta = (i % 4) * math.pi / 4.0
                elif mode == 5:
                    theta = phi + (math.pi / 4.0 if (i % 2 == 0) else -math.pi / 4.0)
                else:
                    theta = (variant * 0.37 + i * 0.91) % math.pi
                angles.append(theta)
            arr = np.column_stack([np.asarray(centers, dtype=float),
                                   np.asarray(angles, dtype=float)])
            try:
                arr = center_layout(wrap_angles(arr))
            except Exception as error:
                record_exception("orbit_ring_seed_prepare", error)
                return None
            if (arr.ndim == 2 and arr.shape == (n, 3) and
                    np.all(np.isfinite(arr)) and
                    is_overlap_free(arr, tol=1e-7)):
                return arr
        return None
    except Exception as error:
        record_exception("orbit_ring_seed", error)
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
            out_val = center_layout(grid_layout(nv)).
