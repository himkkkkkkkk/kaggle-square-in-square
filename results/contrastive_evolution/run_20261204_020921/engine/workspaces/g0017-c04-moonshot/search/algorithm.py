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
BRIDGE_NS = frozenset((2, 3, 5, 6, 7, 10, 11, 12, 17, 18, 19, 26))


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


def _direct_shrink_objective(z, n, weight):
    """Compact side/SAT objective used by the new direct shrink primitive."""
    z = np.asarray(z, dtype=float)
    if z.shape != (3 * n,):
        return 1.0e9
    x = z[0:n]
    y = z[n:2 * n]
    ang = z[2 * n:3 * n]
    c = np.cos(ang)
    s = np.sin(ang)
    h = 0.5 * (np.abs(c) + np.abs(s))
    width = float(np.max(x + h) - np.min(x - h))
    height = float(np.max(y + h) - np.min(y - h))
    side = max(width, height)
    if n < 2:
        return side
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    c_i = c[:, None]
    s_i = s[:, None]
    c_j = c[None, :]
    s_j = s[None, :]

    cosdiff = c_j * c
