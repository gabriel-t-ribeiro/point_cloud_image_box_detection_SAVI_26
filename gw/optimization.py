"""Part 3 - main method: nonlinear least-squares box fitting.

Fits K boxes simultaneously in the table frame (z up) using
scipy.optimize.least_squares. Each box has 7 parameters:
    [x, y, z, yaw, length, width, height]

On every residual evaluation:
  1. Each point dynamically picks its closest box (unsigned surface distance).
  2. A pairwise 3D overlap penalty (exact 3D penetration depth via Separating
     Axis Theorem in xy + height overlap in z) prevents boxes from swallowing
     each other or interpenetrating across seams.
  3. A tiny (L + W) regularization keeps unseen horizontal walls from drifting
     into empty space without pulling the cropped z=0 bottom upward.
  4. Face support (model -> data): points sampled on every box face must have a
     data point nearby, unless the face cannot be seen (on the table, or touching /
     covered by another box). Terms 1 and 4 together are a two-sided (Chamfer-like)
     fit: without 4, a box can grow over empty space at no cost (e.g. in level_4
     three thin horizontal slabs covering the whole footprint won over three
     side-by-side boxes).

How many boxes there are can be given (`num_boxes`) or decided by the data (evidence.py:
top faces and walls that the boxes do not explain). When segmentation merges touching boxes into
fewer clusters than boxes (Level 3), `optimize_boxes` grows the box set one box at a time by trying
up to six split candidates and keeping the one with the lowest objective.
If the caller passes `groups` (the points of each segmented cluster, e.g. the colour
clusters of Level 4), all of this is done PER CLUSTER (see `_fit_by_group`): a cluster that
is already a single box is fitted once, on its own points, and is never touched again by
the search; only the cluster that needs another box is split, using only its own points.
The candidates are:
  - peel_add:   add a new box on the largest high-residual (> 1.5 cm) cluster
                (handles disjoint/stacked unexplained regions).
  - peel_carve: trim the existing box that owns the high-residual cluster along
                its separating axis and fit a new box to the cut-away points
                (handles touching boxes of different heights, widths, or yaws).
  - region_carve: the same carve, once per region of unexplained faces (evidence.py)
                (when every wall of a box is unexplained the high-residual cluster is the whole box,
                and the carve above has nothing left to keep).
  - bisect:     split the highest-error (or largest) box in half along its
                longest horizontal axis (handles flush aligned boxes and acts
                as a clean fallback).
"""

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from bounding_box import Box
from evidence import CLUSTER_EPS, CLUSTER_MIN_PTS, MIN_FACE_POINTS, Faces
from segmentation import chromaticity, to_frame, COLOUR_MIN_BRIGHTNESS

F_SCALE = 0.01            # soft_l1 transition scale (m): errors > 1 cm are treated robustly
SIZE_REG_XY = 0.05        # gentle pull on (L + W) only; leaves z and H free for stacked boxes
OVERLAP_WEIGHT = 500.0    # weight on 3D penetration depth (m) between any two boxes
MIN_DIM = 0.02            # minimum box side length (m)
TABLE_Z_SNAP = 0.025      # boxes with z_init < 2.5 cm rest on the table (anchor z = 0)
CONTACT_GAP = 0.01        # a box whose bottom starts this close to another box's top (centre over it) rests on it ...
CONTACT_WEIGHT = 100.0    # ... residual CONTACT_WEIGHT * (bottom - top of the support) (0 = off). See _contacts
FACE_SUPPORT_WEIGHT = 1.0 # weight on face-sample -> nearest data point distance (0 = off; 0.3 too weak for level_4)
FACE_SAMPLES = 6          # n x n samples per face (6 faces -> 6 n^2 residuals per box)
FACE_HIDDEN_MARGIN = 0.01 # face samples this close to the table or to another box are unobservable (m)

# Colour in the objective (association="colour"). Each error is divided by its expected noise
# (Parte 06, ex. 3): a colour error of COLOUR_SIGMA costs the same as a distance of GEOMETRY_SIGMA.
GEOMETRY_SIGMA = 0.002    # point-to-surface noise (m): depth noise ~1.5 mm, 2 mm voxels
# COLOUR_SIGMA is how much a colour can be trusted as evidence of the box, not the chromaticity noise
# (0.01). Colour only has to break geometric ties (a flush seam); with 0.15 a full colour mismatch
# (~0.47) costs like a 6 mm distance. colour_weight_study.py (level_4, true poses, clean start, 30 % wrong
# colours): 0.01 -> IoU 0.65, 0.05 -> 0.98, 0.15 -> 0.995, 0.5 -> 0.995 (but 0.993 with clean colours).
COLOUR_SIGMA = 0.15
BOX_COLOUR_DISTANCE = 0.01  # points closer than this to a box (m) give its colour (median)

# Iterative splitting parameters (used only when len(initial_boxes) < num_boxes)
RESIDUAL_THRESH = 0.015       # point distance (m) above which a point is considered unexplained
RESIDUAL_DBSCAN_EPS = 0.03    # DBSCAN radius (m) to group unexplained points
RESIDUAL_DBSCAN_MIN_PTS = 20  # minimum points for an unexplained cluster
MIN_CLUSTER_PTS = 30          # minimum points needed to fit a seed box

# Number of boxes decided by the data (when --num_boxes is not given). See _fit_by_group and evidence.py
MAX_BOXES = 8                 # never more boxes than this (also the cap of the number of clusters kept)
ACCEPT_COST_DROP = 0.3        # a split is kept only if it lowers the cost of the cluster by more than this fraction
ACCEPT_MIN_SIDE = 0.03        # ... and no box of the split has a side smaller than this (m)
ACCEPT_MIN_POINTS = 100       # ... and every box of the split owns at least this many points
TIE_TOLERANCE = 0.02          # candidates whose cost is within this fraction of the best are a tie ...
                              # ... and the tie goes to the one with fewer stacked boxes (see _choose)
SEARCH_MAX_POINTS = 12000     # subsample size during candidate search for speed
SEARCH_MAX_NFEV = 60          # cap least_squares evaluations per candidate during search

# Speed (see _fit_boxes). None of these change the objective, only how it is minimised.
FINAL_MAX_POINTS = 60000      # the final fit uses a random subsample of this many points (0 = all of them) ...
POLISH_NFEV = 3               # ... followed by a short polish on ALL the points (0 = no polish; 1 is not enough)
FTOL = 1e-6                   # least_squares stops when the cost improves by less than FTOL (relative); default 1e-8
XTOL = 1e-6                   # ... or when the parameters move by less than XTOL (relative); default 1e-8
FD_REL_STEP = np.sqrt(np.finfo(float).eps)   # finite-difference step of the Jacobian (same as scipy's)

# Flying pixels (see _inliers): statistical outlier removal before any fit, same as bounding_box.py
OUTLIER_NEIGHBOURS = 20       # k: mean distance of every point to its k nearest neighbours ...
OUTLIER_STD = 2.0             # ... points with mean distance > average + OUTLIER_STD * std are removed (0 = off)


def box_surface_distances(points: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Unsigned distance from N points (table frame) to 1 box [x, y, z, yaw, L, W, H]."""
    x, y, z, yaw, L, W, H = params
    center = np.array([x, y, z + H / 2.0])
    ca, sa = np.cos(yaw), np.sin(yaw)
    # R_T maps table-frame offsets into the box-aligned frame
    R_T = np.array([[ca, sa, 0.0],
                    [-sa, ca, 0.0],
                    [0.0, 0.0, 1.0]])
    q = (points - center) @ R_T.T
    d = np.abs(q) - np.array([L / 2.0, W / 2.0, H / 2.0])
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(np.max(d, axis=1), 0.0)
    return outside - inside


def _surface_distances_cols(px: np.ndarray, py: np.ndarray, pz: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Same as box_surface_distances, on the point coordinates as three contiguous 1D arrays.

    A z-up box only rotates in xy, so z needs no matrix product, and 1D arrays avoid the (N, 3)
    temporaries. This is the inner loop of the optimisation (called 7K times per Jacobian).
    """
    x, y, z, yaw, L, W, H = params
    ca, sa = np.cos(yaw), np.sin(yaw)
    dx, dy = px - x, py - y
    qx = np.abs(ca * dx + sa * dy) - L / 2.0
    qy = np.abs(ca * dy - sa * dx) - W / 2.0
    qz = np.abs(pz - (z + H / 2.0)) - H / 2.0
    outside = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2)
    inside = np.minimum(np.maximum(np.maximum(qx, qy), qz), 0.0)
    return outside - inside


def _unit_face_samples(n: int) -> np.ndarray:
    """n x n cell centres on each of the 6 faces of the unit box [-0.5, 0.5]^3 -> (6 n^2, 3)."""
    g = (np.arange(n) + 0.5) / n - 0.5
    u, v = [a.ravel() for a in np.meshgrid(g, g)]
    faces = []
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        for side in (-0.5, 0.5):
            f = np.zeros((n * n, 3))
            f[:, axis] = side
            f[:, others[0]], f[:, others[1]] = u, v
            faces.append(f)
    return np.vstack(faces)


UNIT_FACE_SAMPLES = _unit_face_samples(FACE_SAMPLES)


def _box_to_table(params: np.ndarray, unit_points: np.ndarray) -> np.ndarray:
    """Maps points of the unit box to the table frame for box [x, y, z, yaw, L, W, H]."""
    x, y, z, yaw, L, W, H = params
    c, s = np.cos(yaw), np.sin(yaw)
    q = unit_points * np.array([L, W, H])
    return np.column_stack([c * q[:, 0] - s * q[:, 1] + x,
                            s * q[:, 0] + c * q[:, 1] + y,
                            q[:, 2] + z + H / 2.0])


def _inside_or_on(points: np.ndarray, params: np.ndarray, margin: float) -> np.ndarray:
    """True for points inside the box or within `margin` of its surface (signed distance < margin)."""
    x, y, z, yaw, L, W, H = params
    c, s = np.cos(yaw), np.sin(yaw)
    d = points - np.array([x, y, z + H / 2.0])
    q = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]])
    return np.max(np.abs(q) - np.array([L, W, H]) / 2.0, axis=1) < margin


def _face_samples(params: np.ndarray, tree: cKDTree) -> tuple[np.ndarray, np.ndarray]:
    """Face samples of one box (table frame) and the distance of each to the nearest data point.

    Depends on this box only: the Jacobian reuses it for every box whose parameters did not move.
    """
    samples = _box_to_table(params, UNIT_FACE_SAMPLES)
    dist, _ = tree.query(samples)
    return samples, dist


def _face_support_residuals(boxes_params: np.ndarray, tree: cKDTree, weight: float, face_data=None,
                            context: np.ndarray | None = None) -> np.ndarray:
    """One residual per face sample: weight * distance to the nearest data point.

    Samples that cannot be observed give 0 (least_squares needs a fixed-length residual vector):
    on the table (bottom of a resting box) or inside/on another box (faces where two boxes
    touch, the part of a lower box's top covered by a stacked box).

    face_data: optional [_face_samples(box) for every box], when the caller already has them.
    context:   optional (C, 7) boxes that are NOT being fitted but exist (the other clusters, when a
               single cluster is fitted on its own): faces touching them are hidden too.
    """
    if face_data is None:
        face_data = [_face_samples(p, tree) for p in boxes_params]
    out = []
    for kb, (samples, dist) in enumerate(face_data):
        hidden = samples[:, 2] < FACE_HIDDEN_MARGIN
        for j, other in enumerate(boxes_params):
            if j != kb:
                hidden |= _inside_or_on(samples, other, FACE_HIDDEN_MARGIN)
        if context is not None:
            for other in context:
                hidden |= _inside_or_on(samples, other, FACE_HIDDEN_MARGIN)
        out.append(np.where(hidden, 0.0, weight * dist))
    return np.concatenate(out)


def _contacts(boxes_params: np.ndarray, context: np.ndarray | None = None) -> list:
    """Stacked boxes: [(i, j, top)] for every box i that rests on box j (top None) or on a context box (top given).

    The bottom of a stacked box is never seen (and its face samples are hidden, touching the box below), so
    only the few wall points next to the seam place it, among thousands of others: the cost is almost flat
    over ~5 mm (cube of stress_test3: 0.2 % between 224 and 228 mm), and the box ended 2-5 mm above its support. Like TABLE_Z_SNAP for the table: a box whose bottom
    STARTS within CONTACT_GAP of another box's top, with its centre over that box, rests on it. Decided once per
    fit, from the start; a floating box (nothing under it) is left alone.
    """
    supports = list(enumerate(boxes_params)) + [(None, c) for c in (context if context is not None else [])]
    out = []
    for i, b in enumerate(boxes_params):
        if b[2] < TABLE_Z_SNAP:
            continue
        best = None
        for j, sup in supports:
            if j == i:
                continue
            top = sup[2] + sup[6]
            c, s = np.cos(sup[3]), np.sin(sup[3])
            dx, dy = b[0] - sup[0], b[1] - sup[1]
            over = abs(c * dx + s * dy) <= sup[4] / 2 and abs(-s * dx + c * dy) <= sup[5] / 2
            if over and abs(b[2] - top) <= CONTACT_GAP and (best is None or abs(b[2] - top) < best[0]):
                best = (abs(b[2] - top), j, float(top))
        if best is not None:
            out.append((i, best[1], best[2] if best[1] is None else None))
    return out


def _box_overlap_depth(b1: np.ndarray, b2: np.ndarray) -> float:
    """3D penetration depth (m) between two z-vertical boxes (0 if disjoint)."""
    x1, y1, z1, yaw1, L1, W1, H1 = b1
    x2, y2, z2, yaw2, L2, W2, H2 = b2

    dz = min(z1 + H1, z2 + H2) - max(z1, z2)
    if dz <= 0.0:
        return 0.0

    # Separating Axis Theorem across the 4 horizontal face normals
    u1 = np.array([np.cos(yaw1), np.sin(yaw1)])
    v1 = np.array([-u1[1], u1[0]])
    u2 = np.array([np.cos(yaw2), np.sin(yaw2)])
    v2 = np.array([-u2[1], u2[0]])
    delta = np.array([x2 - x1, y2 - y1])

    min_xy_overlap = np.inf
    for axis in (u1, v1, u2, v2):
        r1 = 0.5 * (L1 * abs(np.dot(u1, axis)) + W1 * abs(np.dot(v1, axis)))
        r2 = 0.5 * (L2 * abs(np.dot(u2, axis)) + W2 * abs(np.dot(v2, axis)))
        ov = r1 + r2 - abs(np.dot(delta, axis))
        if ov <= 0.0:
            return 0.0
        if ov < min_xy_overlap:
            min_xy_overlap = ov

    return min(min_xy_overlap, dz)


def _pack_boxes(boxes: list[Box]) -> np.ndarray:
    return np.array(
        [[b.x, b.y, b.z, b.yaw, b.length, b.width, b.height] for b in boxes],
        dtype=float,
    ).ravel()


def _unpack_boxes(theta: np.ndarray, num_boxes: int) -> list[Box]:
    rows = theta.reshape(num_boxes, 7)
    return [Box(*row) for row in rows]


def _fit_box_to_points(points_table: np.ndarray, force_ground: bool = False) -> Box:
    """Fast rough z-up Box from 3D points in the table frame (minAreaRect + z percentiles)."""
    xy = points_table[:, :2].astype(np.float32)
    (cx, cy), (w, h), angle_deg = cv2.minAreaRect(xy)
    if w < h:
        length, width = float(h), float(w)
        yaw = np.radians(angle_deg + 90.0)
    else:
        length, width = float(w), float(h)
        yaw = np.radians(angle_deg)
    z_bot = 0.0 if force_ground else float(np.percentile(points_table[:, 2], 2))
    if z_bot < TABLE_Z_SNAP:
        z_bot = 0.0
    z_top = float(np.percentile(points_table[:, 2], 98))
    height = max(z_top - z_bot, MIN_DIM)
    return Box(float(cx), float(cy), z_bot, float(yaw), max(length, MIN_DIM), max(width, MIN_DIM), height)


def _split_box_along_axis(box: Box, axis: int = 0) -> tuple[Box, Box]:
    """Bisect a box into two touching halves along local u (axis=0), v (axis=1), or z (axis=2)."""
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    if axis == 0:
        dx, dy = c * (box.length / 4.0), s * (box.length / 4.0)
        b1 = Box(box.x - dx, box.y - dy, box.z, box.yaw, box.length / 2.0, box.width, box.height)
        b2 = Box(box.x + dx, box.y + dy, box.z, box.yaw, box.length / 2.0, box.width, box.height)
    elif axis == 1:
        dx, dy = -s * (box.width / 4.0), c * (box.width / 4.0)
        b1 = Box(box.x - dx, box.y - dy, box.z, box.yaw, box.length, box.width / 2.0, box.height)
        b2 = Box(box.x + dx, box.y + dy, box.z, box.yaw, box.length, box.width / 2.0, box.height)
    else:
        half_h = box.height / 2.0
        b1 = Box(box.x, box.y, box.z, box.yaw, box.length, box.width, half_h)
        b2 = Box(box.x, box.y, box.z + half_h, box.yaw, box.length, box.width, half_h)
    return b1, b2


def _carve_box_in_z(
    box: Box,
    cluster_pts: np.ndarray,
    owner_pts: np.ndarray,
) -> tuple[Box, Box] | None:
    """Split `box` horizontally at the z boundary of `cluster_pts` (for stacked boxes)."""
    if np.median(cluster_pts[:, 2]) > box.z + 0.5 * box.height:
        z_cut = float(np.percentile(cluster_pts[:, 2], 5))
    else:
        z_cut = float(np.percentile(cluster_pts[:, 2], 95))

    if z_cut <= box.z + MIN_DIM or z_cut >= box.z + box.height - MIN_DIM:
        return None

    lower_mask = owner_pts[:, 2] <= z_cut
    upper_mask = ~lower_mask
    if lower_mask.sum() < MIN_CLUSTER_PTS or upper_mask.sum() < MIN_CLUSTER_PTS:
        return None

    b_low = _fit_box_to_points(owner_pts[lower_mask], force_ground=(box.z < TABLE_Z_SNAP))
    b_high = _fit_box_to_points(owner_pts[upper_mask], force_ground=False)
    return b_low, b_high


def _carve_box_for_cluster(
    box: Box,
    cluster_pts: np.ndarray,
    owner_pts: np.ndarray,
) -> tuple[Box, Box] | None:
    """Trim `box` away from `cluster_pts` along its local u or v axis, and fit a new box
    to the points of `owner_pts` on the cut-away side."""
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    u_vec = np.array([c, s])
    v_vec = np.array([-s, c])

    rel = cluster_pts[:, :2] - np.array([box.x, box.y])
    u, v = rel @ u_vec, rel @ v_vec
    u_lo, u_hi = np.percentile(u, 5), np.percentile(u, 95)
    v_lo, v_hi = np.percentile(v, 5), np.percentile(v, 95)
    u_med, v_med = float(np.median(u)), float(np.median(v))

    half_l, half_w = box.length / 2.0, box.width / 2.0
    u_keep = (max(-half_l, u_hi), half_l) if u_med < 0.0 else (-half_l, min(half_l, u_lo))
    v_keep = (max(-half_w, v_hi), half_w) if v_med < 0.0 else (-half_w, min(half_w, v_lo))
    rem_u = u_keep[1] - u_keep[0]
    rem_v = v_keep[1] - v_keep[0]

    rel_own = owner_pts[:, :2] - np.array([box.x, box.y])
    u_own, v_own = rel_own @ u_vec, rel_own @ v_vec
    min_keep = 2.0 * MIN_DIM

    if rem_u / box.length >= rem_v / box.width and rem_u >= min_keep:
        du = 0.5 * (u_keep[0] + u_keep[1])
        trimmed = Box(box.x + du * c, box.y + du * s, box.z, box.yaw, rem_u, box.width, box.height)
        cut_mask = (u_own < u_keep[0] - 0.01) if u_med < 0.0 else (u_own > u_keep[1] + 0.01)
    elif rem_v >= min_keep:
        dv = 0.5 * (v_keep[0] + v_keep[1])
        trimmed = Box(box.x - dv * s, box.y + dv * c, box.z, box.yaw, box.length, rem_v, box.height)
        cut_mask = (v_own < v_keep[0] - 0.01) if v_med < 0.0 else (v_own > v_keep[1] + 0.01)
    else:
        return None

    fit_pts = owner_pts[cut_mask] if cut_mask.sum() >= MIN_CLUSTER_PTS else cluster_pts
    new_box = _fit_box_to_points(fit_pts, force_ground=(box.z < TABLE_Z_SNAP))
    return trimmed, new_box


def _fit_boxes(
    points_table: np.ndarray,
    boxes: list[Box],
    f_scale: float,
    size_reg_xy: float,
    overlap_weight: float,
    max_nfev: int | None = None,
    assignment: np.ndarray | None = None,
    colour_dist: np.ndarray | None = None,
    on_iteration=None,
    stage: str = "",
    support_tree: cKDTree | None = None,
    context: np.ndarray | None = None,
) -> tuple[list[Box], float]:
    """Run joint nonlinear least-squares on `boxes` in the table frame.

    on_iteration(boxes_params (K, 7), cost, stage) is called after every accepted iteration
    (least_squares callback), e.g. to draw the boxes while they move.

    Point -> box association, recomputed in every evaluation unless fixed:
      - default:            the box whose surface is closest (geometry only);
      - assignment (N,):    fixed box index per point (separate by colour, then fit);
      - colour_dist (K, N): chromaticity distance of each point to each box colour; the point
                            takes the box minimising (d / GEOMETRY_SIGMA)^2 + (c / COLOUR_SIGMA)^2
                            and also returns its colour error, scaled to metres.

    support_tree: cKDTree of the data points for the face-support term; built here if not given
    (the final fit passes the tree of ALL the points, so a subsample does not weaken that term).

    context: (C, 7) boxes that are not optimised but are there (the other clusters, when only one
    cluster's points are used). Only used to decide which faces cannot be seen (a face covered by
    a neighbour has no data, so it must not be penalised). Not used in the overlap penalty: those
    boxes are still rough estimates, and the final joint fit takes care of the overlaps.

    Speed: the cost is dominated by the distances from the N points to the K boxes. Perturbing one
    parameter of box b changes only the distances to box b, so the Jacobian (finite differences,
    same step as scipy's '2-point') recomputes one row of the (K, N) distance matrix per column
    instead of all K: K times fewer distance evaluations than letting scipy do it.
    """
    k = len(boxes)
    x0 = _pack_boxes(boxes)

    # Physical bounds per box: [x, y, z, yaw, L, W, H]
    # Anchor z at 0 for table-resting boxes so the 8 mm segmentation crop cannot pull z up;
    # keep z free for stacked boxes (z_init >= TABLE_Z_SNAP).
    lb_rows, ub_rows = [], []
    for b in boxes:
        z_ub = 1e-6 if b.z < TABLE_Z_SNAP else 1.5
        lb_rows.append([-2.0, -2.0, 0.0, -np.inf, MIN_DIM, MIN_DIM, MIN_DIM])
        ub_rows.append([2.0, 2.0, z_ub, np.inf, 1.5, 1.5, 1.5])
    lb = np.array(lb_rows, dtype=float).ravel()
    ub = np.array(ub_rows, dtype=float).ravel()
    x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)

    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    contacts = _contacts(x0.reshape(k, 7), context) if CONTACT_WEIGHT > 0.0 else []
    tree = support_tree if support_tree is not None else cKDTree(points_table)   # face-support term
    px, py, pz = (np.ascontiguousarray(points_table[:, a]) for a in range(3))
    every_point = np.arange(len(points_table))
    colour_to_metres = GEOMETRY_SIGMA / COLOUR_SIGMA
    colour_term = None                         # (K, N): constant during the fit, so computed once
    if assignment is None and colour_dist is not None:
        colour_term = (colour_dist / COLOUR_SIGMA) ** 2

    def all_distances(boxes_params: np.ndarray) -> np.ndarray:
        return np.vstack([_surface_distances_cols(px, py, pz, p)[None, :] for p in boxes_params])

    def assemble(boxes_params: np.ndarray, dists: np.ndarray, face_data: list) -> np.ndarray:
        """Residual vector from the box parameters, their (K, N) point distances and face samples."""
        if assignment is not None:
            parts = [dists[assignment, every_point]]
        elif colour_term is not None:
            best = np.argmin((dists / GEOMETRY_SIGMA) ** 2 + colour_term, axis=0)
            parts = [dists[best, every_point], colour_to_metres * colour_dist[best, every_point]]
        else:
            parts = [np.min(dists, axis=0)]
        parts.append(size_reg_xy * (boxes_params[:, 4] + boxes_params[:, 5]))
        if FACE_SUPPORT_WEIGHT > 0.0:
            parts.append(_face_support_residuals(boxes_params, tree, FACE_SUPPORT_WEIGHT, face_data, context))
        if pairs and overlap_weight > 0.0:
            parts.append(np.array(
                [overlap_weight * _box_overlap_depth(boxes_params[i], boxes_params[j]) for i, j in pairs],
                dtype=float,
            ))
        if contacts:
            parts.append(np.array(
                [CONTACT_WEIGHT * (boxes_params[i, 2] - (top if j is None else boxes_params[j, 2] + boxes_params[j, 6]))
                 for i, j, top in contacts],
                dtype=float,
            ))
        return np.concatenate(parts)

    last = {}                                  # distances and residuals at the last evaluated theta

    def residuals(theta: np.ndarray) -> np.ndarray:
        boxes_params = theta.reshape(k, 7)
        dists = all_distances(boxes_params)
        face_data = [_face_samples(p, tree) for p in boxes_params]
        r = assemble(boxes_params, dists, face_data)
        last.update(theta=theta.copy(), dists=dists, face=face_data, r=r)
        return r

    def jacobian(theta: np.ndarray) -> np.ndarray:
        boxes_params = theta.reshape(k, 7)
        if "theta" in last and np.array_equal(last["theta"], theta):   # least_squares just evaluated here
            dists, face_data, base = last["dists"], list(last["face"]), last["r"]
        else:
            dists = all_distances(boxes_params)
            face_data = [_face_samples(p, tree) for p in boxes_params]
            base = assemble(boxes_params, dists, face_data)
        jac = np.empty((base.size, 7 * k))
        for b in range(k):
            saved, saved_face = dists[b].copy(), face_data[b]
            for j in range(7):
                i = 7 * b + j
                h = FD_REL_STEP * max(1.0, abs(theta[i]))
                if theta[i] + h > ub[i]:       # stay inside the bounds, like scipy does
                    h = -h
                perturbed = boxes_params.copy()
                perturbed[b, j] += h
                h = perturbed[b, j] - boxes_params[b, j]          # the step actually taken
                dists[b] = _surface_distances_cols(px, py, pz, perturbed[b])
                face_data[b] = _face_samples(perturbed[b], tree)
                jac[:, i] = (assemble(perturbed, dists, face_data) - base) / h
            dists[b], face_data[b] = saved, saved_face
        return jac

    if "points)" not in stage:   # how many points this fit uses: the cost plot divides by it to compare fits
        stage = f"{stage} ({len(points_table)} points)"

    # Called once per accepted iteration, not per objective call: the Jacobian also evaluates the
    # objective 7K times with tiny parameter nudges, not worth drawing.
    # (scipy passes the OptimizeResult because the argument is named intermediate_result.)
    def callback(intermediate_result):
        on_iteration(intermediate_result.x.reshape(k, 7), float(intermediate_result.cost), stage)

    if on_iteration is not None:   # initial state, with the same robust cost least_squares reports
        z = (residuals(x0) / f_scale) ** 2   # soft_l1: rho(z) = 2 (sqrt(1 + z) - 1), cost = 0.5 f^2 sum(rho)
        on_iteration(x0.reshape(k, 7), float(0.5 * f_scale ** 2 * np.sum(2.0 * (np.sqrt(1.0 + z) - 1.0))),
                     stage + " (start)")
    res = least_squares(
        residuals,
        x0,
        jac=jacobian,
        bounds=(lb, ub),
        loss="soft_l1",
        f_scale=f_scale,
        ftol=FTOL,
        xtol=XTOL,
        max_nfev=max_nfev,
        callback=callback if on_iteration is not None else None,
    )
    return _unpack_boxes(res.x, k), float(res.cost)


def _final_fit(
    points_table: np.ndarray,
    boxes: list[Box],
    f_scale: float,
    size_reg_xy: float,
    overlap_weight: float,
    assignment: np.ndarray | None = None,
    colour_dist: np.ndarray | None = None,
    on_iteration=None,
    label: str = "final fit",
) -> list[Box]:
    """The last fit, on all the points of the objects.

    With more than FINAL_MAX_POINTS points it first fits a random subsample, then polishes with
    POLISH_NFEV iterations on all the points. The polish is needed: the face-support and size
    terms do not depend on N, so with 5x fewer points they weigh 5x more against the point terms
    and the optimum moves ~0.5 mm (measured on a synthetic scene; without the polish the error
    vs the true boxes went from 0.09 to 0.48 mm). Two polish iterations bring it back.
    The face-support term always uses the tree of all the points.
    """
    n = len(points_table)
    tree = cKDTree(points_table)
    if not FINAL_MAX_POINTS or n <= FINAL_MAX_POINTS:
        fitted, _ = _fit_boxes(points_table, boxes, f_scale, size_reg_xy, overlap_weight,
                               assignment=assignment, colour_dist=colour_dist,
                               on_iteration=on_iteration, stage=label, support_tree=tree)
        return fitted

    keep = np.sort(np.random.default_rng(0).choice(n, FINAL_MAX_POINTS, replace=False))
    fitted, _ = _fit_boxes(points_table[keep], boxes, f_scale, size_reg_xy, overlap_weight,
                           assignment=None if assignment is None else assignment[keep],
                           colour_dist=None if colour_dist is None else colour_dist[:, keep],
                           on_iteration=on_iteration, stage=f"{label} ({FINAL_MAX_POINTS} points)",
                           support_tree=tree)
    if POLISH_NFEV > 0:
        fitted, _ = _fit_boxes(points_table, fitted, f_scale, size_reg_xy, overlap_weight, max_nfev=POLISH_NFEV,
                               assignment=assignment, colour_dist=colour_dist,
                               on_iteration=on_iteration, stage=f"{label} (polish, all points)",
                               support_tree=tree)
    return fitted


def _fit_by_group(
    points_table: np.ndarray,
    boxes: list[Box],
    groups: list[np.ndarray],
    target_boxes: int | None,
    f_scale: float,
    size_reg_xy: float,
    overlap_weight: float,
    on_iteration=None,
    notes: list | None = None,
) -> list[Box]:
    """Fit the boxes cluster by cluster. Returns the boxes (one list, group order), ready for the joint fit.

    groups[g] are the indices (into points_table) of cluster g, and boxes[g] is its initial box.
    This is what the colour segmentation already knows: the points of a cluster belong to the boxes
    of that cluster and to no other. So every cluster is fitted ALONE (its own points, its own boxes,
    a few ms per Jacobian) and the caller finishes with the joint fit on all the points, which starts
    from boxes that are almost in place and fixes the seams, overlaps and points with no clear colour.
    The other clusters' boxes are passed as `context`, so a face covered by a neighbour is not
    penalised as "unsupported" while its cluster is fitted alone.

    How many boxes a cluster holds is decided by EVIDENCE (evidence.Faces): top faces and walls, seen by
    the normals of the points, that none of the cluster's boxes explains.

      target_boxes = None (no --num_boxes): each cluster grows while there is evidence. Candidates are
          the five of _propose_split_candidates plus "one box per top face" (Faces.boxes_from_tops).
          They are fitted and the best is KEPT only if it lowers the cost by more than ACCEPT_COST_DROP
          and is plausible (no sliver, every box owns points). Without this test the cost always
          prefers more boxes (a real box fitted as two halves costs ~1% less). Up to MAX_BOXES boxes.

      target_boxes = N: the count is a fact, so boxes are added until there are N, in the cluster with
          the most evidence (the cluster that its boxes explain worst if there is none), keeping the
          candidate with the lowest cost. A box added with no evidence (only the bisect fallback could
          propose it) is reported in `notes`: the data do not show it.
    """
    notes = notes if notes is not None else []
    rng = np.random.default_rng(0)
    pts, faces = [], []
    for idx in groups:
        sel = rng.choice(idx, SEARCH_MAX_POINTS, replace=False) if len(idx) > SEARCH_MAX_POINTS else idx
        pts.append(points_table[sel])
        faces.append(Faces(points_table[idx]))
    group_boxes = [[b] for b in boxes]

    def total() -> int:
        return sum(len(gb) for gb in group_boxes)

    def params(g: int) -> np.ndarray:
        return _pack_boxes(group_boxes[g]).reshape(-1, 7)

    def context(g: int) -> np.ndarray | None:
        others = [b for h, gb in enumerate(group_boxes) if h != g for b in gb]
        return _pack_boxes(others).reshape(-1, 7) if others else None

    def fit(g: int, candidate: list[Box], stage: str) -> tuple[list[Box], float]:
        return _fit_boxes(pts[g], candidate, f_scale, size_reg_xy, overlap_weight, max_nfev=SEARCH_MAX_NFEV,
                          on_iteration=on_iteration, stage=stage, context=context(g))

    def candidates(g: int, evidence_points) -> list[list[Box]]:
        cands = _propose_split_candidates(pts[g], group_boxes[g], evidence_points=evidence_points)
        from_tops = faces[g].boxes_from_tops()
        if from_tops is not None and len(from_tops) > len(group_boxes[g]):
            cands.append(from_tops)
        return cands

    def plausible(fitted: list[Box], g: int) -> bool:
        if any(min(b.length, b.width, b.height) < ACCEPT_MIN_SIDE for b in fitted):
            return False
        d = np.vstack([box_surface_distances(pts[g], p) for p in _pack_boxes(fitted).reshape(-1, 7)])
        return bool(np.all(np.bincount(np.argmin(d, axis=0), minlength=len(fitted)) >= ACCEPT_MIN_POINTS))

    # 1. every cluster on its own
    for g in range(len(groups)):
        group_boxes[g], _ = fit(g, group_boxes[g], f"cluster {g + 1}/{len(groups)}: fit {len(group_boxes[g])} box(es)")

    # 2. how many boxes does each cluster hold?
    if target_boxes is None:
        for g in range(len(groups)):
            while total() < MAX_BOXES:
                evidence_points, n_regions = faces[g].evidence(params(g))
                if n_regions == 0:
                    break
                room = MAX_BOXES - total() + len(group_boxes[g])
                cands = [c for c in candidates(g, evidence_points) if len(group_boxes[g]) < len(c) <= room]
                group_boxes[g], base_cost = fit(g, group_boxes[g], f"cluster {g + 1}: current {len(group_boxes[g])} box(es)")
                results = []
                for c, cand in enumerate(cands):
                    fitted, cost = fit(g, cand, f"cluster {g + 1}: split candidate {c + 1}/{len(cands)}")
                    if plausible(fitted, g):
                        results.append((fitted, cost))
                best, best_cost = _choose(results) if results else (None, np.inf)
                if best is None or base_cost - best_cost <= ACCEPT_COST_DROP * base_cost:
                    notes.append(f"cluster {g + 1}: {n_regions} region(s) of faces that its {len(group_boxes[g])} box(es) "
                                 f"do not explain, but no split lowered the cost by more than "
                                 f"{100 * ACCEPT_COST_DROP:.0f}%: kept {len(group_boxes[g])}")
                    break
                group_boxes[g] = best
        if total() >= MAX_BOXES and any(faces[g].evidence(params(g))[1] for g in range(len(groups))):
            notes.append(f"reached the limit of {MAX_BOXES} boxes with evidence of more")
    else:
        while total() < target_boxes:
            found = [faces[g].evidence(params(g)) for g in range(len(groups))]
            with_evidence = [g for g in range(len(groups)) if found[g][1] > 0]
            if with_evidence:
                g = max(with_evidence, key=lambda k: len(found[k][0]))
                evidence_points = found[g][0]
            else:   # the data do not show another box: the one with the worst fit, or the biggest, is bisected
                evidence_points = None
                energy = []
                for k in range(len(groups)):
                    d = np.min(np.vstack([box_surface_distances(pts[k], p) for p in params(k)]), axis=0)
                    energy.append(float(np.sum(np.minimum(d, 0.05) ** 2)))
                if max(energy) > 1e-3:
                    g = int(np.argmax(energy))
                else:
                    g = int(np.argmax([sum(b.length * b.width * b.height for b in gb) for gb in group_boxes]))
                notes.append(f"cluster {g + 1}: a box was added only because --num_boxes asks for it; the faces "
                             f"seen are explained by its {len(group_boxes[g])} box(es) (touching boxes with "
                             f"flush walls and the same height cannot be told apart)")
            cands = [c for c in candidates(g, evidence_points) if len(c) == len(group_boxes[g]) + 1]
            results = [fit(g, cand, f"cluster {g + 1}: split candidate {c + 1}/{len(cands)}")
                       for c, cand in enumerate(cands)]
            group_boxes[g] = _choose(results)[0]

    return [b for gb in group_boxes for b in gb]


def _choose(results: list[tuple[list[Box], float]]) -> tuple[list[Box], float]:
    """The best (boxes, cost) of the fitted candidates, with a tie-break for stacking.

    Some arrangements show exactly the same surface to the cameras: a 10 cm box next to a 6 cm box is
    the same, for the visible faces, as a 6 cm slab under both with a 4 cm box on top (the hidden walls
    are what differ), and their costs differ by ~0.5%, which noise decides. When costs are within
    TIE_TOLERANCE, boxes resting on the table win over stacked ones: stacking is only chosen when the
    cost clearly asks for it (a really stacked box, which a table-resting box cannot explain, costs far more).
    """
    best_cost = min(cost for _, cost in results)
    tied = [r for r in results if r[1] <= best_cost * (1.0 + TIE_TOLERANCE)]
    return min(tied, key=lambda r: (sum(b.z > TABLE_Z_SNAP for b in r[0]), r[1]))


def _propose_split_candidates(
    points_table: np.ndarray,
    boxes: list[Box],
    colour_dist: np.ndarray | None = None,
    evidence_points: np.ndarray | None = None,
) -> list[list[Box]]:
    """Build candidate (m + 1)-box initializations from the current m-box fit (up to 5, plus one per
    region of evidence).

    evidence_points: faces that no box explains (evidence.Faces.evidence). They are added to the points
    farther than RESIDUAL_THRESH from every box, so a step of a few millimetres (invisible to a 1.5 cm
    residual) also gives the peel / carve candidates something to work on.
    """
    bp = _pack_boxes(boxes).reshape(len(boxes), 7)
    dists = np.vstack([box_surface_distances(points_table, p) for p in bp])
    if colour_dist is not None:
        owner = np.argmin((dists / GEOMETRY_SIGMA) ** 2 + (colour_dist / COLOUR_SIGMA) ** 2, axis=0)
        min_d = dists[owner, np.arange(len(points_table))]
    else:
        min_d = np.min(dists, axis=0)
        owner = np.argmin(dists, axis=0)

    candidates: list[list[Box]] = []

    # Candidates 1 & 2: residual peeling (add + carve) on the largest high-residual cluster
    high_mask = min_d > RESIDUAL_THRESH
    res_pts, res_owner = points_table[high_mask], owner[high_mask]
    if evidence_points is not None and len(evidence_points):
        ev_dists = np.vstack([box_surface_distances(evidence_points, p) for p in bp])
        res_pts = np.vstack([res_pts, evidence_points])
        res_owner = np.concatenate([res_owner, np.argmin(ev_dists, axis=0)])
    if len(res_pts) >= MIN_CLUSTER_PTS:
        rc = o3d.geometry.PointCloud()
        rc.points = o3d.utility.Vector3dVector(res_pts)
        labels = np.asarray(rc.cluster_dbscan(eps=RESIDUAL_DBSCAN_EPS, min_points=RESIDUAL_DBSCAN_MIN_PTS))
        valid = labels >= 0
        if valid.any():
            vals, counts = np.unique(labels[valid], return_counts=True)
            sel = labels == vals[np.argmax(counts)]
            cluster_pts = res_pts[sel]
            if len(cluster_pts) >= MIN_CLUSTER_PTS:
                candidates.append(list(boxes) + [_fit_box_to_points(cluster_pts)])
                c_owner = int(np.bincount(res_owner[sel], minlength=len(boxes)).argmax())
                carved = _carve_box_for_cluster(boxes[c_owner], cluster_pts, points_table[owner == c_owner])
                if carved is not None:
                    trimmed, b_new = carved
                    others = [boxes[i] for i in range(len(boxes)) if i != c_owner]
                    candidates.append(others + [trimmed, b_new])
                carved_z = _carve_box_in_z(boxes[c_owner], cluster_pts, points_table[owner == c_owner])
                if carved_z is not None:
                    b_low, b_high = carved_z
                    others = [boxes[i] for i in range(len(boxes)) if i != c_owner]
                    candidates.append(others + [b_low, b_high])

    # Candidate 2b: one carve per region of unexplained faces. One box fitted over two touching boxes has a
    # wrong yaw, so ALL its walls are unexplained; together with the high residuals they form one cluster
    # around the whole box (DBSCAN joins the walls at the corners), and the carve above returns None.
    # Each region alone (evidence.py's clustering, on face points only) is one wall, and can be cut away.
    if evidence_points is not None and len(evidence_points) >= MIN_FACE_POINTS:
        ev_owner = np.argmin(ev_dists, axis=0)
        ev_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(evidence_points))
        ev_labels = np.asarray(ev_cloud.cluster_dbscan(eps=CLUSTER_EPS, min_points=CLUSTER_MIN_PTS))
        for k in range(ev_labels.max() + 1):
            region = ev_labels == k
            if region.sum() < MIN_FACE_POINTS:
                continue
            r_owner = int(np.bincount(ev_owner[region], minlength=len(boxes)).argmax())
            carved = _carve_box_for_cluster(boxes[r_owner], evidence_points[region], points_table[owner == r_owner])
            if carved is not None:
                others = [boxes[i] for i in range(len(boxes)) if i != r_owner]
                candidates.append(others + list(carved))

    # Candidates 3 & 4: bisect the box with highest residual energy (or largest volume)
    # along its longest horizontal axis AND along z (for flush aligned boxes).
    err_per_box = [float(np.sum(np.minimum(min_d[owner == i], 0.05) ** 2)) for i in range(len(boxes))]
    if max(err_per_box) > 1e-3:
        target = int(np.argmax(err_per_box))
    else:
        target = int(np.argmax([b.length * b.width * b.height for b in boxes]))
    b = boxes[target]
    long_axis = 0 if b.length >= b.width else 1
    b1, b2 = _split_box_along_axis(b, long_axis)
    others = [boxes[i] for i in range(len(boxes)) if i != target]
    candidates.append(others + [b1, b2])
    if b.height >= 2.0 * MIN_DIM:
        bz1, bz2 = _split_box_along_axis(b, 2)
        candidates.append(others + [bz1, bz2])

    return candidates


def optimize_boxes(
    points_camera0: np.ndarray,
    initial_boxes: list[Box],
    T_camera0_table: np.ndarray,
    num_boxes: int | None = None,
    f_scale: float = F_SCALE,
    size_reg_xy: float = SIZE_REG_XY,
    overlap_weight: float = OVERLAP_WEIGHT,
    association: str = "geometric",
    point_colours: np.ndarray | None = None,
    assignment: np.ndarray | None = None,
    on_iteration=None,
    groups: list[np.ndarray] | None = None,
    verbose: bool = True,
) -> list[Box]:
    """Refine box poses and dimensions in the table frame using least_squares.

    num_boxes: how many boxes there are, if known. If None, the number is decided by the data: a cluster
    gets another box only where faces (tops and walls) are not explained by its boxes and the split
    lowers the cost clearly (see `_fit_by_group` and evidence.py), up to MAX_BOXES. If given, it is
    trusted (boxes are added until there are that many), and the data are used to warn when they
    disagree: faces that the final boxes do not explain, or a box added with no evidence for it.

    groups (optional): one index array (into points_camera0) per initial box, with the points of
    the cluster that box was made from (Level 4: the colour clusters). The boxes are then fitted cluster
    by cluster, and only a cluster that needs another box is split, with its own points only, before the
    joint fit on all the points (see `_fit_by_group`). With `num_boxes` given and every cluster already
    one box, the initial boxes are good and a single joint fit is enough, so `groups` changes nothing.
    Without `groups` and without `num_boxes`, the points are given to the closest initial box.
    verbose: print the warnings above.

    on_iteration(boxes_params (K, 7) in the table frame, cost, stage): called after every
    iteration of every fit (initial fit, each split candidate, final fit), for visualization.

    If `num_boxes` is greater than `len(initial_boxes)` (merged clusters of touching
    boxes), iteratively splits/peels until `num_boxes` boxes are fitted jointly.

    association (level 4 comparison):
      "geometric": each point goes to the closest box surface (recomputed every evaluation);
      "fixed":     `assignment` gives the box of each point (its colour group) and never changes;
                   needs one initial box per group, so no splitting;
      "colour":    like geometric, but a point also pays for a colour different from the box's
                   (`point_colours`, RGB). Box colours are measured once, before the final fit.
    """
    auto = num_boxes is None and association != "fixed"      # the number of boxes is decided by the data
    target_boxes = len(initial_boxes) if num_boxes is None else num_boxes
    if len(points_camera0) == 0 or (not auto and target_boxes <= 0):
        return []

    points_table = to_frame(points_camera0, T_camera0_table)
    boxes = list(initial_boxes)

    keep = _inliers(points_table)
    if keep is not None:
        new_index = np.full(len(points_table), -1)
        new_index[keep] = np.arange(len(keep))
        points_table = points_table[keep]
        point_colours = None if point_colours is None else np.asarray(point_colours)[keep]
        assignment = None if assignment is None else np.asarray(assignment)[keep]
        groups = None if groups is None else [new_index[g][new_index[g] >= 0] for g in groups]

    if association == "fixed":
        if assignment is None or len(boxes) != target_boxes:
            raise ValueError("association='fixed' needs one initial box per colour group and their assignment")
        return _final_fit(points_table, boxes, f_scale, size_reg_xy, overlap_weight,
                          assignment=np.asarray(assignment), on_iteration=on_iteration,
                          label="final fit (fixed colour association)")

    if len(boxes) == 0:
        boxes = [_fit_box_to_points(points_table)]
    use_colour = association == "colour" and point_colours is not None

    if auto and groups is None:
        boxes, groups = _groups_from_boxes(points_table, boxes)
    notes: list[str] = []
    if groups is not None and len(groups) == len(boxes) and (auto or len(boxes) < target_boxes):
        boxes = _fit_by_group(points_table, boxes, groups, None if auto else target_boxes, f_scale, size_reg_xy,
                              overlap_weight, on_iteration=on_iteration, notes=notes)
    elif not auto and len(boxes) < target_boxes:
        rng = np.random.default_rng(0)
        if len(points_table) > SEARCH_MAX_POINTS:
            keep = rng.choice(len(points_table), SEARCH_MAX_POINTS, replace=False)
            pts_search = points_table[keep]
            cols_search = np.asarray(point_colours)[keep] if use_colour else None
        else:
            pts_search = points_table
            cols_search = np.asarray(point_colours) if use_colour else None

        search_colour_dist = _colour_distances(pts_search, cols_search, boxes) if use_colour else None
        boxes, _ = _fit_boxes(pts_search, boxes, f_scale, size_reg_xy, overlap_weight, max_nfev=SEARCH_MAX_NFEV,
                              colour_dist=search_colour_dist, on_iteration=on_iteration,
                              stage=f"search: fit {len(boxes)} box(es)")
        while len(boxes) < target_boxes:
            search_colour_dist = _colour_distances(pts_search, cols_search, boxes) if use_colour else None
            candidates = _propose_split_candidates(pts_search, boxes, colour_dist=search_colour_dist)
            best_boxes, best_cost = None, np.inf
            for c, cand in enumerate(candidates):
                cand_colour_dist = _colour_distances(pts_search, cols_search, cand) if use_colour else None
                fitted, cost = _fit_boxes(
                    pts_search, cand, f_scale, size_reg_xy, overlap_weight, max_nfev=SEARCH_MAX_NFEV,
                    colour_dist=cand_colour_dist, on_iteration=on_iteration,
                    stage=f"search: {len(cand)} boxes, candidate {c + 1}/{len(candidates)}",
                )
                if cost < best_cost:
                    best_cost, best_boxes = cost, fitted
            boxes = best_boxes

    colour_dist = _colour_distances(points_table, point_colours, boxes) if use_colour else None
    fitted = _final_fit(points_table, boxes, f_scale, size_reg_xy, overlap_weight,
                        colour_dist=colour_dist, on_iteration=on_iteration)
    if verbose:
        for note in notes:
            print(f"  WARNING: {note}")
        _report_unexplained(points_table, fitted, None if auto else num_boxes)
    return fitted


def _inliers(points_table: np.ndarray) -> np.ndarray | None:
    """Indices of the points that are not flying pixels (None if the filter is off).

    Where the depth jumps (a box edge in front of the table) the camera gives a few points in between.
    The point term pulls a face towards them, and a face no camera sees has nothing to hold it: the
    bottom of a floating box went 8 mm down (stress_test3). Open3D's remove_statistical_outlier: for
    every point, the mean distance d_i to its OUTLIER_NEIGHBOURS nearest neighbours; points with
    d_i > mean(d) + OUTLIER_STD * std(d) are removed (isolated points have far neighbours).
    """
    if not OUTLIER_STD or len(points_table) <= OUTLIER_NEIGHBOURS:
        return None
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points_table))
    _, keep = cloud.remove_statistical_outlier(nb_neighbors=OUTLIER_NEIGHBOURS, std_ratio=OUTLIER_STD)
    return np.asarray(keep, dtype=int)


def _groups_from_boxes(points_table: np.ndarray, boxes: list[Box]) -> tuple[list[Box], list[np.ndarray]]:
    """Without clusters from the caller: every point goes to the closest initial box (boxes with no points are dropped)."""
    dists = np.vstack([box_surface_distances(points_table, p) for p in _pack_boxes(boxes).reshape(-1, 7)])
    owner = np.argmin(dists, axis=0)
    groups = [np.where(owner == k)[0] for k in range(len(boxes))]
    keep = [k for k, g in enumerate(groups) if len(g) >= MIN_CLUSTER_PTS]
    return [boxes[k] for k in keep], [groups[k] for k in keep]


def _report_unexplained(points_table: np.ndarray, boxes: list[Box], num_boxes: int | None) -> None:
    """After the final fit: warn if some faces of the cloud are still not explained by any box."""
    evidence_points, n_regions = Faces(points_table).evidence(_pack_boxes(boxes).reshape(-1, 7))
    if n_regions == 0:
        return
    why = ("there may be more boxes than --num_boxes " + str(num_boxes) + ", or a box is badly placed"
           if num_boxes is not None else "no split lowered the cost enough, or the limit of boxes was reached")
    print(f"  WARNING: {n_regions} region(s) of the cloud ({len(evidence_points)} face points) are not "
          f"explained by the {len(boxes)} boxes: {why}")


def _colour_distances(points_table: np.ndarray, point_colours: np.ndarray, boxes: list[Box]) -> np.ndarray:
    """(K, N) chromaticity distance of every point to every box colour.

    Box colour = median chromaticity of the points within BOX_COLOUR_DISTANCE of its surface
    (closest box only). Too-dark points get distance 0 to every box: only geometry decides for them.
    """
    chrom, brightness = chromaticity(np.asarray(point_colours))
    bp = _pack_boxes(boxes).reshape(len(boxes), 7)
    dists = np.vstack([box_surface_distances(points_table, p) for p in bp])
    owner, closest = np.argmin(dists, axis=0), np.min(dists, axis=0)
    bright = brightness >= COLOUR_MIN_BRIGHTNESS
    box_chrom = []
    for kb in range(len(boxes)):
        mine = bright & (owner == kb) & (closest < BOX_COLOUR_DISTANCE)
        box_chrom.append(np.median(chrom[mine], axis=0) if mine.any() else np.median(chrom[bright], axis=0))
    colour_dist = np.linalg.norm(chrom[None, :, :] - np.array(box_chrom)[:, None, :], axis=2)
    colour_dist[:, ~bright] = 0.0
    return colour_dist