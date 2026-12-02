"""Part 2 - Segmentation of the objects on top of the table, on the AGGREGATED cloud.

Based on our part7/ex6_part7.py (plane RANSAC + DBSCAN) and the professor's
Parte08/ex4/main.py (table frame + crop above the table), adapted to these scenes:

  1. Find the table plane with RANSAC (segment_plane). The scene has many planes
     (floor, walls, furniture), so we look for several and pick the table:
       - it is horizontal: its normal is close to "up". Camera 0 is roughly level
         and its y axis points down, so up is about -y of camera 0;
       - among the big horizontal planes (area > MIN_TABLE_AREA, so not a box top),
         it is the first one hit by the optical axis of camera 0 (all cameras look
         at the table, the floor is behind it). We cannot just take the biggest
         plane: the floor has about 10x more points than the table.
       - it is a table TOP: after the refit of step 2 its points cover most of its
         rectangle (table_coverage). A plane that only slices box walls and furniture
         at the same height also counts as "big" by its scattered inliers, and is
         closer than the table, so the candidates are checked closest first.
       - it is not box tops: several boxes of the same height have tops that together
         also look like a table top, closer than the table. The table is the lowest
         plane of its stack (NESTED_CHECK) and has nothing under it (BELOW_CHECK).
  2. Keep the biggest DBSCAN cluster of the plane inliers (drops other furniture at
     the same height), refit the plane, and build a table frame: origin at the
     table centre, z up, x along the table's long side (minimum-area rectangle).
  3. Keep the points above the table (z > MIN_HEIGHT) and inside its limits.
  4. Separate the objects with euclidean clustering (DBSCAN).
  5. Colour (level 4): touching boxes of different colours form one euclidean
     cluster, so each cluster is split by colour. We use chromaticity
     (r, g) = (R, G) / (R + G + B): it removes the brightness, so the top and the
     sides of a box (lit differently) get the same value. The colours present are
     the peaks of the 2D chromaticity histogram; each point takes the colour of the
     nearest peak, or none if it is too far from every peak (colours mixed at the
     seams between boxes). A cluster with a single peak is left as it is.

All indices returned are indices into the aggregated cloud, so the same points can
be used later by the box fitting (Part 3) and by the evaluation.
"""

import numpy as np
import open3d as o3d
from scipy import ndimage

# ---------------------------------------------------------------------------
# Parameters (meters)
# ---------------------------------------------------------------------------
PLANE_VOXEL = 0.01            # downsampling used only to find the planes (faster)
PLANE_DISTANCE = 0.01         # RANSAC inlier distance for the planes
MAX_PLANES = 12               # how many planes to try before giving up (walls, furniture and box tops use slots too:
                              # with 8 the table was sometimes the 9th plane found)
MAX_TILT_DEG = 45             # max angle between a plane normal and "up" to call it horizontal
MIN_TABLE_AREA = 0.25         # m^2; smaller horizontal planes (e.g. box tops) are not the table
MIN_TABLE_FILL = 0.75         # after the refit, plane points must cover >= this fraction of the table rectangle
                              # (real tables 94-98 %; a plane through box tops of stress_test3 61-64 %: was 0.6)
COVERAGE_CELL = 0.02          # grid cell (m) used to measure how much of the rectangle is covered
FILL_HOLES = True             # count holes enclosed by the table (box footprints) as covered (False: big boxes
                              # covering half the table made the real table fail MIN_TABLE_FILL)
FLOOR_MIN_AREA = 4.0          # m^2; a horizontal plane this big is the floor (the table is ~1 m^2)
FLOOR_REMOVE_DISTANCE = 0.10  # remove the floor with this +- band (m) before looking for more planes; 0 = off
# Box tops of the same height can look like a table (big, rectangular, closer to camera 0 than the table):
NESTED_CHECK = True           # the table is the lowest table-shaped plane of its stack, and the biggest of its level
STACK_MIN_HEIGHT = 0.02       # ... "lying on" = between this and MAX_HEIGHT above the lower plane (m) ...
STACK_MARGIN = 0.02           # ... and inside its rectangle seen from above, with this tolerance (m)
SAME_LEVEL_MAX_ANGLE_DEG = 10  # two planes are "the same surface" only if their normals are this close
BELOW_CHECK = False           # a table top has (almost) nothing under it; box tops have their walls and the table under them.
                              # Off: it does not hold. The cameras see under the table rim (and flying pixels fill the gap to
                              # the floor), so real tables had points under 41% of their cells vs 38-50% for box tops.
BELOW_MIN_DEPTH = 0.04        # ... points from this depth under the plane (skips the 3 cm table thickness) to MAX_HEIGHT ...
MAX_BELOW_FRACTION = 0.05     # ... under more than this fraction of its cells: not the table

TABLE_CLUSTER_EPS = 0.03      # DBSCAN on the table inliers
PLANE_REFIT_ITERS = 5         # iterative SVD refits to remove initial RANSAC plane tilt
MIN_HEIGHT = 0.008            # points closer than this to the table top are the table itself
MAX_HEIGHT = 0.6              # ignore anything higher above the table
RETRY_MAX_PLANES = 24         # no object on the table chosen: look for this many planes and choose again (0 = off).
                              # A tilted table (simulator table.tilt_deg) is found late: the walls and the floor's
                              # layers use the first slots. More slots for every scene is worse: on stress_test3 a
                              # plane through box tops and furniture at the same height then wins.
EDGE_MARGIN = 0.01            # shrink the table limits a bit (table edge is noisy)

OBJECT_CLUSTER_EPS = 0.015    # DBSCAN eps for the objects (max gap inside one object)
OBJECT_MIN_POINTS = 30        # DBSCAN min_points
MIN_OBJECT_POINTS = 500       # clusters smaller than this are noise, not boxes

# Colour split (chromaticity units: r, g in [0, 1])
COLOUR_SPLIT = True           # False = euclidean clustering only (levels 1-3 behaviour)
COLOUR_BIN = 0.01             # histogram bin size (chromaticity noise of one box is ~0.01)
COLOUR_SMOOTH = 1.0           # Gaussian smoothing of the histogram (in bins)
COLOUR_MIN_PEAK = 0.003       # a colour peak must hold >= 0.3% of the cluster's points (real ~2-9%, seams ~0.01%)
COLOUR_MAX_DISTANCE = 0.06    # farther than this from every peak = no clear colour (seam mixing)
COLOUR_MIN_BRIGHTNESS = 0.15  # R + G + B below this: too dark, chromaticity is unreliable


class Segmentation:
    """Result of segment_objects()."""

    def __init__(self, T_camera0_table, table_indices, object_indices, table_size, no_colour_indices=None):
        self.T_camera0_table = T_camera0_table   # 4x4, table frame: origin at the centre, z up
        self.table_indices = table_indices       # points of the table top
        self.object_indices = object_indices     # list, one index array per object (biggest first)
        self.table_size = table_size             # (length along x, width along y)
        # points of colour-split clusters that matched no colour (left out of object_indices)
        self.no_colour_indices = no_colour_indices if no_colour_indices is not None else np.array([], int)
        self.colour_split = False                # True if some cluster was split by colour


# ---------------------------------------------------------------------------
# 1. Table plane
# ---------------------------------------------------------------------------
def find_table_planes(cloud, up_guess=np.array([0.0, -1.0, 0.0]), max_planes=None):
    """Candidate table planes [(t, normal, d)], n.p + d = 0 with n pointing up, closest to camera 0 first.

    t is where the optical axis of camera 0 hits the plane. choose_table() decides which one is the table.
    """
    remaining = cloud.voxel_down_sample(PLANE_VOXEL)
    candidates = []   # (inliers, distance along camera 0's optical axis, normal, d)

    floor_removed = False
    for _ in range(max_planes or MAX_PLANES):
        if len(remaining.points) < 100:
            break
        (a, b, c, d), inliers = remaining.segment_plane(PLANE_DISTANCE, 3, 1000)
        normal = np.array([a, b, c])
        if normal @ up_guess < 0:          # make the normal point up
            normal, d = -normal, -d

        tilt = np.degrees(np.arccos(np.clip(normal @ up_guess, -1, 1)))
        horizontal = tilt < MAX_TILT_DEG and abs(normal[2]) > 1e-6
        if (FLOOR_REMOVE_DISTANCE > 0 and horizontal and not floor_removed
                and len(inliers) * PLANE_VOXEL ** 2 >= FLOOR_MIN_AREA):
            # The floor (much bigger than any table). It is 3-4 m from the cameras, where the depth noise
            # (which grows with distance^2) is more than 1 cm, so removing only its inliers leaves a second
            # floor layer that RANSAC finds again as another plane. Remove a wider slab: |n.p + d| < distance.
            distance = np.abs(np.asarray(remaining.points) @ normal + d)
            remaining = remaining.select_by_index(np.where(distance < FLOOR_REMOVE_DISTANCE)[0], invert=True)
            floor_removed = True
            # The floor's normal is the room's true vertical; up_guess is only "up" in camera 0's image, which is
            # already ~30 deg off (the camera looks down at the table). Measure the next planes against the floor,
            # so a table tilted in the room (simulator table.tilt_deg) still counts as horizontal up to MAX_TILT_DEG.
            up_guess = normal
            continue
        if horizontal:
            # Optical axis of camera 0: points t * (0, 0, 1). Hits the plane at t = -d / n_z
            t = -d / normal[2]
            if t > 0:
                candidates.append((len(inliers), t, normal, d))
        remaining = remaining.select_by_index(inliers, invert=True)

    if not candidates:
        raise RuntimeError("No horizontal plane found: cannot find the table")

    # Quick filter: each inlier of the 1 cm downsampled cloud covers about PLANE_VOXEL^2 of surface.
    # It counts scattered inliers too (a plane slicing walls and furniture at the same height passes),
    # so the real test is choose_table(), after the refit.
    big_enough = [c for c in candidates if c[0] * PLANE_VOXEL ** 2 >= MIN_TABLE_AREA]
    if not big_enough:
        raise RuntimeError("No horizontal plane big enough to be the table")
    return [(t, normal, d) for _, t, normal, d in sorted(big_enough, key=lambda c: c[1])]


def coverage_mask(points, T_camera0_table, table_size, fill_holes=None):
    """2D grid (COVERAGE_CELL cells) of the table rectangle: True where points lie on the plane.

    Points within PLANE_DISTANCE of the plane and inside the rectangle mark their cell. With fill_holes
    (default FILL_HOLES), scipy.ndimage.binary_fill_holes marks as covered every empty region that does not
    reach the border of the grid (a box in the middle of the table); a box touching the table edge leaves
    an open notch, which stays empty.
    """
    p = to_frame(points, T_camera0_table)
    half = table_size / 2
    on = (np.abs(p[:, 2]) < PLANE_DISTANCE) & (np.abs(p[:, 0]) < half[0]) & (np.abs(p[:, 1]) < half[1])
    cells = np.floor((p[on, :2] + half) / COVERAGE_CELL).astype(int)
    mask = np.zeros(np.ceil(table_size / COVERAGE_CELL).astype(int), bool)
    mask[cells[:, 0], cells[:, 1]] = True
    if FILL_HOLES if fill_holes is None else fill_holes:
        mask = ndimage.binary_fill_holes(mask)
    return mask


def table_coverage(points, T_camera0_table, table_size):
    """(coverage, covered area m^2) of the table rectangle by the points on the table plane:
    coverage = covered cells * cell^2 / (length * width), with the grid of coverage_mask().

    A table top is one rectangle full of points (minus the footprints of the boxes on it, which the
    cameras cannot see under). A plane that only slices scattered things at the same height (box walls,
    furniture) covers a small part of its rectangle.
    """
    area = coverage_mask(points, T_camera0_table, table_size).sum() * COVERAGE_CELL ** 2
    return area / (table_size[0] * table_size[1]), area


def lies_on(upper, lower):
    """True if plane `upper` lies on plane `lower` (a box top on the table): its 4 corners, written in the
    lower plane's frame (inv(T_lower) @ T_upper @ corner), are inside the lower rectangle (+- STACK_MARGIN)
    and between STACK_MIN_HEIGHT and MAX_HEIGHT above it."""
    half = upper["size"] / 2
    corners = np.array([[sx * half[0], sy * half[1], 0.0, 1.0] for sx in (-1, 1) for sy in (-1, 1)])
    c = (np.linalg.inv(lower["T"]) @ upper["T"] @ corners.T).T
    inside = np.all(np.abs(c[:, :2]) <= lower["size"] / 2 + STACK_MARGIN)
    return bool(inside and STACK_MIN_HEIGHT < c[:, 2].mean() < MAX_HEIGHT)


def same_level(p, q):
    """True if plane p is at the level of plane q (two RANSAC planes through the same surface, e.g. a tilted
    one catching a strip of the table): p's centre, in q's frame, is inside q's rectangle and less than
    STACK_MIN_HEIGHT from q's plane, and the two are nearly parallel (SAME_LEVEL_MAX_ANGLE_DEG). Without the
    last test, on a tilted table (simulator table.tilt_deg) a level plane through the table's middle line and
    furniture at that height "covered" the real table."""
    c = np.linalg.inv(q["T"]) @ p["T"][:, 3]
    parallel = abs(p["T"][:3, 2] @ q["T"][:3, 2]) > np.cos(np.radians(SAME_LEVEL_MAX_ANGLE_DEG))
    return bool(parallel and np.all(np.abs(c[:2]) <= q["size"] / 2) and abs(c[2]) < STACK_MIN_HEIGHT)


def fraction_below(points, plane):
    """Fraction of the plane's COVERAGE_CELL cells with points under it (BELOW_MIN_DEPTH to MAX_HEIGHT deep).

    The cameras are above the table, so they see (almost) nothing under a table top: only the legs.
    Under box tops there are their walls and, between the boxes, the table.
    """
    p = to_frame(points, plane["T"])
    half = plane["size"] / 2
    under = ((p[:, 2] < -BELOW_MIN_DEPTH) & (p[:, 2] > -MAX_HEIGHT) &
             (np.abs(p[:, 0]) < half[0]) & (np.abs(p[:, 1]) < half[1]))
    cells = np.unique(np.floor((p[under, :2] + half) / COVERAGE_CELL).astype(int), axis=0)
    return len(cells) / np.prod(np.ceil(plane["size"] / COVERAGE_CELL))


def choose_table(points, candidates, verbose=True, decisions=None):
    """T_camera0_table and table size of the table: the first candidate (closest to camera 0) that looks like a
    table top and, with NESTED_CHECK / BELOW_CHECK, is not box tops lying on a lower plane.

    Each candidate is refitted with table_frame() first: RANSAC's plane is often tilted and only catches
    part of the table, so its raw inliers say little about the shape.
    decisions: optional list; every plane checked is appended to it (its dict, with "why" = the reason it was
    rejected, or "chosen"). Used by segmentation_plots.py.
    """
    planes = []
    for t, normal, d in candidates:
        T, size = table_frame(points, normal, d)
        coverage, area = table_coverage(points, T, size)
        planes.append({"t": t, "T": T, "size": size, "coverage": coverage, "area": area,
                       "shaped": coverage >= MIN_TABLE_FILL and area >= MIN_TABLE_AREA})
    shaped = [p for p in planes if p["shaped"]]
    # A bigger plane through the same surface takes the place of the smaller ones it covers (same_level): on a
    # tilted table the RANSAC planes of the table cross camera 0's axis at very different distances, and the
    # bigger one could come after another surface (furniture at the table's height) and never be tried.
    for q in planes:
        covered = [p["t"] for p in shaped if p is not q and q["shaped"] and same_level(p, q) and q["area"] > p["area"]]
        q["order"] = min([q["t"]] + covered)
    planes.sort(key=lambda p: p["order"])

    for p in planes:                              # closest to camera 0 first
        where = f"plane at {p['t']:.2f} m from camera 0 ({p['size'][0]:.2f} x {p['size'][1]:.2f} m)"
        if p["area"] < MIN_TABLE_AREA:
            why = f"too small for a table: {p['area']:.2f} m^2 covered (< {MIN_TABLE_AREA} m^2)"
        elif not p["shaped"]:
            why = f"not a table top: {100 * p['coverage']:.0f}% covered (< {100 * MIN_TABLE_FILL:.0f}%)"
        elif NESTED_CHECK and any(lies_on(p, q) for q in shaped if q is not p):
            why = "lies on a lower table-shaped plane: box tops"
        elif NESTED_CHECK and any(same_level(p, q) and q["area"] > p["area"] for q in shaped if q is not p):
            why = "a bigger table-shaped plane at the same height covers it: a piece of the same surface"
        elif BELOW_CHECK and (below := fraction_below(points, p)) > MAX_BELOW_FRACTION:
            why = f"{100 * below:.0f}% of it has points under it: box tops"
        else:
            if decisions is not None:
                decisions.append(dict(p, why="chosen"))
            if verbose:
                print(f"  table plane: {len(candidates)} candidates, chosen the {where}, {100 * p['coverage']:.0f}% covered")
            return p["T"], p["size"]
        if decisions is not None:
            decisions.append(dict(p, why=why))
        if verbose:
            print(f"  {where} {why}")

    best = max(planes, key=lambda p: p["coverage"])
    print(f"  WARNING: no candidate passed; using the most covered one ({best['size'][0]:.2f} x {best['size'][1]:.2f} m, "
          f"{100 * best['coverage']:.0f}% covered)")
    return best["T"], best["size"]


# ---------------------------------------------------------------------------
# 2. Table frame
# ---------------------------------------------------------------------------
def table_frame(points, normal, d):
    """Table points (biggest cluster on the plane) and T_camera0_table.

    1. Iteratively collect points within PLANE_DISTANCE of the current plane, keep
       the biggest DBSCAN cluster (= table top), and refit the plane by least
       squares (SVD: the normal is the direction of least variance).
       Why iterate? RANSAC's 3-point plane with a ±1 cm slab can be tilted by
       1–2 deg, so a single pass clips one edge of the table and includes the
       bottom of the boxes on the other side, leaving a ~0.5–1 deg residual tilt.
       Over a 1.25 m table, even 0.8 deg raises one end by ~9 mm > MIN_HEIGHT,
       causing part of the table to be detected as a box. Repeating 3–5 times
       converges to < 0.02 deg.
    2. Seen from above, the table is a rectangle: cv2.minAreaRect gives its centre,
       size and direction. x = long side, z = normal (up), y = z cross x.
    """
    import cv2

    for _ in range(PLANE_REFIT_ITERS):
        distance = points @ normal + d
        on_plane = np.where(np.abs(distance) < PLANE_DISTANCE)[0]

        plane_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[on_plane]))
        plane_cloud = plane_cloud.voxel_down_sample(PLANE_VOXEL / 2)
        labels = np.array(plane_cloud.cluster_dbscan(eps=TABLE_CLUSTER_EPS, min_points=10))
        biggest_label = np.bincount(labels[labels >= 0]).argmax()
        table_points = np.asarray(plane_cloud.points)[labels == biggest_label]

        # Least-squares plane: normal = last right singular vector of the centred points
        centre = table_points.mean(axis=0)
        _, _, Vt = np.linalg.svd(table_points - centre, full_matrices=False)
        z_axis = Vt[2] if Vt[2] @ normal > 0 else -Vt[2]
        new_d = -float(z_axis @ centre)

        angle_change = np.arccos(np.clip(z_axis @ normal, -1.0, 1.0))
        offset_change = abs(new_d - d)
        normal, d = z_axis, new_d
        if angle_change < 1e-4 and offset_change < 1e-4:
            break

    # 2D coordinates in the plane (any two perpendicular in-plane directions u, v)
    u = Vt[0]
    v = np.cross(z_axis, u)
    uv = np.column_stack([(table_points - centre) @ u, (table_points - centre) @ v]).astype(np.float32)
    (cu, cv), (size_a, size_b), angle_deg = cv2.minAreaRect(uv)

    # Direction of the side of length size_a, rotated by angle_deg from u
    angle = np.radians(angle_deg)
    side_a = np.cos(angle) * u + np.sin(angle) * v
    if size_a >= size_b:
        x_axis, table_size = side_a, np.array([size_a, size_b])
    else:
        x_axis, table_size = np.cross(z_axis, side_a), np.array([size_b, size_a])
    y_axis = np.cross(z_axis, x_axis)

    T_camera0_table = np.eye(4)
    T_camera0_table[:3, 0], T_camera0_table[:3, 1], T_camera0_table[:3, 2] = x_axis, y_axis, z_axis
    T_camera0_table[:3, 3] = centre + cu * u + cv * v
    return T_camera0_table, table_size


# ---------------------------------------------------------------------------
# 3 + 4. Objects
# ---------------------------------------------------------------------------
def objects_above(aggregated, points, T_camera0_table, table_size):
    """(points above the table, table points, Euclidean clusters above it), all as indices into points."""
    p = to_frame(points, T_camera0_table)
    half = table_size / 2 - EDGE_MARGIN
    inside = (np.abs(p[:, 0]) < half[0]) & (np.abs(p[:, 1]) < half[1])
    candidate_indices = np.where((p[:, 2] > MIN_HEIGHT) & (p[:, 2] < MAX_HEIGHT) & inside)[0]
    table_indices = np.where((np.abs(p[:, 2]) < PLANE_DISTANCE) & inside)[0]
    return candidate_indices, table_indices, euclidean_clusters(aggregated, candidate_indices)


def segment_objects(aggregated, verbose=True):
    points = np.asarray(aggregated.points)
    T_camera0_table, table_size = choose_table(points, find_table_planes(aggregated), verbose=verbose)

    # Crop (above the table and within its limits) and Euclidean clustering
    candidate_indices, table_indices, clusters = objects_above(aggregated, points, T_camera0_table, table_size)
    if not clusters and RETRY_MAX_PLANES > MAX_PLANES:
        # Nothing on the table chosen: probably not the table (or an empty scene). Look for more planes; keep the
        # new table only if it has objects on it, so an empty table stays an empty table.
        if verbose:
            print(f"  no objects on that table: looking for up to {RETRY_MAX_PLANES} planes and choosing again")
        T2, size2 = choose_table(points, find_table_planes(aggregated, max_planes=RETRY_MAX_PLANES), verbose=verbose)
        found = objects_above(aggregated, points, T2, size2)
        if found[2]:
            T_camera0_table, table_size = T2, size2
            candidate_indices, table_indices, clusters = found

    # Colour: split clusters that contain more than one colour
    object_indices, no_colour, n_split = [], [], 0
    colours = np.asarray(aggregated.colors)
    for idx in clusters:
        groups, rejected = split_by_colour(colours[idx]) if COLOUR_SPLIT and aggregated.has_colors() else ([], [])
        if len(groups) <= 1:
            object_indices.append(idx)
            continue
        no_colour.append(idx[rejected])
        n_split += 1
        for group in groups:   # a colour may appear in separate pieces (red | blue | red): cluster again
            object_indices += euclidean_clusters(aggregated, idx[group])
        if verbose:
            print(f"  cluster of {len(idx)} points split by colour into {len(groups)} "
                  f"({100 * len(rejected) / len(idx):.1f}% of its points with no clear colour)")
    object_indices.sort(key=len, reverse=True)
    no_colour = np.concatenate(no_colour) if no_colour else np.array([], int)

    if verbose:
        print(f"  table {table_size[0]:.2f} x {table_size[1]:.2f} m, {len(candidate_indices)} points above it, "
              f"{len(object_indices)} objects: {[len(i) for i in object_indices]} points")
    segmentation = Segmentation(T_camera0_table, table_indices, object_indices, table_size, no_colour)
    segmentation.colour_split = n_split > 0
    return segmentation


def euclidean_clusters(cloud, indices):
    """DBSCAN on the given points of the cloud; returns the clusters as index arrays into the cloud."""
    if len(indices) == 0:       # nothing above the table (or a wrong table): no clusters, instead of labels.max() failing
        return []
    labels = np.array(cloud.select_by_index(indices).cluster_dbscan(eps=OBJECT_CLUSTER_EPS,
                                                                    min_points=OBJECT_MIN_POINTS))
    clusters = [indices[labels == label] for label in range(labels.max() + 1)]
    return [c for c in clusters if len(c) >= MIN_OBJECT_POINTS]


# ---------------------------------------------------------------------------
# 5. Colour
# ---------------------------------------------------------------------------
def chromaticity(rgb):
    """(r, g) = (R, G) / (R + G + B): colour without brightness. Returns (N, 2) and the brightness R + G + B."""
    brightness = rgb.sum(axis=1)
    return rgb[:, :2] / np.maximum(brightness, 1e-6)[:, None], brightness


def colour_peaks(chrom):
    """Peaks of the smoothed 2D chromaticity histogram holding >= COLOUR_MIN_PEAK of the points -> (P, 2)."""
    bins = int(round(1.0 / COLOUR_BIN))
    hist, _, _ = np.histogram2d(chrom[:, 0], chrom[:, 1], bins=bins, range=[[0, 1], [0, 1]])
    hist = ndimage.gaussian_filter(hist, COLOUR_SMOOTH)
    is_peak = (hist == ndimage.maximum_filter(hist, size=5)) & (hist >= COLOUR_MIN_PEAK * len(chrom))
    return (np.argwhere(is_peak) + 0.5) * COLOUR_BIN   # bin centres


def split_by_colour(rgb):
    """Splits the points of one cluster by colour.

    Returns (groups, rejected): one index array per colour peak (indices into rgb), and the
    indices of the points with no clear colour (too dark, or farther than COLOUR_MAX_DISTANCE
    from every peak). With a single peak, groups has one element and nothing should change.
    """
    chrom, brightness = chromaticity(rgb)
    bright = brightness >= COLOUR_MIN_BRIGHTNESS
    peaks = colour_peaks(chrom[bright])
    if len(peaks) <= 1:
        return [np.arange(len(rgb))], np.array([], int)
    distances = np.linalg.norm(chrom[:, None, :] - peaks[None, :, :], axis=2)   # (N, P)
    nearest = np.argmin(distances, axis=1)
    clear = bright & (distances[np.arange(len(rgb)), nearest] < COLOUR_MAX_DISTANCE)
    groups = [np.where(clear & (nearest == p))[0] for p in range(len(peaks))]
    return groups, np.where(~clear)[0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def to_frame(points, T_camera0_frame):
    """Points in camera0 coordinates -> coordinates in the given frame: p_frame = inv(T) p_camera0."""
    T = np.linalg.inv(T_camera0_frame)
    return points @ T[:3, :3].T + T[:3, 3]
