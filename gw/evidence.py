"""Evidence of boxes: do the current boxes explain every FACE that the camera saw?

Used by optimization.py to decide whether there is another box (when --num_boxes is not given),
and as a diagnostic of --num_boxes when it is given.

Why faces and not a point residual (RESIDUAL_THRESH = 1.5 cm)? A point residual only sees an
error larger than 1.5 cm, so two touching boxes whose heights differ by 1 cm are invisible to it.
A face needs many consistent points, so the threshold can be a few millimetres, and a few flying
pixels cannot trigger it. We use the points whose NORMAL says which kind of face they are on:

  - top faces: points with a vertical normal. Explained if their height is within FACE_DISTANCE of the
    top of a box that is under them.
  - walls: points with a horizontal normal. Explained if they are within FACE_DISTANCE of a wall of a
    box AND their normal is along that wall (so a wall rotated by a different yaw is not explained,
    even if it crosses the box).

Points with an oblique normal (edges, corners, flying pixels) are not used. The points no box
explains are clustered; a cluster with at least MIN_FACE_POINTS points is EVIDENCE.

This is not RANSAC planes: RANSAC returns a compromise plane for a small step (tested: a 1 cm step
gave one plane in the middle, 5 mm from both tops) and its inliers pick up strips of the neighbouring
walls. The heights of the points with a vertical normal, in a 1 mm histogram, do not have those problems.

What no method here can see: boxes of the same height whose walls are flush (their faces are
coplanar, so the data cannot tell one box from two). boxes_from_tops() also checks that every top is a
rectangle; an L-shaped top is two boxes.
"""

import cv2
import numpy as np
import open3d as o3d
from scipy import ndimage

from bounding_box import Box, point_normals

FACE_DISTANCE = 0.005          # a face farther than this from every box face is not explained (m)
NORMAL_TOLERANCE = np.radians(15)   # a wall normal must be this close to the wall's axis
CORNER = 0.015                 # within this of a vertical edge the normal mixes two walls (m)
MIN_FACE_POINTS = 150          # a region of unexplained points needs this many points to count as evidence
CLUSTER_EPS = 0.02             # DBSCAN radius to group unexplained points (m)
CLUSTER_MIN_PTS = 20
MIN_Z = 0.02                   # points this close to the table are not used for the top faces (m)
MAX_POINTS = 100000            # at most this many points per cloud (normals are the slow part)
UP_NORMAL = 0.95               # |n_z| above this: top face
WALL_NORMAL = 0.30             # |n_z| below this: wall
LEVEL_BIN = 0.001              # histogram bin of the heights of the top faces (m)
LEVEL_WINDOW = 0.003           # points this close to a level belong to it (m)
RECTANGULARITY = 0.85          # area of the convex hull / area of its minimum rectangle, for a rectangular top
MIN_SIDE = 0.03                # smaller sides are not boxes (m)


class Faces:
    """The top and wall points of a cloud (in the table frame), with what is needed to judge boxes."""

    def __init__(self, points_table, seed=0):
        p = np.asarray(points_table, dtype=float)
        if len(p) > MAX_POINTS:
            p = p[np.sort(np.random.default_rng(seed).choice(len(p), MAX_POINTS, replace=False))]
        n = point_normals(p) if len(p) else np.empty((0, 3))
        up = (np.abs(n[:, 2]) > UP_NORMAL) & (p[:, 2] > MIN_Z)
        wall = (np.abs(n[:, 2]) < WALL_NORMAL) & (p[:, 2] > 0.01)
        keep = up | wall
        self.p = p[keep]
        self.up = up[keep]
        self.wall = wall[keep]
        self.angle = np.arctan2(n[keep, 1], n[keep, 0])       # direction of the normal seen from above

    # ------------------------------------------------------------------
    def unexplained(self, boxes_params):
        """Boolean mask over self.p: face points that no box explains. boxes_params is (K, 7)."""
        ok = np.zeros(len(self.p), bool)
        for x, y, z0, yaw, length, width, height in np.asarray(boxes_params).reshape(-1, 7):
            c, s = np.cos(yaw), np.sin(yaw)
            d = self.p[:, :2] - [x, y]
            u, v = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
            w = self.p[:, 2] - z0
            under = (np.abs(u) <= length / 2 + FACE_DISTANCE) & (np.abs(v) <= width / 2 + FACE_DISTANCE)
            ok |= self.up & under & (np.abs(w - height) <= FACE_DISTANCE)

            # A wall point is explained if it lies on a wall of the box and its normal is along that wall.
            # Near a vertical corner the normal mixes the two walls, so there the position is enough.
            rel = self.angle - yaw
            along_u = np.abs(np.cos(rel)) >= np.cos(NORMAL_TOLERANCE)       # normal along the length axis
            along_v = np.abs(np.sin(rel)) >= np.cos(NORMAL_TOLERANCE)
            du, dv = np.abs(np.abs(u) - length / 2), np.abs(np.abs(v) - width / 2)
            corner = (du <= CORNER) & (dv <= CORNER)
            on_u = (du <= FACE_DISTANCE) & (np.abs(v) <= width / 2 + FACE_DISTANCE)
            on_v = (dv <= FACE_DISTANCE) & (np.abs(u) <= length / 2 + FACE_DISTANCE)
            in_height = (w >= -FACE_DISTANCE) & (w <= height + FACE_DISTANCE)
            ok |= self.wall & in_height & ((on_u & (along_u | corner)) | (on_v & (along_v | corner)))
        return ~ok

    def evidence(self, boxes_params):
        """(points, number of regions) of the unexplained faces that are big enough to be evidence."""
        pts = self.p[self.unexplained(boxes_params)]
        if len(pts) < MIN_FACE_POINTS:
            return np.empty((0, 3)), 0
        labels = _cluster(pts)
        big = [k for k in range(labels.max() + 1) if (labels == k).sum() >= MIN_FACE_POINTS]
        return pts[np.isin(labels, big)], len(big)

    # ------------------------------------------------------------------
    def top_levels(self):
        """[(height, xy of the points)] for every horizontal face (a height with a peak in the 1 mm histogram,
        and a connected group of points on it)."""
        z = self.p[self.up, 2]
        if len(z) < MIN_FACE_POINTS:
            return []
        xy_all = self.p[self.up, :2]
        edges = np.arange(z.min() - LEVEL_BIN, z.max() + 2 * LEVEL_BIN, LEVEL_BIN)
        counts = np.histogram(z, bins=edges)[0].astype(float)
        smooth = ndimage.uniform_filter1d(counts, 3)
        window = ndimage.uniform_filter1d(counts, 7) * 7                      # points within +-3 mm
        size = int(round(2 * FACE_DISTANCE / LEVEL_BIN)) | 1
        is_peak = (smooth == ndimage.maximum_filter1d(smooth, size)) & (window >= MIN_FACE_POINTS)
        levels = []
        for h in (edges[:-1] + LEVEL_BIN / 2)[is_peak]:
            if levels and h - levels[-1] < FACE_DISTANCE:                       # flat top of the histogram peak
                continue
            levels.append(h)
        out = []
        for h in levels:
            near = np.abs(z - h) <= LEVEL_WINDOW
            if near.sum() < MIN_FACE_POINTS:
                continue
            xy = xy_all[near]
            labels = _cluster(np.column_stack([xy, np.zeros(len(xy))]))
            for k in range(labels.max() + 1):
                if (labels == k).sum() >= MIN_FACE_POINTS:
                    out.append((float(np.median(z[near][labels == k])), xy[labels == k]))
        return out

    def boxes_from_tops(self):
        """One box per top face: the hypothesis "this cluster is these boxes". None if it does not apply
        (fewer than two tops, or a top that is not a rectangle).

        The footprint of each top is its minimum rectangle. A box rests on the table, unless its top is
        inside the footprint of a lower top: then it is stacked on it. This is only the START of a fit.
        """
        tops = []
        for h, xy in self.top_levels():
            xy = xy.astype(np.float32)
            (cx, cy), (a, b), angle = cv2.minAreaRect(xy)
            if cv2.contourArea(cv2.convexHull(xy)) < RECTANGULARITY * a * b:
                return None
            length, width, yaw = (b, a, np.radians(angle + 90)) if a < b else (a, b, np.radians(angle))
            tops.append((h, float(cx), float(cy), float(yaw), float(length), float(width)))
        if len(tops) < 2:
            return None
        boxes = []
        for h, cx, cy, yaw, length, width in tops:
            base = 0.0
            for h2, cx2, cy2, yaw2, length2, width2 in tops:
                if h2 < h - FACE_DISTANCE and _in_footprint((cx, cy), cx2, cy2, yaw2, length2, width2):
                    base = max(base, h2)
            if h - base < MIN_SIDE:
                return None
            boxes.append(Box(cx, cy, base, yaw, length, width, h - base))
        return boxes


def _cluster(points):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    return np.asarray(cloud.cluster_dbscan(eps=CLUSTER_EPS, min_points=CLUSTER_MIN_PTS))


def _in_footprint(point, cx, cy, yaw, length, width):
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = point[0] - cx, point[1] - cy
    return abs(c * dx + s * dy) <= length / 2 and abs(-s * dx + c * dy) <= width / 2
