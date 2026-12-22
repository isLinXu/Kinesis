"""Read-only, metric top-face estimates for a blue rectangular prism. Camera frame, metres."""
import numpy as np


def locate(bgr, depth, k, age_s, distortion=None):
    """Depth is aligned optical Z. Return a right-handed frame modulo a half turn."""
    import cv2
    k = np.asarray(k, float)
    if not 0 <= age_s <= .12:
        return {"status": "stale"}
    if (depth.ndim != 2 or bgr.shape != (*depth.shape, 3) or bgr.dtype != np.uint8
            or k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("Expected aligned BGR, depth in metres and pinhole intrinsics")
    if distortion is not None:
        distortion = np.asarray(distortion, float)
        if distortion.shape != (5,) or not np.isfinite(distortion).all():
            raise ValueError("Expected five forward Brown coefficients")
    color = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), (95, 95, 60), (135, 255, 255))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(color)
    ids = [i for i in range(1, count) if stats[i, 4] >= 90]
    if len(ids) != 1:
        return {"status": "ambiguous" if ids else "missing"}
    x, y, w, h, area = stats[ids[0]]
    if min(x, y) <= 0 or x+w >= depth.shape[1] or y+h >= depth.shape[0]:
        return {"status": "clipped"}
    v, u = np.where(labels == ids[0])
    z = depth[v, u].astype(float)
    good = np.isfinite(z) & (z > .08) & (z < 3)
    if good.mean() < .8:
        return {"status": "depth_dropout"}
    uv = np.column_stack([u[good], v[good]]).astype(float)
    rays = cv2.undistortPoints(uv[:, None], k, distortion).reshape(-1, 2)
    points = np.column_stack([rays, np.ones(len(rays))]) * z[good, None]
    # Trim edge pixels and depth spikes before fitting the visible plane.
    rng = np.random.default_rng(49)
    a, b, c = points[rng.integers(len(points), size=(3, 48))]
    normals = np.cross(b-a, c-a)
    scale = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(scale[:, None], 1e-12)
    subset = points[::max(1, len(points)//1500)]
    votes = (np.abs(subset @ normals.T - (a*normals).sum(axis=1)) < .0015).sum(axis=0)
    votes[scale < 1e-7] = 0
    i = votes.argmax()
    if not votes[i]:
        return {"status": "nonplanar"}
    points = points[np.abs((points-a[i]) @ normals[i]) < .002]
    if len(points) < .72*area:
        return {"status": "nonplanar"}
    center = points.mean(axis=0)
    for _ in range(3):
        _, _, axes = np.linalg.svd(points-center, full_matrices=False)
        normal = axes[2]
        residual = np.abs((points-center) @ normal)
        points = points[residual <= .002]
        if len(points) < .72*area:
            return {"status": "nonplanar"}
        center = points.mean(axis=0)
    if normal[2] > 0:
        normal = -normal
    basis = axes[:2]
    xy = (points-center) @ basis.T
    rect = cv2.minAreaRect(xy.astype(np.float32))
    box = cv2.boxPoints(rect)
    sides = np.diff(box, axis=0)[:2]
    lengths = np.linalg.norm(sides, axis=1)
    short, long = sorted(map(float, lengths))
    if not (.018 < short < .065 and 1.25*short < long < .105):
        return {"status": "unsupported_shape"}
    fill = cv2.contourArea(cv2.convexHull(uv.astype(np.float32)))
    if fill and area < .88*fill:
        return {"status": "occluded"}
    axis = sides[lengths.argmax()] @ basis
    axis /= np.linalg.norm(axis)
    if axis[0] < 0:
        axis *= -1
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([axis, np.cross(normal, axis), normal])
    pose[:3, 3] = center + np.array(rect[0]) @ basis
    return dict(status="observed", camera_from_face=pose.tolist(), size_m=[long, short],
                pixels=int(area), inliers=len(points), age_ms=round(age_s*1000, 2),
                symmetry_deg=180)
