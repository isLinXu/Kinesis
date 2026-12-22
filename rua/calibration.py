"""Camera intrinsics, independent holdout evaluation and fixed-height ray intersection."""
import math

import numpy as np


BOARD = (9, 6)
SQUARE_M = .025


def validate(profile):
    if not isinstance(profile, dict) or profile.get("schema") != 1 or profile.get("model") != "opencv5":
        raise ValueError("Expected an opencv5 profile")
    w, h = profile["size"]
    if any(type(v) is not int or not 240 <= v <= 8192 for v in (w, h)):
        raise ValueError("Invalid image dimensions")
    k = np.asarray(profile["K"], dtype=float)
    d = np.asarray(profile["dist"], dtype=float)
    if (k.shape != (3, 3) or d.shape != (5,) or not np.isfinite(k).all()
            or not np.isfinite(d).all() or not np.allclose(k[2], [0, 0, 1])
            or k[0, 1] or k[1, 0] or not .2*w < k[0, 2] < .8*w or not .2*h < k[1, 2] < .8*h
            or not all(.2*w < f < 5*w for f in (k[0, 0], k[1, 1]))
            or not .8 < k[0, 0]/k[1, 1] < 1.25 or abs(d).max() > 5):
        raise ValueError("Implausible intrinsics")
    if (not isinstance(profile["device"], str) or not 1 <= len(profile["device"]) <= 100
            or profile["origin"] not in ("fixture", "captured")):
        raise ValueError("Missing camera identity")
    q = profile["quality"]
    if (type(q["fit_views"]) is not int or q["fit_views"] < 10
            or type(q["test_views"]) is not int or q["test_views"] < 3
            or not 0 <= q["fit_rms_px"] <= .65 or not 0 <= q["worst_test_rms_px"] <= 1.
            or not .2 <= q["coverage"] <= 1 or not 12 <= q["tilt_span_deg"] <= 180):
        raise ValueError("Insufficient calibration quality or view diversity")
    return k, d


def fit(images, device, *, origin="captured"):
    """Images are (grayscale array, held_out) pairs, never paths supplied over HTTP."""
    import cv2
    grid = np.zeros((BOARD[0]*BOARD[1], 3), np.float32)
    grid[:, :2] = np.mgrid[:BOARD[0], :BOARD[1]].T.reshape(-1, 2)*SQUARE_M
    size = None
    train, test = [], []
    for i, (image, hold) in enumerate(images):
        if image is None or image.ndim != 2:
            raise ValueError(f"Unreadable image {i}")
        if size is None:
            size = image.shape[::-1]
        if size != image.shape[::-1]:
            raise ValueError("Mixed resolutions")
        ok, corners = cv2.findChessboardCornersSB(image, BOARD)
        if not ok:
            raise ValueError(f"Missing checkerboard in image {i}")
        corners = corners.reshape(-1, 2)
        if any(min(np.linalg.norm(p-corners, axis=1).mean(),
                   np.linalg.norm(p[::-1]-corners, axis=1).mean()) < 2 for p in train+test):
            raise ValueError(f"Repeated view {i}")
        (test if hold else train).append(corners)
    if len(train) < 10 or len(test) < 3:
        raise ValueError("Need at least 10 training and 3 independent validation images")
    coverage = cv2.contourArea(cv2.convexHull(np.vstack(train))) / math.prod(size)
    rms, k, d, rotations, _ = cv2.calibrateCamera([grid]*len(train), train, size, None, None)
    normals = [cv2.Rodrigues(r)[0][:, 2] for r in rotations]
    span = max(math.degrees(math.acos(np.clip(a@b, -1, 1))) for a in normals for b in normals)
    errors = []
    for pts in test:
        ok, r, t = cv2.solvePnP(grid, pts, k, d)
        if not ok:
            raise ValueError("Validation pose failed")
        pred = cv2.projectPoints(grid, r, t, k, d)[0].reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum((pred-pts)**2, axis=1)))))
    profile = dict(schema=1, model="opencv5", origin=origin, device=device, size=list(size),
                   K=k.tolist(), dist=d.ravel().tolist(),
                   quality=dict(fit_views=len(train), test_views=len(test), fit_rms_px=rms,
                                worst_test_rms_px=max(errors), coverage=coverage, tilt_span_deg=span))
    validate(profile)
    return profile


def projector(anchors, pixels, k):
    """Recover the table pose from four undistorted anchor centres. Marker 4 stays unseen."""
    import cv2
    xyz = np.column_stack((np.asarray(anchors[:4], dtype=float), np.zeros(4)))
    ok, r, t = cv2.solvePnP(xyz, pixels.astype(float), k, None)
    if not ok:
        raise ValueError("Pose unavailable")
    rotation = cv2.Rodrigues(r)[0]
    origin = -rotation.T @ t.ravel()
    pred = cv2.projectPoints(xyz, r, t, k, None)[0].reshape(-1, 2)
    if (not .35 < origin[2] < 4 or np.linalg.norm(pred-pixels, axis=1).max() > 2):
        raise ValueError("Camera pose rejected")
    inverse = rotation.T @ np.linalg.inv(k)

    def intersect(uv, height):
        ray = inverse @ np.r_[uv, 1.]
        if ray[2] >= -.1 or height >= origin[2]:
            raise ValueError("Invalid marker plane")
        return (origin + ray * ((height-origin[2])/ray[2]))[:2].tolist()
    return intersect, origin
