"""Optional independent planar feedback from a fixed, tagged workspace."""
import math
import time

import numpy as np

from .real_cameras import HAS_CV2
from .calibration import projector, validate

# Marker centres in metres. The fifth marker is never used to fit the homography.
ANCHORS = ((-.46, .26), (.46, .26), (.46, -.26), (-.46, -.26), (0., 0.))
TAGS = {10: "blue_cube", 11: "red_mug", 12: "green_bottle", 13: "yellow_glass", 14: "orange_apple"}


def detect(raw, anchors, profile=None, heights=None, tool_offset=None, tcp_z=None):
    """Decode one actual image. No reference to simulator object positions."""
    if not HAS_CV2:
        return {"status": "opencv_unavailable"}
    import cv2
    if not hasattr(cv2, "aruco"):
        return {"status": "aruco_unavailable"}
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return {"status": "bad_image"}
    if profile:
        k, d = validate(profile)
        if list(image.shape[::-1]) != profile["size"]:
            return {"status": "resolution_mismatch"}
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    corners, ids, _ = detector.detectMarkers(image)
    points = {}
    for tag, quad in zip([] if ids is None else ids.flatten(), corners):
        if tag not in TAGS and not 0 <= tag < 5 and not (profile and tag == 15):
            continue
        if tag in points:
            return {"status": "ambiguous_tag"}
        if profile:
            quad = cv2.undistortPoints(quad, k, d, P=k)
        a, b, c, corner = quad.reshape(4, 2)
        if abs(cv2.contourArea(quad)) < 144:
            return {"status": "small_tag"}
        # Diagonal intersection is invariant to projective distortion.
        line = lambda p, q: np.cross(np.r_[p, 1.], np.r_[q, 1.])
        center = np.cross(line(a, c), line(b, corner))
        if abs(center[2]) < 1e-6:
            return {"status": "invalid_tag"}
        points[int(tag)] = center[:2] / center[2]
    if not all(i in points for i in range(5)):
        return {"status": "missing_reference"}
    src = np.float32([points[i] for i in range(4)])
    if not cv2.isContourConvex(src) or abs(cv2.contourArea(src)) < .08 * image.size:
        return {"status": "poor_coverage"}
    matrix = cv2.getPerspectiveTransform(src, np.float32(anchors[:4]))

    if profile:
        try:
            intersect, origin = projector(anchors, src, k)
        except (ValueError, cv2.error):
            return {"status": "pose_rejected"}

    def project(tag):
        if profile:
            return intersect(points[tag], (heights or {}).get(TAGS.get(tag), 0.))
        p = matrix @ np.r_[points[tag], 1.]
        if not np.isfinite(p).all() or abs(p[2]) < 1e-8:
            raise ValueError("Invalid projection")
        return (p[:2]/p[2]).tolist()

    error = math.dist(project(4), anchors[4])
    if error > .008:
        return {"status": "reference_error", "error_mm": round(error*1000, 2)}
    objects = {name: project(tag) for tag, name in TAGS.items()
               if tag in points and cv2.pointPolygonTest(src, tuple(map(float, points[tag])), False) >= 0}
    result = dict(status="observed", error_mm=round(error*1000, 2), objects=objects)
    if profile:
        result["camera_xyz"] = origin.round(5).tolist()
        if tool_offset is not None and tcp_z is not None and 15 in points:
            tag_xy = intersect(points[15], tcp_z + tool_offset[2])
            result["tool_xy"] = [v-off for v, off in zip(tag_xy, tool_offset[:2])]
    return result


class TableVision:
    MAX_AGE = .35

    def __init__(self, enabled=False, anchors=ANCHORS):
        self.enabled = enabled
        self.anchors = anchors
        self.profile = self.tool_offset = None
        self.heights = {}
        self.clear()

    @classmethod
    def configure(cls, payload):
        if payload.get("enabled") is False:
            return cls()
        import cv2
        if type(payload.get("enabled")) is not bool:
            raise ValueError("enabled must be boolean")
        anchors = np.asarray(payload.get("anchors", ANCHORS), dtype=np.float32)
        if (anchors.shape != (5, 2) or not np.isfinite(anchors).all()
                or (abs(anchors) > [.52, .32]).any() or not cv2.isContourConvex(anchors[:4])
                or abs(cv2.contourArea(anchors[:4])) < .05
                or cv2.pointPolygonTest(anchors[:4], tuple(map(float, anchors[4])), True) < .03):
            raise ValueError("Invalid table references")
        feedback = cls(True, anchors.tolist())
        if "profile" in payload:
            validate(payload["profile"])
            feedback.profile = payload["profile"]
            heights = payload.get("heights", {})
            offset = payload.get("tool_offset")
            if (not isinstance(heights, dict) or set(heights)-set(TAGS.values()) or
                    any(type(z) not in (float, int) or not 0 <= z <= .3 for z in heights.values())):
                raise ValueError("Invalid marker heights")
            if offset is not None and (not isinstance(offset, list) or len(offset) != 3 or
                                       any(type(x) not in (float, int) or not abs(x) <= .25 for x in offset)):
                raise ValueError("Invalid tool offset")
            feedback.heights, feedback.tool_offset = heights, offset
        return feedback

    def measure(self, raw, device, tcp_z):
        if self.profile and self.profile["device"] != device:
            return {"status": "device_mismatch"}
        return detect(raw, self.anchors, self.profile, self.heights, self.tool_offset, tcp_z)

    def clear(self):
        self.at = None
        self.sample = {}
        self.tracks = {}

    def accept(self, result, at, mode, capture, now=None):
        now = time.monotonic() if now is None else now
        if self.at is not None and at <= self.at:
            return
        previous = self.tracks
        if (self.at is None or at - self.at > self.MAX_AGE or self.sample.get("mode") != mode
                or now < at or now - at > self.MAX_AGE):
            previous = {}
        self.at = at
        self.tracks = {}
        self.sample = dict(status=result["status"], mode=mode, error_mm=result.get("error_mm"),
                           clock="receive" if mode == "browser_webcam" else "camera_read",
                           seq=capture.sample.seq if capture else None,
                           arm_source=capture.sample.source if capture else None)
        if self.profile:
            self.sample.update(camera_xyz=result.get("camera_xyz"), tool_xy=result.get("tool_xy"),
                               capture_tcp=list(capture.sample.proprio[:3]) if capture else None,
                               skew_ms=round((at-capture.sample.at)*1000, 2) if capture else None)
        if not 0 <= now-at <= self.MAX_AGE:
            self.sample["status"] = "late_frame"
            return
        for oid, xy in result.get("objects", {}).items():
            old = previous.get(oid)
            samples = old["samples"] if old and math.dist(old["samples"][0], xy) <= .008 else []
            samples = (samples + [xy])[-3:]
            self.tracks[oid] = dict(samples=samples, xy=np.median(samples, axis=0).tolist())

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        age = now-self.at if self.at is not None else None
        fresh = age is not None and 0 <= age <= self.MAX_AGE and self.sample["status"] == "observed"
        objects = {k: [round(x, 5) for x in t["xy"]] for k, t in self.tracks.items()
                   if fresh and len(t["samples"]) == 3}
        out = dict(enabled=self.enabled, status="waiting" if self.enabled else "disabled")
        if self.profile:
            out["calibration"] = dict(device=self.profile["device"], origin=self.profile["origin"],
                                      validation_px=self.profile["quality"]["worst_test_rms_px"])
        out.update(self.sample)
        if age is not None and not 0 <= age <= self.MAX_AGE:
            out["status"] = "stale"
        return dict(**out, fresh=fresh, candidates=sorted(self.tracks) if fresh else [], objects=objects, age_ms=None if age is None else round(age*1000, 1))
