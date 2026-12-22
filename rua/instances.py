"""Class-independent RGB-D tabletop proposals. Never infer a semantic ID from a color."""
import math

import numpy as np


def detect(bgr, z, k, age, distortion=None, *, top_color=False):
    import cv2
    if not 0 <= age <= .12:
        return dict(status="stale", instances=[])
    k = np.asarray(k, float)
    if (z.ndim != 2 or bgr.shape != (*z.shape,3) or bgr.dtype != np.uint8 or
            k.shape != (3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1]) <= 0):
        raise ValueError("Invalid aligned RGB-D")
    v,u = np.where(np.isfinite(z) & (z>.1) & (z<4))
    if len(v) < z.size*.35:
        return dict(status="no_depth", instances=[])
    uv = np.column_stack((u,v)).astype(float)
    xy = cv2.undistortPoints(uv[:,None], k, distortion).reshape(-1,2)
    cloud = np.column_stack((xy,np.ones(len(u))))*z[v,u,None]
    sample = cloud[::max(1,len(u)//1500)]
    a,b,c = sample[np.random.default_rng(7).integers(len(sample), size=(3,64))]
    normals = np.cross(b-a,c-a)
    norms = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(norms[:,None], 1e-9)
    score = (np.abs(np.einsum("ij,kj->ik",sample,normals) - (normals*a).sum(1)) < .004).mean(0)
    score[(norms < 1e-5) | (abs(normals[:,2]) < .65)] = 0
    if score.max() < .45:
        return dict(status="no_support", instances=[])
    best = score.argmax()
    n = normals[best]
    if n[2] > 0:
        n = -n
    heights = np.einsum("ij,j->i",cloud-a[best],n)
    mask = np.zeros(z.shape,np.uint8)
    mask[v,u] = (heights>.012) & (heights<.20)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    active = labels[v,u]
    instances = []
    for i in range(1,count):
        x,y,w,h,area = map(int, stats[i])
        if area < 48 or area > z.size*.15 or min(x,y)<1 or x+w>=z.shape[1] or y+h>=z.shape[0]:
            continue
        idx = (active==i) & (heights>.012)
        if idx.sum() < .75*area:
            continue
        pts = cloud[idx]
        height = float(np.percentile(heights[idx],95))
        top = pts[heights[idx] >= height-.006]
        if len(top)<12:
            continue
        color_mask = idx & (heights>=height-.006) if top_color else idx
        rgb = np.median(bgr[v[color_mask],u[color_mask],::-1],axis=0)
        center = np.median(top, axis=0)
        _,s,axes = np.linalg.svd(top-center,full_matrices=False)
        axis = axes[0]
        if axis[0]<0:
            axis = -axis
        top_size = cv2.minAreaRect(np.float32(top[:,:2]))[1]
        instances.append(dict(label="unknown",top_pixels=len(top),top_size=sorted(round(float(x),5) for x in top_size), bbox=[x,y,w,h], pixels=len(pts),
            surface_xyz=center.round(5).tolist(), height_m=round(height,5), rgb=rgb.astype(int).tolist(),
            axis=axis.round(5).tolist() if s[0] > 1.3*s[1] else None,
            fill=round(len(pts)/(w*h),3)))
    return dict(status="observed" if instances else "empty", instances=instances,
                support_fraction=round(float(score.max()),3), size=[z.shape[1],z.shape[0]])


class InstanceTracker:
    """Conservative mutual matches. Ambiguous crossing tracks never issue a pose."""
    def __init__(self):
        self.tracks = {}
        self.serial = 0
        self.last = None

    def update(self, frame, at):
        if not math.isfinite(at) or (self.last is not None and at <= self.last):
            return dict(status="out_of_order",instances=[])
        self.last = at
        self.tracks = {i:t for i,t in self.tracks.items() if at-t[0] <= .5}
        rows = [dict(r) for r in frame["instances"]]
        edges = []
        for row in rows:
            choices = []
            for i,(when,prev) in self.tracks.items():
                d = math.dist(row["surface_xyz"],prev["surface_xyz"])
                color = math.dist(row["rgb"],prev["rgb"])
                if d < min(.13,.028+.5*(at-when)) and color<75:
                    choices.append((d+color*.0006,i))
            edges.append(sorted(choices))
        for row,choices in zip(rows,edges):
            if choices:
                cost,i = choices[0]
                if ((len(choices)>1 and choices[1][0]-cost < .015) or
                        sum(bool(e and e[0][1]==i) for e in edges)>1):
                    row.update(track=None, state="ambiguous", surface_xyz=None, axis=None)
                    continue
                row.update(track=i,state="tracked")
            else:
                self.serial += 1
                row.update(track=self.serial,state="new")
            self.tracks[row["track"]] = (at,row.copy())
        return dict(frame,instances=rows)


def associate(frame, detections):
    """Match normalized detector boxes to the very same depth frame. Abstain on ties."""
    if not frame["instances"]:
        return
    w,h = frame["size"]
    matches = {}
    for det in detections:
        if det["score"] < .3 or not det["label"]:
            continue
        x1,y1,x2,y2 = det["box_norm"]
        left,top,right,bottom = x1*w,y1*h,x2*w,y2*h
        choices = []
        for i,obj in enumerate(frame["instances"]):
            x,y,bw,bh = obj["bbox"]
            area = max(0,min(right,x+bw)-max(left,x))*max(0,min(bottom,y+bh)-max(top,y))
            union = (right-left)*(bottom-top)+bw*bh-area
            if union>0 and area/union >= .45:
                choices.append(i)
        if len(choices)==1:
            matches.setdefault(choices[0],[]).append(det)
    for i, candidates in matches.items():
        if len({c["label"] for c in candidates})==1:
            best=max(candidates,key=lambda c:c["score"])
            frame["instances"][i].update(label=best["label"], score=best["score"])
