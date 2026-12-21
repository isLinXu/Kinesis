"""Object-centric visual tracking without simulator state."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from .spatial_v34 import project, frame
from .ground_v35 import descriptor


def assignment(names,projections,appearances,detections,radius=45):
    if not names or not detections:
        return {}
    costs = np.empty((len(names),len(detections)))
    for i,(name,uv,hist) in enumerate(zip(names,projections,appearances)):
        for j,d in enumerate(detections):
            semantic = len(set(name.split()) & set(d["label"].split()))/len(name.split())
            visual = float(hist@d["appearance"]) if hist is not None else 0.
            costs[i,j] = np.linalg.norm(uv-d["uv"])/radius-(1. if radius>100 else .45)*semantic-.4*visual-.2*d["score"]
    a,b = linear_sum_assignment(np.c_[costs,np.full((len(names),len(names)),.85)])
    return {int(i):int(j) for i,j in zip(a,b) if j<len(detections) and costs[i,j]<.85}


def triangulate(cameras,uv,prior,weight=.05):
    # Regularized closest point to the viewing rays, in meters.
    A = np.eye(3)*weight
    b = prior*weight
    for c,p in zip(cameras,uv):
        ray = c["rot"]@np.r_[(p-127.5)/c["f"],1.]
        normal = np.eye(3)-np.outer(ray,ray)/(ray@ray)
        A += normal
        b += normal@c["origin"]
    return np.linalg.solve(A,b)


def skew(x):
    a,b,c = x
    return np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])


def visual_increment(cam,center,before,after):
    # Rigid-motion image Jacobian on a locally front-facing surface patch.
    z = ((center-cam["origin"])@cam["rot"])[2]
    offsets = np.c_[(before-project(center,cam))*z/cam["f"],np.zeros(len(before))]@cam["rot"].T
    blocks = []
    for pix,r in zip(before,offsets):
        J = np.c_[np.eye(2)*cam["f"],127.5-pix]@cam["rot"].T/z
        blocks.append(J@np.c_[np.eye(3),-skew(r)])
    return np.vstack(blocks),(after-before).ravel()


class Track:
    def __init__(self,pose,images,cams,masks):
        self.pos = pose["center"].copy()
        self.rot = pose["rot"].copy()
        self.cams = cams
        self.previous = [cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in images]
        self.appearance = []
        self.features = []
        self.updates = self.lost = 0
        self.speed = 0.
        self.ee = None
        self.velocity = np.zeros(3)
        for im,gray,c,mask in zip(images,self.previous,cams,masks):
            if mask is None:
                mask = np.zeros(gray.shape,np.uint8)
                cv2.circle(mask,tuple(np.rint(project(self.pos,c)).astype(int)),9,1,-1)
            self.appearance.append(descriptor(im,mask))
            self.features.append(cv2.goodFeaturesToTrack(gray,22,.008,2,mask=mask))

    def update(self,images,p,held,ticks):
        ee = (p[:3],Rotation.from_quat(p[3:7]).as_matrix())
        prior = np.zeros(6)
        if held and self.ee is not None:
            R = ee[1]@self.ee[1].T
            prior[:3] = ee[0]+R@(self.pos-self.ee[0])-self.pos
            prior[3:] = Rotation.from_matrix(R).as_rotvec()
        self.ee = ee
        blocks = []
        for i,(img,cam) in enumerate(zip(images,self.cams)):
            old = self.previous[i]
            gray = cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
            points = self.features[i]
            if points is not None and len(points)>=3:
                guess = (points+project(self.pos+prior[:3],cam)-project(self.pos,cam)).astype(np.float32)
                new,ok,err = cv2.calcOpticalFlowPyrLK(old,gray,points,guess,winSize=(13,13),maxLevel=2,
                                                      flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
                back,valid,_ = cv2.calcOpticalFlowPyrLK(gray,old,new,None,winSize=(13,13),maxLevel=2)
                keep = ((ok*valid).ravel()>0)&(err.ravel()<32)&(np.linalg.norm(back-points,axis=2).ravel()<1.8)
                if keep.sum()>=3:
                    blocks.append(visual_increment(cam,self.pos,points[keep,0],new[keep,0]))
            self.previous[i] = gray
        delta = prior
        if blocks:
            A = np.vstack([a for a,_ in blocks])
            b = np.concatenate([b for _,b in blocks])
            reg = np.diag([450 if held else 200]*3+[18]*3)
            delta = prior+np.linalg.solve(A.T@A+reg@reg,A.T@(b-A@prior))
            self.updates += 1
        else:
            self.lost += 1
        self.pos += delta[:3]
        self.rot = frame(Rotation.from_rotvec(delta[3:]).as_matrix()@self.rot)
        self.velocity = delta[:3]*20/max(ticks,1)
        self.speed = float(np.linalg.norm(self.velocity))
        for i,(gray,cam) in enumerate(zip(self.previous,self.cams)):
            mask = np.zeros(gray.shape,np.uint8)
            cv2.circle(mask,tuple(np.rint(project(self.pos,cam)).astype(int)),9,1,-1)
            self.features[i] = cv2.goodFeaturesToTrack(gray,22,.008,2,mask=mask)

    def recheck(self,images):
        scores = []
        for im,cam,hist in zip(images,self.cams,self.appearance):
            mask = np.zeros(im.shape[:2],np.uint8)
            cv2.circle(mask,tuple(np.rint(project(self.pos,cam)).astype(int)),8,1,-1)
            scores.append(float(descriptor(im,mask)@hist))
        return max(scores)


def stability(track,dest,similarity):
    distance = np.linalg.norm((track.pos-dest)[:2])
    # Short-term risk score, not a calibrated probability.
    return float(np.exp(-distance/.12-track.speed/.23)*np.clip(similarity,0.,1.))
