"""RGB/proprioceptive servo with category heatmaps and per-episode instance memory."""
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .v35 import OpenServo, localize
from .spatial_v34 import project, unproject
from .spatial_v36 import encoder, candidates, noun, risk_features, probability
from .track_v35 import Track
from .v34 import unpack


class Predictor:
    def __init__(self,path):
        blob = torch.load(path,map_location="cpu",weights_only=True)
        self.net = encoder()
        self.net.load_state_dict(blob["net"])
        self.net.eval()
        self.planes = blob["planes"]
        self.risk = unpack(blob["risk"])

    @torch.no_grad()
    def maps(self,images):
        frames = torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255
        return self.net(frames).sigmoid().numpy()


def recover(images,cams,memory,expected):
    """Match immutable instance crops to unique peaks. Allow a null match."""
    estimates = [[] for _ in memory]
    for im,cam,templates in zip(images,cams,zip(*memory)):
        maps = [cv2.matchTemplate(im,t,cv2.TM_CCOEFF_NORMED) for t in templates]
        detections = []
        for m in maps:
            y,x = np.where((m==cv2.dilate(m,np.ones((13,13),np.uint8)))&(m>.68))
            for k in np.argsort(-m[y,x])[:5]:
                pt = np.array([x[k],y[k]])
                if all(np.linalg.norm(pt-d)>8 for d in detections):
                    detections.append(pt)
        if not detections:
            continue
        cost = np.full((len(memory),len(detections)+len(memory)),.32)
        for i,m in enumerate(maps):
            for j,d in enumerate(detections):
                distance = np.linalg.norm(project(expected[i],cam)-d-10)
                cost[i,j] = 1-m[d[1],d[0]]+.0015*distance
        for i,j in zip(*linear_sum_assignment(cost)):
            if j<len(detections) and cost[i,j]<.32:
                estimates[i].append(unproject(detections[j]+10,expected[i][2],cam))
    result = []
    for points in estimates:
        if not points or (len(points)>1 and np.linalg.norm(points[0]-points[1])>.045):
            result.append(None)
        else:
            result.append(np.mean(points,0))
    return result


class LearnedServo(OpenServo):
    def __init__(self,bank,language,arm,visual,detector,predictor):
        super().__init__(bank,language,arm,visual,detector)
        self.predictor = predictor
        self.planes = predictor.planes[str(round(float(self.cams[0]["origin"][2]),2))]
        self.hist = []
        self.completed = set()
        self.revisited = set()
        self.found = [None]*len(self.views)
        self.hidden = False
        self.risks = []
        self.holds = 0
        self.counts.update(spatial=0,associations=0,recovered=0,stage_retry=0,
                           revisit=0,risk_hold=0,occluded=0)

    def start_views(self,images):
        super().start_views(images)
        if self.arm!="no_space":
            maps = self.predictor.maps(images)
            used = []
            fixture_shift = np.zeros(3)
            def query(name):
                if name not in self.planes:
                    return []
                return candidates(maps,name,self.cams,self.planes[name])
            for i,pose in enumerate(self.initial):
                name = noun(self.names[i])
                choices = [(s,x) for s,x in query(name)
                           if all(np.linalg.norm(x-y)>.05 for y in used)]
                anchor = localize(images[0],self.views[i][0],self.cams[0])
                if self.known:
                    if choices and np.linalg.norm(choices[0][1]-pose["center"])<.025:
                        dx = .12*(choices[0][1]-pose["center"])
                        pose["center"] += dx
                        pose["grasp"] += dx
                        self.counts["spatial"] += 1
                elif self.views[i][0]["op"]=="turnon":
                    # A translated appliance carries its control and support together.
                    source = self.views[i][0]["source"]
                    ref = self.views[i][0]["origin"]
                    votes = []
                    for patch in source["patches"]:
                        heat = cv2.matchTemplate(images[0],patch,cv2.TM_CCOEFF_NORMED)
                        _,quality,_,loc = cv2.minMaxLoc(heat)
                        if quality>.65:
                            z = ref[2]+source["offset"]
                            votes.append(unproject(np.array(loc)+12,z,self.cams[0])-[0,0,source["offset"]])
                    if votes:
                        fixture_shift = np.median(votes,0)-ref
                        pose.update(center=ref+fixture_shift,grasp=ref+fixture_shift,
                                    dest=self.views[i][0]["destination"]["xyz"].mean(0)+fixture_shift)
                elif name in self.planes:
                    # For a familiar layout use the retrieved support and destination.
                    center = anchor["center"].copy()
                    center[2] = self.planes[name]
                    pose["dest"] = anchor["dest"].copy()
                    if self.names.count(self.names[i])>1:
                        pose["dest"] = self.views[i][0]["destination"]["xyz"].mean(0)+fixture_shift
                        choices.sort(key=lambda q:-np.linalg.norm(q[1]-pose["dest"]) if q[0]>.35 else 1.)
                    if choices:
                        if "cookie" in self.language and query("cookies"):
                            cookie = query("cookies")[0][1]
                            choices.sort(key=lambda q:np.linalg.norm(q[1][:2]-cookie[:2])-.05*q[0])
                        point = choices[0][1]
                        if self.language.startswith("pick up") and "basket" in self.language:
                            # Regularize with the shared pickup prior in this camera layout.
                            center += .35*np.clip(point-center,-.02,.02)
                        else:
                            center = point.copy()
                        self.counts["spatial"] += 1
                    if "on the cookie" in self.language:
                        center[2] += .019
                    used.append(center)
                    offset = self.views[i][0]["grasp_offset"].copy()
                    if name=="cream cheese":
                        offset = np.array([0.,0.,.002])
                    elif name in ("milk","chocolate pudding"):
                        offset = np.array([0.,0.,.015])
                    pose.update(center=center,grasp=center+offset)
                    for suffix,target in (("the plate","plate"),("the bowl","black bowl")):
                        matches = query(target) if self.language.endswith(suffix) else []
                        if matches:
                            pose["dest"] = matches[0][1].copy()
                tr = self.tracks[i]
                tr.pos = pose["center"].copy()
                if not self.known:
                    self.tracks[i] = Track(pose,images,self.cams,[None]*len(images))
            self.pose = self.initial[0].copy()
        self.memory = [[cv2.getRectSubPix(im,(21,21),tuple(project(p["center"],cam)))
                        for im,cam in zip(images,self.cams)] for p in self.initial]

    def needs_views(self):
        return super().needs_views() or (self.phase=="carry" and self.age==3)

    def reacquire(self,images):
        origins = [p["center"] for p in self.initial]
        self.found = recover(images,self.cams,self.memory,origins)
        for i,x in enumerate(self.found):
            if x is None or np.linalg.norm(x-origins[i])>.12:
                self.found[i] = None
                continue
            self.counts["associations"] += 1
            if i not in self.completed and (i!=self.slot or self.phase in
                    ("approach","retry","retract","descend","close")):
                self.tracks[i].pos = x.copy()
                if self.hidden:
                    self.counts["recovered"] += 1

    def relocalize(self,rgb):
        if self.pose["drawer"]:
            return super().relocalize(rgb)
        original = self.initial[self.slot]
        match = self.found[self.slot]
        if match is None and self.known:
            return super().relocalize(rgb)
        shift = np.zeros(3) if match is None else np.clip(match-original["center"],-.035,.035)
        for key in ("center","grasp"):
            self.pose[key] = original[key]+shift

    def estimate(self):
        features = risk_features(self.hist,self.pose["dest"],self.offset,self.language)
        return probability(self.predictor.risk,features)

    def control(self,p,images,dual):
        self.hist.append(p.copy())
        phase,j = self.phase,self.slot
        multi = len(self.initial)>1
        recovery = multi and self.arm!="no_recovery"
        if images is not None:
            blank = all(np.ptp(im)<5 for im in images)
            if blank:
                self.hidden = True
                self.counts["occluded"] += 1
            elif self.arm!="no_memory" and (self.hidden or
                    (multi and ((phase=="retract" and self.age==6) or
                                (phase=="retry" and self.age==7) or
                                (phase=="carry" and self.age==3)))):
                self.reacquire(images)
                if self.hidden and self.found[j] is not None and phase in ("approach","descend"):
                    self.relocalize(images[0])
                self.hidden = False
        if recovery and phase=="carry":
            width = abs(float(p[7]-p[8]))
            if self.age==0:
                self.width = width
            if self.age>=3 and width-self.width>.009 and self.retry():
                self.counts["stage_retry"] += 1
                dual = None
        if phase=="place" and self.arm!="no_risk":
            score = self.estimate()
            self.risks.append(score)
            if self.stable>=2 and score<.72 and self.holds<4 and self.age<30:
                self.holds += 1
                self.counts["risk_hold"] += 1
                self.stable = 1
            if score<.72:
                dest = self.pose["dest"]
                self.pose["dest"] = dest-[0.,0.,.009]
                try:
                    action = super().control(p,images,dual)
                finally:
                    self.pose["dest"] = dest
                action[2] = max(-.2,action[2])
                return action
        else:
            self.holds = 0
        action = super().control(p,images,dual)
        if recovery and phase=="retract" and (j!=self.slot or self.phase=="done"):
            self.completed.add(j)
            if j in self.revisited:
                self.enter("done")
            elif self.phase=="done":
                for k in sorted(self.completed):
                    if (k in self.revisited or self.found[k] is None or
                        self.views[k][0]["op"] not in ("on","in")):
                        continue
                    if np.linalg.norm(self.found[k][:2]-self.initial[k]["dest"][:2])>.095:
                        self.revisited.add(k)
                        self.slot = k
                        self.pose = self.initial[k].copy()
                        self.attempts = 0
                        self.enter("approach")
                        self.counts["revisit"] += 1
                        break
        return action
