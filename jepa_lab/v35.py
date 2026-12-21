"""Language-grounded visual servo. Inputs are RGB, proprioception and an instruction."""
import re
from difflib import SequenceMatcher
import numpy as np
from .v34 import Servo
from .spatial_v34 import project,predict,unproject
from .track_v35 import assignment,triangulate,Track,stability


def prompts(bank,language):
    """Retrieve visual prototypes for new instructions, composing object slots."""
    if language in bank:
        scene = bank[language]
        return scene,[v[0]["noun"] for v in scene["slots"]]
    nearest = max(bank,key=lambda t: SequenceMatcher(None,t,language).ratio())
    scene = bank[nearest]
    slots = scene["slots"].copy()
    names = [s[0]["noun"] for s in slots]
    if "both" in language:
        if "moka pots" in language:
            scene = next(s for k,s in bank.items() if "moka pot" in k)
            slots = scene["slots"]+[scene["slots"][-1]]
            names = [s[0]["noun"] for s in slots]
        else:
            parts = language.split("both the ")[-1].split(" in the ")[0].split(" and the ")
            options = [v for k,s in bank.items() if "both" in k for v in s["slots"]]
            slots = [max(options,key=lambda v:SequenceMatcher(None,v[0]["noun"],part).ratio())
                     for part in parts]
            names = parts
    elif language.startswith("pick up the ") and "basket" in language:
        names = [language.split("pick up the ")[1].split(" and place")[0]]
        scene = next(s for k,s in bank.items() if k.startswith("pick up the ") and "basket" in k)
        slots = scene["slots"][:1]
    elif language.startswith("put the "):
        source = re.split(r" on | in ",language[8:])[0]
        names = ["black bowl" if source=="bowl" else source]
        scene = next(s for k,s in bank.items() if k=="put the bowl on the stove")
        slots = scene["slots"][:1]
    return dict(cameras=scene["cameras"],slots=slots),names


def localize(image,slot,camera):
    uv = project(slot["origin"],camera)
    if np.any(uv<14) or np.any(uv>241):
        return predict(image,slot,camera,"coarse")
    return predict(image,slot,camera)


class OpenServo(Servo):
    def __init__(self,bank,language,arm,visual,detector):
        self.known = language in bank
        scene,self.names = prompts(bank,language)
        self.views = scene["slots"]
        parent = dict(camera=scene["cameras"][0],slots=[v[0] for v in self.views])
        super().__init__({language:parent},language,arm,visual)
        if arm=="no_verify":
            self.mode = "coarse"  # Skip the legacy source-visibility retry only.
        self.detector = detector
        self.cams = scene["cameras"][:1 if arm=="single" else 2]
        self.tracks = []
        self.counts = dict(detections=0,matches=0,checks=0,corrections=0,switches=0,waits=0,reanchors=0)
        self.forecasts = []
        self.last_update = 0
        self.waits = 0

    def associate(self,images,poses,refresh=False):
        masks = [[] for _ in poses]
        centers = [[] for _ in poses]
        for v,(im,c) in enumerate(zip(images,self.cams)):
            names = self.names.copy()
            goal = re.search(r"(?:on|in) the (plate|bowl|basket)$",self.language)
            if not self.known and not refresh and goal:
                names.append(goal[1])
            dets = [] if self.arm=="no_open" else self.detector.detect(im,names)
            self.counts["detections"] += len(dets)
            expected = [project(p["center"],c) for p in poses]
            appearance = [t.appearance[v] for t in self.tracks] if refresh else [None]*len(poses)
            if len(names)>len(poses):
                expected.append(project(poses[0]["dest"],c))
                appearance.append(None)
            assigned = assignment(names,expected,appearance,dets,45 if self.known or refresh else 350)
            if len(poses) in assigned:
                target = dets[assigned[len(poses)]]
                if goal[1] in target["label"]:
                    for pose in poses:
                        point = unproject(target["uv"],pose["dest"][2],c)
                        pose["dest"] = .25*pose["dest"]+.75*point
            for j in range(len(poses)):
                d = dets[assigned[j]] if j in assigned else None
                masks[j].append(None if d is None else d["mask"])
                centers[j].append(None if d is None else d["uv"])
                self.counts["matches"] += int(d is not None)
        return masks,centers

    def start_views(self,images):
        self.initial = []
        for views in self.views:
            preds = [localize(im,s,c) for im,s,c in zip(images,views,self.cams)]
            pose = preds[0].copy()
            if len(preds)==2:
                for key in ("center","dest"):
                    a,b = [p[key] for p in preds]
                    if np.linalg.norm(a-b)<.045:
                        pose[key] = .72*a+.28*b
                pose["grasp"] = preds[0]["grasp"]+pose["center"]-preds[0]["center"]
            self.initial.append(pose)
        masks,centers = self.associate(images,self.initial)
        for j,pose in enumerate(self.initial):
            old = pose["center"]
            uv = centers[j]
            if all(p is not None for p in uv):
                measured = triangulate(self.cams,uv,old) if len(uv)>1 else unproject(
                    uv[0],old[2],self.cams[0])
                delta = measured-old
                if self.known:
                    delta = np.clip(delta,-.015,.015)*.08
                else:
                    delta = np.clip(delta,-.45,.45)
                    delta[2] = np.clip(delta[2],-.04,.04)
                pose["center"] = old+delta
                pose["grasp"] = pose["grasp"]+delta
            self.tracks.append(Track(pose,images,self.cams,masks[j]))
        self.pose = self.initial[0].copy()

    def relocalize(self,rgb):
        slot = self.views[self.slot][0]
        est = localize(rgb,slot,self.cams[0])
        start = self.initial[self.slot]
        if self.pose["drawer"]:
            axis = start["rot"][:,0]
            motion = (est["center"]-start["center"])@axis
            shift = axis*np.clip(motion,0,.15)
        else:
            shift = np.clip(est["center"]-start["center"],-.02,.02)
        for k in ("center","grasp"):
            self.pose[k] = start[k]+shift

    def need_gate(self):
        return (super().need_gate() and self.age%10==0 and
                self.views[self.slot][0]["op"] not in ("close","turnon","push"))

    def needs_views(self):
        return (self.need_image() or (self.phase!="done" and self.step%6==0) or
                (self.phase=="place" and self.stable>=2) or
                (self.phase=="release" and self.age in (0,4)) or
                (self.phase=="retract" and self.age==5))

    def special(self,p,op):
        # Visual servo primitives for rotary switches, pushes and door closure.
        self.age += 1
        self.step += 1
        self.phase_counts[op] += 1
        src,dst = self.pose["center"],self.pose["dest"]
        ee = p[:3]
        if op=="turnon":
            d = np.cross([0.,0.,1.],src-dst)
        elif op=="close":
            d = -self.pose["rot"][:,0] if self.pose["drawer"] else np.cross([0.,0.,1.],src-dst)
        else:
            d = dst-src
        d = d/max(1e-6,np.linalg.norm(d))
        goal = src-.04*d
        if self.age<25:
            goal = goal+[0,0,.09]
        elif self.age<50:
            goal = goal+[0,0,.018]
        elif self.age<92:
            goal = src+.14*d+[0,0,.018]
        else:
            goal = ee+[0,0,.1]
        self.planner.observe(ee,float(p[7]),src,dst)
        act = self.planner.plan_se3_action(ee,goal,1.,src,dst,gain=1.65)
        if self.age>=102 and self.slot+1<len(self.initial):
            self.slot += 1
            self.pose = self.initial[self.slot].copy()
            self.enter("approach")
        return np.r_[act,1.]

    def control(self,p,images,dual):
        j = self.slot
        tracker = self.tracks[j]
        phase = self.phase
        held = phase in ("lift","carry","place","pull")
        if images is not None and self.arm!="no_track":
            ticks = self.step-self.last_update
            for k,t in enumerate(self.tracks):
                t.update(images,p,k==j and held,ticks)
            self.last_update = self.step
            if phase=="carry" and self.age>=6 and not self.pose["drawer"]:
                offset = p[:2]-tracker.pos[:2]
                self.offset[:2] += .15*np.clip(offset-self.offset[:2],-.012,.012)
        if phase=="place" and self.stable>=2 and self.arm!="no_verify" and self.waits<3:
            score = stability(tracker,self.pose["dest"],tracker.recheck(images))
            if score<.25:
                self.stable = 1
                self.waits += 1
                self.counts["waits"] += 1
        if phase!="place":
            self.waits = 0
        if images is not None and self.arm!="no_verify" and phase=="retract" and self.age==5:
            self.counts["checks"] += 1
            score = stability(tracker,self.pose["dest"],tracker.recheck(images))
            self.forecasts.append(score)
            # Re-ground all identities. Avoid classifying a low-confidence occlusion as a drop.
            poses = [dict(center=t.pos) for t in self.tracks]
            _,centers = self.associate(images,poses,True)
            if self.arm!="no_track" and len(self.cams)==2:
                for t,uv in zip(self.tracks,centers):
                    if all(v is not None for v in uv):
                        measured = triangulate(self.cams,uv,t.pos)
                        if np.linalg.norm(measured-t.pos)<.055:
                            t.pos += .4*(measured-t.pos)
                            self.counts["reanchors"] += 1
            if all(v is not None for v in centers[j]) and len(self.cams)==2:
                seen = triangulate(self.cams,centers[j],tracker.pos)
                if (score<.22 and np.linalg.norm(seen-self.pose["center"])<.055 and
                    np.linalg.norm(seen[:2]-self.pose["dest"][:2])>.09 and self.retry()):
                    self.counts["corrections"] += 1
        op = self.views[j][0]["op"]
        if op in ("close","turnon","push"):
            a = self.special(p,op)
        else:
            a = super().act(p,None if images is None else images[0],dual)
        if phase=="pull" and self.phase=="pull" and j+1<len(self.initial):
            travel = (self.pose["center"]-self.initial[j]["center"])@self.pose["rot"][:,0]
            if travel>.085 or self.age>=44:
                self.release_point = p[:3].copy()
                self.enter("release")
        if self.slot!=j:
            self.counts["switches"] += 1
        return a
