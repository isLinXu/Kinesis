"""Version 19. Cross-check calibrated geometry and reacquire before closing."""
import numpy as np
from .aligned_task import AlignedSession,FeedbackWorld,FeedbackController,Adapter
from .interaction import Session
from .multitask import COLORS
from .surface_policy import SurfaceCheck,check_angles
from .visual_pick import Blocked
from .volume_task import experiment as volume_experiment
from .pose_world import reconstruct

FAMILIES = ("step","spine","feet","taper")


class ChallengeWorld(FeedbackWorld):
    PHYSICS_VERSION = physics_version = 19
    blackout = 0

    def populate(self):
        super().populate()
        for i,obj in enumerate(self.objects.values()):
            family = FAMILIES[(self.seed+i)%4]
            top = obj.volumes[0]
            w,l = top[3:5]
            if family=="spine":
                obj.volumes = [top,[0.,0.,-.022,w*.8,l*.96,.016]]
            elif family=="feet":
                obj.volumes = [top]+[[a*w*.31,b*l*.32,-.022,w*.36,l*.34,.016]
                                     for a in (-1,1) for b in (-1,1)]
            elif family=="taper":
                obj.volumes = [top,[0.,0.,-.018,w*.94,l*.95,.008],[0.,0.,-.026,w*.8,l*.86,.008]]
            obj.family = family

    def rgbd(self,*args,**kwargs):
        rgb,z,k = super().rgbd(*args,**kwargs)
        if self.blackout:
            self.blackout -= 1
            rgb.fill(78)
            z.fill(.45)
        return rgb,z,k


def verify_surface(check,row,xyz):
    gap = check_angles(check.predict(xyz),np.asarray(row["pose"]["rotation"]))
    if gap["jaw_deg"]>18 or gap["normal_deg"]>12:
        raise Blocked("surface_disagreement")
    return {k:round(v,5) for k,v in gap.items()}


class DetailController(FeedbackController):
    def prepare(self,clause,row,xyz,cloud):
        gap = verify_surface(self.session.surface,row,xyz)
        self.session.log.append(dict(task="surface",tick=self.session.ep.tick,**gap))
        super().prepare(clause,row,xyz,cloud)

    def refresh(self):
        s = self.session
        color = COLORS[self.color]
        if not self.injected:
            if s.requested in ("combo","turn"):
                s.env.turn(color)
            if s.requested in ("combo","reacquire"):
                s.env.blackout = 3
            self.injected = True
        # Hold the robot during a lost observation. Never reuse the old pose.
        for extra in (False,True):
            try:
                rows,xyz,cloud = reconstruct(s.env,s.occlusion,extra=extra)
                verify_surface(s.surface,rows[color],xyz[color])
                break
            except Blocked as exc:
                if extra:
                    raise
                s.log.append(dict(task="resurvey",tick=s.ep.tick,reason=str(exc)))
        row = rows[color]
        old = np.asarray(self.pose["rotation"])[:,1]
        new = np.asarray(row["pose"]["rotation"])[:,1]
        angle = float(np.rad2deg(np.arccos(np.clip(abs(old@new),0,1))))
        drift = float(np.linalg.norm(self.tcp-row["pose"]["tcp"]))
        if drift>.04:
            raise Blocked("target_displaced")
        s.views.append(dict(tick=s.ep.tick,objects=list(rows.values())))
        s.cloud = cloud
        if angle>5 or drift>.004:
            self.relocks += 1
            s.log.append(dict(task="reorient",tick=s.ep.tick,color=color,angle=angle,drift=drift))
        elapsed,prev = self.elapsed,self.previous
        self.prepare(s.clause,row,xyz[color],cloud)
        self.elapsed,self.previous = elapsed,prev


class DetailSession(AlignedSession):
    world_type = ChallengeWorld
    controller_type = DetailController

    def __init__(self,seed,text,fault=None,poses=None,occlusion="bars"):
        if occlusion not in ("bars","clear","opaque","transient"):
            raise ValueError("invalid visibility")
        self.visibility = occlusion
        self.occlusion = "bars" if occlusion=="transient" else occlusion
        self.scans = 0
        self.requested = fault
        inject = {"combo":"miss","turn":None,"reacquire":None}.get(fault,fault)
        Session.__init__(self,seed,text,inject,world=lambda i:self.world_type(i,poses))
        self.surface = SurfaceCheck()
        self.actor = self.controller_type(self,Adapter(self.env))

    def run(self):
        r = super().run()
        counts = dict(resurveys=sum(v["task"]=="resurvey" for v in self.log),
                      checks=sum(v["task"]=="surface" for v in self.log))
        self.ep.events[-1].update(policy="detail",fault=self.requested,surface=self.surface.digest,**counts)
        r.update(**counts)
        return r


def experiment(seed,payload):
    if "volumes" in payload:
        raise ValueError("use poses with detail mode")
    return volume_experiment(seed,dict(payload,volumes=payload.get("poses")),DetailSession)


def audit(data,session_type=DetailSession,policy="detail"):
    from .foundation_task import compare_trace
    if not data["events"] or data["events"][-1].get("policy")!=policy:
        raise ValueError("missing detail result")
    last = data["events"][-1]
    s = session_type(data["visual_seed"],last["prompt"],last["fault"],last["poses"],last["occlusion"])
    if last.get("surface")!=s.surface.digest or last.get("checkpoint")!=s.actor.net.checkpoint:
        raise ValueError("wrong policy checkpoint")
    result = s.run()
    compare_trace(data,result)
    return dict(verified=result["success"],completed=s.finished,settled=s.check(),retries=s.retries,
                frames=sum(v["objects"][0]["views"] for v in s.views),checks=result["checks"],
                resurveys=result["resurveys"],reoriented=result["reoriented"])
