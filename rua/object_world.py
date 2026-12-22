"""Object-centric, short-horizon tabletop dynamics, in metres and seconds."""
import json
from pathlib import Path

import numpy as np

from .object_replay import QuantileBuffer

DT = .04
REGIMES = ("rest","slide","flight","interaction")


def features(state):
    """One row per body, with permutation-equivariant relative impact features."""
    p,v = state[...,:3],state[...,3:6]
    dz = np.maximum(p[...,2]-state[...,7],0)
    free = (dz>.002) | (v[...,2]>.1)
    travel = v*DT
    speed = np.linalg.norm(v[...,:2],axis=-1)
    friction = np.maximum(0.,1-.19/np.maximum(speed,1e-6))
    base = travel.copy()
    base[...,:2] *= np.where(free,1.,friction)[...,None]
    base[...,2] = np.maximum(travel[...,2]-.5*9.81*DT**2,-dz)
    future = p+base
    delta = future[:,:,None,:]-future[:,None,:,:]
    size = state[...,6]
    gap = np.max(abs(delta[...,:2]),axis=-1)-size[:,:,None]-size[:,None,:]
    height = state[...,7]
    vertical = abs(delta[...,2])-height[:,:,None]-height[:,None,:]
    overlap = np.maximum(0,.005-np.maximum(gap,vertical))
    overlap[:,np.arange(state.shape[1]),np.arange(state.shape[1])] = 0.
    normal = delta/np.maximum(1e-6,np.linalg.norm(delta,axis=-1,keepdims=True))
    impulse = (normal*overlap[...,None]).sum(axis=2)
    mode = np.where(overlap.max(axis=2)>0,3,np.where(free,2,np.where(speed>.025,1,0)))
    x = np.concatenate([base,travel,impulse,dz[...,None],np.ones_like(dz[...,None])*.01],axis=-1)
    return x,mode,base


class ObjectWorld:
    def __init__(self,w,radii,scales=None):
        self.scales = np.ones(5) if scales is None else np.asarray(scales,float)
        if self.scales.shape!=(5,) or not np.all((self.scales>=1)&(self.scales<=20)):
            raise ValueError("Invalid forecast scales")
        self.w = np.asarray(w,float)
        self.radii = np.asarray(radii,float)
        if (self.w.shape!=(4,4,11,3) or not np.isfinite(self.w).all() or abs(self.w).max()>20
                or self.radii.shape!=(4,) or not np.all((self.radii>0)&(self.radii<.2))):
            raise ValueError("Invalid object checkpoint")

    @classmethod
    def load(cls,path):
        data = json.loads(Path(path).read_text())
        if data["schema"]=="object4-40ms-v2":
            return cls(data["weights"],data["radii"],data["scales"])
        if data["schema"]!="object4-40ms-v1":
            raise ValueError("Unsupported object dynamics")
        return cls(data["weights"],data["radii"])

    def predict(self,state):
        x,mode,base = features(state)
        members = np.einsum("bof,mbofk->mbok",x,self.w[:,mode])
        paths = state[None,:,:,:3]+base[None]+members
        paths[...,2] = np.maximum(paths[...,2],state[None,:,:,7])
        # A settled box may rest on a different face after a tumble.
        paths[:,mode==0] = state[mode==0,:3]
        mean = paths.mean(axis=0)
        spread = np.linalg.norm(paths.std(axis=0),axis=2)
        return mean,spread+self.radii[mode],mode


def fit(store):
    """Stream bootstrap-weighted sufficient statistics, stratified by event type."""
    rng = np.random.default_rng(41)
    xx = np.zeros((4,4,11,11))
    xy = np.zeros((4,4,11,3))
    counts = np.zeros(4,int)
    for _,batch in store.batches("train"):
        x,mode,base = features(batch)
        y = batch[...,8:]-batch[...,:3]-base
        for k in range(4):
            a,b = x[mode==k],y[mode==k]
            counts[k] += len(a)
            for m in range(4):
                # Replay rare modes separately so static bodies cannot dominate them.
                wt = rng.poisson(1,len(a))
                xx[m,k] += (a.T*wt)@a
                xy[m,k] += (a.T*wt)@b
    if counts.min()<64:
        raise ValueError("Insufficient interaction support")
    w = np.linalg.solve(xx+np.eye(11)*.001,xy)
    model = ObjectWorld(w,np.full(4,1e-9))
    scores = [QuantileBuffer(k) for k in range(len(REGIMES))]
    for _,batch in store.batches("calibration"):
        mean,spread,mode = model.predict(batch)
        residual = np.linalg.norm(batch[...,8:]-mean,axis=2)-spread
        for k in range(4):
            scores[k].add(residual[mode==k])
    radii = [max(.0001,a.quantile()) for a in scores]
    return ObjectWorld(w,radii),counts.tolist()


class Belief:
    """Visual tracks plus an attachment estimate. No simulator body identifiers."""
    def __init__(self,model,tracks):
        self.model = model
        self.target = tracks.selected
        self.state = np.array([[*r["xy"],r["height"]/2,0.,0.,0.,r["width"]/2,r["height"]/2]
                               for r in tracks.last],float)
        self.offset = None
        self.confirmed = self.state[self.target,:2].copy()
        self.ages = np.zeros(len(self.state))
        self.last_seen = self.state[:,:2].copy()

    def observe(self,tracks):
        for i in tracks.visible:
            if i==self.target and self.offset is not None:
                continue
            xy = np.array(tracks.last[i]["xy"])
            diff = xy-self.last_seen[i]
            velocity = diff/max(DT,self.ages[i]*DT)
            self.state[i,3:5] = velocity if np.linalg.norm(diff)>.004 else 0.
            self.state[i,:2] = self.last_seen[i] = xy
            # Only table-height detections enter this association gate.
            self.state[i,2] = self.state[i,7]
            self.state[i,5] = 0.
            self.ages[i] = 0.

    def sync(self,robot):
        i = self.target
        tcp = np.asarray(robot["ee_pos"])
        if robot["held_object"]:
            if self.offset is None:
                # Suppress a final, partially occluded centroid before finger closure.
                if np.linalg.norm(self.state[i,:2]-self.confirmed)<.006:
                    self.state[i,:2] = .25*self.state[i,:2]+.75*self.confirmed
                self.offset = self.state[i,:3]-tcp
            self.state[i,:3] = tcp+self.offset
            self.state[i,3:6] = robot["ee_vel"]
        elif self.offset is not None:
            self.offset = None


    def advance(self,info):
        self.state[:,:3] = info["next_state"][:,:3]
        self.state[:,3:6] = info["next_state"][:,3:6]
        self.ages += 1

    def evaluate(self,robot,paths,grip,contact=None):
        """Predict free and attached bodies and inflate separations by forecast uncertainty."""
        n = paths.shape[1]
        state = np.tile(self.state,(n,1,1))
        i = self.target
        others = np.arange(len(self.state))!=i
        cost = np.zeros(n)
        unsafe = np.zeros(n,bool)
        before = np.asarray(robot["ee_pos"])
        velocity = np.asarray(robot["ee_vel"])*DT
        sensor = np.tile((.0015+np.minimum(self.ages,24)*.00018)**2,(n,1))
        variance = np.zeros_like(sensor)
        frames = []
        for t,tcp in enumerate(paths):
            pos,radius,_ = self.model.predict(state)
            step = tcp-before
            held = self.offset is not None and (grip<=0 or t==0)
            if held:
                pos[:,i] = tcp+self.offset
                radius[:,i] = .001+np.linalg.norm(step-velocity,axis=1)*.12
                if contact is not None and (t==0 or len(contact)==3):
                    if len(contact)==3:
                        residual,force = contact[0][t],contact[1][t]
                        if t==0:
                            cost += .015*contact[2]
                    else:
                        residual,force = contact
                    pos[:,i,2] += residual
                    radius[:,i] += abs(residual)
                    cost += 2*np.maximum(0.,-residual)+.0005*np.maximum(0.,8.-force)
                # Inertial load proxy penalizes abrupt reversals with a payload.
                load = np.linalg.norm(step-velocity,axis=1)
                effort = np.clip(15/max(robot["grip_force"],1.),1.,3.)
                cost += effort*(.32*load+7*np.maximum(0.,load-.004))
            variance += radius**2
            scales = np.full(len(self.state),self.model.scales[t])
            if held:
                scales[i] = 1.
            uncertainty = np.sqrt(sensor+variance*scales**2)
            center = pos[:,i] if held else tcp
            bottom = center[:,2]-(state[:,i,7] if held else .035)
            gap = np.linalg.norm(center[:,None,:2]-pos[:,others,:2],axis=2)
            gap -= state[:,others,6]+(.048 if held else .038)
            inflated = uncertainty[:,others]+uncertainty[:,i,None]
            low = bottom[:,None]<pos[:,others,2]+state[:,others,7]+inflated
            margin = gap-inflated
            unsafe |= np.any(low & (margin<0),axis=1)
            cost += np.sum(low*np.maximum(0,.035-margin),axis=1)*1.5
            state[:,:,3:6] = (pos-state[:,:,:3])/DT
            state[:,:,:3] = pos
            if t==0:
                first = state.copy()
            frames.append(np.concatenate([pos,uncertainty[...,None]],axis=2))
            before,velocity = tcp,step
        return cost,unsafe,first,np.asarray(frames)
