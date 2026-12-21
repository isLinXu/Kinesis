"""Language-indexed RGB pose estimation. All labels and camera parameters are training-only."""
import cv2
import numpy as np
from .protocol_v34 import SIZE


def project(x,camera):
    xyz = (x-camera["origin"])@camera["rot"]
    return (SIZE-1)/2+camera["f"]*xyz[...,:2]/xyz[...,2:]


def unproject(uv,height,camera):
    ray = camera["rot"]@np.r_[(uv-(SIZE-1)/2)/camera["f"],1.]
    return camera["origin"]+ray*((height-camera["origin"][2])/ray[2])


def keypoints(center,rot):
    """Three orthogonal object-frame landmarks, 35 mm from the body origin."""
    return center + .035*rot.T


def frame(axes):
    u,_,v = np.linalg.svd(axes)
    return u@np.diag([1.,1.,np.linalg.det(u@v)])@v


def crop(rgb,uv):
    patch = cv2.getRectSubPix(rgb,(72,72),tuple(map(float,uv)))
    return cv2.resize(patch,(24,24),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()/255


def fit_kernel(x,y,uv):
    x = np.stack(x)
    mean = x.mean(0)
    x -= mean
    scale = max(float(np.mean((x*x).sum(1))),1e-4)
    dot = x@x.T
    norm = np.diag(dot)
    kernel = np.exp((2*dot-norm[:,None]-norm[None,:])/(3*scale))
    offset = y.mean(0)
    coef = np.linalg.solve(kernel+.012*np.eye(len(x)),y-offset)
    return dict(uv=uv,x=x,mean=mean,scale=scale,offset=offset,coef=coef)


def regress(rgb,model):
    query = crop(rgb,model["uv"])-model["mean"]
    sq = ((query-model["x"])**2).sum(1)
    return model["offset"]+np.exp(-sq/(3*model["scale"]))@model["coef"]


def fit_slot(rows,camera):
    labels = [r["label"] for r in rows]
    centers = np.stack([s["center"] for s in labels])
    uv = project(centers.mean(0),camera)
    y = np.stack([np.r_[s["center"],s["grasp"],keypoints(s["center"],s["rot"]).ravel()]
                  for s in labels])
    return fit_kernel([crop(r["rgb"].numpy(),uv) for r in rows],y,uv)


def fit_anchor(rows,camera,field,offset=0.):
    xyz = np.stack([r["label"][field] for r in rows])+[0.,0.,offset]
    uv = project(xyz,camera)
    patches = np.stack([cv2.getRectSubPix(r["rgb"].numpy(),(25,25),tuple(map(float,v)))
                        for r,v in zip(rows,uv)])
    return dict(xyz=xyz,uv=uv,patches=patches,offset=offset)


def fit_source(rows,camera):
    # Avoid projecting an occluded origin onto a distractor. Fit the most
    # repeatable vertical landmark with a split internal to the training data.
    def error(offset):
        anchor = fit_anchor(rows[1::2],camera,"center",offset)
        return sum(np.linalg.norm(register(r["rgb"].numpy(),anchor,camera)[0]-r["label"]["center"])
                   for r in rows[::2])
    best = min((0.,.015,.03,.04,.05,.06,-.015),key=error)
    return fit_anchor(rows,camera,"center",best)


def register(rgb,anchor,camera):
    """Subpixel RGB registration with a learned support-height prior."""
    uv = anchor["uv"]
    lo = np.maximum(np.floor(uv.min(0)).astype(int)-20,0)
    hi = np.minimum(np.ceil(uv.max(0)).astype(int)+21,SIZE)
    search = rgb[lo[1]:hi[1],lo[0]:hi[0]]
    votes = []
    for template in anchor["patches"]:
        scores = cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
        _,score,_,peak = cv2.minMaxLoc(scores)
        x,y = peak
        def refine(line,i):
            if i==0 or i==len(line)-1:
                return 0.
            a,b,c = map(float,line[i-1:i+2])
            return .5*(a-c)/(a-2*b+c) if a-2*b+c < -1e-6 else 0.
        votes.append((score,lo+12+peak+[refine(scores[y],x),refine(scores[:,x],y)]))
    best = sorted(votes,key=lambda v:-v[0])[:5]
    pixel = np.median([v[1] for v in best],axis=0)
    world = unproject(pixel,anchor["xyz"][:,2].mean(),camera)
    return world-[0.,0.,anchor["offset"]],best[0][0]


def predict(rgb,slot,camera,mode="fine"):
    dynamic = mode=="dynamic"
    y = regress(rgb,slot["dynamic" if dynamic else "static"])
    center,grasp = y[:3],y[3:6]
    rot = frame((y[6:].reshape(3,3)-center).T)
    dest = slot["destination"]["xyz"].mean(0)
    if mode=="coarse":
        center = slot["source"]["xyz"].mean(0)-[0.,0.,slot["source"]["offset"]]
        grasp = center+slot["grasp_offset"]
        rot = slot["rot"]
    elif not dynamic:
        anchor,score = register(rgb,slot["source"],camera)
        if score>.72:
            delta = anchor-center
            center = anchor
            grasp = grasp+delta
        dest,_ = register(rgb,slot["destination"],camera)
    if slot["drawer"]:
        dest = slot["destination"]["xyz"].mean(0)
    return dict(center=center,grasp=grasp,rot=rot,dest=dest,drawer=slot["drawer"],
                points=keypoints(center,rot))


def errors(pred,true):
    points = keypoints(true["center"],true["rot"])
    cos = (np.trace(pred["rot"].T@true["rot"])-1)*.5
    metrics = {k+"_mm":float(np.linalg.norm(pred[k]-true[k])*1000) for k in ("center","grasp","dest")}
    metrics.update(angle_deg=float(np.degrees(np.arccos(np.clip(cos,-1.,1.)))),
                   landmarks_mm=float(np.linalg.norm(pred["points"]-points,axis=1).mean()*1000))
    return metrics
