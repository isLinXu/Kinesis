"""Ground controlled Chinese relations in RGB-D regions and check planar support."""
import itertools
import math
import re

import numpy as np

from .spatial import holds, SITES
from .stack_task import surfaces

COLORS = {"红":[228,69,85],"蓝":[71,137,239],"黄":[255,213,87],"绿":[53,218,164]}
WORDS = {"左":"left","右":"right","前":"front","后":"behind","靠近":"near","远离":"far"}
DEFAULT = "把圆柱放在长板右边，圆柱远离长板"


def regions(image,offset=0.):
    import cv2
    bgr,z,k = image
    rows = []
    for r in surfaces(image,offset,graph=True):
        mask = (np.abs(1-z-r["height"])<.002) & np.all(bgr[:,:,::-1]==r["rgb"],axis=2)
        contours,_ = cv2.findContours(mask.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours,key=cv2.contourArea)
        x,y,w,h = cv2.boundingRect(contour)
        if min(w,h)<9:
            continue
        depth = 1-r["height"]
        polygon = [[round(offset+(int(u)-k[0][2])*depth/k[0][0],5),
                    round((k[1][2]-int(v))*depth/k[1][1],5)] for u,v in contour[:,0]]
        fill = cv2.contourArea(contour)/((w-1)*(h-1))
        corners = len(cv2.approxPolyDP(contour,.025*cv2.arcLength(contour,True),True))
        shape = "长板" if max(w,h)>1.8*min(w,h) else "圆柱" if corners>=6 and .6<fill<.96 else "方块"
        color = next((c for c,rgb in COLORS.items() if math.dist(r["rgb"],rgb)<25),"")
        xy = [offset+(x+(w-1)/2-k[0][2])*depth/k[0][0],(k[1][2]-y-(h-1)/2)*depth/k[1][1]]
        r.update(shape=shape,color=color,polygon=polygon,xy=[round(t,5) for t in xy])
        rows.append(r)
    return rows


def support(polygon,center,bases):
    """Raster contact intersections at 1 mm. Static vertical gravity only."""
    import cv2
    origin = np.asarray(center,float)
    def mask(points):
        p = (np.asarray(points,float)-origin)*1000
        if p.ndim!=2 or p.shape[1]!=2 or not 3<=len(p)<=1024 or not np.isfinite(p).all() or abs(p).max()>512:
            raise ValueError("invalid footprint")
        return cv2.fillPoly(np.zeros((1025,1025),np.uint8),[np.int32(np.rint(p))+512],1)
    top = mask(polygon)
    contacts = np.zeros_like(top)
    areas = []
    for base in bases:
        patch = top & mask(base)
        area = int(patch.sum())
        if area>=16 and int((contacts & patch).sum())>=area*.5:
            raise ValueError("ambiguous support patches")
        areas.append(area)
        if area>=16:
            contacts |= patch
    pts = cv2.findNonZero(contacts)
    margin = -1. if pts is None else cv2.pointPolygonTest(cv2.convexHull(pts),(512.,512.),True)
    return dict(areas_mm2=areas,margin_mm=round(margin,2),stable=margin>=3,contacts=sum(a>=16 for a in areas))


def ground(prompt,rows):
    if not isinstance(prompt,str) or not 1<=len(prompt)<=120 or len(rows)!=2:
        raise ValueError("需要两件可见物体和一条简短指令")
    def resolve(noun):
        matches = []
        for i,row in enumerate(rows):
            color,shape = row["color"],row["shape"]
            names = [shape,"物体"]+(["木板","横板"] if shape=="长板" else ["圆柱体"] if shape=="圆柱" else [])
            if row.get("level")==2:
                names += ["架上的物体","支座上的物体","上层物体"]
            if row.get("level")==1:
                names += ["桌上的物体","桌面上的物体"]
            dx = row["xy"][0]-rows[1-i]["xy"][0]
            if abs(dx)>.04:
                side = "左" if dx<0 else "右"
                names += [side+"侧物体",side+"边的物体",side+"侧的物体"]
            if noun and (noun in names or (color and noun in [color+s+n for s in ("","色") for n in names+[""]])):
                matches.append(i)
        if len(matches)!=1:
            raise ValueError("描述无法唯一匹配可见物体")
        return matches[0]
    goals = []
    for clause in re.split("[，,；;](?:并且)?|并且",re.sub(r"\s+","",prompt).rstrip("。")):
        m = re.fullmatch(r"(?:请)?(?:把|将|让)?(.+?)(?:移到|放在|放到|在|移至)(.+?)(?:的)?([左右前后])(?:边|面|方|侧)?",clause)
        if m:
            a,b,rel = m.groups()
        else:
            m = re.fullmatch(r"(?:请)?(?:让)?(.+?)(靠近|远离)(.+)",clause)
            if not m:
                raise ValueError("无法解析完整指令，请使用“把圆柱放在长板右边”等表达")
            a,rel,b = m.groups()
        goals.append([resolve(a),WORDS[rel],resolve(b)])
    choices = []
    for pair in itertools.permutations(SITES,2):
        # Keep a full beam length clear of the exposed pedestals.
        if any(r["shape"]=="长板" and abs(p[0])<.2 and p[0]<0 for r,p in zip(rows,pair)):
            continue
        if all(holds(pair[i],rel,pair[j]) for i,rel,j in goals):
            cost = sum(math.dist(p,r["xy"]) for p,r in zip(pair,rows))
            choices.append((cost,pair))
    if not choices:
        raise ValueError("空间关系冲突或没有可用落点")
    return dict(goals=goals,sites=list(min(choices)[1]),labels=[r["color"]+r["shape"] for r in rows])
