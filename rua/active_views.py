"""Two optional parallel RGB-D cameras, registered in the table frame."""
import math


def choose_camera(rows,tracks,tcp):
    missing = [i for i,r in enumerate(tracks.templates)
               if not any(math.dist(r["rgb"],x["rgb"])<42 and
                          x["support"]>=.78*r["support"] for x in rows)]
    if not missing:
        return None
    z = min(.8,tcp[2])
    def utility(offset):
        shadow = [(tcp[0]-offset*z)/(1-z),tcp[1]/(1-z)]
        return sum((2 if i==tracks.selected else 1)*min(.25,math.dist(shadow,tracks.last[i]["xy"]))
                   for i in missing if abs(tracks.last[i]["xy"][0]-offset)<.46)
    return max((-.14,.14),key=utility)


def fuse(primary,side,offset,templates):
    """Keep the stronger top surface only for unambiguous appearance matches."""
    if offset not in (-.14,.14):
        raise ValueError("Invalid camera")
    rows = list(primary)
    recovered = 0
    for t in templates:
        def candidates(source):
            return [r for r in source if math.dist(t["rgb"],r["rgb"])<42
                    and abs(t["height"]-r["height"])<.007]
        a,b = candidates(primary),candidates(side)
        if len(b)!=1 or len(a)>1 or b[0]["support"]<.78*t["support"]:
            continue
        r = dict(b[0],xy=[round(b[0]["xy"][0]+offset,5),b[0]["xy"][1]])
        if a:
            if a[0]["support"]>=.78*t["support"] or math.dist(a[0]["xy"],r["xy"])>.018:
                continue
            rows.remove(a[0])
        rows.append(r)
        recovered += 1
    return sorted(rows,key=lambda r:r["xy"][0]),recovered
