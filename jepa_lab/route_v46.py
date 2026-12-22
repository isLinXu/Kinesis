"""Global Cartesian roadmap for a held or pushed mug in a fixed-yaw cavity."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from .collision_v45 import door,HINGE,WALLS


def hits(starts,ends,centres,half):
    """Continuous slab test for a batch of segments against expanded boxes."""
    delta = (ends-starts)[:,None,:]
    offset = centres-starts[:,None,:]
    fixed = abs(delta)<1e-10
    scale = np.where(fixed,1.,delta)
    a,b = (offset-half)/scale,(offset+half)/scale
    near = np.where(fixed,-np.inf,np.minimum(a,b)).max(2)
    far = np.where(fixed,np.inf,np.maximum(a,b)).min(2)
    miss = (fixed & (abs(offset)>half)).any(2)
    return ((np.maximum(near,0)<=np.minimum(far,1)) & ~miss).any(1)


def door_hit(a,b,extent,theta):
    r = door(theta)
    return hits((a-HINGE)@r.T,(b-HINGE)@r.T,np.array([[.1295,-.013,0.]]),
                np.array([[.1295,.012,.0925]])+abs(r)@extent)


class Roadmap:
    def __init__(self,rotation,handle,pushing):
        self.angle = float(np.clip(np.arctan2(*(handle-HINGE)[1::-1])+.08,-2.094,0.))
        self.mug = np.array([.038,.038,.046])+.014*abs(rotation[:,1])
        self.shapes = [(np.zeros(3),self.mug),
                       (np.array([0.,-.075 if pushing else -.035,.005 if pushing else .021]),
                        np.array([.042,.017,.024]))]

    def collisions(self,a,b):
        blocked = np.zeros(len(a),bool)
        for offset,extent in self.shapes:
            start,end = a+offset,b+offset
            blocked |= hits(start,end,WALLS[:,:3],WALLS[:,3:]+extent)
            blocked |= door_hit(start,end,extent,self.angle)
            blocked |= (np.minimum(start[:,2],end[:,2])-extent[2]<-.096)
        return blocked

    def closing(self,goals):
        # Sample the whole hinge arc after the gripper withdraws.
        return np.logical_or.reduce([door_hit(goals,goals,self.mug,t)
                                     for t in np.linspace(self.angle,0.,32)])

    def route(self,start):
        # Bidirectional edges across height/lateral layers also allow retreat.
        nodes = [start]
        for y in (-.36,-.27,-.195,-.15,-.092,-.055):
            for x in (-.14,-.08,-.04,0.,.07):
                for z in (-.012,.004,.021,.078):
                    nodes.append([x,y,z])
        goals = np.array([[x,y,0.] for x in (-.065,-.04,-.015) for y in (-.019,.005,.016)])
        nodes = np.vstack([nodes,goals])
        free = ~self.collisions(nodes,nodes)
        free[-len(goals):] &= ~self.closing(goals)
        if not free[0] or not free[-len(goals):].any():
            return []
        i,j = np.triu_indices(len(nodes),1)
        distance = np.linalg.norm(nodes[i]-nodes[j],axis=1)
        keep = free[i]&free[j]&((distance<.19)|(i==0))
        i,j,distance = i[keep],j[keep],distance[keep]
        valid = ~self.collisions(nodes[i],nodes[j])
        graph = csr_matrix((distance[valid]+.008,(i[valid],j[valid])),shape=(len(nodes),len(nodes)))
        cost,prev = dijkstra(graph,directed=False,indices=0,return_predecessors=True)
        target = np.array([-.04,.005,0.])
        penalty = np.linalg.norm(goals-target,axis=1)
        k = len(nodes)-len(goals)+np.argmin(cost[-len(goals):]+penalty)
        if not np.isfinite(cost[k]):
            return []
        path = []
        while k:
            path.append(nodes[k])
            k = prev[k]
        return path[::-1]
