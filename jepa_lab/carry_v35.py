"""Experimental carry-loss guard. No simulator or intervention interface."""
import numpy as np
from .placement_v35 import PlacementServo
from .spatial_v34 import project, register


class CarryServo(PlacementServo):
    def act(self,p,rgb=None,dual=None):
        width=abs(float(p[7]-p[8]))
        if self.phase=="carry" and len(self.initial)>1:
            if self.age==0:
                self.carry_width=width
                self.suspect=0
            # Gripper should be closed on a load through transport.
            changed=width<.005 or width-self.carry_width>.006
            self.suspect=self.suspect+1 if changed else 0
            if self.suspect>=2 and self.retry():
                self.loss_events=getattr(self,"loss_events",0)+1
                dual=None  # The carry gate cannot score a retry action.
                self.search_near=p[:3]-self.offset
        return super().act(p,rgb,dual)

    def relocalize(self,rgb):
        if getattr(self,"search_near",None) is None:
            return super().relocalize(rgb)
        slot=self.scene["slots"][self.slot]
        camera=self.scene["camera"]
        anchor=slot["source"]
        start=self.initial[self.slot]
        guess=self.search_near.copy()
        self.search_near=None
        guess[2]=start["center"][2]+anchor["offset"]
        # Cover the swept path around the last estimated object position.
        pixel=project(guess,camera)
        bounds=np.clip([pixel-20,pixel+20],14,241)
        window=dict(anchor,uv=np.vstack([anchor["uv"],bounds]))
        pos,score=register(rgb,window,camera)
        if (score<.60 or np.linalg.norm(pos[:2]-guess[:2])>.18 or
                np.linalg.norm(pos[:2]-start["dest"][:2])<.075):
            return super().relocalize(rgb)
        for k in ("center","grasp"):
            self.pose[k]=start[k]+(pos-start["center"])
        self.alignments+=1
