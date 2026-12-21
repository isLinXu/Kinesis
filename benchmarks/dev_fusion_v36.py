"""Offline diagnostics on the existing development start only."""
import sys
from benchmarks.paired_v36 import old,base,torch,cv2,np,random


@torch.no_grad()
def main():
    old.spatial_v34.register = old.v34.register = old.safe_register
    cv2.setNumThreads(1)
    lab = base.Lab()
    visual = base.VisualGate(lab,base.load(2,lab))
    grounder = base.Grounder()
    bank = base.unpack(torch.load(old.BANK,weights_only=True))
    model = old.Predictor(old.MODEL)
    start = old.DEV
    cls = old.LearnedServo
    if sys.argv[1]=="fusion":
        from jepa_lab.fusion_v36 import FusionServo
        cls = FusionServo
    for arg in sys.argv[2:]:
        suite,tid = arg.split(":")
        suite = "libero_"+suite
        random.seed(36000+start)
        np.random.seed(36000+start)
        torch.manual_seed(36000+start)
        env,states,language = old.scene(suite,int(tid))
        try:
            env.seed(36000+start)
            env.reset()
            env.set_init_state(states[start])
            obs = old.settle(env)
            ctrl = cls(bank,language,"full",visual,grounder,model)
            ctrl.start_views(base.views(env,"full",None))
            goals = old._parse_bddl_subgoals(env)
            print("DEV",arg,language,ctrl.names)
            for j,pose in enumerate(ctrl.initial):
                print("PLAN",j,*[pose[k].round(3) for k in ("center","grasp","dest")])
            for tick in range(10,old.horizon(suite)):
                p = old.extract_proprio9(obs)
                phase,j = ctrl.phase,ctrl.slot
                dual = ((old.image(env,size=128),old.image(env,"robot0_eye_in_hand",128))
                        if ctrl.need_gate() else None)
                act = ctrl.control(p,base.views(env,"full",None) if ctrl.needs_views() else None,dual)
                obs,_,done,_ = env.step(act)
                success = bool(env.check_success())
                if (phase,j)!=(ctrl.phase,ctrl.slot) or success:
                    current = old.geometry(env,goals[j])
                    print("TRACE",tick,j,phase,ctrl.phase,p[:3].round(3),round(float(abs(p[7]-p[8])),3),
                          current["center"].round(3),ctrl.pose["grasp"].round(3))
                if done or success or ctrl.phase=="done":
                    break
            print("RESULT",arg,success,ctrl.counts)
        finally:
            env.close()


if __name__=="__main__":
    main()
