"""Development-only paired placement sweep on stream 508."""
from pathlib import Path
import sys
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import run_v45 as runner
from jepa_lab import v45


def main(suite,task):
    control = v45.Precision.control
    run = runner.run
    def trial(*args):
        assert args[5]==runner.DEV
        def modified(self,p,frames,dual):
            phase,age = self.phase,self.age
            a = control(self,p,frames,dual)
            if phase=="place":
                if task==5 and age>=24:
                    a[0] += bias-.04
                elif task!=5:
                    a[2] = max(-speed,a[2])
                    a[1] += bias+.08
            return np.clip(a,-1.,1.)
        v45.Precision.control = modified
        for i,(bias,speed) in enumerate((b,.045) for b in (-.14,-.08,-.04,0.,.04,.08,.14)):
            key = args[13]
            runner.random.seed(key)
            runner.np.random.seed(key)
            runner.torch.manual_seed(key)
            env,_,_ = runner.scene(suite,task)
            try:
                row = run(env,*args[1:])
            finally:
                env.close()
            if i==0:
                start = row["settled"],row["rgb"]
            assert start==(row["settled"],row["rgb"])
            print("trial",task,bias,speed,row["steps"],row["success"],sum(row["post"]),row["stable"])
        return row
    runner.run = trial
    sys.argv = [sys.argv[0],"dev","--suites",suite]
    runner.main((task,))


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]))
