"""Synthetic clock replay through the same stdin protocol as hardware bridges."""
import base64
import json
from pathlib import Path
import sys
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.passive_capture import record,STREAMS


def packets(n=120):
    yield dict(source="synthetic",registered=True,camera="sim_rgbd",robot="sim_arm",
               action_convention="tool delta m rad, opening",state_convention="q rad",
               instruction="capture timing test",shape=[24,32],state_dim=7,action_dim=7,
               K=[[31,0,16],[0,31,12],[0,0,1]],depth_unit_m=.001,clock_id="monotonic-test")
    epoch = 1700000000000000000
    for i,key in enumerate(STREAMS):
        def stamp(t):
            return 100000000*(i+1)+t+(t*(i-2)*80)//1000000
        for j in range(6):
            t = (n+1)*30000000*j//5
            yield dict(stream=key,device_ns=stamp(t),host_ns=epoch+t+(j%2)*10000)
        for j in range(n):
            if key=="depth" and j%20==0:
                continue
            t = (j+1)*30000000+[0,2000000,4000000,9000000][i]
            if key=="rgb" and j%20==1:
                t -= 7000000
            if key in ("rgb","depth"):
                img = np.full((24,32,3),j%255,"u1") if key=="rgb" else np.full((24,32),1000+j,"u2")
                value = base64.b64encode(cv2.imencode(".png",img)[1]).decode()
            else:
                value = [j*.001]*7
            yield dict(stream=key,device_ns=stamp(t),seq=j,value=value)


def evaluate(path):
    report = record(map(json.dumps,packets()),path)
    with np.load(path,allow_pickle=False) as a:
        ids = a["action_seq"]
        if (not np.array_equal(ids,np.where(np.arange(120)%20>=2)[0])
                or not np.allclose(a["depth"][:,0,0],1+ids*.001)
                or any(not np.array_equal(a[k+"_seq"],ids) for k in STREAMS)):
            raise ValueError("capture misalignment")
    (path.parent/"capture.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    if sys.argv[1]=="--stream":
        for packet in packets():
            print(json.dumps(packet))
    else:
        evaluate(Path(sys.argv[1]))
