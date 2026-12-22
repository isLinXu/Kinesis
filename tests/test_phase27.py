import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from rua.passive_capture import synchronize,record
from rua.sensor_adapter import fit,route

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase27"
OLD = DATA.parent/"phase26"
VISION = unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV")
ML = unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("torch","scipy")),"ML")


class Phase27(unittest.TestCase):
    def test_release(self):
        from benchmarks.check_phase27 import check
        check(DATA)

    def test_clock_precision(self):
        epoch = 1700000000000000000
        ts = [10000000*i for i in range(6)]
        mapped,stats = synchronize(ts,[(t,epoch+t+t//10000) for t in ts])
        np.testing.assert_array_equal(mapped-epoch,[t+t//10000 for t in ts])
        self.assertAlmostEqual(stats["ppm"],100,places=4)

    def test_bad_clock(self):
        anchors = [(i*10000000,i*10000000) for i in range(5)]
        for times,pairs in [([1],anchors[:3]),([2,1],anchors),([50000000],anchors),
                            ([1],[(t,h*2) for t,h in anchors]),
                            ([1],anchors[:2]+[(20000000,22000000)]+anchors[3:])]:
            with self.assertRaises(ValueError):
                synchronize(times,pairs)

    @VISION
    def test_replay(self):
        from benchmarks.capture_phase27 import packets
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"sample.npz"
            meta = record(map(json.dumps,packets()),path)
            self.assertEqual(meta["matched"],108)
            with np.load(path) as a:
                self.assertTrue(np.all(a["host_ns"][:,:3]<=a["host_ns"][:,3:]))
                np.testing.assert_array_equal(a["depth_seq"],a["action_seq"])
            with self.assertRaises(FileExistsError):
                record(map(json.dumps,packets()),path)
            self.assertEqual(list(Path(d).iterdir()),[path])

    @VISION
    def test_bad_packet(self):
        from benchmarks.capture_phase27 import packets
        for fault in ("image","duplicate","action","calibration"):
            data = list(packets(20))
            if fault=="duplicate":
                data.append(data[-1])
            if fault=="image":
                next(r for r in data if r.get("stream")=="depth" and r.get("seq")==4)["value"] = "AAAA"
            if fault=="action":
                data[-1]["value"] = [np.nan]*7
            if fault=="calibration":
                data[0]["K"][0][0] = 0
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaises(ValueError):
                    record(map(json.dumps,data),Path(d)/"bad.npz")
                self.assertFalse(list(Path(d).iterdir()))

    def test_separate_calibration(self):
        a = np.tile([.2,.1,.3,.4,1.],(400,1))
        a[:,4] = np.linspace(1,4,400)
        b = a.copy()
        b[:,1] = 2
        spec = fit(a,b)
        value,radius = route(spec,a[:,:4],a[:,4])
        np.testing.assert_allclose(value,.1)
        self.assertGreater(radius.mean(),1.)
        with self.assertRaises(ValueError):
            fit(a[:10],b)

    @ML
    def test_sensor_inference(self):
        import torch
        from rua.sensor_adapter import estimate
        from rua.ray_depth import RayDepth
        net = RayDepth()
        net.load_state_dict(torch.load(OLD/"rays.pt",weights_only=True))
        spec = json.loads((DATA/"sensor.json").read_text())["static"]["adapter"]
        rgb = np.zeros((12,12,3),"u1")
        z = np.ones((12,12),"f")
        p,r,ok = estimate(net,spec,rgb,z,[[5,6]])
        self.assertTrue(ok[0] and r[0]>0)
        z[6,5] = 10
        np.testing.assert_allclose(estimate(net,spec,rgb,z,[[5,6]])[0],p)
        z.fill(0)
        p,r,ok = estimate(net,spec,rgb,z,[[5,6]])
        self.assertFalse(ok[0])
        self.assertTrue(np.isnan(p[0]) and np.isinf(r[0]))

    @ML
    def test_decode(self):
        import torch
        from rua.calibrated_decoder import load
        decoder = load(OLD/"decoder.pt",DATA/"adapters.json")
        for name in decoder.names:
            motion,native = decoder.predict(name,torch.zeros(2,944))
            self.assertEqual(motion.shape,(2,6))
            self.assertEqual(native.shape,(2,7))
            self.assertTrue(np.isfinite(native).all())
        for name,x in [("other",torch.zeros(2,944)),(name,torch.full((2,944),float("inf")))]:
            with self.assertRaises(ValueError):
                decoder.predict(name,x)
        with self.assertRaisesRegex(ValueError,"backbone"):
            load(DATA/"push.pt",DATA/"adapters.json")

    @ML
    def test_waypoints(self):
        import torch
        from rua.neural_push import policy,waypoints
        net = policy()
        net.load_state_dict(torch.load(DATA/"push.pt",weights_only=True))
        b = np.zeros((2,2))
        g = np.array([[.1,0],[0,-.15]])
        h = np.array([.02,.03])
        p = waypoints(net,b,g,h)
        self.assertLess(p[0,0,0],-.07)
        self.assertGreater(p[1,0,1],.07)
        with self.assertRaises(ValueError):
            waypoints(net,b,g*10,h)
        with self.assertRaises(ValueError):
            waypoints(net,b,g,np.array([np.nan,.02]))
