"""Offline fixture replay through the local DINOv2 and trained JEPA v2 checkpoint."""
import math
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from rua.embodiment import ActionCommand
from rua.real_models import RealModelHub
from rua.franka_kinematics import FrankaPandaKinematics
from rua.vision_sync import quaternion_xyzw


def main():
    torch.set_num_threads(1)
    hub = RealModelHub()
    hub.device = "cpu"
    for status in (hub.load_jepa_v2(str(ROOT / "jepa_lab/checkpoints/kinesis_jepa_v2.pt")),
                   hub.load_dinov2(), hub.load_grounding_dino()):
        assert status["status"] == "ready", status
    sync = hub.vision_sync
    kin = FrankaPandaKinematics()
    rotation = kin.forward_kinematics(kin.q)["tcp_rot"]
    print("FK quaternion", quaternion_xyzw(rotation))
    # Virtual replay clock isolates correctness from device load and compilation.
    with patch("time.monotonic") as clock:
        for seq in range(1, 5):
            at = 1 + seq * .04
            clock.return_value = at
            arm = dict(state_source="simulation", ee_pos=[seq*.001, .03, .25], gripper=.7)
            sync.record(seq, at, arm, rotation, ActionCommand(dx=.001))
            if seq in (1, 4):
                for cam in ("wrist", "exo"):
                    jpeg = (ROOT / f"benchmarks/fixtures/{cam}_optical_calm.jpg").read_bytes()
                    result = hub.encode_vision_jepa(cam, jpeg, sync=sync,
                                                   capture=sync.capture(at, "fixture", seq))
                    assert result["jepa_paired"] == (cam == "exo")
                assert math.isfinite(result["visual_surprise"])
                print(sync.snapshot(), result["visual_surprise"])
        assert sync.latest.info["steps"] == 3
        assert sync.latest.sample.proprio[0] == .004
        assert sync.latest.vector.shape == (896,)
        assert torch.isfinite(sync.latent).all()
        action = hub.predict_jepa_v2("pick up the mug")
        assert action["ok"] and action["chunk_steps"] == 16, action
        assert action["proprio_source"] == "simulation" and action["sync"]["seq"] == 4
        assert all(math.isfinite(x) for x in action["first_action_7d"])
        print("Motion probe", action)
        assert not hub.predict_jepa_v2("open", proprio_9d=[1, 2])["ok"]
        clock.return_value += 2
        assert not hub.predict_jepa_v2("open")["ok"]
    print("PASS: DINOv2 + v2 state fusion and multi-step rollout")


if __name__ == "__main__":
    main()
