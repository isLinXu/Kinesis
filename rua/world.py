"""One observation boundary for the tabletop twin, device feedback and model outputs."""
from copy import deepcopy
from dataclasses import dataclass
import time


@dataclass(frozen=True)
class WorldState:
    """Detached snapshot. The planner sees observations, never predictions as measurements."""
    episode_id: str
    sequence: int
    captured_at: float
    observation: dict
    devices: dict
    environment: dict
    sources: dict
    vision: dict
    prediction: dict

    @classmethod
    def capture(cls, runtime, sequence, observation=None, prediction=None):
        raw = observation if observation is not None else runtime.hardware.estimate(runtime.env.get_observation())
        obs = deepcopy(raw)
        arm = obs["robot"]
        source = arm["state_source"]
        driver = runtime.hardware.driver
        feedback_at = getattr(driver, "feedback_at", None) if source == "franka_feedback" else None
        now = time.monotonic()
        sources = {
            "arm_peer": getattr(driver, "peer_kind", "unknown" if driver else "simulation"),
            "arm": source, "objects": "simulation", "zones": "simulation",
            "held_object": "simulation", "obstacle": "simulation",
            "feedback_age_ms": None if feedback_at is None else round(1000*(now-feedback_at), 2),
        }
        sources["physics"] = getattr(runtime,"physics","tabletop")
        devices = {}
        for name in ("dexhand", "desktop_robot", "quadruped"):
            device = getattr(runtime, name)
            devices[name] = deepcopy(device.get_state())
            sources[name] = "device_adapter" if device.driver else "simulation"
        obstacle = runtime.agent._get_microduck_obstacle()
        if obstacle:
            devices["desktop_robot"]["safety_radius"] = obstacle["radius"]
        vision = deepcopy(runtime.models.vision_sync.snapshot())
        vision["table"] = runtime.table_vision.snapshot(now)
        scan = getattr(runtime, "last_scan", None)
        if scan and now-scan["received"] <= .25:
            vision["instances"] = deepcopy(scan)
        pair = vision.get("last_pair")
        if pair and (pair["seq"] > sequence or pair["source"] != source):
            vision.update(fresh=False, status="source_or_sequence_mismatch")
        return cls(runtime.episode.id, sequence, now, obs, devices,
                   deepcopy(runtime.terrain.snapshot()), sources, vision, deepcopy(prediction or {}))

    def metadata(self):
        return dict(schema=1, episode_id=self.episode_id, sequence=self.sequence,
                    captured_at=self.captured_at, sim_time=self.observation["sim_time"],
                    frame="table", units={"position": "m", "time": "s", "velocity": "m/s"},
                    sources=self.sources, vision=self.vision, prediction=self.prediction)

    def export(self):
        return deepcopy(dict(**self.metadata(), observation=self.observation,
                             devices=self.devices, environment=self.environment))

    def embodiment(self):
        """Backward-compatible Studio representation from this same sample."""
        return {**self.observation, **self.devices, "environment": self.environment}

    def trace(self):
        """Small provenance record, without images, calibration data or feature vectors."""
        pair = self.vision["last_pair"] or {}
        return dict(sequence=self.sequence, captured_at=self.captured_at,
                    sources=self.sources, environment=self.environment["active_env"],
                    **({"table": self.vision["table"]} if self.vision["table"]["enabled"] else {}),
                    vision_seq=pair.get("seq"), vision_fresh=self.vision["fresh"],
                    vision_age_ms=pair.get("age_ms"), prediction=self.prediction,
                    devices={k: {field: v[field] for field in
                                  ("driver", "connected", "pos", "yaw", "leg_joints", "head_joints", "body_roll", "body_pitch",
                                   "beak", "visible", "safety_radius", "gesture", "active_behavior", "estop")
                                  if field in v} for k, v in self.devices.items()})
