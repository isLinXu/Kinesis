"""Paired simulation outcomes. Never populated by a live robot or by the holdout set."""
import math

LOW, HIGH = .8, 3.5


class GraspMemory:
    def __init__(self, pairs=()):
        self.rows = {}
        for pair in pairs:
            self.add(**pair)

    def add(self, seed, width, low, high):
        if (type(seed) is not int or seed < 0 or seed in self.rows
                or type(width) not in (int, float) or not .018 < width < .065
                or low not in ("placed", "slip", "dropped", "miss", "table_collision")
                or high not in ("placed", "slip", "dropped", "miss", "table_collision")):
            raise ValueError("Invalid or repeated simulation pair")
        self.rows[seed] = dict(seed=seed, width=width, low=low, high=high)

    def learn(self, low, high):
        if (low["seed"] != high["seed"] or low["scene"] != high["scene"]
                or low["observation"] != high["observation"]
                or low["force_n"] != LOW or high["force_n"] != HIGH
                or any(r["source"] != "mujoco" or r["motion_authorized"] for r in (low, high))):
            raise ValueError("Need matched simulations")
        self.add(low["seed"], low["observation"]["size_m"][1], low["reason"], high["reason"])

    def recommend(self, width):
        if not math.isfinite(width):
            raise ValueError("Invalid width")
        nearby = sorted((abs(width-r["width"]), seed) for seed, r in self.rows.items()
                        if abs(width-r["width"]) <= .004)[:7]
        ids = [s for _, s in nearby]
        scores = {a: sum(self.rows[s][a] == "placed" for s in ids) for a in ("low", "high")}
        # Require replicated evidence. Never escalate on missed contact or collisions.
        improved = sum(self.rows[s]["low"] in ("slip", "dropped") and
                       self.rows[s]["high"] == "placed" for s in ids)
        use_high = (len(ids) >= 3 and scores["high"] > scores["low"] and improved >= 3
                    and all(self.rows[s]["low"] not in ("miss", "table_collision")
                            and self.rows[s]["high"] == "placed" for s in ids))
        return dict(force_n=HIGH if use_high else LOW, neighbors=ids, successes=scores,
                    recovered=improved, supported=len(ids) >= 3)

    def after_slip(self, force):
        slips = [r for r in self.rows.values() if r["low"] == "slip"]
        if force == LOW and len(slips) >= 3 and all(r["high"] == "placed" for r in slips):
            return HIGH
        return None

    def __call__(self, width):
        return self.recommend(width)["force_n"]
