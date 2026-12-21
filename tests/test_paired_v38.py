import unittest
from benchmarks.summarize_paired_v38 import ARMS, SUITES, STARTS, validate


class PairedV38Tests(unittest.TestCase):
    def test_pairing_and_outcomes(self):
        plan = dict(holdout={s:[] for s in SUITES},budgets={s:220 for s in SUITES})
        rows = [dict(task=f"{s}:{t}",instruction=f"{s} {t}",known=True,init=i,arm=a,
                     state=(s,t,i),settled=i,rgb=i,seed=100000*i+SUITES.index(s)*100+t,steps=172,trigger=None,forced=0,
                     success=True,stable=False,post=[True]*9+[False])
                for s in SUITES for t in range(10) for i in STARTS for a in ARMS]
        resets = {(r["task"],r["init"]):dict(sha=r["state"],seed=r["seed"],instruction=r["instruction"])
                  for r in rows}
        self.assertEqual(len(validate(rows,plan,resets)),80)
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            validate(rows[:-1],plan,resets)
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            validate(rows+rows[:1],plan,resets)
        for k,v in dict(rgb=2,state=2,settled=2,known=False,instruction="mismatch",
                        forced=8,trigger=15,post=[True]*10,steps=221,seed=100).items():
            with self.subTest(field=k), self.assertRaises(ValueError):
                validate(rows[:-1]+[dict(rows[-1],**{k:v})],plan,resets)

        # A shared wrong reset can pass pairwise equality but must fail the manifest check.
        for r in rows[-3:]:
            r["seed"] += 1
        with self.assertRaisesRegex(ValueError,"Invalid"):
            validate(rows,plan,resets)
