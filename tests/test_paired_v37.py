import unittest
from benchmarks.summarize_paired_v37 import ARMS, SUITES, STARTS, contrast, validate


class PairedV37Tests(unittest.TestCase):
    def test_pairing_and_outcomes(self):
        plan = dict(holdout={s:[] for s in SUITES},budgets={s:220 for s in SUITES})
        rows = [dict(task=f"{s}:{t}",instruction=f"{s} {t}",known=True,init=i,arm=a,
                     state=i,settled=i,rgb=i,seed=37000+i,steps=172,trigger=None,forced=0,
                     success=True,stable=False,post=[True]*9+[False])
                for s in SUITES for t in range(10) for i in STARTS for a in ARMS]
        self.assertEqual(len(validate(rows,plan)),80)
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            validate(rows[:-1],plan)
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            validate(rows+rows[:1],plan)
        for k,v in dict(rgb=2,state=2,settled=2,known=False,instruction="mismatch",
                        forced=8,trigger=15,post=[True]*10,steps=221,seed=100).items():
            with self.subTest(field=k), self.assertRaises(ValueError):
                validate(rows[:-1]+[dict(rows[-1],**{k:v})],plan)

    def test_clustered_differences(self):
        groups = {(task,i):{"full":{"stable":True},"fusion":{"stable":False}}
                  for task in range(2) for i in STARTS}
        self.assertEqual(contrast(groups,"fusion","stable"),
                         dict(gains=4,losses=0,pp=100.,task_flip_p=.5))
        for (_,i),g in groups.items():
            if i==40:
                g["full"],g["fusion"] = g["fusion"],g["full"]
        self.assertEqual(contrast(groups,"fusion","stable"),
                         dict(gains=2,losses=2,pp=0.,task_flip_p=1.))
