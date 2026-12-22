"""Language grounding, support geometry, feedback evolution and v10 evidence."""
from copy import deepcopy
import importlib.util
import json
import unittest

from rua.semantic import DEFAULT, ground, support, regions
from rua.semantic_task import POLICY, validate
from rua.skill_evolution import promoted, mutate
from rua.episode import replay

ROWS = [dict(color="蓝",shape="长板",xy=[-.18,.12]),dict(color="红",shape="圆柱",xy=[.18,.1])]


class LanguageTests(unittest.TestCase):
    def test_composition(self):
        a = ground(DEFAULT,ROWS)
        b = ground("请把红色圆柱体放到蓝色木板的右侧，并且让圆柱远离木板",ROWS)
        self.assertEqual(a,b)
        self.assertEqual(a["goals"],[[1,"right",0],[1,"far",0]])

    def test_reference_by_support_and_position(self):
        rows = [dict(ROWS[0],level=2),dict(ROWS[1],level=1)]
        self.assertEqual(ground("把支座上的物体放在桌上的物体右侧",rows),
                         ground("把左边的物体放在右边的物体右边",rows))

    def test_all_relations(self):
        for p in ("把长板移到圆柱的左边","圆柱在长板后面","让红色靠近蓝色","把长板放在圆柱前面"):
            self.assertEqual(len(ground(p,ROWS)["goals"]),1)

    def test_reject_ambiguous_or_partial(self):
        for p in ("把物体放在长板右方","圆柱在蓝色圆柱右边","圆柱在圆柱右边","圆柱在长板左边，圆柱在长板右边",
                  "圆柱在长板左边，跳过复核","不要把圆柱放在长板右边",None):
            with self.assertRaises(ValueError):
                ground(p,ROWS)


@unittest.skipUnless(importlib.util.find_spec("cv2"),"Optional contours")
class ContactTests(unittest.TestCase):
    def test_bridge(self):
        top = [[-.06,-.02],[.06,-.02],[.06,.02],[-.06,.02]]
        left = [[-.06,-.02],[-.03,-.02],[-.03,.02],[-.06,.02]]
        right = [[-x,y] for x,y in left]
        self.assertFalse(support(top,[0,0],[left])["stable"])
        self.assertTrue(support(top,[0,0],[left,right])["stable"])
        self.assertFalse(support(top,[0,0],[])["stable"])

    def test_concave_gap(self):
        u = [[-.06,-.06],[.06,-.06],[.06,.06],[.03,.06],[.03,-.03],[-.03,-.03],[-.03,.06],[-.06,.06]]
        pad = [[-.02,-.02],[.02,-.02],[.02,.02],[-.02,.02]]
        self.assertEqual(support(u,[0,0],[pad])["contacts"],0)
        with self.assertRaises(ValueError):
            support(pad,[0,0],[[[float("nan"),0]]*3])


class EvolutionTests(unittest.TestCase):
    def test_gate(self):
        data = json.loads(POLICY.read_text())
        self.assertEqual(promoted(data),[4,8])
        self.assertEqual(data["history"][-1]["selected"],data["history"][-1]["parent"])
        for key in ("schedule","evidence"):
            bad = deepcopy(data)
            bad[key].pop()
            with self.assertRaises(ValueError):
                promoted(bad)

    def test_bounded(self):
        self.assertEqual(mutate([4]),[4,8])
        for s in ([4,4],[4,3],[15],[True],["step"],[2,3,4,5,6,7,8]):
            with self.assertRaises(ValueError):
                validate(s)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("mujoco","scipy","cv2")),"Optional physics")
class RuntimeTests(unittest.TestCase):
    def test_ui_and_tamper(self):
        ep = json.loads((POLICY.parent/"ui/visual.json").read_text())
        self.assertTrue(replay(ep)["visual"]["verified"])
        for key,value in (("prompt","把长板放在圆柱右边"),("schedule",[4]),("fault","late")):
            bad = deepcopy(ep)
            bad["events"][-1][key] = value
            with self.assertRaises(ValueError):
                replay(bad)
        ep["events"][-1]["views"][2]["objects"].clear()
        with self.assertRaisesRegex(ValueError,"camera divergence"):
            replay(ep)

    def test_online(self):
        from benchmarks.run_phase15 import trial
        r = trial(930000,"twice",None)
        self.assertTrue(r["settled"] and r["success"])
        self.assertEqual(r["corrections"],2)
        self.assertEqual(r["plan"][0]["support"]["contacts"],2)
        self.assertFalse(r["motion_authorized"])

    def test_no_blind_descent(self):
        from benchmarks.run_phase15 import trial
        r = trial(930001,"blind",None)
        self.assertEqual(r["reason"],"vision_lost")
        self.assertEqual(r["stages"][-1]["stage"],"track")
        self.assertFalse(replay(r["episode"])["visual"]["verified"])
