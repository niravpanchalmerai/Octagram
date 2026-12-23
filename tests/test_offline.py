import json,unittest
from pathlib import Path
from tools.check import validate,rows,codec
from tools.compare import score,wilson
from tools.estimate import calculate
ROOT=Path(__file__).resolve().parents[1]
class Kit(unittest.TestCase):
    def setUp(self):
        self.c=json.loads((ROOT/'configs/pilot.json').read_text())
        self.e=list(rows(ROOT/'examples/episodes.jsonl'))
        self.r=list(rows(ROOT/'examples/trials.jsonl'))
    def fail_check(self):
        with self.assertRaises(ValueError):validate(self.c,self.e)
    def test_expected(self):
        self.assertEqual(validate(self.c,self.e)['windows'],30)
    def test_nested_mask_error(self):
        self.c['relative_arm_names']+=self.e[0]['channels']['hands']['left']
        self.fail_check()
    def test_causality(self):
        self.e[0]['frames'][3]['times_us']['wrist'][1]+=10000
        self.fail_check()
    def test_duplicate_order(self):
        self.e[0]['channels']['arms']['left'][0]='left_arm_1'
        self.fail_check()
    def test_split(self):
        self.e[0]['group']=self.e[1]['group']
        self.fail_check()
    def test_skew(self):
        self.e[0]['frames'][0]['times_us']['wrist'][0]-=30000
        self.fail_check()
    def test_nonfinite(self):
        self.e[0]['frames'][0]['state'][2]=float('nan')
        self.fail_check()
    def test_override(self):
        self.e[0]['frames'][20]['bc_ok']=False
        self.assertEqual(validate(self.c,self.e)['windows'],20)
    def test_perturb_channels(self):
        for i in range(26):
            mask=[True]*14+[False]*12
            anchor=[.2]*26;target=[.2]*26;target[i]=.4
            y=codec(target,anchor,mask)
            self.assertEqual(y[i],.2 if i<14 else .4)
            self.assertEqual(codec(y,anchor,mask,True),target)
    def test_oracle(self):
        for n in (1,4,6,10):
            x0=-1.2;x1=0.27;x=x0
            for _ in range(n):x+=(x1-x0)/n
            self.assertAlmostEqual(x,x1)
    def test_incomplete_pair(self):
        with self.assertRaises(ValueError):score(self.r[:-1])
    def test_duplicate(self):
        with self.assertRaises(ValueError):score(self.r+self.r[:1])
    def test_intervention(self):
        self.r[0]['intervention']=True
        self.assertEqual(score(self.r[:2])['baseline']['successes'],0)
    def test_wilson(self):
        self.assertAlmostEqual(wilson(80,100)[0],.711,places=3)
    def test_estimate(self):
        d=calculate(json.loads((ROOT/'configs/capacity.json').read_text()))
        self.assertEqual(d['global_batch'],128)
        self.assertAlmostEqual(d['video_GB_per_recorded_hour'],10.8)
        self.assertAlmostEqual(d['usable_episodes_per_station_hour'],24)
