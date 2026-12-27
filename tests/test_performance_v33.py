"""V3.3 formula, sample eligibility, and preserved original inputs."""
import gzip
import json
import math
import unittest
from pathlib import Path
from performance_v33 import upgrade_analysis, public_score, VERSION, _measure
from site_catalog import ROOT, REVIEW, score_index, detail

class V33Tests(unittest.TestCase):
    def load(self, key):
        with gzip.open(REVIEW/(key+'.gz'),'rt') as f:
            return json.load(f)
    def test_cases_match_frozen_research(self):
        for key, expected in [
            ('1696653199030103244',(4.562,8.862)),
            ('tengse13_offline_29',(4.248,4.346)),
        ]:
            raw=self.load(key)
            before=json.dumps(raw,sort_keys=True)
            result=upgrade_analysis(raw)
            self.assertEqual(result['score_version'],VERSION)
            self.assertEqual(before,json.dumps(raw,sort_keys=True))
            self.assertEqual(result['audit'],raw['audit'])
            self.assertEqual(result['positions'],raw['positions'])
            for s,e in zip(result['players'],expected):
                self.assertAlmostEqual(s['rawscore'],e,places=3)
            self.assertIs(upgrade_analysis(result),result)
    def test_pair_and_pass(self):
        raw=self.load('cup2026-pair-04')
        new=upgrade_analysis(raw)
        self.assertEqual(len(new['players']),4)
        self.assertEqual(sum(p['n'] for p in new['players']),len(raw['audit'])-1)
        self.assertEqual([p['n'] for p in new['players']],[p['n'] for p in raw['players']])
        self.assertEqual(new['audit'],raw['audit'])
        self.assertTrue(all(s['rawscore']<=r['rawscore'] for s,r in zip(new['players'],raw['players'])))
    def test_defensive_floor_is_never_a_reward(self):
        r=[dict(i=1,c='B',B=2.,L=4.,sw=1.,ac32=4.),
           dict(i=2,c='B',B=2.,L=0.,sw=.1,ac32=0.)]
        p=[dict(wr=.5),dict(wr=.01),dict(wr=.01)]
        old,new,E,T=_measure(r,p)
        # Raising the weight of the harmless trailing move would lower E,
        # so guarded V3.3 retains the original E.
        base=(4*1)/(1+.1)
        self.assertAlmostEqual(E,base)
        self.assertTrue(0<new<=10)
    def test_catalog_and_detail_agree(self):
        cat=json.load(gzip.open(ROOT/'frontend/catalog.json.gz'))
        self.assertEqual(cat['scoreVersion'],VERSION)
        for g in cat['games'].values():
            if g.get('score') and g['score']['analysis']=='1696653199030103244':
                result=detail(g)
                self.assertEqual(result['params']['version'],VERSION)
                self.assertIn('"score_version": "V3.3"',result['board'])
                self.assertAlmostEqual(g['score']['players']['王福臣']['score'],4.562,places=3)
                return
        self.fail('Expected regression game missing')
