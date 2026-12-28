"""The curated life/death pilot is independent of personal drill banks."""
import gzip,json,re,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class LifeDeathPilotTests(unittest.TestCase):
    def test_public_pilot_source_and_evidence(self):
        page=(ROOT/'frontend/life-death.html').read_text()
        data=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',page,re.S)[1])
        games=json.load(gzip.open(ROOT/'frontend/catalog.json.gz'))['games']
        qs=data['questions']
        self.assertEqual(len(qs),30)
        self.assertEqual(len({q['game'] for q in qs}),30)
        self.assertEqual(data['storageKey'],'dingbang-life-death-v1')
        self.assertEqual(sum(data['counts'].values()),30)
        for q in qs:
            g=games[q['game']]
            self.assertTrue(g['score'])
            self.assertIn(q['player'],(g['p'],g['q']))
            self.assertLessEqual(q['n'],g['score']['moves'])
            self.assertTrue(q['corroborated'])
            self.assertGreaterEqual(q['ownershipDelta'],.55)
            self.assertEqual(len(q['target']),q['targetSize'])
            for m,f in [('pv','pvFrames'),('alternative','alternativeFrames'),('actual','actualFrames')]:
                self.assertEqual(len(q[m]),len(q[f]))
            self.assertEqual(q['pv'][0],q['best'])
            self.assertEqual(q['alternative'][0],q['wrong'])
            self.assertEqual(q['actual'][0],q['actualMove'])
if __name__=='__main__':unittest.main()
