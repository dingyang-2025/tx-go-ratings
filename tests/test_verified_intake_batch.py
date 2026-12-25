import gzip,json,unittest
from site_catalog import ROOT,detail
from submission_inbox import can_submit,_sgf_key

class VerifiedIntakeBatch(unittest.TestCase):
 def test_63_verified_records_are_replayable_and_scored(self):
  games=json.load(gzip.open(ROOT/"frontend/catalog.json.gz"))["games"]
  ids=['legacy-3d92f12666145186-2841', 'legacy-3d92f12666145186-2758', 'legacy-3d92f12666145186-2612', 'legacy-3d92f12666145186-1397', 'legacy-3d92f12666145186-1408', 'legacy-3d92f12666145186-1423', 'legacy-3d92f12666145186-1436', 'legacy-3d92f12666145186-1504', 'legacy-3d92f12666145186-1514', 'legacy-3d92f12666145186-2745', 'legacy-3d92f12666145186-1541', 'legacy-3d92f12666145186-1560', 'legacy-3d92f12666145186-1577', 'legacy-3d92f12666145186-1588', 'legacy-3d92f12666145186-1598', 'legacy-3d92f12666145186-2750', 'legacy-3d92f12666145186-1613', 'legacy-3d92f12666145186-2739', 'legacy-3d92f12666145186-1648', 'legacy-3d92f12666145186-1730', 'legacy-3d92f12666145186-1744', 'legacy-3d92f12666145186-1761', 'legacy-3d92f12666145186-1773', 'legacy-3d92f12666145186-2727', 'legacy-3d92f12666145186-1791', 'legacy-3d92f12666145186-1805', 'legacy-3d92f12666145186-1834', 'legacy-3d92f12666145186-2724', 'legacy-3d92f12666145186-1848', 'legacy-3d92f12666145186-2726', 'legacy-3d92f12666145186-2677', 'legacy-3d92f12666145186-2711', 'legacy-3d92f12666145186-2705', 'legacy-3d92f12666145186-2662', 'legacy-3d92f12666145186-1689', 'legacy-3d92f12666145186-2717', 'legacy-3d92f12666145186-1821', 'legacy-3d92f12666145186-1928', 'legacy-3d92f12666145186-2165', 'legacy-3d92f12666145186-2967', 'legacy-3d92f12666145186-2947', 'legacy-3d92f12666145186-2801', 'legacy-3d92f12666145186-2761', 'legacy-3d92f12666145186-2756', 'legacy-3d92f12666145186-2752', 'legacy-3d92f12666145186-2738', 'legacy-3d92f12666145186-2734', 'legacy-3d92f12666145186-2729', 'legacy-3d92f12666145186-2707', 'legacy-3d92f12666145186-2698', 'legacy-3d92f12666145186-2598', 'legacy-3d92f12666145186-2633', 'legacy-3d92f12666145186-2477', 'legacy-3d92f12666145186-2675', 'legacy-3d92f12666145186-2650', 'legacy-3d92f12666145186-2654', 'legacy-3d92f12666145186-2639', 'legacy-3d92f12666145186-2749', 'legacy-3d92f12666145186-75', 'legacy-3d92f12666145186-1415', 'legacy-3d92f12666145186-2731', 'legacy-3d92f12666145186-2744', 'legacy-3d92f12666145186-2722']
  self.assertEqual(len(set(ids)),63)
  for gid in ids:
   g=games[gid]
   self.assertTrue(g.get("record"))
   self.assertFalse(can_submit(g))
   self.assertTrue(g.get("score"))
   self.assertIsNone(detail(g)["issue"])
   self.assertTrue(_sgf_key(detail(g)["sgf"]))
  self.assertEqual(sum(bool(g.get("record")) for g in games.values()),802)
  self.assertEqual(sum(bool(g.get("score")) for g in games.values()),802)
