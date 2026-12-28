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
  self.assertEqual(sum(bool(g.get("record")) for g in games.values()),969)
  self.assertEqual(sum(bool(g.get("score")) for g in games.values()),969)

 def test_new_verified_batch_upload_closed(self):
  games=json.load(gzip.open(ROOT/"frontend/catalog.json.gz"))["games"]
  for gid in ['legacy-3d92f12666145186-1282', 'legacy-3d92f12666145186-1290', 'legacy-3d92f12666145186-1298', 'legacy-3d92f12666145186-1333', 'legacy-3d92f12666145186-1454', 'legacy-3d92f12666145186-1464', 'legacy-3d92f12666145186-1472', 'legacy-3d92f12666145186-1486', 'legacy-3d92f12666145186-1494', 'legacy-3d92f12666145186-1511', 'legacy-3d92f12666145186-1512', 'legacy-3d92f12666145186-1543', 'legacy-3d92f12666145186-1562', 'legacy-3d92f12666145186-1570', 'legacy-3d92f12666145186-1586', 'legacy-3d92f12666145186-1597', 'legacy-3d92f12666145186-1651', 'legacy-3d92f12666145186-1665', 'legacy-3d92f12666145186-1672', 'legacy-3d92f12666145186-1674', 'legacy-3d92f12666145186-1675', 'legacy-3d92f12666145186-1682', 'legacy-3d92f12666145186-1690', 'legacy-3d92f12666145186-1695', 'legacy-3d92f12666145186-1696', 'legacy-3d92f12666145186-1706', 'legacy-3d92f12666145186-1713', 'legacy-3d92f12666145186-1801', 'legacy-3d92f12666145186-1900', 'legacy-3d92f12666145186-1951', 'legacy-3d92f12666145186-2139', 'legacy-3d92f12666145186-2147', 'legacy-3d92f12666145186-2148', 'legacy-3d92f12666145186-2160', 'legacy-3d92f12666145186-2170', 'legacy-3d92f12666145186-2177', 'legacy-3d92f12666145186-2180', 'legacy-3d92f12666145186-2200', 'legacy-3d92f12666145186-2206', 'legacy-3d92f12666145186-2395', 'legacy-3d92f12666145186-2409', 'legacy-3d92f12666145186-2416', 'legacy-3d92f12666145186-2428', 'legacy-3d92f12666145186-2619', 'legacy-3d92f12666145186-2771']:
   g=games[gid];self.assertTrue(g.get("record"));self.assertFalse(can_submit(g));self.assertIsNone(detail(g)["issue"]);self.assertTrue(_sgf_key(detail(g)["sgf"]))
  for gid in ("legacy-3d92f12666145186-1951","legacy-3d92f12666145186-1298"):
   self.assertTrue(games[gid]["recordIncomplete"]);self.assertEqual(games[gid]["win"],"丁阳")

 def test_evening_intake_replay(self):
  games=json.load(gzip.open(ROOT/"frontend/catalog.json.gz"))["games"]
  for gid in ['legacy-3d92f12666145186-1499', 'legacy-3d92f12666145186-1539', 'legacy-3d92f12666145186-1572', 'legacy-3d92f12666145186-1587', 'legacy-3d92f12666145186-2599', 'legacy-3d92f12666145186-2618', 'legacy-3d92f12666145186-2627', 'legacy-3d92f12666145186-2712', 'legacy-3d92f12666145186-2913']:
   g=games[gid];self.assertTrue(g.get("record"));self.assertTrue(g.get("score"));self.assertFalse(can_submit(g));self.assertIsNone(detail(g)["issue"]);self.assertTrue(_sgf_key(detail(g)["sgf"]))

 def test_user_confirmed_evening_intake(self):
  games=json.load(gzip.open(ROOT/"frontend/catalog.json.gz"))["games"]
  for gid in ['legacy-3d92f12666145186-1520', 'legacy-3d92f12666145186-1527', 'legacy-3d92f12666145186-1561', 'legacy-3d92f12666145186-1602']:
   g=games[gid];self.assertTrue(g.get("record"));self.assertTrue(g.get("score"));self.assertFalse(can_submit(g));self.assertIsNone(detail(g)["issue"]);self.assertTrue(_sgf_key(detail(g)["sgf"]))

 def test_luo_1226_verified_batch_upload_closed(self):
  games=json.load(gzip.open(ROOT/"frontend/catalog.json.gz"))["games"]
  for gid in ['legacy-3d92f12666145186-1195', 'legacy-3d92f12666145186-1207', 'legacy-3d92f12666145186-1221', 'legacy-3d92f12666145186-1229', 'legacy-3d92f12666145186-1248', 'legacy-3d92f12666145186-1319', 'legacy-3d92f12666145186-1348', 'legacy-3d92f12666145186-1363', 'legacy-3d92f12666145186-1373', 'legacy-3d92f12666145186-1381', 'legacy-3d92f12666145186-1390', 'legacy-3d92f12666145186-1396', 'legacy-3d92f12666145186-1407', 'legacy-3d92f12666145186-1418', 'legacy-3d92f12666145186-1424', 'legacy-3d92f12666145186-1429', 'legacy-3d92f12666145186-1503', 'legacy-3d92f12666145186-1532', 'legacy-3d92f12666145186-1549', 'legacy-3d92f12666145186-1556', 'legacy-3d92f12666145186-1574', 'legacy-3d92f12666145186-1853', 'legacy-3d92f12666145186-1859', 'legacy-3d92f12666145186-186', 'legacy-3d92f12666145186-1880', 'legacy-3d92f12666145186-1883', 'legacy-3d92f12666145186-208', 'legacy-3d92f12666145186-2089', 'legacy-3d92f12666145186-2339', 'legacy-3d92f12666145186-241', 'legacy-3d92f12666145186-245', 'legacy-3d92f12666145186-257', 'legacy-3d92f12666145186-2630', 'legacy-3d92f12666145186-2637', 'legacy-3d92f12666145186-264', 'legacy-3d92f12666145186-271', 'legacy-3d92f12666145186-359', 'legacy-3d92f12666145186-364', 'legacy-3d92f12666145186-377', 'legacy-3d92f12666145186-585', 'legacy-3d92f12666145186-599', 'legacy-3d92f12666145186-601', 'legacy-3d92f12666145186-616', 'legacy-3d92f12666145186-617', 'legacy-3d92f12666145186-696', 'legacy-3d92f12666145186-709', 'legacy-3d92f12666145186-726', 'legacy-3d92f12666145186-760', 'legacy-3d92f12666145186-780', 'legacy-3d92f12666145186-797', 'legacy-3d92f12666145186-822', 'legacy-3d92f12666145186-830', 'legacy-3d92f12666145186-834', 'legacy-3d92f12666145186-847', 'legacy-3d92f12666145186-857']:
   g=games[gid];self.assertTrue(g.get("record"));self.assertFalse(can_submit(g));self.assertIsNone(detail(g)["issue"]);self.assertTrue(_sgf_key(detail(g)["sgf"]))
  for gid in ("legacy-3d92f12666145186-1951","legacy-3d92f12666145186-1298"):
   self.assertTrue(games[gid]["recordIncomplete"]);self.assertEqual(games[gid]["win"],"丁阳")

 def test_zao_1226_verified_batch_upload_closed(self):
  games=json.load(gzip.open(ROOT/"frontend/catalog.json.gz"))["games"]
  for gid in ['legacy-3d92f12666145186-1262', 'legacy-3d92f12666145186-1271', 'legacy-3d92f12666145186-1279', 'legacy-3d92f12666145186-1285', 'legacy-3d92f12666145186-1299', 'legacy-3d92f12666145186-1305', 'legacy-3d92f12666145186-1314', 'legacy-3d92f12666145186-1343', 'legacy-3d92f12666145186-1439', 'legacy-3d92f12666145186-1446', 'legacy-3d92f12666145186-1456', 'legacy-3d92f12666145186-1465', 'legacy-3d92f12666145186-1473', 'legacy-3d92f12666145186-1496', 'legacy-3d92f12666145186-1896', 'legacy-3d92f12666145186-1956', 'legacy-3d92f12666145186-383', 'legacy-3d92f12666145186-398', 'legacy-3d92f12666145186-625', 'legacy-3d92f12666145186-633', 'legacy-3d92f12666145186-641', 'legacy-3d92f12666145186-649', 'legacy-3d92f12666145186-657', 'legacy-3d92f12666145186-666', 'legacy-3d92f12666145186-861', 'legacy-3d92f12666145186-869', 'legacy-3d92f12666145186-876', 'legacy-3d92f12666145186-896', 'legacy-3d92f12666145186-904', 'legacy-3d92f12666145186-910', 'legacy-3d92f12666145186-913']:
   g=games[gid];self.assertTrue(g.get("record"));self.assertFalse(can_submit(g));self.assertIsNone(detail(g)["issue"]);self.assertTrue(_sgf_key(detail(g)["sgf"]))

 def test_wei_1228_verified_batch_upload_closed(self):
  games=json.load(gzip.open(ROOT/"frontend/catalog.json.gz"))["games"]
  for gid in ['legacy-3d92f12666145186-420', 'legacy-3d92f12666145186-444', 'legacy-3d92f12666145186-466', 'legacy-3d92f12666145186-496', 'legacy-3d92f12666145186-512', 'legacy-3d92f12666145186-528', 'legacy-3d92f12666145186-547', 'legacy-3d92f12666145186-566', 'legacy-3d92f12666145186-590', 'legacy-3d92f12666145186-634', 'legacy-3d92f12666145186-642', 'legacy-3d92f12666145186-650', 'legacy-3d92f12666145186-697', 'legacy-3d92f12666145186-715', 'legacy-3d92f12666145186-734', 'legacy-3d92f12666145186-762', 'legacy-3d92f12666145186-783', 'legacy-3d92f12666145186-801', 'legacy-3d92f12666145186-819', 'legacy-3d92f12666145186-831', 'legacy-3d92f12666145186-839', 'legacy-3d92f12666145186-862']:
   g=games[gid];self.assertTrue(g.get("record"));self.assertFalse(can_submit(g));self.assertIsNone(detail(g)["issue"]);self.assertTrue(_sgf_key(detail(g)["sgf"]))
