import base64,json,unittest
from submission_inbox import validate, can_submit, SubmissionError, GitHubInbox, API
GAME={"id":"legacy-test","state":"已核验赛果","eligible":True,"p":"甲","q":"乙","win":"甲"}
SGF="(;FF[4]GM[1]SZ[19]PB[甲]PW[乙];B[pd];W[dd])"
URL="https://h5.txwq.qq.com/txwqshare/index.html?chessid=12345&boardsize=19"
class IntakeTests(unittest.TestCase):
 def test_valid_sgf(self):
  data=validate(GAME,"sgf",SGF);self.assertEqual(data["content"],SGF)
  self.assertEqual(data["digest"],validate(GAME,"sgf",SGF.replace("PB[甲]","PB[甲甲]"))["digest"])
 def test_pass(self):
  self.assertTrue(validate(GAME,"sgf","(;SZ[19];B[pd];W[];B[pp])"))
 def test_legal_capture(self):
  self.assertTrue(validate(GAME,"sgf","(;SZ[19];B[aa];W[ba];B[pp];W[ab])"))
 def test_valid_link_and_equivalent_digest(self):
  self.assertEqual(validate(GAME,"tencent",URL)["digest"],validate(GAME,"tencent",URL+"&title=abc")["digest"])
 def test_ineligible(self):
  for g in [None,{**GAME,"record":"x"},{**GAME,"state":"确认弃权"},{**GAME,"state":"轮空"},{**GAME,"eligible":False},{**GAME,"win":None}]:
   with self.subTest(g=g),self.assertRaises(SubmissionError):validate(g,"sgf",SGF)
 def test_invalid_sgfs(self):
  for sgf in ["garbage","SGF 2 garbage","(;",SGF+" garbage",SGF+SGF,"(;SZ[9];B[aa])","(;GM[2]SZ[19];B[aa])","(;SZ[19])","(;SZ[19];B[tt];B[aa])","(;SZ[19];B[aa];W[aa])","(;SZ[19];B[zz])","(;SZ[19];B[aa][bb])","(;SZ[19];B[aa]W[bb])","(;SZ[19];B[aa];AB[bb])"]:
   with self.subTest(sgf=sgf),self.assertRaises(SubmissionError):validate(GAME,"sgf",sgf)
 def test_invalid_links(self):
  for url in ["http"+URL[5:],URL.replace("h5.txwq.qq.com","evil.example"),URL.replace("h5.txwq.qq.com","h5.txwq.qq.com.evil.example"),URL.replace("h5.txwq.qq.com","evil@h5.txwq.qq.com"),URL.replace("h5.txwq.qq.com","h5.txwq.qq.com:443"),URL+"#frag",URL+"&chessid=12345",URL.replace("12345","%ZZ"),URL.replace("12345","abc"),URL.replace("/txwqshare/index.html","/other"),URL.replace("12345",""),URL.replace("12345","12345\n")]:
   with self.subTest(url=url),self.assertRaises(SubmissionError):validate(GAME,"tencent",url)
 def test_size_and_type(self):
  for k,v in [("html",SGF),("sgf","x"*32769),("sgf",None),("sgf","\x00")]:
   with self.subTest(k=k,v=str(v)[:10]),self.assertRaises(SubmissionError):validate(GAME,k,v)
 def test_storage_receipt_and_dedupe(self):
  items=[]; calls=[]
  def transport(method,url,body=None):
   self.assertTrue(url.startswith(API));calls.append(method)
   if method=="GET":return items[:]
   self.assertNotIn("@everyone",body["body"])
   content=body["body"].split("```text\n")[1].split("\n```")[0]
   self.assertEqual(json.loads(base64.b64decode(content))["content"],SGF.replace("甲]","甲@everyone]"))
   issue={"number":1,"title":body["title"],"created_at":"2026-12-24T00:00:00Z"};items.append(issue);return issue
  payload=validate(GAME,"sgf",SGF.replace("甲]","甲@everyone]"))
  self.assertEqual(GitHubInbox("mock",transport).submit(payload),(1,False))
  self.assertEqual(GitHubInbox("mock",transport).submit(payload),(1,True))
  self.assertEqual(calls.count("POST"),1)
 def test_daily_cap_200_and_dedup_at_capacity(self):
  import datetime as dt
  day=dt.datetime.now(dt.timezone.utc).date().isoformat()
  payload=validate(GAME,"sgf",SGF)
  items=[{"number":i+1,"title":"other "+str(i),"created_at":day+"T00:00:00Z"} for i in range(199)]
  posts=[]
  def transport(method,url,body=None):
   if method=="GET":
    page=int(url.rsplit("=",1)[1]); return items[(page-1)*50:page*50]
   posts.append(body)
   issue={"number":len(items)+1,"title":body["title"],"created_at":day+"T00:00:00Z"}
   items.insert(0,issue); return issue
  inbox=GitHubInbox("mock",transport)
  self.assertEqual(inbox.submit(payload),(200,False))
  self.assertEqual(inbox.submit(payload),(200,True))
  with self.assertRaisesRegex(SubmissionError,"今日投稿已达上限"):
   inbox.submit(validate(GAME,"tencent",URL))
  self.assertEqual(len(posts),1)

 def test_failed_storage(self):
  def transport(method,url,body=None):
   return [] if method=="GET" else {"title":"bad"}
  with self.assertRaises(SubmissionError):GitHubInbox("mock",transport).submit(validate(GAME,"sgf",SGF))
 def test_no_token(self):
  with self.assertRaises(SubmissionError):GitHubInbox("")
 def test_existing_public_games_contract(self):
  import gzip
  from pathlib import Path
  cat=json.load(gzip.open(Path(__file__).resolve().parents[1]/"frontend/catalog.json.gz"))
  self.assertEqual(sum(can_submit(g) for g in cat["games"].values()),2192)
  # Six verified, unscored submissions are replayable and no longer accept duplicate submissions.
  for line in (1660,1668,1678,1686,1699,1707):
   g=cat["games"][f"legacy-3d92f12666145186-{line}"]
   self.assertTrue(g.get("record"))
   self.assertEqual(g["win"],"黄博阳")
   self.assertTrue(g["eligible"])
   self.assertFalse(can_submit(g))
   self.assertEqual(bool(g.get("score")),g["id"] in {'legacy-3d92f12666145186-1588', 'legacy-3d92f12666145186-1821', 'legacy-3d92f12666145186-2654', 'legacy-3d92f12666145186-2717', 'legacy-3d92f12666145186-2756', 'legacy-3d92f12666145186-1504', 'legacy-3d92f12666145186-2677', 'legacy-3d92f12666145186-1514', 'legacy-3d92f12666145186-1397', 'legacy-3d92f12666145186-1598', 'legacy-3d92f12666145186-1730', 'legacy-3d92f12666145186-1848', 'legacy-3d92f12666145186-2724', 'legacy-3d92f12666145186-1834', 'legacy-3d92f12666145186-1773', 'legacy-3d92f12666145186-2761', 'legacy-3d92f12666145186-2662', 'legacy-3d92f12666145186-1744', 'legacy-3d92f12666145186-2165', 'legacy-3d92f12666145186-2711', 'legacy-3d92f12666145186-2650', 'legacy-3d92f12666145186-2477', 'legacy-3d92f12666145186-2744', 'legacy-3d92f12666145186-1761', 'legacy-3d92f12666145186-2745', 'legacy-3d92f12666145186-1613', 'legacy-3d92f12666145186-1408', 'legacy-3d92f12666145186-2738', 'legacy-3d92f12666145186-2752', 'legacy-3d92f12666145186-2707', 'legacy-3d92f12666145186-2750', 'legacy-3d92f12666145186-1928', 'legacy-3d92f12666145186-2726', 'legacy-3d92f12666145186-2801', 'legacy-3d92f12666145186-2758', 'legacy-3d92f12666145186-1423', 'legacy-3d92f12666145186-2731', 'legacy-3d92f12666145186-2612', 'legacy-3d92f12666145186-2598', 'legacy-3d92f12666145186-1805', 'legacy-3d92f12666145186-2633', 'legacy-3d92f12666145186-2947', 'legacy-3d92f12666145186-2705', 'legacy-3d92f12666145186-2749', 'legacy-3d92f12666145186-2739', 'legacy-3d92f12666145186-2967', 'legacy-3d92f12666145186-1541', 'legacy-3d92f12666145186-1560', 'legacy-3d92f12666145186-1791', 'legacy-3d92f12666145186-2698', 'legacy-3d92f12666145186-2722', 'legacy-3d92f12666145186-2727', 'legacy-3d92f12666145186-2729', 'legacy-3d92f12666145186-2841', 'legacy-3d92f12666145186-75', 'legacy-3d92f12666145186-2675', 'legacy-3d92f12666145186-1577', 'legacy-3d92f12666145186-1436', 'legacy-3d92f12666145186-1648', 'legacy-3d92f12666145186-2639', 'legacy-3d92f12666145186-2734', 'legacy-3d92f12666145186-1689'})

 def test_auto_detection_preserves_dedup_and_validation(self):
  self.assertEqual(validate(GAME,"auto",SGF),validate(GAME,"sgf",SGF))
  self.assertEqual(validate(GAME,"auto",URL),validate(GAME,"tencent",URL))
  for value in ["SGF 1 garbage","http://h5.txwq.qq.com/txwqshare/index.html?chessid=32","https://evil.example/?chessid=32","(;SZ[9];B[aa])"]:
   with self.subTest(value=value),self.assertRaises(SubmissionError):validate(GAME,"auto",value)

 def test_approved_first_submissions(self):
  import gzip
  from pathlib import Path
  cat=json.load(gzip.open(Path(__file__).resolve().parents[1]/"frontend/catalog.json.gz"))
  for gid in ("legacy-3d92f12666145186-2948","legacy-3d92f12666145186-2958"):
   g=cat["games"][gid]
   self.assertTrue(g.get("record"))
   self.assertFalse(can_submit(g))
   self.assertEqual(bool(g.get("score")),g["id"] in {'legacy-3d92f12666145186-2676', 'legacy-3d92f12666145186-2389', 'legacy-3d92f12666145186-2696', 'legacy-3d92f12666145186-2190', 'legacy-3d92f12666145186-2610', 'legacy-3d92f12666145186-2202', 'legacy-3d92f12666145186-2621', 'legacy-3d92f12666145186-2434', 'legacy-3d92f12666145186-2415', 'legacy-3d92f12666145186-2665', 'legacy-3d92f12666145186-2725', 'legacy-3d92f12666145186-2146', 'legacy-3d92f12666145186-2178', 'legacy-3d92f12666145186-2442', 'legacy-3d92f12666145186-2419', 'legacy-3d92f12666145186-2636', 'legacy-3d92f12666145186-2398', 'legacy-3d92f12666145186-2159', 'legacy-3d92f12666145186-2847', 'legacy-3d92f12666145186-2948', 'legacy-3d92f12666145186-2436', 'legacy-3d92f12666145186-1670', 'legacy-3d92f12666145186-2048', 'legacy-3d92f12666145186-2386', 'legacy-3d92f12666145186-2958', 'legacy-3d92f12666145186-2156', 'legacy-3d92f12666145186-2184', 'legacy-3d92f12666145186-1694', 'legacy-3d92f12666145186-2176', 'legacy-3d92f12666145186-2628', 'legacy-3d92f12666145186-2396', 'legacy-3d92f12666145186-2601', 'legacy-3d92f12666145186-2669', 'legacy-3d92f12666145186-2645', 'legacy-3d92f12666145186-2152'})

 def test_pending_only_valid_unlinked_game_ids(self):
  payload=validate(GAME,"sgf",SGF)
  body="<!-- submission-v1 -->\n```text\n"+base64.b64encode(json.dumps(payload).encode()).decode()+"\n```"
  issue={"title":"SGF投稿 "+payload["digest"],"body":body}
  inbox=GitHubInbox("mock",lambda *_:[issue,issue,{"title":"bad","body":body},{"title":issue["title"],"body":"garbage"}])
  self.assertEqual(inbox.pending_ids({GAME["id"]:GAME}),[GAME["id"]])
  self.assertEqual(inbox.pending_ids({GAME["id"]:{**GAME,"record":"existing"}}),[])

 def test_approved_second_submissions(self):
  import gzip
  from pathlib import Path
  games=json.load(gzip.open(Path(__file__).resolve().parents[1]/"frontend/catalog.json.gz"))["games"]
  for gid in ('legacy-3d92f12666145186-2396', 'legacy-3d92f12666145186-2386', 'legacy-3d92f12666145186-2415', 'legacy-3d92f12666145186-2159', 'legacy-3d92f12666145186-2436', 'legacy-3d92f12666145186-2398', 'legacy-3d92f12666145186-2434', 'legacy-3d92f12666145186-2725'):
   self.assertTrue(games[gid].get("record"))
   self.assertEqual(bool(games[gid].get("score")),gid in {'legacy-3d92f12666145186-2676', 'legacy-3d92f12666145186-2389', 'legacy-3d92f12666145186-2696', 'legacy-3d92f12666145186-2190', 'legacy-3d92f12666145186-2610', 'legacy-3d92f12666145186-2202', 'legacy-3d92f12666145186-2621', 'legacy-3d92f12666145186-2434', 'legacy-3d92f12666145186-2415', 'legacy-3d92f12666145186-2665', 'legacy-3d92f12666145186-2725', 'legacy-3d92f12666145186-2146', 'legacy-3d92f12666145186-2178', 'legacy-3d92f12666145186-2442', 'legacy-3d92f12666145186-2419', 'legacy-3d92f12666145186-2636', 'legacy-3d92f12666145186-2398', 'legacy-3d92f12666145186-2159', 'legacy-3d92f12666145186-2847', 'legacy-3d92f12666145186-2948', 'legacy-3d92f12666145186-2436', 'legacy-3d92f12666145186-1670', 'legacy-3d92f12666145186-2048', 'legacy-3d92f12666145186-2386', 'legacy-3d92f12666145186-2958', 'legacy-3d92f12666145186-2156', 'legacy-3d92f12666145186-2184', 'legacy-3d92f12666145186-1694', 'legacy-3d92f12666145186-2176', 'legacy-3d92f12666145186-2628', 'legacy-3d92f12666145186-2396', 'legacy-3d92f12666145186-2601', 'legacy-3d92f12666145186-2669', 'legacy-3d92f12666145186-2645', 'legacy-3d92f12666145186-2152'})
  self.assertTrue(games["legacy-3d92f12666145186-2419"]["recordResultConflict"])

 def test_approved_third_submissions(self):
  import gzip
  from pathlib import Path
  games=json.load(gzip.open(Path(__file__).resolve().parents[1]/"frontend/catalog.json.gz"))["games"]
  for gid in ('legacy-3d92f12666145186-2665', 'legacy-3d92f12666145186-2156', 'legacy-3d92f12666145186-2184', 'legacy-3d92f12666145186-2442', 'legacy-3d92f12666145186-2176', 'legacy-3d92f12666145186-2146'):
   self.assertTrue(games[gid].get("record"))
   self.assertEqual(bool(games[gid].get("score")),gid in {'legacy-3d92f12666145186-2676', 'legacy-3d92f12666145186-2389', 'legacy-3d92f12666145186-2696', 'legacy-3d92f12666145186-2190', 'legacy-3d92f12666145186-2610', 'legacy-3d92f12666145186-2202', 'legacy-3d92f12666145186-2621', 'legacy-3d92f12666145186-2434', 'legacy-3d92f12666145186-2415', 'legacy-3d92f12666145186-2665', 'legacy-3d92f12666145186-2725', 'legacy-3d92f12666145186-2146', 'legacy-3d92f12666145186-2178', 'legacy-3d92f12666145186-2442', 'legacy-3d92f12666145186-2419', 'legacy-3d92f12666145186-2636', 'legacy-3d92f12666145186-2398', 'legacy-3d92f12666145186-2159', 'legacy-3d92f12666145186-2847', 'legacy-3d92f12666145186-2948', 'legacy-3d92f12666145186-2436', 'legacy-3d92f12666145186-1670', 'legacy-3d92f12666145186-2048', 'legacy-3d92f12666145186-2386', 'legacy-3d92f12666145186-2958', 'legacy-3d92f12666145186-2156', 'legacy-3d92f12666145186-2184', 'legacy-3d92f12666145186-1694', 'legacy-3d92f12666145186-2176', 'legacy-3d92f12666145186-2628', 'legacy-3d92f12666145186-2396', 'legacy-3d92f12666145186-2601', 'legacy-3d92f12666145186-2669', 'legacy-3d92f12666145186-2645', 'legacy-3d92f12666145186-2152'})

 def test_administrator_confirmed_official_result(self):
  import gzip
  from pathlib import Path
  games=json.load(gzip.open(Path(__file__).resolve().parents[1]/"frontend/catalog.json.gz"))["games"]
  for gid in ('legacy-3d92f12666145186-2676', 'legacy-3d92f12666145186-2696', 'legacy-3d92f12666145186-2190', 'legacy-3d92f12666145186-2419', 'legacy-3d92f12666145186-2389'):
   self.assertTrue(games[gid].get("record"))
   self.assertEqual(bool(games[gid].get("score")),gid in {'legacy-3d92f12666145186-2676', 'legacy-3d92f12666145186-2389', 'legacy-3d92f12666145186-2696', 'legacy-3d92f12666145186-2190', 'legacy-3d92f12666145186-2610', 'legacy-3d92f12666145186-2202', 'legacy-3d92f12666145186-2621', 'legacy-3d92f12666145186-2434', 'legacy-3d92f12666145186-2415', 'legacy-3d92f12666145186-2665', 'legacy-3d92f12666145186-2725', 'legacy-3d92f12666145186-2146', 'legacy-3d92f12666145186-2178', 'legacy-3d92f12666145186-2442', 'legacy-3d92f12666145186-2419', 'legacy-3d92f12666145186-2636', 'legacy-3d92f12666145186-2398', 'legacy-3d92f12666145186-2159', 'legacy-3d92f12666145186-2847', 'legacy-3d92f12666145186-2948', 'legacy-3d92f12666145186-2436', 'legacy-3d92f12666145186-1670', 'legacy-3d92f12666145186-2048', 'legacy-3d92f12666145186-2386', 'legacy-3d92f12666145186-2958', 'legacy-3d92f12666145186-2156', 'legacy-3d92f12666145186-2184', 'legacy-3d92f12666145186-1694', 'legacy-3d92f12666145186-2176', 'legacy-3d92f12666145186-2628', 'legacy-3d92f12666145186-2396', 'legacy-3d92f12666145186-2601', 'legacy-3d92f12666145186-2669', 'legacy-3d92f12666145186-2645', 'legacy-3d92f12666145186-2152'})
  for gid in ("legacy-3d92f12666145186-2419","legacy-3d92f12666145186-2190"):
   self.assertTrue(games[gid]["recordResultConflict"])
   self.assertEqual(games[gid]["win"],"高一君")

 def test_normalized_and_new_submission(self):
  import gzip
  from pathlib import Path
  games=json.load(gzip.open(Path(__file__).resolve().parents[1]/"frontend/catalog.json.gz"))["games"]
  for gid in ('legacy-3d92f12666145186-2048', 'legacy-3d92f12666145186-2847'):
   self.assertTrue(games[gid].get("record"))
   self.assertEqual(bool(games[gid].get("score")),gid in {'legacy-3d92f12666145186-2676', 'legacy-3d92f12666145186-2389', 'legacy-3d92f12666145186-2696', 'legacy-3d92f12666145186-2190', 'legacy-3d92f12666145186-2610', 'legacy-3d92f12666145186-2202', 'legacy-3d92f12666145186-2621', 'legacy-3d92f12666145186-2434', 'legacy-3d92f12666145186-2415', 'legacy-3d92f12666145186-2665', 'legacy-3d92f12666145186-2725', 'legacy-3d92f12666145186-2146', 'legacy-3d92f12666145186-2178', 'legacy-3d92f12666145186-2442', 'legacy-3d92f12666145186-2419', 'legacy-3d92f12666145186-2636', 'legacy-3d92f12666145186-2398', 'legacy-3d92f12666145186-2159', 'legacy-3d92f12666145186-2847', 'legacy-3d92f12666145186-2948', 'legacy-3d92f12666145186-2436', 'legacy-3d92f12666145186-1670', 'legacy-3d92f12666145186-2048', 'legacy-3d92f12666145186-2386', 'legacy-3d92f12666145186-2958', 'legacy-3d92f12666145186-2156', 'legacy-3d92f12666145186-2184', 'legacy-3d92f12666145186-1694', 'legacy-3d92f12666145186-2176', 'legacy-3d92f12666145186-2628', 'legacy-3d92f12666145186-2396', 'legacy-3d92f12666145186-2601', 'legacy-3d92f12666145186-2669', 'legacy-3d92f12666145186-2645', 'legacy-3d92f12666145186-2152'})

 def test_approved_26_to_36(self):
  import gzip
  from pathlib import Path
  games=json.load(gzip.open(Path(__file__).resolve().parents[1]/"frontend/catalog.json.gz"))["games"]
  for gid in ('legacy-3d92f12666145186-2645', 'legacy-3d92f12666145186-2636', 'legacy-3d92f12666145186-2628', 'legacy-3d92f12666145186-2621', 'legacy-3d92f12666145186-2610', 'legacy-3d92f12666145186-2601', 'legacy-3d92f12666145186-2202', 'legacy-3d92f12666145186-2178', 'legacy-3d92f12666145186-2152', 'legacy-3d92f12666145186-1694', 'legacy-3d92f12666145186-1670'):
   self.assertTrue(games[gid].get("record"))
   self.assertEqual(bool(games[gid].get("score")),gid in {'legacy-3d92f12666145186-2676', 'legacy-3d92f12666145186-2389', 'legacy-3d92f12666145186-2696', 'legacy-3d92f12666145186-2190', 'legacy-3d92f12666145186-2610', 'legacy-3d92f12666145186-2202', 'legacy-3d92f12666145186-2621', 'legacy-3d92f12666145186-2434', 'legacy-3d92f12666145186-2415', 'legacy-3d92f12666145186-2665', 'legacy-3d92f12666145186-2725', 'legacy-3d92f12666145186-2146', 'legacy-3d92f12666145186-2178', 'legacy-3d92f12666145186-2442', 'legacy-3d92f12666145186-2419', 'legacy-3d92f12666145186-2636', 'legacy-3d92f12666145186-2398', 'legacy-3d92f12666145186-2159', 'legacy-3d92f12666145186-2847', 'legacy-3d92f12666145186-2948', 'legacy-3d92f12666145186-2436', 'legacy-3d92f12666145186-1670', 'legacy-3d92f12666145186-2048', 'legacy-3d92f12666145186-2386', 'legacy-3d92f12666145186-2958', 'legacy-3d92f12666145186-2156', 'legacy-3d92f12666145186-2184', 'legacy-3d92f12666145186-1694', 'legacy-3d92f12666145186-2176', 'legacy-3d92f12666145186-2628', 'legacy-3d92f12666145186-2396', 'legacy-3d92f12666145186-2601', 'legacy-3d92f12666145186-2669', 'legacy-3d92f12666145186-2645', 'legacy-3d92f12666145186-2152'})
   self.assertFalse(can_submit(games[gid]))

 def test_approved_37(self):
  import gzip
  from pathlib import Path
  games=json.load(gzip.open(Path(__file__).resolve().parents[1]/"frontend/catalog.json.gz"))["games"]
  g=games['legacy-3d92f12666145186-2669']
  self.assertTrue(g.get("record"))
  self.assertEqual(g["win"],"陈愚夫")
  self.assertEqual(bool(g.get("score")),g["id"] in {'legacy-3d92f12666145186-2676', 'legacy-3d92f12666145186-2389', 'legacy-3d92f12666145186-2696', 'legacy-3d92f12666145186-2190', 'legacy-3d92f12666145186-2610', 'legacy-3d92f12666145186-2202', 'legacy-3d92f12666145186-2621', 'legacy-3d92f12666145186-2434', 'legacy-3d92f12666145186-2415', 'legacy-3d92f12666145186-2665', 'legacy-3d92f12666145186-2725', 'legacy-3d92f12666145186-2146', 'legacy-3d92f12666145186-2178', 'legacy-3d92f12666145186-2442', 'legacy-3d92f12666145186-2419', 'legacy-3d92f12666145186-2636', 'legacy-3d92f12666145186-2398', 'legacy-3d92f12666145186-2159', 'legacy-3d92f12666145186-2847', 'legacy-3d92f12666145186-2948', 'legacy-3d92f12666145186-2436', 'legacy-3d92f12666145186-1670', 'legacy-3d92f12666145186-2048', 'legacy-3d92f12666145186-2386', 'legacy-3d92f12666145186-2958', 'legacy-3d92f12666145186-2156', 'legacy-3d92f12666145186-2184', 'legacy-3d92f12666145186-1694', 'legacy-3d92f12666145186-2176', 'legacy-3d92f12666145186-2628', 'legacy-3d92f12666145186-2396', 'legacy-3d92f12666145186-2601', 'legacy-3d92f12666145186-2669', 'legacy-3d92f12666145186-2645', 'legacy-3d92f12666145186-2152'})
  self.assertFalse(can_submit(g))
