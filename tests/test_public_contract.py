import gzip
import json
import sqlite3
import unittest

import pandas as pd

from site_catalog import PUBLIC, ROOT, db, event_id, event_name, owner
from rating_system import calculate_ratings


class ReleaseContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat=json.load(gzip.open(ROOT/"frontend/catalog.json.gz"))
        cls.games=cls.cat["games"]

    def test_rating_history_matches_every_published_row(self):
        frame=pd.read_csv(ROOT/"data_current.csv").assign(Date=lambda f:pd.to_datetime(f.Date))
        for col in ("Player1","Player2","Winner"):
            frame[col]=frame[col].replace({"youngysu":"苏洋","mzwchen":"陈远腾","joshuaxchen":"陈翔"})
        baseline=calculate_ratings(frame,version="v2")
        self.assertEqual(len(frame),2990)
        for name,history in baseline.history.groupby("Name"):
            person=self.cat["people"][name]
            self.assertEqual(person["rating"],baseline.ratings[name])
            series=[self.games[id]["rating"][name][:2] for id in person["games"]]
            self.assertEqual(series,history[["Rating","Rating_Change"]].values.tolist())
        self.assertAlmostEqual(self.cat["people"]["郭启嘉"]["rating"],baseline.ratings["郭启嘉"])

    def test_all_entities_and_status(self):
        with db() as conn:
            ids={r[0] for r in conn.execute("select game_id from game")}
        self.assertEqual(len(ids),2995)
        self.assertTrue(ids<=self.games.keys())
        self.assertEqual(sum(g["eligible"] for g in self.games.values()),2990)
        for state,count in [("确认弃权",89),("轮空",35)]:
            rows=[g for g in self.games.values() if g["state"]==state]
            self.assertEqual(len(rows),count)
            self.assertTrue(all(not g["eligible"] and not g.get("rating") for g in rows))

    def test_strict_standings_and_aliases(self):
        ranks=self.cat["ranks"]
        self.assertNotIn("捉早杯",ranks)
        self.assertIsNone(owner(22,"小组赛排名"))
        self.assertIn("排名",ranks["tx-13-团体赛预选赛"])
        self.assertNotIn("排名",ranks.get("tx-13-团体赛现场赛",{}))
        key=event_id(event_name("第10届腾讯围棋大赛个人赛A组"))
        self.assertIn("名次表（混合）",ranks[key])
        with db() as conn:
            ids=[r[0] for r in conn.execute("select game_id from evidence where event=? and game_id is not null",("第10届腾讯围棋大赛个人赛预选赛A组",))]
        self.assertEqual(len(set(ids)),137)
        self.assertTrue(all(self.games[id]["event"]==key for id in ids))

    def test_analysis_reference_and_slim_payload(self):
        scored=[g for g in self.games.values() if g.get("score")]
        self.assertEqual(len(scored),860)
        self.assertEqual(sum(g["score"]["moves"] for g in scored),167621)
        for g in scored:
            s=g["score"]
            self.assertEqual({s["black"],s["white"]},{g["p"],g["q"]})
            self.assertEqual(s["record"],g["record"])
            valid=sum(p["loss"][1] for p in s["players"].values())
            self.assertEqual(valid,s["moves"]-{'cup2026-pair-04': 1, 'historic-23': 1, 'historic-49': 2, 'historic-91': 1}.get(s["analysis"],0))
        payload=json.dumps(self.cat,ensure_ascii=False)
        for private in ["sgf_text","raw_json","chessid","Mobile Documents","file://","HumanSL","云盘"]:
            self.assertNotIn(private,payload)

    def test_person_status_calendar_and_parameters(self):
        for name,state,k,actual in [("付麟","暂定",48,6.7),("黄博阳","校准中",40,26.0),("李志辉","校准中",40,10)]:
            p=self.cat["people"][name]
            self.assertEqual((p["status"],p["nextK"]),(state,k))
            self.assertAlmostEqual(p["effective"],actual)
        from rating_system import k_factor_for
        self.assertEqual([k_factor_for(x) for x in [9.9999,10,29.9999,30]],[48,40,40,28])
        cup=[g for g in self.games.values() if g["event"]=="捉早杯"]
        self.assertTrue(any(g["date"].startswith("2026") for g in cup))
        self.assertEqual({g["competitionYear"] for g in cup},{2025})
        manifest=json.loads((PUBLIC/"review/index.json").read_text())["games"]
        for g in self.games.values():
            if g.get("score"):
                self.assertGreater(manifest[g["score"]["analysis"]]["visits"],0)

    def test_current_tournament_and_retained_release(self):
        current=[g for g in self.games.values() if g["event"]=="第二届捉早杯"]
        self.assertEqual(len(current),14)
        self.assertEqual(sum(g["eligible"] for g in current),10)
        self.assertEqual(sum(bool(g.get("score")) for g in current),14)
        self.assertEqual({g["competitionYear"] for g in current},{2026})
        self.assertEqual(len({(g["round"],g["board"],g["leftTeam"],g["rightTeam"]) for g in current}),14)
        singles=[g for g in current if g["eligible"]]
        self.assertTrue(all(set(g["rating"])=={g["p"],g["q"]} and all(v[3]==.5 for v in g["rating"].values()) for g in singles))
        for g in current:
            if g["eligible"]: continue
            self.assertNotIn("rating",g)
            self.assertEqual(set(g["score"]["players"]),{m["name_raw"] for m in g["members"]})
            self.assertEqual(len(g["members"]),4)
        old=[g for g in self.games.values() if g["event"]!="第二届捉早杯"]
        self.assertEqual(sum(g["eligible"] for g in old),2980)
        self.assertEqual(sum(g["score"]["moves"] for g in old if g.get("score")),164457)

    def test_confirmed_identity_merge(self):
        self.assertEqual(len(self.cat["people"]["苏洋"]["games"]),65)
        self.assertNotIn("youngysu",self.cat["people"])
        self.assertEqual(sum(bool(g.get("score")) for g in self.games.values()),860)
        self.assertEqual(sum(g["eligible"] for g in self.games.values()),2990)
        self.assertTrue(any(row.get("姓名")=="陈远腾" and row.get("原始姓名")=="mzwchen" for rows in self.cat["ranks"].values() for table in rows.values() for row in table))

    def test_published_subset(self):
        self.assertEqual(len(self.games),3118)
        self.assertEqual(sum(g["score"]["moves"] for g in self.games.values() if g.get("score")),167621)
        self.assertEqual(len(self.cat["people"]["苏洋"]["games"]),65)

    def test_no_same_event_pair_double_scoring(self):
        from collections import Counter
        keys=Counter((g['event'],tuple(sorted((g['p'],g['q'])))) for g in self.games.values() if g['eligible'])
        self.assertFalse([k for k,v in keys.items() if v>1])
        rows=[g for g in self.games.values() if g['event']=='tx-4-团体赛现场赛' and {g['p'],g['q']}=={'朱磊','王早'}]
        self.assertEqual(len(rows),1)
        self.assertEqual((rows[0]['round'],rows[0]['board'],rows[0]['date']),('冠亚军决赛','第1台','2017-12-17'))
