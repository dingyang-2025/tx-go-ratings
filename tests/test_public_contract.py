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
        baseline=calculate_ratings(frame,version="v2")
        self.assertEqual(len(frame),3016)
        for name,history in baseline.history.groupby("Name"):
            person=self.cat["people"][name]
            self.assertEqual(person["rating"],baseline.ratings[name])
            series=[self.games[id]["rating"][name][:2] for id in person["games"]]
            self.assertEqual(series,history[["Rating","Rating_Change"]].values.tolist())
        self.assertAlmostEqual(self.cat["people"]["郭启嘉"]["rating"],1631.4,places=1)

    def test_all_entities_and_status(self):
        with db() as conn:
            ids={r[0] for r in conn.execute("select game_id from game")}
        self.assertEqual(len(ids),3017)
        self.assertTrue(ids<=self.games.keys())
        self.assertEqual(sum(g["eligible"] for g in self.games.values()),3016)
        for state,count in [("确认弃权",90),("轮空",35)]:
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
        self.assertEqual(len(set(ids)),144)
        self.assertTrue(all(self.games[id]["event"]==key for id in ids))

    def test_analysis_reference_and_slim_payload(self):
        scored=[g for g in self.games.values() if g.get("score")]
        self.assertEqual(len(scored),663)
        self.assertEqual(sum(g["score"]["moves"] for g in scored),130141)
        for g in scored:
            s=g["score"]
            self.assertEqual({s["black"],s["white"]},{g["p"],g["q"]})
            self.assertEqual(s["record"],g["record"])
            self.assertEqual(sum(p["loss"][1] for p in s["players"].values()),s["moves"])
        payload=json.dumps(self.cat)
        for private in ["sgf_text","raw_json","chessid","Mobile Documents","file://","HumanSL","云盘"]:
            self.assertNotIn(private,payload)
