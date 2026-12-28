"""Published drill banks follow scored solo moves and stable browser identity."""
import gzip
import json
import re
import unittest
from pathlib import Path
from drill_builder import PLAYERS, build, player_banks, games_for, ensure
from site_catalog import drill_catalog

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"

class DrillBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.load(gzip.open(FRONTEND / "catalog.json.gz"))
        cls.index = json.loads((ROOT / "public_data/review/index.json").read_text())["games"]
        cls.manifest = json.loads((FRONTEND / "drill-manifest.json").read_text())
        cls.players = player_banks(cls.catalog)

    def load_bank(self, player):
        filename, key = self.players[player]
        page = (FRONTEND / filename).read_text()
        data = json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',page,re.S)[1])
        return data, key

    def test_published_banks_follow_current_scores(self):
        self.assertEqual(set(self.manifest),set(self.players))
        self.assertEqual(len({v["file"] for v in self.manifest.values()}),len(self.players))
        for who in self.players:
            data,key=self.load_bank(who)
            games=[g for g in self.catalog["games"].values() if g.get("score") and len(g.get("members",[]))!=4 and who in (g.get("p"),g.get("q")) and who in g["score"]["players"]]
            self.assertEqual(data["count"],sum(g["score"]["players"][who]["largeLoss"] for g in games))
            self.assertEqual(data["games"],len(games))
            self.assertEqual(data["count"],self.manifest[who]["count"])
            self.assertEqual(data["who"],who)
            self.assertEqual(data["version"],self.manifest[who]["version"])
            self.assertEqual(data["storageKey"],key+"-go-drill-v1")
            self.assertEqual(data["sessionKey"],key+"-go-drill-session-v1")
            self.assertEqual(len({q["id"] for q in data["questions"]}),data["count"])
            self.assertTrue(all(q["loss"]>5 and q["pv"] and q["pv"][0]==q["best"] and q["opp"]!=who for q in data["questions"]))

    def test_rank_phases_do_not_invalidate_drill_banks(self):
        projected = drill_catalog(self.catalog)
        self.assertEqual(ensure(projected), self.manifest)
        self.assertTrue(any("phaseStats" in p for g in self.catalog["games"].values()
                            for p in (g.get("score") or {}).get("players",{}).values()))

    def test_all_scored_profiles_and_legacy_keys(self):
        expected={n for g in self.catalog["games"].values() if g.get("score") and len(g.get("members",[]))!=4 for n in g["score"]["players"] if n in (g.get("p"),g.get("q")) and n in self.catalog["people"]}
        self.assertEqual(set(self.players),expected)
        self.assertEqual(set(self.manifest),expected)
        self.assertTrue(all(self.players[n]==v for n,v in PLAYERS.items()))
        self.assertEqual(sum(x["count"] for x in self.manifest.values()),sum(g["score"]["players"][n]["largeLoss"] for n in expected for g in games_for(self.catalog,n)))

    def test_adding_a_scored_game_preserves_prior_questions(self):
        who="刘博东"
        full,key=self.load_bank(who)
        gid=full["questions"][-1]["game"]
        subset={**self.catalog,"games":{k:v for k,v in self.catalog["games"].items() if k!=gid}}
        old=build(subset,self.index,who,key,"old-version")
        # The fully regenerated bank keeps exactly the same IDs and board objects for all older games.
        expected={q["id"]:q for q in full["questions"] if q["game"]!=gid}
        self.assertEqual({q["id"]:q for q in old["questions"]},expected)
        self.assertEqual(old["storageKey"],full["storageKey"])
        self.assertGreater(full["count"],old["count"])

if __name__=="__main__":
    unittest.main()
