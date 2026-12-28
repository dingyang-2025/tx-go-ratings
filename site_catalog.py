"""Read models derived exclusively from the approved release bundle."""
import csv
import gzip
import json
import re
import sqlite3
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd
from sgfmill import sgf
from rating_system import calculate_ratings, rating_status, k_factor_for
from review_board import playback, review_html
from performance_v33 import VERSION, upgrade_analysis, public_score

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / "public_data"
REVIEW = PUBLIC / "review"
CHAMPIONS = {"刘博东","彭天佐","彭雄伟","沈张毅","薛亦涵","赵东易","黄博阳","王行健"}
PERSON_ALIASES={"youngysu":"苏洋","mzwchen":"陈远腾","joshuaxchen":"陈翔"}
ALIASES = {
    "第四届预选": "第4届腾讯围棋大赛个人赛预选赛",
    "第10届腾讯围棋大赛个人赛A组": "第10届腾讯围棋大赛个人赛预选赛A组",
}
# Reviewed workbook owners. A workbook with no approved owner never falls back to all ranks.
PERSONAL_BOOKS = {13:10,14:11,15:12,16:5,17:6,18:7,19:8,20:9,23:13}
TEAM_BOOKS = {3:10,4:11,5:12,6:2,7:4,8:5,9:6,10:7,11:8,12:9,24:13}
TEAM_PRELIM_STANDINGS = {3,4,5,10,11,12,24}
DIGITS = dict(zip("一二三四五六七八九", "123456789"))


def db():
    conn = sqlite3.connect(f"file:{PUBLIC/'archive.sqlite'}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def event_name(name, sheet=""):
    name = ALIASES.get(name, name).replace("届届", "届").replace("个人预选", "个人赛预选").replace("团体现场", "团体赛现场")
    if name.endswith("团体赛") and sheet in ("现场赛", "预选赛"):
        name += sheet
    return name


def event_id(name):
    match = re.fullmatch(r"第(\d+)届腾讯围棋大赛(.*)", name)
    if not match:
        return name
    return "tx-" + match[1] + "-" + match[2]


def round_name(value):
    return re.sub(r"第([一二三四五六七八九])轮", lambda m:"第"+DIGITS[m[1]]+"轮", value or "")


def owner(book, sheet):
    if book in PERSONAL_BOOKS:
        edition = PERSONAL_BOOKS[book]
        suffix = "A组" if edition >= 7 else ""
        return event_id(f"第{edition}届腾讯围棋大赛个人赛预选赛{suffix}")
    if book in TEAM_BOOKS:
        # Unscoped team workbooks are available at the team competition level only.
        specific = (book in TEAM_PRELIM_STANDINGS and sheet == "排名") or book in (5,24)
        suffix = "预选赛" if specific else ""
        return event_id(f"第{TEAM_BOOKS[book]}届腾讯围棋大赛团体赛{suffix}")
    return None


def score_index():
    """Build the small per-player summary offline; the website opens only a selected move file."""
    manifest = json.loads((REVIEW/"index.json").read_text())["games"]
    summary = {}
    with db() as conn:
        for ident, item in manifest.items():
            with gzip.open(REVIEW/item["file"], "rt") as stream:
                data = upgrade_analysis(json.load(stream))
            for record in item["records"]:
                row = conn.execute("""select game_id,player1,player2,sgf_text from game_record
                    join game using(game_id) where record_id=?""",(record,)).fetchone()
                node = sgf.Sgf_game.from_bytes(row["sgf_text"].encode(),override_encoding="utf-8").get_root()
                sides = [node.get("PB"), node.get("PW")]
                seats=data.get("seats") or sides
                if data.get("seat_order")=="black_white_confirmed":
                    assert len(seats)==2 and set(seats)=={row["player1"],row["player2"]}
                    sides=list(seats)
                elif data.get("seats"):
                    sides=[row["player1"],row["player2"]]
                    if len(seats)==4:
                        members=[r[0] for r in conn.execute("select name_raw from archive_participant where archive_id=? order by ordinal",(row["game_id"],))]
                        assert members==seats
                    else:
                        assert seats==sides
                else:
                    assert set(sides)=={row["player1"],row["player2"]}
                assert len(data["audit"])==item["moves"] and row["game_id"] not in summary
                players = {}
                for i,name in enumerate(seats):
                    if len(seats)==4:
                        audit=[a for a in data["audit"] if (a["i"]-1)%4==i]
                        assert all(a["c"]=="BW"[i%2] for a in audit)
                    else:
                        audit=[a for a in data["audit"] if a["c"]=="BW"[i]]
                    side=data["players"][i]
                    def metrics(rows, score):
                        def totals(key):
                            valid=[a[key] for a in rows if a.get(key) is not None]
                            return [sum(valid),len(valid)]
                        return {"score":public_score(score),"first":totals("first"),"good":totals("good"),
                                "loss":totals("l"),"difficulty":score.get("B") if score else None,
                                "largeLoss":sum(a["l"]>5 for a in rows if a.get("l") is not None)}
                    players[name]=metrics(audit,side)
                    players[name]["stage"]=[public_score(pair[i]) for pair in data["stage"][1:]] if len(seats)==2 else [None]*3
                    if len(seats)==2:
                        players[name]["phaseStats"]=[
                            metrics([a for a in audit if lo<=a["i"]<=hi],data["stage"][k][i])
                            for k,lo,hi in [(1,1,60),(2,61,150),(3,151,item["moves"])]]
                summary[row["game_id"]]={"record":record,"analysis":ident,"moves":item["moves"],
                                          "black":sides[0],"white":sides[1],"players":players}
    return summary


def snapshot(scores=None):
    games, sources, events, ranks = {}, {}, {}, defaultdict(lambda: defaultdict(list))
    rating_keys = defaultdict(deque)
    def register(name):
        key=event_id(name)
        events[key]=name
        return key
    with db() as conn:
        for row in conn.execute("""select g.*,coalesce(o.rating_order_date,g.date) as sort_date
                from game g left join rating_order_evidence o using(game_id)
                order by g.legacy_line is null,g.legacy_line,g.rowid"""):
            gid=row["game_id"]
            games[gid]={"id":gid,"event":register(event_name(row["event"])),"round":round_name(row["round"]),
                        "p":row["player1"],"q":row["player2"],"win":row["winner"],"date":row["date"],
                        "order":row["sort_date"],"state":"胜负已录","eligible":bool(row["rating_eligible"])}
            if row["rating_eligible"]:
                rating_keys[tuple(row[k] or "" for k in ("sort_date","player1","player2","winner","event","round"))].append(gid)
        for row in conn.execute("""select s.*,e.game_id,f.winner_raw,f.forfeiting_side,
                   a.left_team,a.right_team,a.archive_id,a.status as fixture_status
                from source_pairing s left join evidence e using(source_id)
                left join competition_forfeit f using(source_id) left join archive_fixture a using(source_id)
                order by s.source_table,s.source_row"""):
            sid=row["source_id"]
            gid=row["game_id"] or "fixture-"+sid
            sources[sid]=gid
            if gid not in games:
                games[gid]={"id":gid,"p":row["left_raw"],"q":row["right_raw"],"win":row["winner_raw"],
                            "event":register(event_name(row["event"],row["sheet"])),"round":round_name(row["round"]),
                            "date":None,"order":None,"eligible":False}
            g=games[gid]
            g["roundCertain"]=g.get("roundCertain",True) and (not row["round"] or round_name(row["round"])==g["round"])
            g.update(state=row["state"], board=row["board"], result=row["result_raw"], source=row["source_file"],
                     sheet=row["sheet"],leftTeam=row["left_team"],rightTeam=row["right_team"])
            if row["forfeiting_side"]:
                g["forfeit"]=row["forfeiting_side"]
            if row["archive_id"]:
                g["members"]=[dict(v) for v in conn.execute("select side,ordinal,name_raw from archive_participant where archive_id=? order by side,ordinal",(row["archive_id"],))]
        for row in conn.execute("select source_file,sheet,metrics from public_rankings order by ordinal"):
            key=owner(int(row[0].split()[-1]),row[1])
            if key:
                if key not in events:
                    edition, suffix = key.split("-")[1:]
                    register(f"第{edition}届腾讯围棋大赛{suffix}")
                entry=json.loads(row[2])
                for field in ("姓名","选手名"):
                    value=entry.get(field)
                    if not value: continue
                    original=value
                    if int(row[0].split()[-1])==17:
                        value=re.sub(r"^[^-－]+[-－]","",value)
                        value=re.sub(r"\s*[（(][^）)]*[）)]","",value).rstrip("女男").strip()
                    value=PERSON_ALIASES.get(value,value)
                    if value!=original: entry[field]=value;entry["原始姓名"]=original
                ranks[key][row[1]].append(entry)
        for row in conn.execute("""select game_id,record_id,validation from game_record where sgf_text is not null
                and capture_status='已取得' and validation in
                ('双方及胜者一致','双方及胜者一致_别名复核','唯一候选_胜者一致','多盘别名或繁简核对_双方胜者一致','赛事棋谱及参赛座次确认','双方一致_正式赛果管理员确认','双方一致_执色推定','双方一致_原谱未结束','双方一致_原谱尾段修订')"""):
            games[row[0]]["record"]=row[1]
            if row[2]=="双方一致_正式赛果管理员确认": games[row[0]]["recordResultConflict"]=True
            if row[2]=="双方一致_执色推定": games[row[0]]["recordColorInferred"]=True
            if row[2]=="双方一致_原谱未结束": games[row[0]]["recordIncomplete"]=True
            if row[2]=="双方一致_原谱尾段修订": games[row[0]]["recordTailCorrected"]=True
    df=pd.read_csv(ROOT/"data_current.csv",keep_default_na=False)
    ids=[rating_keys[tuple(r)].popleft() for r in df.itertuples(index=False,name=None)]
    assert not any(rating_keys.values()) and len(ids)==len(set(ids))
    for g in games.values():
        for field in ("p","q","win","forfeit"):
            if g.get(field) in PERSON_ALIASES:
                g[field]=PERSON_ALIASES[g[field]]
    for field in ("Player1","Player2","Winner"):
        df[field]=df[field].replace(PERSON_ALIASES)
    df.index=ids
    df["Date"]=pd.to_datetime(df.Date)
    hist=calculate_ratings(df,version="v2").history
    people={}
    for row in hist.itertuples():
        g=games[row.Game_ID]
        g.setdefault("rating",{})[row.Name]=[row.Rating,row.Rating_Change,row.K_Factor,row.Event_Weight]
        person=people.setdefault(row.Name,{"games":[],"champion":row.Name in CHAMPIONS})
        person["games"].append(row.Game_ID)
        person.update(rating=row.Rating,last=row.Date.date().isoformat(),effective=row.Effective_Games_After,
                      status=rating_status(row.Effective_Games_After),nextK=k_factor_for(row.Effective_Games_After))
    scores = score_index() if scores is None else scores
    for gid,s in scores.items():
        s["black"]=PERSON_ALIASES.get(s["black"],s["black"])
        s["white"]=PERSON_ALIASES.get(s["white"],s["white"])
        s["players"]={PERSON_ALIASES.get(name,name):value for name,value in s["players"].items()}
        assert games[gid]["record"]==s["record"]
        games[gid]["score"]=s
    years=defaultdict(set)
    for g in games.values():
        date=g["date"] or g["order"]
        if date:
            years[g["event"]].add(int(date[:4]))
    # Edition years and calendar dates have different meanings for winter tournaments.
    edition_year={key:next(iter(values)) for key,values in years.items() if len(values)==1}
    edition_year.update({"捉早杯":2025,"第二届捉早杯":2026})
    for g in games.values():
        g["competitionYear"]=edition_year.get(g["event"])
    return dict(games=games,people=people,events=events,ranks=ranks,sources=sources,scoreVersion=VERSION)


def drill_catalog(data):
    # Rankings-only statistics must not invalidate every existing drill bank.
    games = {}
    for ident, g in data["games"].items():
        if not g.get("score"):
            games[ident] = g
            continue
        score = g["score"]
        players = {name: {k:v for k,v in side.items() if k != "phaseStats"}
                   for name, side in score["players"].items()}
        games[ident] = {**g, "score": {**score, "players": players}}
    return {**data, "games": games}


def detail(g):
    if not g or not g.get("record"):
        return None
    with db() as conn:
        record=conn.execute("select sgf_text,raw_link from game_record where record_id=? and game_id=?",
                            (g["record"],g["id"])).fetchone()
    frames,issue=playback(record[0])
    analysis=None
    params={}
    if g.get("score") and not issue:
        item=json.loads((REVIEW/"index.json").read_text())["games"][g["score"]["analysis"]]
        with gzip.open(REVIEW/item["file"],"rt") as stream:
            analysis=upgrade_analysis(json.load(stream))
        params={"visits":item.get("visits"),"version":VERSION,"coverage":analysis.get("min_coverage")}
    return {"id":g["id"],"board":review_html(frames,analysis),"params":params,"sgf":record[0],"link":record[1],"issue":issue}


if __name__=="__main__":
    catalog=snapshot()
    raw=json.dumps(catalog,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
    (ROOT/"frontend/catalog.json.gz").write_bytes(gzip.compress(raw,mtime=0))
    print(len(catalog["games"]),"archive entries,",len(raw),"uncompressed bytes")
    from score_ranges import export
    export(catalog, ROOT)
    from drill_builder import ensure
    ensure(drill_catalog(catalog))
