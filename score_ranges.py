"""Small on-demand public data for exact V3.3 move-range ranking."""
import gzip, json
from pathlib import Path
from performance_v33 import VERSION, SCALE

def range_rows(data):
    out = []
    for a in data["audit"]:
        if a["m"].lower() == "pass":
            out.append(None)
            continue
        i, b, loss, sw, c = (a[k] for k in ("i","B","L","sw","ac32"))
        wr0,wr1 = data["positions"][i-1]["wr"],data["positions"][i]["wr"]
        sign=1 if a["c"]=="B" else -1
        p=wr0 if sign==1 else 1-wr0
        drop=sign*(wr0-wr1)
        local=1 if loss>=3 else .1+.9*min(1,b/1.3)
        w=1 if drop>=.2 else sw*local
        wf=1 if drop>=.2 else (max(sw,.5) if p<.05 else sw)*local
        out.append([0 if sign==1 else 1,b,w,wf,c*w,c*wf,a.get("first"),a.get("good"),a.get("l")])
    return out

def export(catalog, root):
    root=Path(root)
    review=root/"public_data/review"
    index=json.loads((review/"index.json").read_text())["games"]
    result={}
    for game in catalog["games"].values():
        score=game.get("score")
        if not score or len(score["players"])!=2 or len(game.get("members",[]))==4:
            continue
        ident=score["analysis"]
        with gzip.open(review/index[ident]["file"],"rt") as f:
            rows=range_rows(json.load(f))
        assert len(rows)==score["moves"]
        result[ident]=rows
    payload={"version":VERSION,"scale":SCALE,"games":result}
    raw=json.dumps(payload,separators=(",",":"),allow_nan=False).encode()
    dest=root/"frontend/score-ranges.json.gz"
    dest.write_bytes(gzip.compress(raw,mtime=0))
    print(f"Custom range data: {len(result)} games; {dest.stat().st_size:,} compressed bytes")
