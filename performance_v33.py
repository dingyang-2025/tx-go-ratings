"""Frozen V3.3 scoring projection of the retained V3.2 move-audit inputs.

The raw search, SGF, HumanSL costs, and original published V3.2 summaries stay
unchanged on disk. Every consumer derives the same V3.3 from the audit.
"""
import math

VERSION = "V3.3"
SCALE = 0.9186083047740523

def _clip(x, limit):
    return max(-limit, min(limit, x))

def _score(cost, allowance):
    return 10 / (1 + .25 * (cost / allowance) ** 1.7)

def _mean_cost(costs, weights):
    return math.fsum(c*w for c,w in zip(costs, weights)) / math.fsum(weights)

def _measure(rows, positions):
    cost, base_weights, floor_weights, difficulty = [], [], [], []
    for a in rows:
        i = a["i"]
        if not 0 < i < len(positions):
            raise ValueError("Audit index outside position series")
        b, loss, sw, c = (a[k] for k in ("B","L","sw","ac32"))
        if not all(math.isfinite(x) for x in (b,loss,sw,c)) or min(b,loss,sw,c)<0:
            raise ValueError("Missing or invalid move audit")
        wr0, wr1 = positions[i-1]["wr"], positions[i]["wr"]
        sign = 1 if a["c"] == "B" else -1
        p = wr0 if sign == 1 else 1-wr0
        drop = sign*(wr0-wr1)
        local = 1 if loss >= 3 else .1+.9*min(1,b/1.3)
        base_weights.append(1 if drop >= .2 else sw*local)
        floor_weights.append(1 if drop >= .2 else (max(sw,.5) if p < .05 else sw)*local)
        cost.append(c)
        difficulty.append(b)
    b = math.fsum(difficulty)/len(difficulty)
    e0 = _mean_cost(cost, base_weights)
    ef = _mean_cost(cost, floor_weights)
    t0 = 1.3 + _clip(.2*(b-1.3),.12)
    t = (1.3 + _clip(.4*(b-1.3),.6))*SCALE
    # Floor adjustment may only reduce a rating, never raise it.
    e = max(e0,ef)
    return _score(e0,t0), _score(e,t), e, t

def _project(summary, rows, positions):
    if not rows:
        if summary is not None:
            raise ValueError("Nonempty summary for empty phase")
        return None
    if summary is None or summary["n"] != len(rows):
        raise ValueError("Original summary count disagrees with audit")
    old, new, effective_cost, t = _measure(rows, positions)
    if not math.isclose(old,summary["rawscore"],abs_tol=1e-9,rel_tol=0):
        raise ValueError(f"V3.2 reproduction mismatch: {old} vs {summary['rawscore']}")
    return {**summary, "rawscore32":summary["rawscore"], "E32":summary["E"],
            "rawscore":new, "score":round(new,1) if summary["score"] is not None else None,
            "E":effective_cost,"T33":t}

def upgrade_analysis(data):
    """Return V3.3 derived view, leave input and pass records untouched."""
    if data.get("score_version") == VERSION:
        return data
    positions = data["positions"]
    audit = [a for a in data["audit"] if a["m"].lower() != "pass"]
    if len(data["audit"]) != len(positions)-1:
        raise ValueError("Position/audit lengths disagree")
    stages = []
    for k, lo, hi in ((0,1,len(positions)-1),(1,1,60),(2,61,150),(3,151,len(positions)-1)):
        stages.append([_project(data["stage"][k][i],
                        [a for a in audit if a["c"]==c and lo<=a["i"]<=hi],positions)
                       for i,c in enumerate("BW")])
    if len(data["players"])==4:
        players=[_project(s,[a for a in audit if (a["i"]-1)%4==i],positions)
                 for i,s in enumerate(data["players"])]
    elif len(data["players"])==2:
        players=[_project(s,[a for a in audit if a["c"]==c],positions)
                 for s,c in zip(data["players"],"BW")]
    else:
        raise ValueError("Unsupported player count")
    return {**data,"stage":stages,"players":players,"score_version":VERSION}

def public_score(s):
    """Keep the established missing-score threshold; aggregate unrounded ratings."""
    return s["rawscore"] if s and s["score"] is not None else None
