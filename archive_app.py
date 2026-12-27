"""Local tournament archive. Launch with Streamlit from the staging checkout."""
import gzip
import json
import os
import re
import sqlite3
from pathlib import Path
import pandas as pd
import streamlit as st
from performance_v33 import upgrade_analysis
from review_board import playback, review_html
from sgfmill import sgf
from preview_ratings import history as rating_history

ROOT=Path(__file__).resolve().parent/"public_data"
DB=ROOT/"archive.sqlite"
REVIEW=ROOT/"review"
st.set_page_config(page_title="围棋赛事档案",layout="wide")
st.html("""<style>
.stMainBlockContainer{max-width:1190px;padding:4.5rem 2rem 3rem}
h1,h2,h3{color:#194636;letter-spacing:-.025em}
[data-testid="stButton"] button{min-height:44px}
.st-key-page [role="radiogroup"]{gap:.35rem}
.st-key-page [data-testid="stRadioOption"]{display:flex;align-items:center;justify-content:center;min-height:44px;padding:0 .65rem;border:1px solid #d4ded7;border-radius:.5rem;cursor:pointer}
.st-key-page label:has(input:checked){background:#e8f2ec;border-color:#4c7860}
.st-key-page [data-testid="stRadioOption"]>div>div:first-child:not([data-testid]){display:none}
.st-key-page label:has(input:focus-visible){outline:2px solid #28604a}
@media(max-width:650px){
.st-key-event_filters [data-testid="stHorizontalBlock"],.st-key-round_filters [data-testid="stHorizontalBlock"]{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:.5rem}
.st-key-event_filters [data-testid="stColumn"],.st-key-round_filters [data-testid="stColumn"]{width:100%;min-width:0}
.st-key-event_filters [data-testid="stColumn"]:last-child{grid-column:1/-1}
}
[data-testid="stTabs"] [role="tab"]{min-height:44px}
@media(max-width:650px){.stMainBlockContainer{padding:4rem .75rem 2rem}
h1{font-size:1.85rem}h2{font-size:1.45rem}
.st-key-page [role="radiogroup"]{gap:.1rem}
.st-key-page [data-testid="stRadioOption"]{padding:0 .38rem}
[data-testid="stTabs"] [role="tablist"]{gap:.75rem}}
</style>""")

CONFIRMED = ("双方及胜者一致", "双方及胜者一致_别名复核", "多盘别名或繁简核对_双方胜者一致", "唯一候选_胜者一致")
CONFIRM_SQL = "g.game_id is not null and g.validation in (?,?,?,?)"

def rows(query,args=()):
    with sqlite3.connect(f"file:{DB}?mode=ro",uri=True) as conn:
        return pd.read_sql_query(query,conn,params=args)

def go(page,**params):
    st.session_state.page=page
    st.session_state.update(params)

def pick(frame,key,label,fmt):
    options=frame.set_index(key).to_dict("index")
    return st.selectbox(label,options,format_func=lambda k:fmt(options[k]))

@st.cache_data(max_entries=1)
def load_index(path, stamp):
    return json.loads(path.read_text())["games"]

def index():
    path = REVIEW / "index.json"
    return load_index(path, path.stat().st_mtime_ns) if path.exists() else {}

@st.cache_data(max_entries=3)
def legacy_history(path,stamp,preview=False,db_stamp=0):
    return rating_history(DB,Path(path),preview)

def rankings(files):
    data=rows("select source_file,sheet,ordinal,metrics from public_rankings order by source_file,sheet,ordinal")
    if files:
        data=data[data.source_file.isin(files)]
    if not len(data):
        st.caption("当前赛事暂无已核验的公开名次表。")
        return
    choices=sorted(set(zip(data.source_file,data.sheet)))
    chosen=st.selectbox("原始名次表",choices,format_func=lambda x:x[0]+" · "+x[1])
    rows2=data[(data.source_file==chosen[0])&(data.sheet==chosen[1])]
    st.dataframe(pd.DataFrame([json.loads(r) for r in rows2.metrics]),hide_index=True,width="stretch")
    st.caption("仅展示原表中可核验的名次、积分与比赛统计字段；未重新推断排名。")

def saved_selection(label, options, name, default, format_func=str):
    previous = st.session_state.get("archive_" + name, default)
    selected = st.selectbox(label, options, index=options.index(previous) if previous in options else 0,
                            format_func=format_func)
    st.session_state["archive_" + name] = selected
    return selected

def archive():
    st.title("赛事档案")
    events = rows("select event from source_pairing where event is not null union select event from game where event is not null order by event").event.tolist()
    with st.container(key="event_filters"):
        left, right, stage = st.columns([1, .7, 1.4])
    with left:
        family = saved_selection("赛事体系", ["腾讯围棋大赛", "捉早杯", "菜鸡杯"], "family", "腾讯围棋大赛")
    events = [e for e in events if (("捉早" in e) if family == "捉早杯" else (family in e if family != "腾讯围棋大赛" else "杯" not in e))]
    def edition(event):
        match = re.search(r"第([0-9一二三四五六七八九十]+)届", event)
        if not match:
            return "届次未标"
        digits = dict(zip("一二三四五六七八九十", map(str, range(1, 11))))
        return "第" + digits.get(match[1], match[1]) + "届"
    editions = sorted(set(map(edition, events)), key=lambda e: int(e[1:-1]) if e[1:-1].isdigit() else 999)
    with right:
        ed = saved_selection("届次", editions, "edition", "第10届" if "第10届" in editions else editions[0])
    options = [e for e in events if edition(e) == ed]
    default = next((e for e in options if "预选赛A组" in e), options[0])
    def short_event(e):
        return re.sub(r"^第[0-9一二三四五六七八九十]+届+腾讯围棋大赛", "", e)
    with stage:
        event = saved_selection("赛制 / 阶段 / 组别", options, "event", default, short_event)
    # Fetch only scalar listing fields. SGF text is selected inside replay().
    games = rows(f"""with coverage as (
            select g.source_id, count(*) as sgfs, max(case when {CONFIRM_SQL} then 1 else 0 end) as verified
            from game_record g where g.sgf_text is not null and g.sgf_text != '' group by g.source_id)
        select s.source_id,s.source_file,s.sheet,s.round,s.board,s.left_raw,s.right_raw,s.result_raw,
            case when f.status='未完成' then f.status else s.state end as state,
            coalesce(c.sgfs,0) as sgfs, coalesce(c.verified,0) as verified
        from source_pairing s left join coverage c using(source_id)
        left join archive_fixture f using(source_id) where s.event=? order by s.source_table,s.source_row""",
        (*CONFIRMED,event))
    legacy_only=rows("""select g.round,g.player1,g.player2,g.winner,g.date,g.record_status
        from game g where g.event=? and not exists(select 1 from evidence e where e.game_id=g.game_id)
        order by g.legacy_line,g.date,g.game_id""",(event,))
    legacy_cols={"round":"轮次","player1":"一方","player2":"另一方","winner":"胜者","date":"日期","record_status":"核验状态"}
    matchtab,ranktab,officialtab=st.tabs(["各轮成绩","原始名次","规范对局与档案"],key="archive_views",on_change="rerun")
    if officialtab.open:
        with officialtab:
            st.caption("来源已关联的规范对局及独立赛事档案。赛事档案中的未完成或评级待核不自动纳入等级分。")
            official=rows("select distinct g.game_id,g.round,g.player1,g.player2,g.winner,g.date,g.rating_eligible,g.record_status from game g where g.event=? or exists(select 1 from evidence e where e.game_id=g.game_id and e.event=?)",(event,event))
            if len(official): st.dataframe(official.rename(columns={"round":"轮次","player1":"一方","player2":"另一方","winner":"胜者","date":"日期","rating_eligible":"评级资格","record_status":"核验状态"}).drop(columns=["game_id"]),hide_index=True,width="stretch")
            fixtures=rows("select round,board,left_team,right_team,left_raw,right_raw,result_raw,status,played_status,rating_eligible,source_id from archive_fixture where competition=?",(event,))
            if len(fixtures):
                st.dataframe(fixtures.rename(columns={"round":"轮次","board":"台次","left_team":"左队","right_team":"右队","left_raw":"左方","right_raw":"右方","result_raw":"成绩","status":"状态","played_status":"实战状态","rating_eligible":"评级资格"}).drop(columns=["source_id"]),hide_index=True,width="stretch")
                fsid=pick(fixtures,"source_id","查看档案详情",lambda r:f"{r['round']} {r['board']} {r['left_raw']} 对 {r['right_raw']}")
                st.button("查看赛事档案详情",on_click=go,args=("对局与复盘",),kwargs={"sid":fsid})
            if not len(official) and not len(fixtures): st.info("当前筛选下尚无已关联的规范对局或独立档案。")
    if ranktab.open:
        with ranktab:
            st.caption("展示核验后的原始名次和积分，不推断缺失名次。")
            rankings(set(games.source_file))
    if not matchtab.open:
        return
    with matchtab:
        if len(legacy_only):
            st.caption(f"旧库另有 {len(legacy_only)} 局赛果记录，目前无独立原始来源，保留并展示，不作为已核验来源。")
            st.dataframe(legacy_only.rename(columns=legacy_cols),hide_index=True,width="stretch")
        if games.empty:
            st.info("当前赛事暂无单独的原始对阵表或棋谱链接。")
            return
        with st.container(key="round_filters"):
            rcol, scol = st.columns(2)
        with rcol:
            rounds = ["全部", *games["round"].dropna().unique()]
            rnd = saved_selection("轮次", rounds, "round", "全部")
        with scol:
            status = saved_selection("筛选记录", ["全部", "棋谱已核对", "有来源棋谱", "弃权", "轮空", "未完成"], "status", "全部")
        visible = games if rnd == "全部" else games[games["round"] == rnd]
        if status == "棋谱已核对":
            visible = visible[visible.verified == 1]
        elif status == "有来源棋谱":
            visible = visible[visible.sgfs > 0]
        elif status != "全部":
            states = ["弃权", "确认弃权"] if status == "弃权" else [status]
            visible = visible[visible.state.isin(states)]
        st.caption(f"{len(visible)} 条原表记录 · {int(visible.verified.sum())} 条已核对棋谱")
        if visible.empty:
            st.info("这个筛选范围没有记录。")
            return
        ordered = visible.sort_values(["verified", "sgfs"], ascending=False, kind="stable")
        sid = pick(ordered,"source_id","选择对局",lambda r:f"{r['round']} · {r['left_raw']} 对 {r['right_raw']} · {r['result_raw'] or r['state']}")
        record = ordered[ordered.source_id == sid].iloc[0]
        button = "打开已核对棋谱" if record.verified else ("查看棋谱" if record.sgfs else "查看对局详情")
        st.button(button,type="primary",on_click=go,args=("对局与复盘",),kwargs={"sid":sid})
        shown = visible.rename(columns={"round":"轮次","board":"台次","left_raw":"一方","right_raw":"另一方","result_raw":"原成绩","state":"状态"})
        st.dataframe(shown[["轮次","一方","另一方","原成绩","状态","台次"]],hide_index=True,width="stretch")

def player_links(s):
    csv=Path(__file__).with_name("data.csv")
    current=set(legacy_history(csv,csv.stat().st_mtime_ns).Name)
    preview=set(legacy_history(csv,csv.stat().st_mtime_ns,True,DB.stat().st_mtime_ns).Name)
    for i,raw in enumerate([s.left_raw,s.right_raw]):
        name=re.split(r"[（(]",str(raw))[0].strip()
        if name in current or name in preview:
            params = {"person": name}
            if name not in current:
                params["rating_mode"] = "核验新版"
            st.button("查看棋手历史 · "+name,key=f"player-{i}",on_click=go,args=("棋手历史",),kwargs=params)

def replay():
    st.title("对局与复盘")
    sid=st.session_state.get("sid")
    if not sid:
        games=rows("""select distinct s.source_id,s.event,s.left_raw,s.right_raw,s.round from source_pairing s join game_record g using(source_id) where length(g.sgf_text)>0 order by s.event,s.source_row""")
        sid=pick(games,"source_id","选择对局",lambda r:f"{r['event']} · {r['round']} · {r['left_raw']} 对 {r['right_raw']}")
    selected=rows("select * from source_pairing where source_id=?",(sid,))
    if selected.empty:
        st.warning("这条对局链接在当前档案库中没有对应记录。")
        st.button("返回赛事档案",on_click=go,args=("赛事档案",))
        return
    s=selected.iloc[0]
    if st.query_params.get("source") != sid:
        st.query_params["source"] = sid
    st.caption(f"{s.event}　/　{s.sheet}　/　{s['round']}　{s.board}")
    st.subheader(f"{s.left_raw}　对　{s.right_raw}")
    fixture=rows("select * from archive_fixture where source_id=?",(sid,))
    state = "未完成" if len(fixture) and fixture.iloc[0].status == "未完成" else s.state
    st.write(f"原始成绩　{s.result_raw or '未登记'}　 ·　状态　{state or '待核验'}")
    if len(fixture):
        f=fixture.iloc[0]
        if f.status=="与旧库一致":
            st.caption("赛事档案：已与旧库逐局对应，沿用既有等级分，不重复计分。")
        elif f.status=="积分与旧库一致":
            st.caption("赛事档案：原始双向积分与旧库胜负一致；实际落子或弃权尚未核实，旧库不改，不重复计分。")
        else:
            st.caption(f"赛事档案：{f.status} · {f.played_status} · 评级资格 {'不计' if f.rating_eligible==0 else '待核'}")
        if f.left_team or f.right_team: st.write(f"队伍：{f.left_team or '待核'} 对 {f.right_team or '待核'}")
        participants=rows("select side,ordinal,name_raw from archive_participant where archive_id=? order by side,ordinal",(f.archive_id,))
        if len(participants): st.dataframe(participants,hide_index=True,width="stretch")
    if s.rating_eligible==0: st.caption("本条赛事记录不计入等级分。")
    records=rows("select * from game_record where source_id=? order by record_id",(sid,))
    if len(records):
        ids=records.record_id.tolist()
        verified = records[records.validation.isin(CONFIRMED) & records.game_id.notna() & records.sgf_text.notna()]
        default = st.session_state.get("selected_record")
        if default not in ids:
            default = verified.iloc[0].record_id if len(verified) else ids[0]
        label=st.selectbox("棋谱来源",ids,index=ids.index(default)) if len(ids)>1 else ids[0]
        rec=records[records.record_id==label].iloc[0]
        st.caption("来源与棋谱核验　"+str(rec.validation or "待核验"))
        validation=str(rec.validation or '')
        confirmed=pd.notna(rec.game_id) and validation in CONFIRMED
        wrong='指向其他轮次' in validation
        if wrong:
            st.error("错链：原表链接指向其他轮次，以下为来源原谱，归属本局的棋谱待补。")
        elif not confirmed:
            st.warning("待核：棋谱姓名、结果或轮次关联尚未全部确认，下方可查看来源原谱。")
        else:
            st.success("棋谱双方与赛果已核对，赛事轮次按来源记录展示。")
        if rec.sgf_text:
            game_sgf=sgf.Sgf_game.from_bytes(rec.sgf_text.encode(),override_encoding='utf-8')
            origin=game_sgf.get_root()
            if origin.has_property('PB') and origin.has_property('PW'):
                st.caption(f"黑方 {origin.get('PB')}  ·  白方 {origin.get('PW')}")
            frames,issue=playback(rec.sgf_text)
            if issue:st.warning(issue)
            items=index()
            item=items.get(str(rec.chessid))
            if item is None:
                matches=[v for v in items.values() if label in v["records"]]
                item=matches[0] if len(matches)==1 else None
            analysis=None
            if confirmed and item and not issue and label in item["records"]:
                with gzip.open(REVIEW/item["file"],"rt") as fp:analysis=upgrade_analysis(json.load(fp))
                st.caption("KataGo 1.18.2 · TF3 · 500 visits · HumanSL 九段候选覆盖 ≥95% · V3.3；本批未重算精彩时刻。")
            st.iframe(review_html(frames,analysis),height="content",alt="互动棋盘与分析")
        raw=st.expander("棋谱文本与公开来源链接",key="sgf_source",on_change="rerun")
        if raw.open:
            with raw:
                for _,r in records.iterrows():
                    st.text(r.raw_link or "未提供链接")
                    if r.sgf_text:st.code(r.sgf_text,language=None)
                    else:st.write(r.capture_status,r.raw_json)
    else:st.info("这条来源记录尚无棋谱。")
    st.caption(f"成绩来源：{s.source_file} · {s.sheet}（仅公开赛事字段）")
    player_links(s)
    st.button("返回赛事档案",on_click=go,args=("赛事档案",))

def players():
    st.title("棋手历史")
    path=Path(__file__).with_name("data.csv")
    mode=st.radio("评级口径",["现行旧版","核验新版"],horizontal=True,key="rating_mode")
    hist=legacy_history(path,path.stat().st_mtime_ns,mode=="核验新版",DB.stat().st_mtime_ns)
    names=sorted(hist.Name.unique())
    name=st.selectbox("棋手",names,index=names.index(st.session_state.person) if st.session_state.get("person") in names else 0)
    sub=hist[hist.Name==name]
    st.metric("历史 v2 等级分",f"{sub.Rating.iloc[-1]:.1f}",f"{sub.Rating_Change.iloc[-1]:+.1f}（最近一局）")
    st.caption("旧版沿用此前公开赛果；核验新版排除已确认弃权、补录已核验赛果，采用同轮旧库排序日期。")
    st.line_chart(sub.reset_index(drop=True).rename_axis("逐局序号").Rating)
    st.dataframe(sub.iloc[::-1].rename(columns={"Date":"日期","Opponent":"对手","Result":"结果","Note1":"赛事","Note2":"轮次","Rating":"赛后等级分"})[["日期","对手","结果","赛事","轮次","赛后等级分"]],hide_index=True,width="stretch")

if not DB.exists(): st.error("缺少赛事数据");st.stop()
if "page" not in st.session_state and st.query_params.get("source"):
    go("对局与复盘",sid=st.query_params["source"])
page=st.radio("浏览",["赛事档案","对局与复盘","棋手历史","V3.3 分析"],horizontal=True,key="page",label_visibility="collapsed")
if page != "对局与复盘" and "source" in st.query_params:
    del st.query_params["source"]
if page=="赛事档案":archive()
elif page=="对局与复盘":replay()
elif page=="棋手历史":players()
else:
    st.title("V3.3 分析")
    items=index()
    st.write(f"已公开核验 {len(items)} 局，共 {sum(i['moves'] for i in items.values()):,} 手。")
    if len(rows("select name from sqlite_master where type='table' and name='game_analysis'")):
        coverage=rows("select count(*) n, count(case when link_status='confirmed' then 1 end) verified, min(coverage_min) coverage from game_analysis").iloc[0]
        st.caption(f"版本化数据库已导入 {int(coverage.n)} 盘，{int(coverage.verified)} 盘已确认赛果归属；最低候选覆盖 {coverage.coverage:.2%}。")
    available=rows(f"select g.record_id,s.source_id,s.event,s.round,s.left_raw,s.right_raw from game_record g join source_pairing s using(source_id) where {CONFIRM_SQL}",CONFIRMED)
    ids={rid for g in items.values() for rid in g["records"]}
    available=available[available.record_id.isin(ids)]
    st.caption(f"其中 {available.source_id.nunique()} 条赛事来源已核对棋谱归属，可进入分析复盘。")
    if len(available):
        rid=pick(available,"record_id","选择已分析对局",lambda r:f"{r['event']} · {r['round']} · {r['left_raw']} 对 {r['right_raw']}")
        st.button("打开分析复盘",on_click=go,args=("对局与复盘",),kwargs={"sid":available[available.record_id==rid].iloc[0].source_id,"selected_record":rid})
