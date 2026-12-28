"""Streamlit host for the public, read-only tournament site."""
import gzip
import hashlib
import json
import logging
import time
from threading import Thread
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

# Streamlit can hot-reload the entry script while retaining imported modules.
# Refuse stale V3.2 detail logic after the scoring catalog migration.
import importlib
import site_catalog
from performance_v33 import VERSION as PERFORMANCE_VERSION
if getattr(site_catalog, "VERSION", None) != PERFORMANCE_VERSION or not hasattr(site_catalog, "drill_catalog"):
    site_catalog = importlib.reload(site_catalog)

from drill_builder import ensure as update_drill_banks
import submission_inbox
if getattr(submission_inbox, "SCHEMA_REVISION", None) != 2:
    submission_inbox = importlib.reload(submission_inbox)
from submission_inbox import GitHubInbox, SubmissionError, validate

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
st.set_page_config(page_title="腾讯围棋协会数据库", page_icon="⚫", layout="wide", initial_sidebar_state="collapsed")
ui = components.declare_component("association", path=str(FRONTEND))


@st.cache_resource(max_entries=2)
def read_catalog(stamp):
    path = FRONTEND / "catalog.json.gz"
    return json.loads(gzip.decompress(path.read_bytes())), hashlib.sha256(path.read_bytes()).hexdigest()[:14]


def catalog():
    return read_catalog((FRONTEND / "catalog.json.gz").stat().st_mtime_ns)


@st.cache_data(max_entries=6, show_spinner=False)
def selected_game(gid, version, board_stamp, scoring_version):
    data, _ = catalog()
    game = data["games"].get(gid)
    result = site_catalog.detail(game)
    if game and game.get("score") and result and result.get("params", {}).get("version") != scoring_version:
        raise RuntimeError("Scoring detail and catalog versions disagree")
    return result


@st.cache_resource(max_entries=2, show_spinner=False)
def start_drill_refresh(version):
    """Keep the published banks readable while a fallback refresh runs."""
    data, _ = catalog()
    def refresh():
        try:
            update_drill_banks(site_catalog.drill_catalog(data))
        except Exception:
            logging.exception("Drill bank refresh failed; retaining published banks")
    worker = Thread(target=refresh, name="drill-refresh", daemon=True)
    worker.start()
    return worker


def ensure_drills(version):
    # The release contains complete, verified banks. Never block ranking or
    # archive requests on a potentially expensive drill regeneration.
    start_drill_refresh(version)
    try:
        return json.loads((FRONTEND/"drill-manifest.json").read_text())
    except (OSError,ValueError):
        return {}


def intake_token():
    try:
        token = st.secrets.get("SGF_INBOX_TOKEN", "")
        return token if isinstance(token, str) else ""
    except Exception:
        return ""


@st.cache_data(ttl=30, max_entries=2, show_spinner=False)
def pending_games(version, _token):
    if not _token: return []
    data, _ = catalog()
    return GitHubInbox(_token).pending_ids(data["games"])


def submit_message(message, data, token):
    seq = message.get("seq")
    gid = message.get("game_id")
    response = {"seq":seq,"game_id":gid,"ok":False}
    # Do not echo untrusted payload text, URLs, credentials or exception details.
    try:
        if not isinstance(gid,str) or len(gid)>128:
            raise SubmissionError("对局编号不正确")
        if not token:
            raise SubmissionError("投稿暂未开放")
        now=time.monotonic()
        if now-st.session_state.get("last_intake_attempt",float("-inf")) < 5:
            raise SubmissionError("请稍等几秒再提交")
        st.session_state.last_intake_attempt=now
        payload=validate(data["games"].get(gid),"auto",message.get("content"))
        number,duplicate=GitHubInbox(token).submit(payload)
        pending_games.clear()
        response.update(ok=True,receipt=number,message=("已收到相同棋谱" if duplicate else "投稿已收到")+"，待核验。收件编号 #"+str(number))
    except SubmissionError as exc:
        response["message"]=str(exc)
    except Exception:
        response["message"]="收件失败，请稍后重试（未确认收件）"
    return response


def site():
    st.html("""<style>header[data-testid="stHeader"],[data-testid="stToolbar"],footer{display:none}
    .stMainBlockContainer.block-container{max-width:none;padding:0}
    [data-testid="stCustomComponentV1"]{display:block;width:100%;border:none}
    </style>""")
    data, version = catalog()
    drills = ensure_drills(version)
    token=intake_token()
    message = st.session_state.get("association_view")
    if (isinstance(message, dict) and isinstance(message.get("seq"),str)
            and 0<len(message["seq"])<=64 and message["seq"]!=st.session_state.get("handled")):
        st.session_state.handled = message["seq"]
        if message.get("action")=="submit_sgf":
            st.session_state["intake_receipt"] = submit_message(message,data,token)
        route = message.get("route") if message.get("action")!="submit_sgf" else None
        if isinstance(route, dict) and all(isinstance(k,str) and isinstance(v,str) and len(v)<=500 for k,v in route.items()):
            st.session_state["local_route"] = route if message.get("browserHistory") else None
            if not message.get("browserHistory") and dict(st.query_params) != route:
                st.query_params.from_dict(route)
    route = st.session_state.get("local_route")
    if route is None:
        route = dict(st.query_params)
    if "source" in route and route["source"] in data["sources"]:
        route = {"page":"game","id":data["sources"][route["source"]], **({"move": route["move"]} if "move" in route else {})}
    payload = None
    if route.get("page") in ("game","games") and route.get("id") in data["games"]:
        payload = selected_game(route["id"],version,(ROOT/"review_board.html").stat().st_mtime_ns,PERFORMANCE_VERSION)
    try:
        pending = pending_games(version, token)
        st.session_state["pending_games"] = pending
    except Exception:
        pending = st.session_state.get("pending_games", [])
        receipt = st.session_state.get("intake_receipt")
        if receipt and receipt.get("ok") and not data["games"].get(receipt["game_id"],{}).get("record"):
            pending=sorted(set(pending)|{receipt["game_id"]})
    ui(version=version, route=route, ack=st.session_state.get("handled"), detail=payload, drills=drills,
       intake=bool(token), pending_games=pending, intake_receipt=st.session_state.get("intake_receipt"),
       key="association_view", default=None)


def legacy_address():
    site()


st.navigation([st.Page(site,title="腾讯围棋协会",default=True),
               st.Page(legacy_address,title="赛事档案",url_path="archive_app")],position="hidden").run()
