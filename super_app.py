"""Streamlit host for the public, read-only tournament site."""
import gzip
import hashlib
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from site_catalog import detail

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
st.set_page_config(page_title="腾讯围棋协会", page_icon="⚫", layout="wide", initial_sidebar_state="collapsed")
ui = components.declare_component("association", path=str(FRONTEND))


@st.cache_resource(max_entries=2)
def read_catalog(stamp):
    path = FRONTEND / "catalog.json.gz"
    return json.loads(gzip.decompress(path.read_bytes())), hashlib.sha256(path.read_bytes()).hexdigest()[:14]


def catalog():
    return read_catalog((FRONTEND / "catalog.json.gz").stat().st_mtime_ns)


@st.cache_data(max_entries=6, show_spinner=False)
def selected_game(gid, version, board_stamp):
    data, _ = catalog()
    return detail(data["games"].get(gid))


def site():
    st.html("""<style>header[data-testid="stHeader"],[data-testid="stToolbar"],footer{display:none}
    .stMainBlockContainer.block-container{max-width:none;padding:0}
    [data-testid="stCustomComponentV1"]{display:block;width:100%;height:100dvh!important;border:none}
    [data-testid="stMain"]{overflow:hidden}</style>""")
    data, version = catalog()
    message = st.session_state.get("association_view")
    if isinstance(message, dict) and message.get("seq") != st.session_state.get("handled"):
        st.session_state.handled = message.get("seq")
        route = message.get("route", {})
        if isinstance(route, dict) and all(isinstance(k,str) and isinstance(v,str) and len(v)<=500 for k,v in route.items()):
            st.session_state["local_route"] = route if message.get("browserHistory") else None
            if not message.get("browserHistory") and dict(st.query_params) != route:
                st.query_params.from_dict(route)
    route = st.session_state.get("local_route")
    if route is None:
        route = dict(st.query_params)
    if "source" in route and route["source"] in data["sources"]:
        route = {"page":"game","id":data["sources"][route["source"]]}
    payload = None
    if route.get("page") in ("game","games") and route.get("id") in data["games"]:
        payload = selected_game(route["id"],version,(ROOT/"review_board.html").stat().st_mtime_ns)
    ui(version=version, route=route, ack=st.session_state.get("handled"), detail=payload,
       key="association_view", default=None)


def legacy_address():
    site()


st.navigation([st.Page(site,title="腾讯围棋协会",default=True),
               st.Page(legacy_address,title="赛事档案",url_path="archive_app")],position="hidden").run()
