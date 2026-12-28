"""Private anonymous game-record intake. No public DB writes, no URL fetching."""
import base64
import datetime as dt
import hashlib
import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from sgfmill import boards, sgf, sgf_grammar

REPO = "dingyang-2025/tx-go-ratings-inbox"
API = "https://api.github.com/repos/" + REPO + "/issues"
MAX_BYTES = 32 * 1024
SCHEMA_REVISION = 2
STATES = {"已核验赛果", "胜负已录"}
LOCK = threading.Lock()

class SubmissionError(ValueError):
    pass

def can_submit(g):
    return (isinstance(g, dict) and isinstance(g.get("id"), str)
            and 0 < len(g["id"]) <= 128 and g.get("state") in STATES
            and not g.get("record") and bool(g.get("win"))
            and (g.get("eligible") is True or len(g.get("members", [])) == 4))

def _sgf_structure(text):
    # Reject surrounding garbage, multiple independent game trees and excessive nesting;
    # brackets and escaped characters inside SGF property values are not tree delimiters.
    depth = nodes = 0
    closed = value = escaped = False
    for ch in text:
        if closed:
            if not ch.isspace(): raise SubmissionError("只接受一局完整 SGF")
        elif value:
            if escaped: escaped = False
            elif ch == "\\": escaped = True
            elif ch == "]": value = False
        elif ch == "[":
            if depth == 0: raise SubmissionError("SGF 格式不正确")
            value = True
        elif ch == "(":
            depth += 1
            if depth > 40: raise SubmissionError("SGF 变化分支过深")
        elif ch == ")":
            depth -= 1
            if depth == 0: closed = True
            elif depth < 0: raise SubmissionError("SGF 格式不正确")
        elif ch == ";":
            nodes += 1
            if nodes > 1500: raise SubmissionError("SGF 节点过多")
        elif depth == 0 and not ch.isspace():
            raise SubmissionError("SGF 格式不正确")
    if not closed or value or depth or not text.startswith("("):
        raise SubmissionError("SGF 不完整")

def _sgf_key(text):
    _sgf_structure(text)
    try:
        trees = sgf_grammar.parse_sgf_collection(text.encode("utf-8"))
        if len(trees) != 1: raise SubmissionError("只接受一局棋谱")
        game = sgf.Sgf_game.from_coarse_game_tree(trees[0], override_encoding="utf-8")
        root = game.get_root()
        if game.get_size() != 19 or (root.has_property("GM") and root.get("GM") != 1):
            raise SubmissionError("只接受 19 路围棋棋谱")
        board = boards.Board(19)
        setup = root.get_setup_stones()
        if any(setup) and not board.apply_setup(*setup):
            raise SubmissionError("起始摆子不合法")
        expected = root.get("PL") if root.has_property("PL") else ("w" if len(setup[0]) >= 2 and not setup[1] else "b")
        ko = None
        moves = []
        for i, node in enumerate(game.get_main_sequence()):
            if i and any(node.get_setup_stones()): raise SubmissionError("实战途中含摆子")
            if node.has_property("B") and node.has_property("W"):
                raise SubmissionError("同一节点含黑白两手")
            for prop in ("B","W"):
                if node.has_property(prop) and len(node.get_raw_list(prop)) != 1:
                    raise SubmissionError("同一节点含多个着手")
            color, point = node.get_move()
            if color is None: continue
            if color != expected: raise SubmissionError("黑白落子顺序不合法")
            expected = "w" if color == "b" else "b"
            if point is None: ko = None
            else:
                if point == ko or board.get(*point) is not None:
                    raise SubmissionError("存在打劫或占点冲突")
                ko = board.play(*point, color)
                if board.get(*point) != color: raise SubmissionError("存在自提")
            moves.append([color, point])
        if not moves: raise SubmissionError("棋谱没有实战着手")
        return json.dumps([19,[sorted(s) for s in setup],moves],separators=(",",":"))
    except SubmissionError: raise
    except (ValueError, TypeError, IndexError, KeyError, AttributeError, RecursionError, AssertionError):
        raise SubmissionError("无法解析 SGF，请检查棋谱格式") from None

def _link_key(text):
    if len(text)>4096 or any(ord(c)<33 or ord(c)==127 for c in text):
        raise SubmissionError("腾讯围棋链接格式不正确")
    try:
        u = urllib.parse.urlsplit(text)
        if u.scheme != "https" or u.netloc.lower() != "h5.txwq.qq.com" or u.path != "/txwqshare/index.html" or u.fragment or "#" in text:
            raise SubmissionError("请填写腾讯围棋的 HTTPS 分享链接")
        if re.search(r"%(?![0-9a-fA-F]{2})",u.query):
            raise SubmissionError("链接编码不正确")
        values = urllib.parse.parse_qs(u.query, keep_blank_values=True, max_num_fields=80, errors="strict").get("chessid",[])
        if len(values)!=1 or not re.fullmatch(r"[0-9]{1,30}",values[0]):
            raise SubmissionError("链接缺少唯一有效的棋谱编号")
        return values[0].lstrip("0") or "0"
    except SubmissionError: raise
    except (ValueError, UnicodeError): raise SubmissionError("腾讯围棋链接格式不正确") from None

def yike_sgf_id(text):
    """Accept only the existing public Yike SGF detail URL format, never fetch it."""
    if len(text)>4096 or any(ord(c)<33 or ord(c)==127 for c in text):
        raise SubmissionError("弈客围棋链接格式不正确")
    try:
        u = urllib.parse.urlsplit(text)
        if u.scheme != "https" or u.netloc.lower() != "home.yikeweiqi.com" or u.path != "/mobile.html":
            raise SubmissionError("请填写弈客围棋的 HTTPS 棋谱分享链接")
        if not u.fragment.startswith("/sgf/detail?") or u.fragment.count("?") != 1 or "#" in u.fragment:
            raise SubmissionError("弈客围棋链接缺少棋谱详情")
        if re.search(r"%(?![0-9a-fA-F]{2})",u.query+" "+u.fragment):
            raise SubmissionError("链接编码不正确")
        values = urllib.parse.parse_qs(u.fragment.split("?",1)[1],keep_blank_values=True,max_num_fields=20,errors="strict")
        ids = values.get("id",[])
        if len(ids)!=1 or not re.fullmatch(r"[0-9]{1,15}",ids[0]) or int(ids[0])<=0 or values.get("type")!=["0"]:
            raise SubmissionError("弈客链接缺少唯一有效的棋谱编号或 type=0")
        return str(int(ids[0]))
    except SubmissionError: raise
    except (ValueError, UnicodeError): raise SubmissionError("弈客围棋链接格式不正确") from None

def validate(game, kind, value):
    if not can_submit(game): raise SubmissionError("该对局已有棋谱、不是实战或已失效")
    if kind not in ("sgf","tencent","yike","auto") or not isinstance(value,str):
        raise SubmissionError("请选择 SGF、腾讯围棋或弈客围棋链接")
    try:
        if len(value.encode("utf-8"))>MAX_BYTES: raise SubmissionError("投稿内容超过 32 KB")
    except UnicodeError: raise SubmissionError("文字编码不正确") from None
    text=value.strip().lstrip("\ufeff").strip()
    if not text or "\x00" in text: raise SubmissionError("请填写有效棋谱")
    if kind=="auto":
        if text.startswith("("): kind="sgf"
        elif text.startswith("https://"):
            try: host=urllib.parse.urlsplit(text).netloc.lower()
            except ValueError: raise SubmissionError("分享链接格式不正确") from None
            if host=="h5.txwq.qq.com": kind="tencent"
            elif host=="home.yikeweiqi.com": kind="yike"
            else: raise SubmissionError("仅支持腾讯围棋或弈客围棋 HTTPS 分享链接")
        else: raise SubmissionError("请粘贴完整 SGF、腾讯围棋或弈客围棋分享链接")
    key=_sgf_key(text) if kind=="sgf" else yike_sgf_id(text) if kind=="yike" else _link_key(text)
    digest=hashlib.sha256(json.dumps([game["id"],kind,key],ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    return {"game_id":game["id"],"kind":kind,"content":text,"digest":digest,
            "match":{k:game.get(k) for k in ("event","round","board","date","p","q","win")}}

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

class GitHubInbox:
    def __init__(self, token, request=None):
        if not isinstance(token,str) or not token.strip(): raise SubmissionError("投稿暂未开放")
        self.token=token
        self.request=request or self._request

    def _request(self, method, url, payload=None):
        data=json.dumps(payload,ensure_ascii=True).encode() if payload is not None else None
        req=urllib.request.Request(url,data=data,method=method,headers={
            "Authorization":"Bearer "+self.token, "Accept":"application/vnd.github+json",
            "X-GitHub-Api-Version":"2022-11-28","Content-Type":"application/json",
            "User-Agent":"Tencent-Go-Record-Inbox"})
        try:
            with urllib.request.build_opener(NoRedirect).open(req,timeout=10) as res:
                return json.loads(res.read(4*1024*1024))
        except (urllib.error.URLError,TimeoutError,ValueError,OSError):
            raise SubmissionError("收件箱暂不可用，请稍后重试（未确认收件）") from None

    def pending_ids(self, games):
        """Only expose existing eligible game IDs, never private issue contents."""
        result=set()
        for page in range(1,41):
            items=self.request("GET",API+"?state=open&per_page=50&page="+str(page))
            if not isinstance(items,list): raise SubmissionError("收件箱暂不可用")
            for issue in items:
                if "pull_request" in issue: continue
                try:
                    body=issue["body"]
                    if "<!-- submission-v1 -->" not in body: continue
                    raw=body.split("```text\n",1)[1].split("\n```",1)[0]
                    payload=json.loads(base64.b64decode(raw,validate=True))
                    gid=payload["game_id"]
                    if not can_submit(games.get(gid)): continue
                    if issue["title"]!="SGF投稿 "+payload["digest"]: continue
                    if validate(games[gid],payload["kind"],payload["content"])!=payload: continue
                    result.add(gid)
                except (ValueError,TypeError,KeyError,IndexError,AttributeError):
                    continue
            if len(items)<50: return sorted(result)
        raise SubmissionError("收件箱待整理")

    def submit(self,payload):
        title="SGF投稿 "+payload["digest"]
        day=dt.datetime.now(dt.timezone.utc).date().isoformat()
        # A process lock serializes read/check/create. Every request rechecks durable history.
        # Fail closed at a bounded archival threshold rather than accepting duplicates blindly.
        with LOCK:
            daily=0
            for page in range(1,41):
                items=self.request("GET",API+"?state=all&sort=created&direction=desc&per_page=50&page="+str(page))
                if not isinstance(items,list): raise SubmissionError("收件箱暂不可用")
                for issue in items:
                    if "pull_request" in issue: continue
                    if issue.get("title")==title and isinstance(issue.get("number"),int) and issue["number"]>0:
                        return issue["number"],True
                    if str(issue.get("created_at","")).startswith(day): daily+=1
                if len(items)<50: break
            else: raise SubmissionError("收件箱待整理，请稍后再试")
            if daily>=200: raise SubmissionError("今日投稿已达上限，请明日再试")
            encoded=base64.b64encode(json.dumps(payload,ensure_ascii=False,separators=(",",":")).encode()).decode("ascii")
            # Base64 prevents untrusted text from rendering Markdown, pings or embedded URLs.
            body="待人工核验；不得直接修改公开赛果。\n\n<!-- submission-v1 -->\n\n```text\n"+encoded+"\n```"
            if len(body.encode())>60000: raise SubmissionError("投稿内容过大")
            issue=self.request("POST",API,{"title":title,"body":body})
            if not isinstance(issue,dict) or issue.get("title")!=title or type(issue.get("number"))!=int or issue["number"]<=0:
                raise SubmissionError("未确认收件成功，请稍后重试")
            return issue["number"],False
