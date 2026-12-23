"""Replay main-line SGF into immutable snapshots for the local web view."""
from pathlib import Path
import json
from sgfmill import boards, sgf

TEMPLATE = Path(__file__).with_name("review_board.html")
LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"

def playback(text):
    game = sgf.Sgf_game.from_bytes(text.encode(), override_encoding="utf-8")
    size = game.get_size()
    if not 2 <= size <= len(LETTERS):
        raise ValueError("暂不支持此棋盘尺寸")
    board = boards.Board(size)
    frames = []
    ko = None
    def snapshot(color=None, point=None):
        stones = ["".join(board.get(y,x) or "." for x in range(size)) for y in reversed(range(size))]
        return {"stones":stones,"color":color,"move":LETTERS[point[1]]+str(point[0]+1) if point else None,
                "last":[point[1],size-1-point[0]] if point else None}
    frames.append(snapshot())
    for node in game.get_main_sequence():
        setup = node.get_setup_stones()
        if any(setup):
            if not board.apply_setup(*setup):
                raise ValueError("原谱摆子存在无气棋块")
            ko=None
            frames[-1]=snapshot()
        color,point=node.get_move()
        if color is None: continue
        if point is None:
            ko=None
        elif point==ko or board.get(*point) is not None:
            return frames, f"第 {len(frames)} 手出现劫或占点冲突，显示至上一合法局面。"
        else:
            ko=board.play(*point,color)
            if board.get(*point)!=color:
                return frames, f"第 {len(frames)} 手出现自提，显示至上一合法局面。"
        frames.append(snapshot(color,point))
    return frames,None

def review_html(frames,analysis):
    payload=json.dumps({"frames":frames,"analysis":analysis},ensure_ascii=True,allow_nan=False).replace("<","\\u003c")
    return TEMPLATE.read_text().replace("__REVIEW_DATA__",payload)
