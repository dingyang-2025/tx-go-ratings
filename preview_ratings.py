"""Reconstruct the reviewed V2 preview using the original ratings implementation."""
import sqlite3
from pathlib import Path
import pandas as pd
from rating_system import calculate_ratings

def history(database: Path, csv_path: Path, preview: bool):
    data = pd.read_csv(csv_path)
    data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
    if not preview:
        return calculate_ratings(data, version='v2').history
    with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as db:
        excluded = [row[0] for row in db.execute('select legacy_line from game where legacy_line is not null and rating_eligible=0')]
        additions = db.execute('''select g.game_id,g.player1,g.player2,g.winner,g.event,g.round,r.rating_order_date
            from game g left join rating_order_evidence r using(game_id)
            where g.legacy_line is null and g.rating_eligible=1 order by g.rowid''').fetchall()
    data = data.drop(index=[line-2 for line in excluded])
    missing = [row[0] for row in additions if not row[6]]
    if missing:
        raise ValueError(f'{len(missing)} 局缺少已审核的评级排序日期')
    for game_id, p1, p2, winner, event, rnd, date in additions:
        index = max(data.index, default=-1) + 1
        data.loc[index, ['Date','Player1','Player2','Winner','Note1','Note2']] = [pd.Timestamp(date),p1,p2,winner,event,rnd]
    return calculate_ratings(data, version='v2').history
