import base64, collections, gzip, hashlib, html, json, pathlib, re, sqlite3, tempfile, os
from urllib.parse import quote
from sgfmill import sgf, boards
R=pathlib.Path(__file__).resolve().parent
F=R/'frontend'
# Keep the legacy filenames and browser storage namespaces unchanged.
PLAYERS={'丁阳':('ding-drills.html','ding-yang'),'刘博东':('liu-drills.html','liu-bodong'),'王早':('zao-drills.html','wang-zao')}

def games_for(CAT, who):
    return [g for g in CAT['games'].values() if g.get('score') and len(g.get('members',[]))!=4
            and who in (g.get('p'),g.get('q')) and who in g['score']['players']]

def player_banks(CAT):
    # Only canonical public profiles with rated solo games, not arbitrary names.
    scored={name for g in CAT['games'].values() if g.get('score') and len(g.get('members',[]))!=4
            for name in g['score']['players'] if name in (g.get('p'),g.get('q'))}
    result={}
    for who in sorted(scored & set(CAT['people'])):
        key='player-'+hashlib.sha256(who.encode('utf-8')).hexdigest()[:24]
        result[who]=PLAYERS.get(who,(key+'-drills.html',key))
    assert len({v[0] for v in result.values()})==len(result)==len({v[1] for v in result.values()})
    return result
LET='ABCDEFGHJKLMNOPQRST'
def toidx(p):return None if p is None else (18-p[0])*19+p[1]
def pt(m):
    return None if m.lower()=='pass' else (int(m[1:])-1,LET.index(m[0]))
def xy(p):return 'pass' if p is None else LET[p[1]]+str(p[0]+1)
def encode(b):
    a=bytearray(91)
    for i in range(361):
        c=b.get(18-i//19,i%19)
        a[i//4]|=(1 if c=='b' else 2 if c=='w' else 0)<<((i%4)*2)
    return base64.b64encode(a).decode()
def advance(board,ko,c,p):
    if p is None:return None
    if p==ko or board.get(*p) is not None: raise ValueError('illegal')
    k=board.play(*p,c.lower())
    if board.get(*p)!=c.lower():raise ValueError('suicide')
    return k
def legal_points(b,ko,c):
    bits=bytearray(46)
    for i in range(361):
        p=(18-i//19,i%19)
        if p==ko or b.get(*p) is not None:continue
        t=b.copy()
        try:advance(t,ko,c,p)
        except ValueError:continue
        bits[i//8]|=1<<(i%8)
    return base64.b64encode(bits).decode()
def rnd(v,n=3):return round(v,n) if v is not None else None


def build(CAT,INDEX,who,key,signature):
    games=games_for(CAT,who)
    out=[];truncated=[];counts=collections.Counter()
    with sqlite3.connect('file:'+str(R/'public_data/archive.sqlite')+'?mode=ro',uri=True) as db:
        for g in sorted(games,key=lambda g:(g.get('date') or g.get('order') or '',g['id'])):
            sc=g['score']; color='B' if sc['black']==who else 'W'; sg=db.execute('select sgf_text from game_record where record_id=? and game_id=?',(g['record'],g['id'])).fetchone()[0]
            game=sgf.Sgf_game.from_bytes(sg.encode(),override_encoding='utf-8'); assert game.get_size()==19
            ix=INDEX[sc['analysis']];d=json.load(gzip.open(R/'public_data/review'/ix['file']));aud=d['audit'];pos=d['positions']
            b=boards.Board(19);ko=None;history=[];steps=[]
            for node in game.get_main_sequence():
                setup=node.get_setup_stones()
                if any(setup):
                    assert not steps and b.apply_setup(*setup)
                c,p=node.get_move()
                if c:
                    history.append((b.copy(),ko,encode(b)))
                    ko=advance(b,ko,c,p);steps.append((c.upper(),p,encode(b)))
            assert len(steps)==len(aud)==len(pos)-1==sc['moves'],g['id']
            found=0
            for a in aud:
                if a['c']!=color or (a.get('l') or 0)<=5:continue
                i=a['i'];assert steps[i-1][0]==color and xy(steps[i-1][1]).lower()==a['m'].lower()
                root=pos[i-1];after=pos[i];assert root['color']==color
                cs=root['candidates'];best=cs[0];assert best['move']==a['top'];assert best['pv'][0]==best['move']
                start,oldko,initial=history[i-1];vb=start.copy();vko=oldko;frames=[];pv=[]
                for j,m in enumerate(best['pv']):
                    c=color if j%2==0 else ('B' if color=='W' else 'W');p=pt(m)
                    try:vko=advance(vb,vko,c,p)
                    except ValueError:
                        truncated.append((g['id'],i,j,m));break
                    pv.append(m);frames.append(encode(vb))
                assert pv and pv[0]==best['move']
                # Actual continuation, including the original erroneous move.
                actual=steps[i-1:min(len(steps),i+11)]
                sign=1 if color=='B' else -1
                cv=lambda wr: rnd((wr if sign==1 else 1-wr)*100,1)
                cand=[]
                for x in cs:
                    cand.append([x['move'],rnd(max(0,sign*(best['scoreLead']-x['scoreLead'])),2),cv(x['winrate']),rnd(sign*x['scoreLead'],2),x['visits']])
                winloss=rnd(cv(root['wr'])-cv(after['wr']),1)
                opp=sc['white'] if color=='B' else sc['black']
                q=dict(id=g['id']+'-'+str(i),game=g['id'],n=i,color=color,year=g['competitionYear'] or int((g.get('date') or g.get('order'))[:4]),date=g.get('date') or g.get('order') or '',event=CAT['events'].get(g['event'],g['event']) if isinstance(CAT['events'],dict) else g['event'],round=g['round'],opp=opp,visits=ix['visits'],phase='布局' if i<=60 else '中盘' if i<=150 else '末段',loss=(a['l'] if rnd(a['l'],3)<=5 else rnd(a['l'],3)),difficulty=rnd(a.get('B'),2),wr0=cv(root['wr']),wr1=cv(after['wr']),lead0=rnd(sign*root['lead'],2),lead1=rnd(sign*after['lead'],2),best=best['move'],wrong=a['m'],candidate=cand,b=initial,last=toidx(steps[i-2][1]) if i>1 else None,legal=legal_points(start,oldko,color),actual=[xy(x[1]) for x in actual],actualFrames=[x[2] for x in actual],pv=pv,pvFrames=frames,cov=rnd(a.get('cov'),5),pvComplete=len(pv)==len(best['pv']))
                out.append(q);found+=1;counts[q['year']]+=1
            assert found==sc['players'][who]['largeLoss'],(g['id'],found,sc['players'][who]['largeLoss'])
    assert len(out)==len({x['id'] for x in out})
    assert len(out)==sum(g['score']['players'][who]['largeLoss'] for g in games)
    assert all(len(x['pv'])==len(x['pvFrames']) and len(x['actual'])==len(x['actualFrames']) for x in out)
    # A bad tail in an engine variation must not prevent future bank updates.
    # Only its replayable legal prefix is kept; the original board and first move remain verified.
    if truncated: print(who,"truncated PV tails",truncated,flush=True)
    for q in out:
        if not isinstance(q['event'],str): q['event']=str(q['event'])
        q['event']=re.sub(r'^tx-(\d+)-',r'第\1届腾赛 · ',q['event'])
    return dict(version=signature,who=who,games=len(games),count=len(out),years=sorted(counts,reverse=True),questions=out,counts=dict(counts),storageKey=key+'-go-drill-v1',sessionKey=key+'-go-drill-session-v1')


def atomic_text(path, value):
    # Replace complete files only; concurrent requests never see partial HTML.
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f: f.write(value)
        os.chmod(tmp,0o644)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def ensure(catalog=None, force=False):
    CAT=catalog if catalog is not None else json.load(gzip.open(F/'catalog.json.gz'))
    INDEX=json.loads((R/'public_data/review/index.json').read_text())['games']
    template=(R/'drill_template.html').read_text()
    builder=pathlib.Path(__file__).read_bytes()
    manifest_path=F/'drill-manifest.json'
    try: manifest=json.loads(manifest_path.read_text())
    except (OSError,ValueError): manifest={}
    result={}
    for who,(filename,key) in player_banks(CAT).items():
        games=sorted(games_for(CAT,who),key=lambda g:g['id'])
        h=hashlib.sha256(template.encode()+builder)
        for g in games:
            item=INDEX[g['score']['analysis']]
            h.update(json.dumps([g,item,CAT['events'].get(g['event'])],ensure_ascii=False,sort_keys=True).encode())
            h.update(hashlib.sha256((R/'public_data/review'/item['file']).read_bytes()).digest())
        signature=h.hexdigest()[:20]
        old=manifest.get(who,{})
        if not force and old.get('version')==signature and (F/filename).is_file():
            result[who]=old;continue
        data=build(CAT,INDEX,who,key,signature)
        payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
        replacements={'__WHO__':html.escape(who),'__WHO_URL__':quote(who),'__GAMES__':str(data['games']),'__COUNT__':str(data['count']),'__OPEN__':str(sum(5<=q['wr0']<=95 for q in data['questions']))}
        rendered=template
        for a,b in replacements.items(): rendered=rendered.replace(a,b)
        assert rendered.count('__QUESTIONS__')==1
        atomic_text(F/filename,rendered.replace('__QUESTIONS__',payload))
        result[who]={'file':filename,'version':signature,'count':data['count'],'games':data['games']}
        print(who,data['games'],'games',data['count'],'questions',flush=True)
    if result!=manifest: atomic_text(manifest_path,json.dumps(result,ensure_ascii=False,sort_keys=True))
    return result


if __name__=='__main__':
    print(ensure())
