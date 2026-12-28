"use strict";
const sections=[["名次积分","standings"],["轮次成绩","rounds"]];
function orderedStages(ids){
 const priority=id=>shortEvent(id).includes("个人赛预选")?0:shortEvent(id).includes("个人赛")?1:shortEvent(id).includes("团体赛预选")?2:3;
 return [...ids].sort((a,b)=>priority(a)-priority(b)||nat(a,b));
}
function stageCard(id,label,caption){
 return '<a class="card" href="'+e(publicBase()+"?"+encoded({page:"events",event:id}))+'" data-route="'+e(encoded({page:"events",event:id}))+'"><strong>'+e(label)+' ›</strong>'+(caption?'<small>'+e(caption)+'</small>':'')+'</a>';
}
function eventPage(){
 const id=route.event||"";
 if(!id){
  let out='<h1>赛事档案</h1>';
  for(const family of ["腾讯围棋大赛","其他赛事"]){
   const editions=[...new Set(stageKeys.filter(id=>series(id)===family).map(editionKey))];
   out+='<h2>'+family+'</h2><div class="grid">'+editions.map(k=>{
    const stages=orderedStages(stageKeys.filter(id=>editionKey(id)===k));
    return stageCard(stages[0],edition(stages[0])?'第'+edition(stages[0])+'届':eventLabel(stages[0]),
      edition(stages[0])?[...new Set(stages.map(s=>shortEvent(s).startsWith("团体")?"团体赛":"个人赛"))].join(" · ")+"　查成绩":"");
   }).join("")+'</div>';
  }
  return out;
 }
 if(!own(events,id))return empty("未找到已公开的赛事。")+link("浏览历届",{page:"events"});
 const stages=orderedStages(stageKeys.filter(k=>editionKey(k)===editionKey(id)));
 const isTeam=(shortEvent(id).startsWith("团体")||id==="第二届捉早杯");
 const tab=route.view==="rounds"?"rounds":"standings";
 let html=link("‹ 历届赛事",{page:"events"},"crumb")+'<h1>'+e(edition(id)?"第"+edition(id)+"届腾讯围棋大赛":eventLabel(id))+'</h1>'+
 '<div class="controls">'+selectField("赛制 / 阶段 / 组别","event",stages.map(k=>[k,shortEvent(k)]),id)+'</div>'+
 '<div class="tabs">'+sections.map(([title,v])=>link(title,{page:"events",event:id,view:v==="standings"?null:v},tab===v?"active":"")).join("")+'</div>';
 if(tab==="rounds")return html+roundResults(id);
 const tables=catalog.ranks[id]||{};
 const primary=Object.keys(tables).filter(k=>!k.includes("多胜"));
 function priority(k){
  if(k.includes("最终")||k==="排名"||k==="积分")return 0;
  if(k.includes("混合"))return 1;
  if(k.includes("外卡")||k.includes("原始"))return 3;
  return 2;
 }
 primary.sort((a,b)=>priority(a)-priority(b)||nat(a,b));
 const extra=Object.keys(tables).filter(k=>!primary.includes(k));
 html+='<h2>'+ (isTeam?"队伍名次与积分":"名次与积分")+'</h2>';
 if(!primary.length)html+=empty("当前范围暂无已公开的正式名次或积分表。");
 else{
  const book=primary.includes(route.book)?route.book:primary[0];
  if(primary.length>1)html+='<div class="controls">'+selectField("榜单范围","book",primary,book)+'</div>';
  html+='<p class="sub">'+e(eventLabel(id)+" · "+book)+'</p>'+standingTable(tables[book]);
 }
 for(const k of extra)html+='<details><summary>'+e(k)+'</summary>'+standingTable(tables[k])+'</details>';
 const parent=id.replace(/(预选赛|现场赛)$/,"");
 if(isTeam&&parent!==id&&catalog.ranks[parent])html+=link("本届团体赛汇总榜（未细分阶段） ›",{page:"events",event:parent});
 return html;
}
function standingTable(items){
 if(!items.length)return empty("暂无公开行。");
 const cols=[...new Set(items.flatMap(Object.keys))].filter(k=>k!=="原始姓名"),order=["排名","名次","姓名","选手名","队伍","BG","积分","个人积分"];
 cols.sort((a,b)=>(order.includes(a)?order.indexOf(a):100)-(order.includes(b)?order.indexOf(b):100));
 return rankTable(cols,items.map(r=>cols.map(c=>["姓名","选手名"].includes(c)?personLink(r[c]):e(r[c]??"—"))));
}
function roundResults(id){
 const isTeamSummary=shortEvent(id)==="团体赛";
 let rows=allGames.filter(g=>g.event===id||(isTeamSummary&&g.event.startsWith(id)));
 if(isTeamSummary&&rows.length){
  const groups=[...new Set(rows.map(g=>g.event))].sort(nat);
  return '<p class="sub">选择阶段查看队伍对阵与台次。</p><div class="tabs">'+groups.map(k=>link(shortEvent(k),{page:"events",event:k,view:"rounds"})).join("")+'</div>';
 }
 if(!rows.length)return empty("这个范围没有逐局公开记录。");
 const rounds=[...new Set(rows.map(g=>g.round).filter(Boolean))].sort(nat);
 const chosen=rounds.includes(route.round)?route.round:rounds[0]||"";
 if(chosen)rows=rows.filter(g=>g.round===chosen);
 rows.sort((a,b)=>nat(a.board||"",b.board||"")||nat(a.id,b.id));
 let out='<div class="controls">'+(rounds.length?selectField("轮次","round",rounds,chosen):"")+'</div>'+
 '<small>'+rows.length+' 条赛事记录 · '+rows.filter(g=>g.record).length+' 条有公开棋谱</small>';
 const grouped=new Map();
 for(const g of rows){
  const label=g.leftTeam&&g.rightTeam?[g.leftTeam,g.rightTeam].sort(nat).join(" 对 "):"";
  if(!grouped.has(label))grouped.set(label,[]);
  grouped.get(label).push(g);
 }
 for(const [label,group] of grouped){
  if(label)out+='<h3>'+e(label)+'</h3>';
  else if(shortEvent(id).includes("团体"))out+='<p class="sub">按公开台次展示。缺少可核实的队伍配对时，保留双方与台次。</p>';
  out+=group.map(g=>gameRow(g)).join("");
 }
 return out;
}
function gamesPage(){
 const mode=route.mode==="all"?"all":"sgf",who=(route.who||"").trim(),other=(route.other||"").trim();
 const year=route.year||"",scope=route.scope||"",result=route.result||"", scored=route.scored||"";
 let rows=allGames.filter(g=>mode==="all"||g.record);
 if(who||other)rows=rows.filter(g=>{
  const match=(a,b)=>(!who||String(a||"").includes(who))&&(!other||String(b||"").includes(other));
  const [a,b]=sidesOf(g);return a.some(x=>b.some(y=>match(x,y)||match(y,x)));
 });
 rows=rows.filter(g=>(!scope||scopeMatch(g,scope))&&(!year||String(g.competitionYear)===year)&&
  (!scored||(scored==="yes"?!!g.score:!g.score))&&
  (!result||(result==="black"?g.score&&g.win===g.score.black:result==="white"?g.score&&g.win===g.score.white:
   result==="win"?who&&won(g,who)===true:result==="loss"?who&&won(g,who)===false:g.state===result)));
 rows=recent(rows);
 if(route.sort==="edition")rows.sort((a,b)=>edition(b.event)-edition(a.event));
 const years=[...new Set(allGames.map(g=>g.competitionYear).filter(Boolean))].sort().reverse();
 const selected=games[route.id],mobile=matchMedia("(max-width:760px)").matches;
 if(selected&&(mobile||route.collapse==="yes"))return gamePage(true);
 let html=backLink()+'<div class="head"><h1>对局档案</h1><div class="tabs">'+[["sgf","有棋谱"],["all","全部对局"]].map(([v,s])=>link(s,{...route,mode:v,pg:null,id:null},mode===v?"active":"")).join("")+'</div></div>'+
 '<div class="controls">'+searchField("棋手","who",who,"names")+searchField("对手","other",other,"names")+
 selectField("赛事","scope",[["","全部赛事"],...scopes()],scope)+selectField("赛事年度","year",[["","全部年份"],...years],year)+'</div>'+
 '<div class="controls">'+selectField("赛果","result",[["","全部赛果"],["win","指定棋手胜"],["loss","指定棋手负"],["black","黑胜（已知黑白）"],["white","白胜（已知黑白）"],["确认弃权","弃权"],["轮空","轮空"]],result)+
 selectField("评分","scored",[["","全部状态"],["yes","已评分"],["no","未评分"]],scored)+selectField("排序","sort",[["edition","届次从新到旧"],["date","日期从新到旧"]],route.sort||"date")+
 link("清除筛选",{page:"games"})+'</div><p class="sub">'+rows.length+' 条 · 指定棋手胜负按第一个姓名匹配；年份按赛事所属年度。</p>';
 if(!rows.length)return html+empty("没有符合条件的对局。可调整筛选或切换全部对局。");
 const list=visiblePage(rows,part=>part.map(g=>gameRow(g)).join(""),20);
 return html+'<div class="split"><section class="listpane" id="results-list">'+list+'</section><section class="desktop">'+(selected?gamePage(true):empty("选一局查看赛果或打开棋盘。"))+'</section></div>';
}
function gamePage(inList=false){
 const g=games[route.id];
 if(!g)return empty("未找到这条公开对局。")+link("查找对局",{page:"games"});
 let out=(inList?link("‹ 返回筛选结果",{...route,id:null,collapse:null},"crumb"):backLink())+
 '<div class="crumb">'+evtLink(g)+'　'+(g.round?link(g.round,{page:"events",event:g.event,view:"rounds",round:g.round}):"")+" "+e(g.board)+'</div>';
 if(inList&&matchMedia("(min-width:761px)").matches)out+=link(route.collapse==="yes"?"展开列表":"收起列表",{...route,collapse:route.collapse==="yes"?null:"yes"},"crumb");
 if(g.members?.length===4){
  out+='<h2>联棋 · '+sidesOf(g).map(side=>side.map(personLink).join(" / ")).join(" 对 ")+'</h2>';
  if(g.score)out+='<p>● 黑方 '+e(g.score.black)+'　○ 白方 '+e(g.score.white)+' · '+e(g.win)+'胜</p>'+rankTable(["落子者","发挥分"],Object.entries(g.score.players).map(([n,v])=>[personLink(n),num(v.score)]));
 }else if(g.score){
  const s=g.score;
  out+='<div class="board-head"><b>● '+personLink(s.black)+' '+(g.win===s.black?"胜":"负")+'　<strong>'+num(s.players[s.black].score)+'</strong></b>'+
  '<b>○ '+personLink(s.white)+' '+(g.win===s.white?"胜":"负")+'　<strong>'+num(s.players[s.white].score)+'</strong></b></div><small>全局发挥分 · '+s.moves+' 手</small>';
 }else out+='<h2>'+personLink(g.p)+'　对　'+personLink(g.q)+'</h2>';
 out+='<p>'+e(g.result||(g.win?g.win+"胜":g.state))+'　<span class="tag">'+e(gameStatus(g))+'</span></p>';
 if(g.recordResultConflict)out+='<p class="sub">棋谱原始结果与正式赛果存在差异，赛事结果以管理员核验的记录为准。</p>';
 if(g.recordColorInferred)out+='<p class="sub">历史棋谱未注明执色，结合正式赛果与AI末端局面推定黑白。</p>';
 if(g.recordTailCorrected)out+='<p class="sub">原始棋谱尾段第282、284手同色连续落子，已剔除这两手后评分，正式赛果不变。</p>';
 if(g.recordIncomplete)out+='<p class="sub">历史原谱未记录结束，胜负以正式赛果为准，评分仅针对已记录的着法。</p>';
 if(!g.eligible)out+='<p class="sub">'+e(g.state)+' · 不计入个人等级分'+(g.forfeit?" · 原表弃权方 "+e(g.forfeit):"")+'</p>';
 if(g.leftTeam||g.rightTeam)out+='<p>'+e(g.leftTeam||"队伍未收录")+" 对 "+e(g.rightTeam||"队伍未收录")+'</p>';
 if(g.members?.length)out+=rankTable(["方","落子顺序","成员"],g.members.map(m=>[e(({B:"黑",W:"白"})[m.side]||m.side),e(m.ordinal),e(m.name_raw)]));
 if(g.record)out+='<div id="board-slot" data-id="'+e(g.id)+'"><p class="sub">读取本局棋谱…</p></div>';
 else if(isPending(g))out+='<p id="pending-note" class="empty">棋谱已收到，等待管理员核验。核验通过后将开放回放，无需重复上传。</p>';
 else if(canIntake(g))out+=intakeForm(g);
 else out+=empty(g.state==="轮空"?"轮空记入赛程，没有实战棋谱。":"这局暂无公开棋谱，可查看赛果与参赛者。");
 out+='<details><summary>成绩与计分依据</summary><p>'+e(g.source?[g.source,g.sheet].filter(Boolean).join(" · "):"历史公开赛果")+'</p>'+
 '<p>档案日期 '+e(g.date||"未载")+' · 评级排序日期 '+e(g.order||"未载")+'</p>'+
 (g.rating?rankTable(["棋手","赛后等级分","变化","K × 权重"],Object.entries(g.rating).map(([n,v])=>[personLink(n),num(v[0]),delta(v[1]),v[2]+" × "+v[3]])):"")+'</details>';
 return out;
}
function mountBoard(){
 const slot=$("#board-slot");if(!slot||slot.querySelector("iframe"))return;
 const d=detailCache.get(slot.dataset.id);if(!d)return;
 slot.replaceChildren();
 if(d.issue){const alert=document.createElement("p");alert.textContent=d.issue;slot.append(alert);}
 const frame=document.createElement("iframe");frame.className="boardframe";frame.title="互动复盘";frame.dataset.initialMove=route.move??"";frame.dataset.gameId=d.id;frame.dataset.shareBase=publicBase();frame.srcdoc=d.board;
 frame.onload=()=>{const doc=frame.contentDocument;if(!doc)return;
  const resize=()=>{const h=Math.ceil(doc.querySelector("main")?.getBoundingClientRect().bottom||0)+12;
   if(h>50&&frame.style.height!==h+"px")frame.style.height=h+"px";};
  new ResizeObserver(resize).observe(doc.body);resize();
 };
 slot.append(frame);
 const details=document.createElement("details");
 const caption=document.createElement("summary");caption.textContent="棋谱、来源与分析参数";details.append(caption);
 if(d.link){const p=document.createElement("p");if(/^https?:\/\//i.test(d.link)){const a=document.createElement("a");a.href=d.link;a.textContent="原始棋谱链接";a.target="_blank";a.rel="noopener noreferrer";p.append(a);}else p.textContent=d.link;details.append(p);}
 if(games[d.id].score){const p=document.createElement("p"),m=d.params||{};p.textContent=["评分版本 "+(m.version||"未载"),"KataGo visits "+(m.visits??"未载"),"最低候选覆盖 "+pct(m.coverage,2)].join(" · ");details.append(p);}
 const box=document.createElement("textarea");box.id="sgf-text";box.readOnly=true;box.value=d.sgf;box.style.width="100%";box.rows=4;box.setAttribute("aria-label","完整 SGF 文本");details.append(box);
 const copy=document.createElement("button");copy.id="copy-sgf";copy.textContent="复制完整 SGF";
 const status=document.createElement("span");status.id="copy-status";status.className="copy-feedback";status.setAttribute("role","status");
 slot.prepend(copy,status);slot.append(details);
}

function intakeForm(g){
 return '<form id="intake-form" data-game="'+e(g.id)+'" class="intake"><h3>上传棋谱</h3>'+
 '<p class="sub">匿名投稿，将由管理员核验后关联本局。不会直接修改赛果、等级分或评分。</p>'+
 '<label id="intake-content-label">棋谱<textarea id="intake-content" rows="5" maxlength="32768" required placeholder="粘贴 SGF 文本、腾讯围棋或弈客围棋分享链接"></textarea></label>'+
 '<label id="intake-file-label">或选择 SGF 文件<input id="intake-file" type="file" accept=".sgf,text/plain"></label>'+
 '<button type="submit" class="action">提交棋谱</button> <span id="intake-status" role="status" aria-live="polite"></span></form>';
}
