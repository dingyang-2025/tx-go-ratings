"use strict";
function editionKey(id){return id.startsWith("tx-")?id.split("-").slice(0,2).join("-"):id;}
function scopeMatch(g,key){return !key||g.event===key||editionKey(g.event)===key||(shortEvent(key)==="团体赛"&&g.event.startsWith(key));}
function scopes(){
 const keys=[...new Set(stageKeys.map(editionKey))];
 return keys.flatMap(key=>{
  const stages=stageKeys.filter(id=>editionKey(id)===key);
  return key.startsWith("tx-")?[[key,"第"+key.split("-")[1]+"届 · 全部阶段"],...stages.map(id=>[id,"　"+eventLabel(id)])]:[[key,eventLabel(key)]];
 });
}
function ladder(){
 return Object.entries(people).filter(([,v])=>v.games.length>=5)
 .sort((a,b)=>b[1].rating-a[1].rating||nat(a[0],b[0]));
}
function cutoff(months){
 const now=new Date(), day=now.getDate();
 now.setDate(1);now.setMonth(now.getMonth()-months);
 const last=new Date(now.getFullYear(),now.getMonth()+1,0).getDate();
 now.setDate(Math.min(day,last));return now.toLocaleDateString("sv-SE");
}
function honorTags(name,person,wins=null){
 const count=wins??person.games.reduce((total,id)=>total+(games[id]?.win===name?1:0),0);
 return [person.champion?["腾冠","champion"]:"",count>=100?["百胜","hundred"]:""].filter(Boolean)
 .map(([label,kind])=>'<span class="tag honor '+kind+'">'+label+'</span>').join("");
}
function rankPage(){
 const kind=route.changeKind||"year", activity=route.activity||"active", months=Number(route.period||24);
 const latest=recent(allGames.filter(g=>g.eligible&&g.source&&g.order))[0];
 const selected=route.changeEvent||editionKey(latest.event);
 const round=route.changeRound||"", threshold=cutoff(months), year=String(new Date().getFullYear());
 const allRows=ladder();
 let list=allRows.map(([n,p],i)=>{
  const history=p.games.map(id=>games[id]);
  let sample;
  if(kind==="ten")sample=history.slice(-10);
  else if(kind==="year")sample=history.filter(g=>g.order?.startsWith(year));
  else sample=history.filter(g=>scopeMatch(g,selected)&&(!round||(g.round===round&&g.roundCertain!==false)));
  const diff=sample.length?sample.reduce((sum,g)=>sum+g.rating[n][1],0):null;
  return {n,p,rank:i+1,diff,count:sample.length};
 }).filter(({p})=>activity==="all"||(activity==="active"?p.last>=threshold:p.last<threshold)).map((row,i)=>({...row,rank:i+1})).filter(({n})=>n.includes((route.search||"").trim()));
 if(route.sort==="change")list.sort((a,b)=>(b.diff??-Infinity)-(a.diff??-Infinity)||a.rank-b.rank);
 const rounds=[...new Set(allGames.filter(g=>g.eligible&&scopeMatch(g,selected)&&g.round&&g.roundCertain!==false).map(g=>g.round))].sort(nat);
 return '<div class="head"><h1>等级分排行</h1></div>'+
 '<div class="controls">'+searchField("搜索棋手","search",route.search)+selectField("活跃度","activity",[["active","活跃"],["inactive","非活跃"],["all","全部棋手"]],activity)+
 (activity==="all"?"":selectField("有计分对局的期限","period",[["6","近半年"],["12","近一年"],["24","近两年"]],months))+
 '</div><details class="advanced" '+(route.changeKind||route.changeEvent||route.changeRound||route.sort?'open':'')+'><summary>涨跌与排序 · '+e(kind==="event"?eventLabel(selected).replace(/^tx-(\d+)$/,"第$1届"):kind==="year"?"本年度":"最近 10 局")+'</summary><div class="controls">'+
 selectField("变化范围","changeKind",[["event","指定赛事"],["ten","最近 10 局"],["year","本年度"]],kind)+
 (kind==="event"?selectField("赛事 / 届次","changeEvent",scopes(),selected)+selectField("轮次","changeRound",[["","全部轮次"],...rounds],round):"")+
 selectField("排序","sort",[["rating","按等级分"],["change","按涨分"]],route.sort||"rating")+'</div></details>'+
 '<p class="sub">'+list.length+' 人 · 生涯至少 5 局计分对局才进入排行榜。榜位按当前活跃范围。活跃度只筛人；涨跌为所选计分局变化之和，未参赛显示 —。轮次有冲突的计分局仅计入整项赛事变化。</p>'+
 ((route.search||"").trim()&&listedNames.has(route.search.trim())?'<p>棋手档案　'+personLink(route.search.trim())+'</p>':"")+
 (list.length?visiblePage(list,part=>'<table class="rank"><thead><tr><th>名次</th><th>棋手</th><th class="num">等级分</th><th class="num">涨跌</th><th class="num">选中局数</th></tr></thead><tbody>'+part.map(x=>'<tr><td>'+x.rank+'</td><td>'+personLink(x.n)+honorTags(x.n,x.p)+(x.p.status!=="稳定"?'<span class="tag">'+e(x.p.status)+'</span>':"")+'</td><td class="num">'+num(x.p.rating)+'</td><td class="num '+(x.diff<0?"negative":"positive")+'">'+delta(x.diff)+'</td><td class="num">'+x.count+'</td></tr>').join("")+'</tbody></table>',40):empty("没有符合条件的上榜棋手。"))+
 link("评分排行 ›",{page:"scores"},"action");
}
function trend(name,start){
 return {name,values:(people[name]?.games||[]).map(id=>games[id]).filter(g=>g.order>=start).map(g=>({x:Date.parse(g.order),y:g.rating[name][0]}))};
}
function playerPage(){
 const n=route.person;
 if(!own(people,n)&&listedNames.has(n))return backLink()+'<h1>'+e(n)+'</h1><p class="sub">原表登记名称 · 暂无可关联的个人评级</p>'+link("Check My Stats · 查看详细统计",{page:"stats",person:n},"action")+drillEntry(n)+'<h2>赛事记录</h2>'+recent(allGames.filter(g=>hasPlayer(g,n))).map(g=>gameRow(g,n)).join("");
 if(!own(people,n))return empty("当前公开评级档案中没有这名棋手。")+link("查看排行",{page:"rank"});
 const p=people[n],history=p.games.map(id=>games[id]),wins=history.filter(g=>g.win===n).length;
 const rank=ladder().findIndex(([name])=>name===n)+1;
 const allPerson=recent(allGames.filter(g=>hasPlayer(g,n))),opp=route.op||"";
 const matches=opp?allPerson.filter(g=>opponents(g,n).includes(opp)):allPerson;
 const head='<div class="profile"><h1>'+e(n)+'</h1><b>'+num(p.rating)+'</b><span>全榜 '+(rank?"第 "+rank+" 名":"未达门槛")+'</span></div>'+
 '<p class="tagline">'+honorTags(n,p,wins)+'</p>'+
 '<p>'+wins+' 胜 '+(history.length-wins)+' 负 · 胜率 '+pct(wins/history.length,1)+' · '+history.length+' 局计分 · 有效局数 '+num(p.effective)+' · '+e(p.status)+' · 下一局 K '+p.nextK+'</p>';
 const cmp=route.compare||"", period=route.trendPeriod||"0", start=period==="0"?"":cutoff(Number(period));
 const rel=new Map();
 for(const g of history){const other=g.p===n?g.q:g.p;if(!rel.has(other))rel.set(other,[0,0]);const record=rel.get(other);record[g.win===n?0:1]++;}
 const minimum=3, mode=route.relation||"frequent";
 const rows=[...rel.entries()].map(([name,[w,l]])=>({name,w,l,t:w+l,rate:w/(w+l)})).filter(v=>v.t>=minimum&&
 (mode==="even"?Math.abs(v.rate-.5)<=.1:mode==="ahead"?v.rate>=.65:mode==="behind"?v.rate<=.35:true));
 rows.sort((a,b)=>(mode==="even"?Math.abs(a.rate-.5)-Math.abs(b.rate-.5):mode==="ahead"?b.rate-a.rate:mode==="behind"?a.rate-b.rate:0)||b.t-a.t||nat(a.name,b.name));
 const paired=opp?rel.get(opp)||[0,0]:null;
 return backLink()+head+'<h2>近期对局与交手</h2><div class="controls">'+searchField("对手姓名（查全部交手）","op",opp,"names")+
 link("全部对局",{page:"games",who:n,other:opp,mode:"all",back:originRoute()},"action")+'</div>'+
 (paired?'<p>对 '+personLink(opp)+' · 计分实战 '+paired[0]+' 胜 '+paired[1]+' 负，以下另保留赛事事件。</p>':"")+
 (matches.length?visiblePage(matches,part=>part.map(g=>gameRow(g,n)).join(""),8,"playerpg"):empty("没有符合条件的交手。"))+
 '<h2>等级分走势</h2><div class="controls">'+selectField("时间范围","trendPeriod",[["0","全部时间"],["36","近三年"],["12","近一年"],["6","近半年"]],period)+searchField("比较另一位棋手","compare",cmp,"names")+'</div>'+
 chart([trend(n,start),...(own(people,cmp)&&cmp!==n?[trend(cmp,start)]:[])])+'<small>绿线 '+e(n)+(own(people,cmp)&&cmp!==n?" · 棕线 "+e(cmp):"")+' · 时间按评级排序日期</small>'+
 '<h2>交手关系</h2><div class="controls">'+selectField("关系","relation",[["frequent","交手最多"],["even","势均力敌"],["ahead","明显占优"],["behind","明显不利"]],mode)+
 "最少 3 局"+'</div><small>势均力敌为胜率 40–60%，占优 ≥65%，不利 ≤35%。点胜负记录查完整交手。</small>'+
 (rows.length?rankTable(["对手","交手","胜负记录"],rows.slice(0,10).map(v=>[personLink(v.name),e(v.t+" 局"),link(v.w+" 胜 "+v.l+" 负",{...route,op:v.name,playerpg:null})])):empty("该门槛下暂无符合条件的对手。"))+
 scoreStats(n,allPerson);
}

function scoreStats(n,history){
 const sample=statsSample(n,history),sides=sample.scored.map(g=>g.score.players[n]);
 const moves=sides.reduce((sum,p)=>sum+(p.loss?.[1]||0),0);
 return '<h2>发挥分 · '+e(catalog.scoreVersion||"")+'</h2><p>'+sample.scored.length+' / '+sample.finished.length+' 局单人已评分 · '+moves+' 手可计算原始目损</p><p>逐局平均发挥分 '+num(sample.score,2)+' · 一选率 '+pct(sample.first,1)+' · 好手率 '+pct(sample.good,1)+' · 原始均损 '+num(sample.loss,2)+' 目</p>'+link("Check My Stats · 查看详细统计",{page:"stats",person:n,back:originRoute()},"action")+
 drillEntry(n);
}
function drillEntry(n){
 const bank=drillBanks[n];if(!bank||!bank.count)return '<div class="drill-entry"><span class="sub">'+e(n)+'的错题集 · 暂无可练习错题</span><small>已评分单人对局积累后自动开放</small></div>';
 const count=bank.count;const url=new URL(bank.file,location.href);url.searchParams.set("v",bank.version);
 return '<div class="drill-entry"><a class="action" href="'+e(url.href)+'" target="_blank" rel="noopener">'+e(n)+'的错题集 · '+count+' 道 ›</a><small>随机训练 10 题、顺序练习与 AI 正解变化</small></div>';
}
// Activity is a player-level property, not a limit on the scoring sample.
// Match the ratings page's default 24-month activity window.
const scorePhases=[["all","全局"],["0","布局"],["1","中盘"],["2","末段"],["custom","自定义手数"]];
const scoreLengths=[["0","不限"],["100","100手起"],["150","150手起"],["200","200手起"],["250","250手起"],["short","150手以内"],["medium","151–200手"],["long","201–250手"],["extra","251手起"]];
function scoreLengthOK(g,length){
 const moves=g.score.moves;
 if(length==="short")return moves<=150;
 if(length==="medium")return moves>150&&moves<=200;
 if(length==="long")return moves>200&&moves<=250;
 if(length==="extra")return moves>250;
 return moves>=Number(length);
}
let rangeData=null,rangeDataError=false;
function selectedMoveRange(){
 const lo=Number(route.scoreFrom||81),hi=Number(route.scoreTo||120);
 return Number.isInteger(lo)&&Number.isInteger(hi)&&lo>=1&&hi>lo&&hi<=1000?[lo,hi]:[81,120];
}
function intervalStats(g,name,lo,hi){
 const rows=rangeData?.games?.[g.score.analysis];
 if(!rows||rows.length<hi||g.score.moves<hi)return null;
 const color=name===g.score.black?0:name===g.score.white?1:-1;
 let n=0,b=0,w=0,wf=0,c=0,cf=0,largeLoss=0;
 const first=[0,0],good=[0,0],loss=[0,0];
 for(let j=lo-1;j<hi;j++){
  const r=rows[j];if(!r||r[0]!==color)continue;
  n++;b+=r[1];w+=r[2];wf+=r[3];c+=r[4];cf+=r[5];
  if(r[6]!=null){first[0]+=Number(r[6]);first[1]++;}
  if(r[7]!=null){good[0]+=Number(r[7]);good[1]++;}
  if(r[8]!=null){loss[0]+=r[8];loss[1]++;if(r[8]>5)largeLoss++;}
 }
 const min=Math.min(20,Math.floor((hi-lo+1)/2));
 if(n<min||!w||!wf)return null;
 const difficulty=b/n,T=(1.3+Math.max(-.6,Math.min(.6,.4*(difficulty-1.3))))*rangeData.scale;
 return {score:10/(1+.25*Math.pow(Math.max(c/w,cf/wf)/T,1.7)),first,good,loss,difficulty,largeLoss};
}
function phaseRankStats(name,items,phase,moveRange=[81,120]){
 const base=statsSample(name,items);
 if(phase==="all")return {...base,hands:base.scored.reduce((n,g)=>n+(g.score.players[name].loss?.[1]||0),0)};
 const pairs=base.scored.map(g=>[g,phase==="custom"?intervalStats(g,name,...moveRange):g.score.players[name].phaseStats?.[Number(phase)]]).filter(([,v])=>Number.isFinite(v?.score));
 const scored=pairs.map(([g])=>g), sides=pairs.map(([,v])=>v);
 const mean=values=>{const vals=values.filter(Number.isFinite);return vals.length?vals.reduce((a,b)=>a+b,0)/vals.length:null;};
 const weighted=key=>{const count=sides.reduce((n,v)=>n+(v[key]?.[1]||0),0);return count?sides.reduce((n,v)=>n+(v[key]?.[0]||0),0)/count:null;};
 return {...base,scored,score:mean(sides.map(v=>v.score)),first:weighted("first"),good:weighted("good"),loss:weighted("loss"),difficulty:mean(sides.map(v=>v.difficulty)),bad:badPerHundred(sides),hands:sides.reduce((n,v)=>n+(v.loss?.[1]||0),0)};
}
function scoreRankRows(activity,period,sort,minGames=0,phase="all",length="0",minHands=0,moveRange=[81,120]){
 const activeSince=cutoff(24), start=period==="0"?"":cutoff(Number(period));
 const sample=allGames.filter(g=>isSoloStatGame(g)&&g.score&&scoreLengthOK(g,length)&&(!start||(g.order||g.date||"")>=start));
 const list=[...listedNames].filter(name=>{
  const active=Boolean(people[name]?.last && people[name].last>=activeSince);
  return activity==="all"||(activity==="active"?active:!active);
 }).map(name=>({name,stat:phaseRankStats(name,sample.filter(g=>hasPlayer(g,name)),phase,moveRange)})).filter(x=>x.stat.scored.length>=Math.max(1,minGames)&&x.stat.hands>=minHands);
 list.sort((a,b)=>{const x=a.stat[sort],y=b.stat[sort];return x==null?(y==null?nat(a.name,b.name):1):y==null?-1:((sort==="loss"||sort==="bad")?x-y:y-x)||nat(a.name,b.name)});
 return list;
}
function scoreRankPage(){
 const sort=["score","first","good","loss","bad","difficulty"].includes(route.metric)?route.metric:"score";
 const activity=["active","inactive","all"].includes(route.scoreActivity)?route.scoreActivity:"active";
 const period=["0","36","12"].includes(route.scorePeriod)?route.scorePeriod:"0";
 const minGames=route.scoreMin==="0"?0:10;
 const phase=scorePhases.some(([id])=>id===route.scorePhase)?route.scorePhase:"all";
 const length=scoreLengths.some(([id])=>id===route.scoreLength)?route.scoreLength:"0";
 const minHands=[0,300,500,1000,2000].includes(Number(route.scoreHands))?Number(route.scoreHands):0;
 const moveRange=selectedMoveRange();
 const list=phase==="custom"&&!rangeData?[]:scoreRankRows(activity,period,sort,minGames,phase,length,minHands,moveRange);
 const range=period==="0"?"全部年份":"自 "+cutoff(Number(period))+" 起";
 const phaseLabel=scorePhases.find(([id])=>id===phase)[1], phaseRange=phase==="custom"?moveRange.join("–")+"手":({"all":"全局","0":"1–60手","1":"61–150手","2":"151手以后"})[phase];
 return `<h1>评分排行</h1>`+link("‹ 等级分排行",{page:"rank"},"crumb")+
 `<div class="tabs" aria-label="评分阶段">`+scorePhases.map(([id,label])=>link(label,{...route,page:"scores",scorePhase:id,pg:null},phase===id?"active":"")).join("")+`</div>`+
 (phase==="custom"?`<form id="score-range-form" class="controls" aria-label="自定义手数区间"><label>起始手数<input id="score-from" type="number" min="1" max="999" step="1" required value="`+moveRange[0]+`" style="width:8em"></label><label>截止手数<input id="score-to" type="number" min="2" max="1000" step="1" required value="`+moveRange[1]+`" style="width:8em"></label><button type="submit">应用区间</button><span id="score-range-error" class="sub" role="status"></span></form><p class="sub">只计算指定起止手数（含两端），棋谱须完整覆盖所选区间；短于40手的区间评分仅供探索，不能与标准分段排名直接等同。</p>`:"")+
 `<div class="controls">`+selectField("活跃度","scoreActivity" ,[["all","全部棋手"],["active","活跃"],["inactive","非活跃"]],activity)+
 selectField("评分时间范围","scorePeriod",[["0","全部年份"],["36","近三年"],["12","近一年"]],period)+
 selectField("评分局数","scoreMin",[["0","全部"],["10","10局起"]],minGames)+
 selectField("棋谱长度","scoreLength",scoreLengths,length)+
 selectField("本人累计有效手数","scoreHands",[[0,"不限"],[300,"300手起"],[500,"500手起"],[1000,"1000手起"],[2000,"2000手起"]],minHands)+
 selectField("排序指标","metric",[["score","平均发挥分"],["first","一选率"],["good","好手率"],["loss","原始均损"],["bad","百手大失误"],["difficulty","平均难度 B"]],sort)+`</div>`+
 `<p class="sub"><strong>`+list.length+" 人 · "+list.reduce((n,x)=>n+x.stat.scored.length,0)+" 人次评分</strong> · "+e(range)+" · "+e(phaseLabel)+"（"+e(phaseRange)+"）。活跃指近两年有计分对局。局数与累计手数门槛均按当前阶段、时间和棋谱长度筛选后的有效样本计算。</p>"+
 `<p class="sub">发挥分版本 `+e(catalog.scoreVersion||"")+" · 仅统计已评分单人实战（联棋不计入）。棋谱长度指原谱已分析总手数，非截断重算；无该段有效评分的棋局不计入。发挥分和难度 B 每局等权，一选率、好手率和原始均损按有效手数汇总。百手大失误＝当前区间原始目损超过5目的手数 ÷ 本人有效目损手数 × 100。</p>"+
 (phase==="custom"&&!rangeData?empty(rangeDataError?"自定义区间数据加载失败，请刷新页面重试。":"正在加载区间评分数据……"):list.length?visiblePage(list,part=>rankTable(["名次","棋手","已评分","发挥分","一选率","好手率","原始均损","百手大失误","平均难度 B"],part.map(x=>[e(list.indexOf(x)+1),personLink(x.name),e(x.stat.scored.length),num(x.stat.score,2),pct(x.stat.first,1),pct(x.stat.good,1),num(x.stat.loss,2),num(x.stat.bad,2),num(x.stat.difficulty,2)])),30):empty("当前筛选条件下没有符合要求的棋手。"));
}
