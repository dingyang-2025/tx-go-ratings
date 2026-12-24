"use strict";
let rankExport=[];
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
function rankPage(){
 const kind=route.changeKind||"event", activity=route.activity||"active", months=Number(route.period||24);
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
 rankExport=list;
 const rounds=[...new Set(allGames.filter(g=>g.eligible&&scopeMatch(g,selected)&&g.round&&g.roundCertain!==false).map(g=>g.round))].sort(nat);
 return '<div class="head"><h1>等级分排行</h1><small>核验 v2 · 生涯至少 5 局</small></div>'+
 '<div class="controls">'+searchField("搜索棋手","search",route.search)+selectField("活跃度","activity",[["active","活跃"],["inactive","非活跃"],["all","全部棋手"]],activity)+
 (activity==="all"?"":selectField("有计分对局的期限","period",[["6","近半年"],["12","近一年"],["24","近两年"]],months))+
 '</div><details class="advanced" '+(route.changeKind||route.changeEvent||route.changeRound||route.sort?'open':'')+'><summary>涨跌与排序 · '+e(kind==="event"?eventLabel(selected).replace(/^tx-(\d+)$/,"第$1届"):kind==="year"?"本年度":"最近 10 局")+'</summary><div class="controls">'+
 selectField("变化范围","changeKind",[["event","指定赛事"],["ten","最近 10 局"],["year","本年度"]],kind)+
 (kind==="event"?selectField("赛事 / 届次","changeEvent",scopes(),selected)+selectField("轮次","changeRound",[["","全部轮次"],...rounds],round):"")+
 selectField("排序","sort",[["rating","按等级分"],["change","按涨分"]],route.sort||"rating")+'</div></details>'+
 '<p class="sub">'+list.length+' 人 · 榜位按当前活跃范围。活跃度只筛人；涨跌为所选计分局变化之和，未参赛显示 —。轮次有冲突的计分局仅计入整项赛事变化。</p>'+
 ((route.search||"").trim()&&listedNames.has(route.search.trim())?'<p>棋手档案　'+personLink(route.search.trim())+'</p>':"")+
 (list.length?visiblePage(list,part=>'<table class="rank"><thead><tr><th>名次</th><th>棋手</th><th class="num">等级分</th><th class="num">涨跌</th><th class="num">选中局数</th></tr></thead><tbody>'+part.map(x=>'<tr><td>'+x.rank+'</td><td>'+personLink(x.n)+(x.p.status!=="稳定"?'<span class="tag">'+e(x.p.status)+'</span>':"")+'</td><td class="num">'+num(x.p.rating)+'</td><td class="num '+(x.diff<0?"negative":"positive")+'">'+delta(x.diff)+'</td><td class="num">'+x.count+'</td></tr>').join("")+'</tbody></table>',40):empty("没有符合条件的上榜棋手。"))+
 '<button id="export-ranking">导出当前榜单 CSV</button>'+
 '<details><summary>历史口径对照</summary><p class="sub">独立的历史快照，当前排行及棋手档案使用核验 v2。</p>'+
 selectField("历史快照","legacyMode",[["","选择快照"],["old","原公开赛果 · v2"],["v1","2026-09-08 迁移快照 · v1"]],route.legacyMode||"")+
 (route.legacyMode?rankTable(["棋手","历史等级分"],(route.legacyMode==="v1"?catalog.legacy.map(r=>[r.name,+r.rating_exact]):catalog.oldRatings).filter(([n])=>n.includes(route.search||"")).map(([n,v])=>[e(n),num(v)])):"")+'</details>';
}
function exportRanking(){
 const lines=[["全榜名次","棋手","等级分","范围内涨跌","范围内局数"],...rankExport.map(x=>[x.rank,x.n,num(x.p.rating),x.diff==null?"":num(x.diff),x.count])];
 const csv=lines.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(",")).join("\r\n");
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\ufeff",csv],{type:"text/csv;charset=utf-8"}));a.download="等级分排行.csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),500);
}
function trend(name,start){
 return {name,values:(people[name]?.games||[]).map(id=>games[id]).filter(g=>g.order>=start).map(g=>({x:Date.parse(g.order),y:g.rating[name][0]}))};
}
function playerPage(){
 const n=route.person;
 if(!own(people,n)&&listedNames.has(n))return backLink()+'<h1>'+e(n)+'</h1><p class="sub">原表登记名称 · 暂无可关联的个人评级</p>'+link("Check My Stats · 查看详细统计",{page:"stats",person:n},"action")+'<h2>赛事记录</h2>'+recent(allGames.filter(g=>hasPlayer(g,n))).map(g=>gameRow(g,n)).join("");
 if(!own(people,n))return empty("当前公开评级档案中没有这名棋手。")+link("查看排行",{page:"rank"});
 const p=people[n],history=p.games.map(id=>games[id]),wins=history.filter(g=>g.win===n).length;
 const rank=ladder().findIndex(([name])=>name===n)+1;
 const allPerson=recent(allGames.filter(g=>hasPlayer(g,n))),opp=route.op||"";
 const matches=opp?allPerson.filter(g=>opponents(g,n).includes(opp)):allPerson;
 const head='<div class="profile"><h1>'+e(n)+'</h1><b>'+num(p.rating)+'</b><span>全榜 '+(rank?"第 "+rank+" 名":"未达门槛")+'</span></div>'+
 '<p class="tagline">'+[p.champion?"腾冠":"",wins>=100?"百胜":""].filter(Boolean).map(t=>'<span class="tag">'+t+'</span> ').join("")+'</p>'+
 '<p>'+wins+' 胜 '+(history.length-wins)+' 负 · 胜率 '+pct(wins/history.length,1)+' · '+history.length+' 局计分 · 有效局数 '+num(p.effective)+' · '+e(p.status)+' · 下一局 K '+p.nextK+'</p>';
 const cmp=route.compare||"", period=route.trendPeriod||"0", start=period==="0"?"":cutoff(Number(period));
 const rel=new Map();
 for(const g of history){const other=g.p===n?g.q:g.p;if(!rel.has(other))rel.set(other,[0,0]);const record=rel.get(other);record[g.win===n?0:1]++;}
 const minimum=Math.max(1,Number(route.minGames||5)), mode=route.relation||"frequent";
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
 selectField("最小样本","minGames",["5","8","10","20"],String(minimum))+'</div><small>势均力敌为胜率 40–60%，占优 ≥65%，不利 ≤35%。点胜负记录查完整交手。</small>'+
 (rows.length?rankTable(["对手","交手","胜负记录"],rows.slice(0,10).map(v=>[personLink(v.name),e(v.t+" 局"),link(v.w+" 胜 "+v.l+" 负",{...route,op:v.name,playerpg:null})])):empty("该门槛下暂无符合条件的对手。"))+
 scoreStats(n,allPerson)+
 '<details><summary>逐局计分参数与历史极值</summary><p>巅峰 '+num(Math.max(...history.map(g=>g.rating[n][0])))+' · 最低 '+num(Math.min(...history.map(g=>g.rating[n][0])))+'</p>'+
 rankTable(["赛事 / 轮次","对手","赛后分","变化","K × 权重"],history.slice(-20).reverse().map(g=>[gameLink(g,g.round||eventLabel(g.event)),personLink(g.p===n?g.q:g.p),num(g.rating[n][0]),delta(g.rating[n][1]),g.rating[n][2]+" × "+g.rating[n][3]]))+'</details>';
}
function scoreStats(n,history){
 const scope=route.scoreEvent||"",period=route.scorePeriod||"0",since=period==="0"?"":cutoff(+period);
 const eligible=statsSample(n,history.filter(g=>scopeMatch(g,scope)&&(!since||g.order>=since))).finished;
 const scored=eligible.filter(g=>g.score?.players[n]);
 const sides=scored.map(g=>g.score.players[n]);
 const mean=arr=>{const vals=arr.filter(Number.isFinite);return vals.length?vals.reduce((a,b)=>a+b,0)/vals.length:null;};
 const weighted=key=>{let total=0,count=0;for(const s of sides){total+=s[key][0];count+=s[key][1];}return count?total/count:null;};
 const scopeOptions=[...new Set(history.map(g=>g.event))].sort(nat).map(id=>[id,eventLabel(id)]);
 return '<h2>发挥分</h2>'+link("Check My Stats · 查看详细统计",{page:"stats",person:n,back:originRoute()},"action")+'<div class="controls">'+selectField("统计赛事","scoreEvent",[["","全部赛事"],...scopeOptions],scope)+selectField("统计期间","scorePeriod",[["0","全部时间"],["12","近一年"],["36","近三年"]],period)+'</div>'+
 '<p>'+scored.length+' / '+eligible.length+' 局已评分 · '+sides.reduce((a,s)=>a+s.loss[1],0)+' 手可计算原始目损</p>'+
 (scored.length?'<p><b>逐局平均发挥分 '+num(mean(sides.map(s=>s.score)))+'</b> · 一选率 '+pct(weighted("first"),1)+' · 好手率 '+pct(weighted("good"),1)+' · 原始均损 '+num(weighted("loss"),2)+' 目</p><p class="sub">发挥分每局等权；一选率、好手率和均损按各自有效手数汇总。</p>'+
 rankTable(["开局平均","中盘平均","末段平均"],[[0,1,2].map(i=>num(mean(sides.map(s=>s.stage[i]))))])+
 '<details><summary>查看 '+scored.length+' 局评分样本</summary>'+scored.slice().reverse().map(g=>gameRow(g,n)).join("")+'</details>':empty("当前范围暂无可归属的个人评分。"));
}
