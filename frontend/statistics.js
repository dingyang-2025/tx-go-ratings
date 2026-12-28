"use strict";
function sidesOf(g){
 const members=g.members||[];
 if(members.length===4){
  const sides=new Map();
  for(const member of members){
   if(!sides.has(member.side))sides.set(member.side,[]);
   sides.get(member.side).push(member.name_raw);
  }
  if(sides.size===2)return [...sides.values()];
 }
 return [[g.p],[g.q]];
}
function hasPlayer(g,name){return sidesOf(g).some(side=>side.includes(name));}
function opponents(g,name){return sidesOf(g).filter(side=>!side.includes(name)).flat();}
function won(g,name){
 const sides=sidesOf(g),index=sides.findIndex(s=>s.includes(name));
 if(index<0||!g.win)return null;
 const winner=sides.findIndex((s,i)=>s.includes(g.win)||[g.p,g.q][i]===g.win);
 return winner>=0?winner===index:null;
}
// Personal summaries describe singles only. Keep pair-Go records and seat scores
// in the game/archive views, but never use them as player-level summary samples.
function isSoloStatGame(g){
 return (g.members||[]).length!==4 && Object.keys(g.score?.players||{}).length<=2;
}
// Frequency per 100 of the player's actual, scorable moves, not per game.
function badPerHundred(sides){
 let errors=0,hands=0;
 for(const v of sides)if(Number.isInteger(v.largeLoss)&&v.loss?.[1]>0){
  errors+=v.largeLoss;hands+=v.loss[1];
 }
 return hands?100*errors/hands:null;
}
function statsSample(n,items){
 const finished=items.filter(g=>isSoloStatGame(g)&&!['确认弃权','轮空','未完成'].includes(g.state)&&won(g,n)!==null);
 const scored=finished.filter(g=>Number.isFinite(g.score?.players?.[n]?.score));
 const sides=scored.map(g=>g.score.players[n]);
 const mean=values=>{const vals=values.filter(Number.isFinite);return vals.length?vals.reduce((sum,v)=>sum+v,0)/vals.length:null;};
 const weighted=key=>{let sum=0,count=0;for(const side of sides){const v=side[key];if(v&&v[1]>0){sum+=v[0];count+=v[1];}}return count?sum/count:null;};
 return {finished,scored,wins:finished.filter(g=>won(g,n)).length,score:mean(sides.map(v=>v.score)),
  first:weighted("first"),good:weighted("good"),loss:weighted("loss"),difficulty:mean(sides.map(v=>v.difficulty)),
  bad:badPerHundred(sides)};
}
function statsPage(){
 const n=route.person;
 if(!listedNames.has(n))return empty("未找到棋手。");
 const items=allGames.filter(g=>hasPlayer(g,n)),s=statsSample(n,items);
 const labels=["单人实战","胜率","单人评分覆盖","平均发挥分","一选率","好手率","平均目损","平均难度 B","百手大失误"];
 function metrics(t){return [t.finished.length,pct(t.finished.length?t.wins/t.finished.length:null,1),t.scored.length+" / "+t.finished.length,num(t.score,2),pct(t.first,1),pct(t.good,1),num(t.loss,2),num(t.difficulty,2),num(t.bad,2)];}
 const sorted=[...s.scored].sort((a,b)=>b.score.players[n].score-a.score.players[n].score||nat(a.id,b.id));
 let html=link("‹ "+n+"的棋手档案",{page:"player",person:n},"crumb")+"<h1>"+e(n)+"的发挥统计</h1>"+
 '<div class="metric-grid">'+metrics(s).map((value,i)=>'<div><small>'+labels[i]+'</small><b>'+e(value)+'</b></div>').join("")+'</div>'+
 '<p class="sub">发挥分版本 '+e(catalog.scoreVersion||"")+' · 本页所有数据仅统计单人实战，联棋不计入局数、胜率、评分及其他汇总。发挥分、难度按盘等权，一选率、好手率、目损按本人有效手数汇总。百手大失误＝原始目损超过5目的手数 ÷ 本人有效目损手数 × 100。</p>';
 const stages=[0,1,2].map(i=>s.scored.map(g=>g.score.players[n].stage?.[i]).filter(Number.isFinite));
 html+='<h2>阶段平均发挥分</h2><p>'+["开局","中盘","末段"].map((label,i)=>label+' '+num(stages[i].length?stages[i].reduce((a,b)=>a+b,0)/stages[i].length:null,2)+'（'+stages[i].length+' / '+s.scored.length+' 局有数据）').join(' · ')+'</p>';
 if(sorted.length)html+='<h2>单局发挥</h2>'+[["最高",sorted[0]],["最低",sorted.at(-1)]].map(([label,g])=>'<p>'+gameLink(g,label+" "+num(g.score.players[n].score,2)+" · 对 "+opponents(g,n).join(" / ")+" · "+(won(g,n)?"胜":"负")+" · "+eventLabel(g.event)+" "+g.round+" ›")+'</p>').join("");
 const years=new Map();
 for(const g of s.finished){const year=g.competitionYear||"年份待核";if(!years.has(year))years.set(year,new Map());const events=years.get(year);if(!events.has(g.event))events.set(g.event,[]);events.get(g.event).push(g);}
 html+='<h2>逐年赛事</h2><small>按赛事所属年度归档，仅统计单人实战；跨年赛季保留实际对局日期。弃权、轮空及联棋不进入本页统计。</small>';
 for(const [i,[year,events]] of [...years].sort((a,b)=>(Number(b[0])||0)-(Number(a[0])||0)).entries()){
  const annual=statsSample(n,[...events.values()].flat());
  html+='<details '+(i===0?'open':'')+'><summary>'+e(year)+' · '+annual.finished.length+' 局 · 胜率 '+pct(annual.finished.length?annual.wins/annual.finished.length:null,1)+' · 已评分 '+annual.scored.length+' 局 · 发挥分 '+num(annual.score,2)+' · 一选 '+pct(annual.first,1)+' · 好手 '+pct(annual.good,1)+' · 均损 '+num(annual.loss,2)+' · 百手大失误 '+num(annual.bad,2)+'</summary>';
  for(const [id,list] of events){
   const t=statsSample(n,list);
   html+='<section class="stat-event"><h3>'+link(eventLabel(id),{page:"events",event:id})+'</h3><p>'+t.finished.length+' 局实战 · '+t.wins+' 胜 · 胜率 '+metrics(t)[1]+' · 已评分 '+t.scored.length+' 局</p><p class="sub">'+labels.slice(3).map((k,j)=>k+' '+metrics(t)[j+3]).join('　')+'</p>'+
    link("查看该项对局 ›",{page:"games",mode:"all",who:n,scope:id,back:originRoute()})+'</section>';
  }
  html+='</details>';
 }
 return html;
}
