"use strict";
const $ = sel => document.querySelector(sel);
let catalog, games, people, events, allGames, allNames, stageKeys, listedNames;
let route = {}, selectedDetail = null, intakeEnabled = false, pendingGames = new Set(), drillBanks = {};
const all = "全部";
const e = s => String(s ?? "").replace(/[&<>"']/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num=(v,d=1)=>Number.isFinite(v)?v.toFixed(d):"—";
const pct=(v,d=0)=>Number.isFinite(v)?(100*v).toFixed(d)+"%":"—";
const delta=v=>Number.isFinite(v)?(v>0?"+":"")+v.toFixed(1):"—";
const nat=(a,b)=>String(a).localeCompare(String(b),"zh-CN",{numeric:true});
const opts=arr=>arr.map(x=>Array.isArray(x)?x:[x,x]);
function clean(obj){return Object.fromEntries(Object.entries(obj).filter(([,v])=>v!=null&&v!=="").map(([k,v])=>[k,String(v)]));}
function encoded(obj){return new URLSearchParams(clean(obj)).toString();}
function originRoute(){const r={...route};delete r.back;return encoded(r);}
function link(label,target,cls=""){
 const q=encoded(target);
 return '<a href="'+e(publicBase()+"?"+q)+'" data-route="'+e(q)+'" class="'+e(cls)+'">'+e(label)+'</a>';
}
function publicBase(){
 const url=new URL(document.referrer||location.origin);
 return url.origin+url.pathname.replace(/\/\~\/\+\/.*/,"/").replace(/archive_app\/?$/,"");
}
function own(r,k){return Object.hasOwn(r,k);}
function gameLink(g,label,cls=""){
 const target=route.page==="games"?{...route,id:g.id,move:null}:{page:"game",id:g.id,back:originRoute()};
 return link(label,target,cls);
}
function personLink(name){return listedNames.has(name)?link(name,{page:"player",person:name,back:originRoute()}):e(name||"—");}
function evtLink(g){return link(eventLabel(g.event),{page:"events",event:g.event});}
function isPending(g){return !g.record && pendingGames.has(g.id);}
function canIntake(g){return intakeEnabled && !isPending(g) && !g.record && ["已核验赛果","胜负已录"].includes(g.state) && !!g.win && (g.eligible || g.members?.length===4);}
function gameStatus(g){return g.score?"已评分":g.record?"有谱未评":isPending(g)?"待核验":"无公开谱";}
function selectField(label,key,choices,value){
 return '<label>'+e(label)+'<select data-filter="'+e(key)+'" aria-label="'+e(label)+'">'+opts(choices).map(([id,v])=>'<option value="'+e(id)+'" '+(String(value)===String(id)?"selected":"")+'>'+e(v)+'</option>').join("")+'</select></label>';
}
function searchField(label,key,value,list=""){
 return '<label class="wide">'+e(label)+'<input type="search" placeholder="'+e(label)+'" aria-label="'+e(label)+'" data-filter="'+e(key)+'" value="'+e(value||"")+'" '+(list?'list="'+e(list)+'"':"")+'></label>';
}
function empty(msg){return '<p class="empty">'+e(msg)+'</p>';}
function backLink(){
 return route.back?link("‹ 返回结果",Object.fromEntries(new URLSearchParams(route.back)),"crumb"):"";
}
function eventLabel(id){return id==="捉早杯"?"第一届捉早杯":events[id]||id;}
function series(id){return id.startsWith("tx-")?"腾讯围棋大赛":"其他赛事";}
function edition(id){return Number(id.match(/^tx-(\d+)-/)?.[1]||0);}
function shortEvent(id){return id.startsWith("tx-")?id.replace(/^tx-\d+-/,""):eventLabel(id);}
function eventOptions(){return stageKeys.map(id=>[id,eventLabel(id)]);}
function when(g){return g.date|| (edition(g.event)?"第"+edition(g.event)+"届":"日期未载");}
function recent(list){return [...list].sort((a,b)=>(b.order||b.date||"").localeCompare(a.order||a.date||"")||nat(a.round,b.round)||nat(a.board,b.board));}
function visiblePage(list,render,size=30,key="pg"){
 const pages=Math.max(1,Math.ceil(list.length/size));
 const page=Math.min(pages,Math.max(1,parseInt(route[key])||1));
 const bar=pages<2?"":'<div class="pager">'+(page>1?link("上一页",{...route,[key]:page-1}):"")+'<small>'+page+' / '+pages+'</small>'+(page<pages?link("下一页",{...route,[key]:page+1}):"")+'</div>';
 return render(list.slice((page-1)*size,page*size))+bar;
}
function gameRow(g,person=""){
 const opp=g.p===person?g.q:g.p;
 const outcome=person?won(g,person):null;
 const result=(outcome===null?"":outcome?"胜 · ":"负 · ")+(g.result|| (g.win?g.win+"胜":g.state));
 const change=person?g.rating?.[person]?.[1]:null;
 const sides=sidesOf(g);
 const names=g.members?.length===4?'联棋 · '+sides.map(s=>s.map(personLink).join(" / ")).join(" 对 "):person?personLink(opp):personLink(g.p)+" · "+personLink(g.q);
 return '<article class="row '+(route.id===g.id?"selected":"")+'"><div class="players">'+names+
 '</div><div class="context">'+(person?e(eventLabel(g.event)):evtLink(g))+'<small>'+e([when(g),g.round,g.board].filter(Boolean).join(" · "))+'</small></div><div class="end">'+
 (isPending(g)?gameLink(g,"待核验 ›"):canIntake(g)?gameLink(g,"上传棋谱 ›"):person?(g.record?gameLink(g,"复盘 ›"):""):gameLink(g,g.score?"复盘 ›":g.record?"回放 ›":"赛果详情 ›"))+'<small>'+e(result)+(g.state==="确认弃权"?" · 弃权":g.state==="轮空"?" · 轮空":"")+" · "+e(gameStatus(g))+(Number.isFinite(change)?" · "+delta(change):"")+'</small></div></article>';
}
function rankTable(headers,rows){
 return '<div class="scroll"><table><thead><tr>'+headers.map(h=>'<th>'+e(h)+'</th>').join("")+'</tr></thead><tbody>'+
 rows.map(r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join("")+'</tr>').join("")+'</tbody></table></div>';
}
function chart(seriesList){
 const paths=seriesList.filter(s=>s.values.length);
 if(!paths.length)return empty("该范围暂无走势。");
 const vals=paths.flatMap(s=>s.values);
 const low=Math.floor(Math.min(...vals.map(v=>v.y))/25)*25;
 const high=Math.max(low+25,Math.ceil(Math.max(...vals.map(v=>v.y))/25)*25);
 const start=Math.min(...vals.map(v=>v.x)), end=Math.max(...vals.map(v=>v.x));
 const x=v=>56+560*(v-start)/Math.max(1,end-start), y=v=>120-100*(v-low)/(high-low);
 let svg='<svg class="spark" viewBox="0 0 650 158" role="img" aria-label="等级分走势">';
 for(const v of [low,(low+high)/2,high])svg+='<path d="M56 '+y(v)+'h560" stroke="#cad9ce"/><text x="4" y="'+(y(v)+5)+'" font-size="14">'+v+'</text>';
 for(const [i,s] of paths.entries()){
  const color=i?"#9a572d":"#006b60";
  svg+='<polyline fill="none" stroke="'+color+'" stroke-width="2.5" points="'+s.values.map(v=>x(v.x).toFixed(1)+","+y(v.y).toFixed(1)).join(" ")+'"/>';
  const last=s.values.at(-1);svg+='<circle cx="'+x(last.x)+'" cy="'+y(last.y)+'" r="3" fill="'+color+'"/>';
 }
 return svg+'<text x="56" y="147" font-size="14">'+new Date(start).toISOString().slice(0,10)+'</text><text x="616" y="147" text-anchor="end" font-size="14">'+new Date(end).toISOString().slice(0,10)+'</text></svg>';
}
function initCatalog(c){
 catalog=c;games=c.games;people=c.people;events=c.events;allGames=Object.values(games);allNames=Object.keys(people).sort(nat);
 listedNames=new Set([...allNames,...allGames.flatMap(g=>sidesOf(g).flat()).filter(n=>n&&!["轮空","弃权"].includes(n))]);
 stageKeys=Object.keys(events).sort((a,b)=>edition(b)-edition(a)||nat(a,b));
 document.body.insertAdjacentHTML("beforeend",'<datalist id="names">'+allNames.map(n=>'<option value="'+e(n)+'">').join("")+'</datalist>');
}
