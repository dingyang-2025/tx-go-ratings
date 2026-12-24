"use strict";
let browserHistory=false;
try{browserHistory=top.location.origin===location.origin;}catch{}
let loadedVersion, boot, awaiting="", detailAck="", detailCache=new Map();
const post=(type,fields)=>parent.postMessage({isStreamlitMessage:true,type,...fields},"*");
const ready=()=>post("streamlit:componentReady",{apiVersion:1});
let heightTimer, pendingScroll=null;
const scroller=()=>{try{return parent.document.querySelector('[data-testid="stMain"]')||parent.document.scrollingElement;}catch{return null;}};
const scrollToParent=value=>{const el=scroller();if(el)el.scrollTop=value;};
const height=()=>{
 clearTimeout(heightTimer);
 heightTimer=setTimeout(()=>{
  const app=$("#app"), header=document.querySelector("body > header");
  if(!app||!header)return;
  const h=Math.ceil(Math.max(header.getBoundingClientRect().bottom,app.getBoundingClientRect().bottom)+window.scrollY);
  post("streamlit:setFrameHeight",{height:Math.max(120,h)});
  if(pendingScroll!==null){const target=pendingScroll;scrollToParent(target);setTimeout(()=>scrollToParent(target),100);setTimeout(()=>scrollToParent(target),400);pendingScroll=null;}
 },40);
};
new ResizeObserver(height).observe($("#app"));
new MutationObserver(height).observe($("#app"),{subtree:true,childList:true,attributes:true,characterData:true});
ready();height();
function render(){
 $(".brand").href=publicBase();
 const page=route.page||"rank", active=({player:"rank",stats:"rank",scores:"rank",game:"games"})[page]||page;
 $("#nav").innerHTML=[["rank","排行"],["events","赛事"],["games","对局"]].map(([id,label])=>link(label,{page:id},id===active?"active":"")).join("");
 const screens={rank:rankPage,player:playerPage,stats:statsPage,scores:scoreRankPage,events:eventPage,games:gamesPage,game:gamePage};
 $("#app").innerHTML=(screens[page]||rankPage)();
 mountBoard();height();
}
function go(next,restore=true,writeAddress=true){
 const pane=$("#results-list");
 if(pane)sessionStorage.setItem("pane:"+encoded({...route,id:null,collapse:null}),String(pane.scrollTop));
 sessionStorage.setItem("scroll:"+encoded(route),String(scroller()?.scrollTop||0));
 route=clean(next);
 if(browserHistory&&writeAddress){
  const url=new URL(top.location.href);url.search=encoded(route);
  if(url.href!==top.location.href)top.history.pushState(top.history.state,"",url);
 }
 awaiting=String(Date.now())+Math.random();render();
 const target=restore?Number(sessionStorage.getItem("scroll:"+encoded(route))||0):0;
 pendingScroll=target;height();
 const list=$("#results-list");
 if(list&&restore)list.scrollTop=Number(sessionStorage.getItem("pane:"+encoded({...route,id:null,collapse:null}))||0);
 post("streamlit:setComponentValue",{dataType:"json",value:{seq:awaiting,route,browserHistory}});
}
function browserRoute(){
 const r=Object.fromEntries(new URLSearchParams(top.location.search));
 if(r.source&&catalog.sources[r.source])return {page:"game",id:catalog.sources[r.source]};
 return r;
}
if(browserHistory){
 top.addEventListener("popstate",()=>{if(catalog)go(browserRoute(),true,false);});
 if(parent!==top){
  // Community Cloud can replace the shell URL on a rerun after client navigation.
  // Restore only replacements on this document, leaving Back, Forward and reload native.
  const syncAddress=()=>{
   if(!window.frameElement?.isConnected||!parent.frameElement?.isConnected||!catalog||!$("#nav").children.length||!route.page)return;
   const url=new URL(top.location.href),wanted=encoded(route);
   if(url.searchParams.has("source")&&!awaiting)return;
   if(url.searchParams.toString()!==wanted){url.search=wanted;top.history.replaceState(top.history.state,"",url);}
  };
  top.navigation?.addEventListener("currententrychange",ev=>{if(ev.navigationType==="replace")queueMicrotask(syncAddress);});
  top.addEventListener("message",ev=>{if(ev.source===parent)setTimeout(syncAddress,0);});
 }
}
window.addEventListener("message",async ev=>{
 if(ev.source!==parent||ev.data?.type!=="streamlit:render")return;
 const a=ev.data.args;
 try{
  if(loadedVersion!==a.version){
   loadedVersion=a.version;
   boot=fetch("catalog.json.gz?v="+encodeURIComponent(a.version)).then(async response=>{
    if(!response.ok)throw Error("读取失败");
    const bytes=new Uint8Array(await response.arrayBuffer());
    const stream=new Blob([bytes]).stream();
    initCatalog(await new Response(bytes[0]===31&&bytes[1]===139?stream.pipeThrough(new DecompressionStream("gzip")):stream).json());
   });
  }
  await boot;
  if(awaiting && a.ack!==awaiting)return;
  awaiting="";
  if(a.detail){
   detailCache.set(a.detail.id,a.detail);
   while(detailCache.size>2)detailCache.delete(detailCache.keys().next().value);
  }
  const next=clean(a.route||{});
  if(browserHistory&&!$("#nav").children.length){
   const address=browserRoute();
   if(encoded(address)!==encoded(next)){go(address,true,false);return;}
  }
  if(!$("#nav").children.length||encoded(next)!==encoded(route)){
   route=next;pendingScroll=0;render();
  }else mountBoard();
 }catch(err){$("#app").innerHTML=empty("公开数据载入失败，请刷新重试。");console.error(err);}
});
document.addEventListener("click",ev=>{
 const a=ev.target.closest("a[data-route]");
 if(a&&!ev.ctrlKey&&!ev.metaKey&&!ev.shiftKey){ev.preventDefault();go(Object.fromEntries(new URLSearchParams(a.dataset.route)),a.classList.contains("crumb"));return;}
 const row=ev.target.closest(".row");if(row&&!ev.target.closest("a,button,input")){row.querySelector(".end a")?.click();return;}
 if(ev.target.id==="export-ranking")exportRanking();
 if(ev.target.id==="copy-sgf"){
  const text=detailCache.get(route.id)?.sgf;
  if(!text)return;
  const status=$("#copy-status"),box=$("#sgf-text");
  const fallback=()=>{box.parentElement.open=true;box.focus();box.select();status.textContent="已选中完整棋谱，请复制。";};
  try{navigator.clipboard.writeText(text).then(()=>status.textContent="完整棋谱已复制。",fallback);}catch{fallback();}
 }
});
document.addEventListener("change",ev=>{
 const key=ev.target.dataset.filter;if(!key)return;
 const previousScroll=scroller()?.scrollTop||0;
 const next={...route,[key]:ev.target.value,pg:null,playerpg:null};
 if(key==="event" && route.page==="events"){delete next.view;delete next.round;delete next.book;}
 if(key==="changeKind"){delete next.changeEvent;delete next.changeRound;}
 if(key==="changeEvent")delete next.changeRound;
 if(route.page==="games")delete next.id;
 go(next,false);pendingScroll=previousScroll;height();
});
