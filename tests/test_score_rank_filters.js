/* Data and filter contract for the browser-rendered scores ranking. */
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),zlib=require('node:zlib'),path=require('node:path');
const root=path.resolve(__dirname,'..');
const cat=JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(root,'frontend/catalog.json.gz'))));
const ctx=vm.createContext({console,URL,URLSearchParams,document:{body:{insertAdjacentHTML(){}},referrer:'https://example.invalid/'},location:{origin:'https://example.invalid'},cat});
vm.runInContext(`const RealDate=Date; Date=class extends RealDate{constructor(...args){super(...(args.length?args:['2026-12-28T12:00:00Z']))}};`,ctx);
for(const n of ['core.js','statistics.js','ratings.js'])vm.runInContext(fs.readFileSync(path.join(root,'frontend',n),'utf8'),ctx);
vm.runInContext('initCatalog(cat)',ctx);
function rows(a,p,s='score',m=0){return vm.runInContext(`scoreRankRows("${a}","${p}","${s}",${m})`,ctx)}
for(const period of ['0','36','12']){
 const all=rows('all',period),active=rows('active',period),inactive=rows('inactive',period);
 assert.equal(all.length,active.length+inactive.length);
 const names=new Set(active.map(x=>x.name));assert.ok(inactive.every(x=>!names.has(x.name)));
 const cutoff=period==='36'?'2023-12-28':period==='12'?'2025-12-28':'';
 for(const x of all){
  const expected=Object.values(cat.games).filter(g=>(g.members||[]).length!==4&&Number.isFinite(g.score?.players?.[x.name]?.score)&&g.win&&(!cutoff||(g.order||g.date)>=cutoff)&&!['确认弃权','轮空','未完成'].includes(g.state));
  assert.equal(x.stat.scored.length,expected.length);
  const mean=expected.reduce((n,g)=>n+g.score.players[x.name].score,0)/expected.length;
  assert.ok(Math.abs(x.stat.score-mean)<1e-10);
  const valid=expected.map(g=>g.score.players[x.name]).filter(v=>Number.isInteger(v.largeLoss)&&v.loss?.[1]>0);
  const hands=valid.reduce((n,v)=>n+v.loss[1],0);
  const errors=valid.reduce((n,v)=>n+v.largeLoss,0);
  assert.ok(hands?Math.abs(x.stat.bad-100*errors/hands)<1e-10:x.stat.bad===null);
  assert.equal(names.has(x.name),Boolean(cat.people[x.name]?.last&&cat.people[x.name].last>='2024-12-28'));
 }
 const scores=all.map(x=>x.stat.score);assert.ok(scores.every((x,i)=>i===0||x<=scores[i-1]));
 for(const sort of ['first','good','loss','bad']){
  const r=rows('all',period,sort).map(x=>x.stat[sort]);
  assert.ok(r.every((x,i)=>i===0||x==null||r[i-1]!=null&&(['loss','bad'].includes(sort)?x>=r[i-1]:x<=r[i-1])));
 }
 for(const activity of ['all','active','inactive']){
  for(const sort of ['score','first','good','loss','bad']){
   const unrestricted=rows(activity,period,sort),limited=rows(activity,period,sort,10);
   assert.deepEqual(limited,unrestricted.filter(x=>x.stat.scored.length>=10));
  }
 }
 console.log(period,all.length,active.length,inactive.length,'10+ all/active/inactive',...[ 'all','active','inactive'].map(a=>rows(a,period,'score',10).length),'scored player-games',all.reduce((n,x)=>n+x.stat.scored.length,0));
}
const html=vm.runInContext('route={scoreActivity:"active",scorePeriod:"12",scoreMin:"0",metric:"score"};scoreRankPage()',ctx);
assert.match(html,/评分时间范围/);assert.match(html,/活跃度/);assert.match(html,/评分局数/);
assert.match(html,/<option value="0" selected>全部<\/option>/);
const limitedHtml=vm.runInContext('route={scoreActivity:"active",scorePeriod:"12",scoreMin:"10",metric:"score"};scoreRankPage()',ctx);
assert.match(limitedHtml,/<option value="10" selected>10局起<\/option>/);
assert.match(limitedHtml,new RegExp(rows('active','12','score',10).length+' 人 ·'));
const defaultHtml=vm.runInContext('route={page:"scores"};scoreRankPage()',ctx);
assert.match(defaultHtml,/<option value="active" selected>活跃<\/option>/);
assert.match(defaultHtml,/<option value="10" selected>10局起<\/option>/);
assert.match(defaultHtml,new RegExp(rows('active','0','score',10).length+' 人 ·'));
assert.match(html,/<td>\d+\.\d{2}<\/td><td>\d+\.\d%/);
// Protect all personal aggregates, not merely the ranking table.
const pairs=Object.values(cat.games).filter(g=>g.members?.length===4&&g.score);
assert.ok(pairs.length>0);
assert.ok(pairs.every(g=>!g.eligible&&Object.keys(g.score.players).length===4));
const checks=vm.runInContext(`[...listedNames].map(name=>{
 const history=allGames.filter(g=>hasPlayer(g,name));
 return {name,withPairs:statsSample(name,history),solo:statsSample(name,history.filter(g=>g.members?.length!==4))};
})`,ctx);
for(const {name,withPairs,solo} of checks){
 assert.deepEqual(withPairs,solo,name);
 assert.ok(withPairs.scored.every(g=>g.members?.length!==4));
 assert.ok(withPairs.finished.every(g=>g.members?.length!==4));
}
for(const name of new Set(pairs.flatMap(g=>Object.keys(g.score.players)))){
 const rank=rows('all','0').find(r=>r.name===name);
 const expected=Object.values(cat.games).filter(g=>(g.members||[]).length!==4&&Number.isFinite(g.score?.players?.[name]?.score)&&g.win&&!['确认弃权','轮空','未完成'].includes(g.state));
 assert.equal(rank?.stat.scored.length||0,expected.length,name);
 if(expected.length)assert.ok(Math.abs(rank.stat.score-expected.reduce((n,g)=>n+g.score.players[name].score,0)/expected.length)<1e-10,name);
 const views=vm.runInContext(`route={person:${JSON.stringify(name)},page:"stats"};statsPage()`,ctx);
 assert.match(views,/仅统计单人实战/);
 for(const g of pairs.filter(g=>Object.hasOwn(g.score.players,name)))assert.ok(!views.includes(encodeURIComponent(g.id)),name+" pair leaked into personal stats");
}
console.log('All five pair-Go records retain seat scores and are excluded from all personal summaries.');
const baseline=vm.runInContext('[...listedNames].map(name=>({name,stat:statsSample(name,allGames.filter(g=>hasPlayer(g,name)&&g.members?.length!==4))})).filter(x=>x.stat.scored.length)',ctx);
assert.equal(rows('all','0').length,baseline.length);
assert.equal(rows('all','0').reduce((n,x)=>n+x.stat.scored.length,0),baseline.reduce((n,x)=>n+x.stat.scored.length,0));
console.log('All score filters and exact sample averages verified.');

for(const phase of ["0","1","2"]){
 for(const length of ["0","150","short","medium","long","extra"]){
  for(const period of ["0","36","12"]){
   const result=vm.runInContext(`scoreRankRows("active","${period}","score",10,"${phase}","${length}",300)`,ctx);
   const cutoff=period==="36"?"2023-12-28":period==="12"?"2025-12-28":"";
   const lengthOK=g=>length==="short"?g.score.moves<=150:length==="medium"?g.score.moves>150&&g.score.moves<=200:length==="long"?g.score.moves>200&&g.score.moves<=250:length==="extra"?g.score.moves>250:g.score.moves>=Number(length);
   const expected=Object.entries(cat.people).filter(([n,p])=>p.last>="2024-12-28").map(([name])=>{
    const sides=Object.values(cat.games).filter(g=>g.members?.length!==4&&g.win&&!["确认弃权","轮空","未完成"].includes(g.state)&&(!cutoff||(g.order||g.date)>=cutoff)&&Number.isFinite(g.score?.players?.[name]?.score)&&Number.isFinite(g.score.players[name].phaseStats?.[Number(phase)]?.score)&&lengthOK(g)).map(g=>g.score.players[name].phaseStats[Number(phase)]);
    const hands=sides.reduce((n,v)=>n+v.loss[1],0);
    return {name,sides,hands};
   }).filter(v=>v.sides.length>=10&&v.hands>=300);
   assert.equal(result.length,expected.length);
   for(const row of result){
    const x=expected.find(v=>v.name===row.name);assert.ok(x);
    assert.equal(row.stat.scored.length,x.sides.length);
    assert.equal(row.stat.hands,x.hands);
    const errors=x.sides.reduce((n,v)=>n+v.largeLoss,0);
    assert.ok(Math.abs(row.stat.bad-100*errors/x.hands)<1e-10);
    assert.ok(Math.abs(row.stat.score-x.sides.reduce((sum,v)=>sum+v.score,0)/x.sides.length)<1e-10);
    for(const key of ["first","good","loss"]){
     const count=x.sides.reduce((n,v)=>n+v[key][1],0), total=x.sides.reduce((n,v)=>n+v[key][0],0);
     assert.ok(count?Math.abs(row.stat[key]-total/count)<1e-10:row.stat[key]===null);
    }
   }
  }
 }
}
for(const phase of ["0","1","2"]){
 const r=vm.runInContext(`scoreRankRows("active","0","score",10,"${phase}")`,ctx);
 console.log("phase",phase,"players",r.length,"hands",r.reduce((n,x)=>n+x.stat.hands,0));
}
const phaseHtml=vm.runInContext(`route={page:"scores",scorePhase:"2",scoreLength:"200",scoreHands:"500"};scoreRankPage()`,ctx);
assert.match(phaseHtml,/末段（151手以后）/);
assert.match(phaseHtml,/<option value="200" selected>200手起<\/option>/);
assert.match(phaseHtml,/<option value="500" selected>500手起<\/option>/);
console.log("Stage, length and valid-hand filters verified");
// Exact custom ranges from the archived move audits. No lookahead beyond end.
const ranges=JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(root,'frontend/score-ranges.json.gz'))));
ctx.ranges=ranges;
vm.runInContext('rangeData=ranges',ctx);
let verified=0;
for(const game of Object.values(cat.games).filter(g=>g.score&&g.members?.length!==4)){
 const rows=ranges.games[game.score.analysis];
 assert.equal(rows.length,game.score.moves);
 for(const name of Object.keys(game.score.players)){
  for(const [i,lo,hi] of [[0,1,60],[1,61,150]]){
   const expected=game.score.players[name].phaseStats[i];
   if(game.score.moves<hi||expected.score==null)continue;
   ctx.gid=game.id;ctx.who=name;ctx.lo=lo;ctx.hi=hi;
   const actual=vm.runInContext('intervalStats(games[gid],who,lo,hi)',ctx);
   assert.ok(Math.abs(actual.score-expected.score)<1e-10);
   for(const key of ['first','good','loss']){
    assert.ok(Math.abs(actual[key][0]-expected[key][0])<1e-9);
    assert.equal(actual[key][1],expected[key][1]);
   }
   assert.equal(actual.largeLoss,expected.largeLoss);verified++;
  }
 }
}
const custom=vm.runInContext('scoreRankRows("active","0","score",10,"custom","0",0,[81,120])',ctx);
assert.ok(custom.length>0);
for(const row of custom){
 assert.ok(row.stat.scored.every(g=>g.score.moves>=120&&g.members?.length!==4));
 assert.equal(row.stat.hands,row.stat.scored.length*20);
}
const customHTML=vm.runInContext('route={page:"scores",scorePhase:"custom",scoreFrom:"81",scoreTo:"120"};scoreRankPage()',ctx);
assert.match(customHTML,/81–120手/);assert.match(customHTML,/应用区间/);
assert.match(customHTML,/<th>百手大失误<\/th>/);
assert.doesNotMatch(customHTML,/局均大失误/);
const personalHtml=vm.runInContext('route={page:"stats",person:"丁阳"};statsPage()',ctx);
assert.match(personalHtml,/百手大失误/);assert.doesNotMatch(personalHtml,/局均大失误/);
for(const row of custom){
 ctx.customGames=row.stat.scored;ctx.customName=row.name;
 const expected=vm.runInContext('badPerHundred(customGames.map(g=>intervalStats(g,customName,81,120)))',ctx);
 assert.ok(Math.abs(expected-row.stat.bad)<1e-10);
}
assert.match(customHTML,/<th>平均难度 B<\/th>/);
assert.doesNotMatch(customHTML,/<th>有效手数<\/th>/);
const byDifficulty=vm.runInContext('scoreRankRows("active","0","difficulty",10,"custom","0",0,[81,120])',ctx);
assert.ok(byDifficulty.every((v,i)=>!i||byDifficulty[i-1].stat.difficulty>=v.stat.difficulty));
console.log('Exact standard windows verified:',verified,'custom 81–120:',custom.length,'players',custom.reduce((n,r)=>n+r.stat.scored.length,0),'player-games');
