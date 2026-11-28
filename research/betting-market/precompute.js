const S=require('./engine.js');
const seeds=[1,2,3,4,5,6,7,8];
const mae=r=>{let s=0,n=0;for(let t=r.cfg.shockAt;t<r.price.length;t++){s+=Math.abs(r.price[t]-r.value[t]);n++}return s/n};
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const r3=x=>Math.round(x*1000)/1000;
const out={};
const models=['meanvar','cara','kelly','brier','prospect','rn'];
out.models={};
for(const mech of ['cda','lmsr']){
  out.models[mech]={};
  for(const model of models){
    const runs=seeds.map(seed=>S.simulate({seed,model,mech}));
    const T=runs[0].price.length;
    const price=[];for(let t=0;t<T;t+=4)price.push(r3(mean(runs.map(r=>r.price[t]))));
    const t50=runs.map(r=>r.t50).filter(x=>x!==null);
    out.models[mech][model]={price, mae:r3(mean(runs.map(mae))), pre:r3(mean(runs.map(r=>r.pre))),
      t50: t50.length? Math.round(mean(t50)):null, t50n:t50.length, final:r3(mean(runs.map(r=>r.finalGap))), vol:Math.round(mean(runs.map(r=>r.volume)))};
  }
}
function grid(xs,ys,mk,metric){return ys.map(y=>xs.map(x=>r3(mean(seeds.slice(0,5).map(seed=>metric(S.simulate(Object.assign({seed},mk(x,y)))))))))}
out.h1={x:[0.005,0.01,0.02,0.05,0.1],y:[0,0.05,0.1,0.2,0.3],xl:'attention (chance per step to read the news)',yl:'tolerance band τ'};
out.h1.z=grid(out.h1.x,out.h1.y,(x,y)=>({attention:x,tol:y}),mae);
out.h2={x:[0,0.15,0.3,0.5],y:[0.3,1,3,10],xl:'share of liquidity / noise traders',yl:'risk aversion λ'};
out.h2.z=grid(out.h2.x,out.h2.y,(x,y)=>({noise:x,lam:y}),mae);
out.h3={x:[0,250,500,1000,2000],y:[0,0.005,0.01,0.02],xl:'extra time to resolution after the window (steps)',yl:'capital cost r per 100 steps'};
out.h3.z=grid(out.h3.x,out.h3.y,(x,y)=>({horizon:x,r:y}),r=>r.pre-0.2);
out.h4={x:[0.2,0.4,0.6,0.8,1],y:[0,0.3,0.6,0.9],xl:'share of traders who receive the news',yl:'weight on price when uninformed'};
out.h4.z=grid(out.h4.x,out.h4.y,(x,y)=>({informed:x,priceW:y}),r=>r.finalGap);
// early vs late learners
const bins=[[0,25],[25,50],[50,100],[100,200],[200,480]];
const rows=[];for(const seed of seeds){const r=S.simulate({seed});r.agents.forEach(a=>rows.push(a))}
out.learn=bins.map(([a,b])=>{const v=rows.filter(x=>x.kind==='belief'&&x.learnedAt>=120+a&&x.learnedAt<120+b).map(x=>x.epnl);return {lab:`${a}–${b}`,m:r3(mean(v)),n:v.length}});
const never=rows.filter(x=>x.kind==='belief'&&x.learnedAt<0).map(x=>x.epnl);
out.learn.push({lab:'never',m:r3(mean(never)),n:never.length});
const nz=rows.filter(x=>x.kind==='noise').map(x=>x.epnl); out.learn.push({lab:'noise',m:r3(mean(nz)),n:nz.length});
require('fs').writeFileSync('precomputed.json',JSON.stringify(out));
console.log(JSON.stringify(out.learn)); for(const k of ['h1','h2','h3','h4'])console.log(k,JSON.stringify(out[k].z));
for(const m of models)console.log(m,JSON.stringify({...out.models.cda[m],price:undefined}),JSON.stringify({...out.models.lmsr[m],price:undefined}));
