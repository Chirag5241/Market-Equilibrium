const S=require('./engine.js'); const fs=require('fs');
const out=JSON.parse(fs.readFileSync('precomputed.json','utf8'));
const seeds=[1,2,3,4,5,6,7,8,9,10,11,12], mean=a=>a.reduce((x,y)=>x+y,0)/a.length, r3=x=>Math.round(x*1000)/1000;
const med=a=>{const b=a.slice().sort((x,y)=>x-y);return b[Math.floor(b.length/2)]};
const mae=r=>{let s=0,n=0;for(let t=r.cfg.shockAt;t<r.price.length;t++){s+=Math.abs(r.price[t]-r.value[t]);n++}return s/n};
const M=[
 ["cda","Order book (CDA)",{mech:"cda"},80,3,"low"],
 ["lmsr","Market maker (LMSR)",{mech:"lmsr"},80,3,"low"],
 ["p2p","Peer-to-peer, private prices",{mech:"p2p"},80,4,"low"],
 ["p2p_tape","Peer-to-peer + public tape",{mech:"p2p_tape"},80,4,"low"],
 ["p2p_gossip","Peer-to-peer + traders share news (30%)",{mech:"p2p",gossip:0.3},80,4,"low"],
 ["slides","Your slides' protocol: 90 traders, everyone meets each step",{mech:"p2p",matching:"perfect",N:90},90,90,"high"],
 ["slides_tape","Your slides' protocol + public tape",{mech:"p2p_tape",matching:"perfect",N:90},90,90,"high"],
 ["cda_busy","Order book, same activity (45 arrivals per step)",{mech:"cda",N:90,arrivals:45},90,45,"high"],
];
out.mech=M.map(([k,name,cfg,N,active,grp])=>{const rs=seeds.map(seed=>S.simulate(Object.assign({seed},cfg)));const T=rs[0].price.length;const price=[];for(let t=0;t<T;t+=4)price.push(r3(mean(rs.map(r=>r.price[t]))));
 return {k,name,grp,N,active,price,t50:med(rs.map(r=>r.t50==null?999:r.t50)),mae:r3(mean(rs.map(mae))),final:r3(mean(rs.map(r=>r.finalGap))),vol:Math.round(mean(rs.map(r=>r.volume)))}});
fs.writeFileSync('precomputed.json',JSON.stringify(out));
console.log(out.mech.map(m=>`${m.k} N=${m.N} active=${m.active} t50=${m.t50} mae=${m.mae} final=${m.final} vol=${m.vol}`).join("\n"));
