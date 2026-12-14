// AC-06: finite exact-service query/state trade-off; Node.js, no dependencies.
function pop(x){let n=0;while(x){x&=x-1;n++;}return n;}

function partitions(atoms,cap){
  const out=[],p=[];
  function rec(i){if(i===atoms.length){out.push(p.slice());return;}
    const a=atoms[i];
    for(let j=0;j<p.length;j++){p[j]|=a;rec(i+1);p[j]^=a;}
    if(p.length<cap){p.push(a);rec(i+1);p.pop();}}
  rec(0);return out;
}

function split(p,mask){return p.flatMap(x=>[x&mask,x&~mask]).filter(Boolean).sort((a,b)=>(a&-a)-(b&-b));}

function key(p){return p.join(",");}

function queryCost(p,mask){return p.reduce((s,x)=>s+((x&mask)&&(x&~mask)?pop(x):0),0);}

function allParts(n,cap){return partitions(Array.from({length:n},(_,i)=>1<<i),cap);}

function canUpdate(p,q,mask){return split(p,mask).every(x=>q.some(y=>(x&y)===x));}

function replay(n,masks,path){
  let queries=0,legal=0,denied=0;
  const perStep=masks.map(()=>0);
  for(let s=0;s<n;s++){
    let block=path[0].find(x=>x&(1<<s));
    for(let t=0;t<masks.length;t++){
      const mask=masks[t],truth=!!(mask&(1<<s)),mixed=!!((block&mask)&&(block&~mask));
      const decision=mixed?truth:!!(block&mask);
      if(decision!==truth)throw Error("wrong decision");
      if(mixed){queries++;perStep[t]++;}
      if(decision)legal++;else denied++;
      const atom=block&(decision?mask:~mask);
      const next=path[t+1].filter(x=>(x&atom)===atom);
      if(!atom||next.length!==1)throw Error("invalid state update");
      block=next[0];
    }
  }
  return {queries,legal,denied,perStep};
}

function optimize(n,masks,b,independent=false){
  const cap=2**b,ps=allParts(n,cap),ids=new Map(ps.map((p,i)=>[key(p),i]));
  let dp=ps.map(()=>0),choices=[],edges=0;
  for(let t=masks.length-1;t>=0;t--){
    const mask=masks[t],row=[],next=[];
    for(const p of ps){
      const allowed=independent?ps.filter(q=>canUpdate(p,q,mask)):partitions(split(p,mask),cap);
      let best=Infinity,bestId=-1;
      for(const q of allowed){const i=ids.get(key(q));if(i===undefined)throw Error("unknown partition");
        if(dp[i]<best||(dp[i]===best&&i<bestId)){best=dp[i];bestId=i;}edges++;}
      if(bestId<0)throw Error("no update");
      row.push(queryCost(p,mask)+best);next.push(bestId);
    }
    dp=row;choices.unshift(next);
  }
  let i=dp.indexOf(Math.min(...dp)),path=[ps[i]];
  const optimum=dp[i];
  for(const c of choices){i=c[i];path.push(ps[i]);}
  const audit=replay(n,masks,path);
  if(audit.queries!==optimum||audit.legal+audit.denied!==n*masks.length)throw Error("replay mismatch");
  return {optimum,partitions:ps.length,edges,path,audit};
}

function baseline(n,masks,b,history){
  let best=Infinity,initial=null,peak=0;
  for(const p of allParts(n,2**b)){
    let q=p,cost=0,localPeak=p.length;
    for(const mask of masks){cost+=queryCost(q,mask);if(history)q=split(q,mask);localPeak=Math.max(localPeak,q.length);}
    if(cost<best||(cost===best&&localPeak<peak)){best=cost;initial=p;peak=localPeak;}
  }
  return {work:best,initial,peakClasses:peak};
}

function timer(n){return Array.from({length:n-1},(_,t)=>Array.from({length:n},(_,s)=>s>t?1<<s:0).reduce((a,b)=>a|b,0));}

function twoTimers(){const out=[];for(let t=0;t<3;t++)for(let i=0;i<2;i++){let mask=0;for(let s=0;s<8;s++){const r=i===0?Math.floor(s/4):s%4;if(r>t)mask|=1<<s;}out.push(mask);}return out;}

function run(){
 const fixtures=[["timer4",4,timer(4)],["timer8",8,timer(8)],["two_timers",8,twoTimers()]];
 const cases=[];let independentChecks=0;
 for(const [name,n,masks] of fixtures){const rows=[];
   for(let b=0;b<=Math.log2(n);b++){
     const fixed=optimize(n,masks,b),stat=baseline(n,masks,b,false),hist=baseline(n,masks,b,true);
     if(!(hist.work<=fixed.optimum&&fixed.optimum<=stat.work))throw Error("frontier order");
     const independent=n===4||b===1;
     if(independent){const alt=optimize(n,masks,b,true);if(alt.optimum!==fixed.optimum||alt.edges!==fixed.edges||JSON.stringify(alt.path)!==JSON.stringify(fixed.path))throw Error("independent DP mismatch");independentChecks++;}
     if(name.startsWith("timer")){const k=n/2**b,f=k*(k-1)/2+k-1;if(stat.work!==n*(k-1)||hist.work!==2**b*f)throw Error("closed form mismatch");}
     rows.push({bits:b,static:stat,history:hist,fixed,independent});
   }
   cases.push({name,n,masks,rows});
 }
 if(cases[1].rows[1].fixed.optimum!==20||cases[1].rows[1].history.work!==18)throw Error("timer memory-gap regression");
 return {evidence:"exact finite constructed domain",independentChecks,cases};
}

console.log(JSON.stringify(run(),null,2));
