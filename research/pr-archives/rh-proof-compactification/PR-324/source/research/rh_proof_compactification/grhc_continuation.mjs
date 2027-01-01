function campaign(){
 const assert=(ok,m)=>{if(!ok)throw Error(m)};
 const dot=(a,b)=>{let x=a&b,p=0;while(x){p^=1;x&=x-1}return p};
 const apply=(T,x)=>T.reduce((v,r,i)=>v|(dot(r,x)<<i),0);
 const rowTimes=(r,T)=>T.reduce((v,row,i)=>v^((r&(1<<i))?row:0),0);
 const spanBasis=rows=>{let piv=[],b=[];for(let r of rows){let x=r;while(x){const i=31-Math.clz32(x);if(piv[i])x^=piv[i];else{piv[i]=x;b.push(r);break}}}return b};
 const obs=(M,x)=>M.map(r=>dot(r,x)).join("");
 function examine(d,M,Ts){
  const initial=spanBasis(M),basis=initial.map(row=>({row,word:[],origin:M.indexOf(row)}));
  for(let k=0;k<basis.length;k++)for(let a=0;a<Ts.length;a++){
    const w=basis[k],row=rowTimes(w.row,Ts[a]);
    if(spanBasis([...basis.map(b=>b.row),row]).length>basis.length)basis.push({row,word:[a,...w.word],origin:w.origin});
  }
  const rows=basis.map(b=>b.row),n=1<<d;
  assert(basis.length<=d&&Ts.every(T=>rows.every(r=>spanBasis([...rows,rowTimes(r,T)]).length===rows.length)),"invariance");
  let replay=0;
  for(let x=0;x<n;x++)for(const b of basis){
    let y=x;for(const a of b.word)y=apply(Ts[a],y);
    assert(dot(b.row,x)===dot(M[b.origin],y),"future word certificate");replay++;
  }
  // Independent explicit-state Moore partition refinement to fixed point.
  const relabel=signatures=>{const map=new Map();return signatures.map(s=>{if(!map.has(s))map.set(s,map.size);return map.get(s)})};
  let labels=relabel(Array.from({length:n},(_,x)=>obs(M,x))),rounds=0;
  for(;;){const next=relabel(labels.map((_,x)=>JSON.stringify([obs(M,x),...Ts.map(T=>labels[apply(T,x)])])));rounds++;if(next.every((v,i)=>v===labels[i]))break;labels=next;assert(rounds<=d+1,"rank closure horizon");}
  const signatures=Array.from({length:n},(_,x)=>obs(rows,x));
  let pairChecks=0;for(let x=0;x<n;x++)for(let y=0;y<n;y++){
    assert((signatures[x]===signatures[y])===(labels[x]===labels[y]),"future equivalence");
    if(signatures[x]===signatures[y])for(const T of Ts)assert(signatures[apply(T,x)]===signatures[apply(T,y)],"successor congruence");
    pairChecks++;
  }
  assert(new Set(labels).size===1<<basis.length,"minimal code count");
  return {d,initial_rank:initial.length,closed_rank:basis.length,classes:new Set(labels).size,max_witness_length:Math.max(0,...basis.map(b=>b.word.length)),rounds,replay,pairChecks,basis};
 }
 let counts={pools:0,states:0,pairChecks:0,witnessReplays:0,rankGrowthPools:0,strictSavingsPools:0,initialBits:0,closedBits:0,rawBits:0,maxWitnessLength:0};
 const rng=seed=>{let x=seed|0;return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return x>>>0}};
 for(let d=1;d<=6;d++)for(let seed=1;seed<=48;seed++){
  const rnd=rng(seed+8191*d),mask=(1<<d)-1;
  const M=[rnd()&mask];if(seed%3===0)M.push(rnd()&mask);
  const Ts=Array.from({length:2},()=>Array.from({length:d},()=>rnd()&mask));
  // Deliberately preserve one unobservable coordinate for a preregistered subset.
  if(seed%4===0){const hidden=1<<(d-1);for(let i=0;i<M.length;i++)M[i]&=~hidden;for(const T of Ts)for(let j=0;j<d-1;j++)T[j]&=~hidden;}
  const r=examine(d,M,Ts);counts.pools++;counts.states+=1<<d;counts.pairChecks+=r.pairChecks;counts.witnessReplays+=r.replay;counts.rankGrowthPools+=+(r.closed_rank>r.initial_rank);counts.strictSavingsPools+=+(r.closed_rank<d);counts.initialBits+=r.initial_rank;counts.closedBits+=r.closed_rank;counts.rawBits+=d;counts.maxWitnessLength=Math.max(counts.maxWitnessLength,r.max_witness_length);
 }
 const shift=examine(6,[1],[[2,4,8,16,32,0]]);
 assert(shift.initial_rank===1&&shift.closed_rank===6&&shift.max_witness_length===5,"delayed observable shift");
 const dead=examine(6,[1],[[2,1,4,8,16,32]]);
 assert(dead.initial_rank===1&&dead.closed_rank===2&&dead.classes===4,"dead hidden coordinates");
 return {schema:"grh-c-linear-continuation-v1",counts,controls:{shift,dead},scope:"synthetic GF(2) linear transitions with declared action set; no Lean proof-state linearization or kernel acceptance claim"};
}
console.log(JSON.stringify(campaign(),null,2));
