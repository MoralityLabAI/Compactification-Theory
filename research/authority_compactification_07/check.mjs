// AC-07: one-bit expiry timer frontier, standard JS only.
function pop(x){let n=0;while(x){x&=x-1;n++;}return n;}

function tail(m){if(m<1)throw Error("bad tail");return m*(m+1)/2-1;}

function bound(n,k){return k*(k-1)+tail(n-k);}

function atoms(a,full,t){const low=(1<<(t+1))-1,high=full^low,b=full^a;return [a&low,a&high,b&low,b&high].filter(Boolean);}

function mixedCost(a,full,t){const low=(1<<(t+1))-1,hi=full^low,b=full^a;return ((a&low)&&(a&hi)?pop(a):0)+((b&low)&&(b&hi)?pop(b):0);}

function solve(n,independent=false){
 const full=(1<<n)-1,N=1<<(n-1);let dp=new Int32Array(N),edges=0;
 for(let t=n-2;t>=0;t--){
  const nd=new Int32Array(N);
  for(let j=0;j<N;j++){
   const a=2*j+1,parts=atoms(a,full,t);let best=Infinity;
   if(independent){
    for(let h=0;h<N;h++){const q=2*h+1;if(parts.every(x=>((x&q)===x)||!(x&q))){best=Math.min(best,dp[h]);edges++;}}
   }else{
    if(!(parts[0]&1))throw Error("canonical bit");
    const opts=[parts[0]];
    for(const x of parts.slice(1)){const len=opts.length;for(let i=0;i<len;i++)opts.push(opts[i]|x);}
    for(const q of opts){best=Math.min(best,dp[q>>1]);edges++;}
   }
   nd[j]=mixedCost(a,full,t)+best;
  }
  dp=nd;
 }
 const bySize=Array(Math.floor(n/2)+1).fill(Infinity),counts=bySize.map(()=>0);
 let opt=Infinity,initial=0;
 for(let j=0;j<N;j++){
  const a=2*j+1,k=Math.min(pop(a),n-pop(a)),v=dp[j];
  const floor=k===0?tail(n):bound(n,k);
  if(v<floor)throw Error("size lower bound violated");
  counts[k]++;bySize[k]=Math.min(bySize[k],v);
  if(v<opt){opt=v;initial=a;}
 }
 for(let k=0;k<bySize.length;k++)if(bySize[k]!== (k===0?tail(n):bound(n,k)))throw Error("size optimum mismatch");
 if(opt!==Math.floor(n*n/3)-1)throw Error("global formula mismatch");
 return {n,opt,initial,bySize,counts,edges,states:N*(n-1),values:Array.from(dp)};
}

function witness(n,k){
 let cost=0,decisions=0,denied=0,allowed=0;
 const perStep=Array(n-1).fill(0);
 for(let r=0;r<n;r++){
  let z=Number(r>=k);
  for(let t=0;t<n-1;t++){
   const split=t<k?k:t;
   const lo=z?split:0,hi=z?n-1:split-1;
   if(!(lo<=r&&r<=hi))throw Error("witness code membership");
   const mixed=lo<=t&&t<hi;
   const truth=Number(r>t),out=mixed?truth:Number(lo>t);
   if(out!==truth)throw Error("witness wrong decision");
   if(mixed){cost++;perStep[t]++;}
   decisions++;allowed+=out;denied+=1-out;
   // Before k, retain initial code. Afterwards, merge just-expired with dead.
   if(t>=k)z=out;
  }
 }
 if(cost!==bound(n,k)||decisions!==n*(n-1))throw Error("witness cost mismatch");
 return {n,k,cost,decisions,allowed,denied,perStep};
}

function run(){
 const exact=[],witnesses=[];let stateCount=0,edgeCount=0,independentCount=0,initialChecks=0;
 for(let n=2;n<=16;n++){
  const r=solve(n);stateCount+=r.states;edgeCount+=r.edges;initialChecks+=r.values.length;
  let independent=false;
  if(n<=8){const alt=solve(n,true);if(alt.edges!==r.edges||alt.values.some((v,j)=>v!==r.values[j]))throw Error("independent disagreement");independent=true;independentCount++;}
  const {values,...summary}=r;exact.push({...summary,independent});
 }
 let eventCount=0;
 for(let n=2;n<=128;n++){
  const k=Math.ceil(n/3),w=witness(n,k);
  if(w.cost!==Math.floor(n*n/3)-1)throw Error("closed form witness mismatch");
  eventCount+=w.decisions;witnesses.push(w);
 }
 return {evidence:"exact finite constructed domain",exact,witnesses,totals:{stateCount,edgeCount,independentCount,initialChecks,eventCount,witnessCount:witnesses.length}};
}

console.log(JSON.stringify(run(),null,2));
