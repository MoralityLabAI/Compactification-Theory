import {readFileSync} from 'node:fs';
function study(source){
  const assert=(x,m)=>{if(!x)throw Error(m)};
  function exact(nodes){
    const keys=Object.keys(nodes).sort(), n=keys.length;
    assert(n>0&&n<=18,"DP size");
    const full=(1<<n)-1,idx=new Map(keys.map((k,i)=>[k,i])),w=keys.map(k=>nodes[k].bytes);
    const deps=keys.map(k=>nodes[k].imports.reduce((m,d)=>idx.has(d)?m|(1<<idx.get(d)):m,0));
    const children=keys.map((_,i)=>deps.reduce((m,d,j)=>d&(1<<i)?m|(1<<j):m,0));
    const boundary=keys.flatMap(k=>nodes[k].imports.filter(d=>!idx.has(d)).map(d=>[k,d]));
    function live(s){return keys.reduce((v,_,i)=>v+((s&(1<<i))&&(children[i]&~s)?w[i]:0),0)}
    function ready(s){return keys.map((_,i)=>i).filter(i=>!(s&(1<<i))&&(deps[i]&s)===deps[i])}
    let dp=new Array(full+1).fill(Infinity),prev=new Array(full+1).fill(-1),ideals=0,edges=0;dp[0]=0;
    for(let s=0;s<=full;s++){if(!Number.isFinite(dp[s]))continue;ideals++;for(const i of ready(s)){edges++;const t=s|(1<<i),v=Math.max(dp[s],live(s)+w[i]);if(v<dp[t]){dp[t]=v;prev[t]=i;}}}
    assert(Number.isFinite(dp[full]),"cycle");
    const order=[];for(let s=full;s;){const i=prev[s];assert(i>=0,"parent");order.unshift(keys[i]);s^=1<<i}
    function replay(order){let s=0,peak=0;for(const k of order){const i=idx.get(k);assert(ready(s).includes(i),"invalid order");peak=Math.max(peak,live(s)+w[i]);s|=1<<i;}assert(s===full,"missing nodes");return peak}
    assert(replay(order)===dp[full],"witness mismatch");
    // Independent recurrence on remaining states, direct closure of readiness, branch-and-bound not shared with forward DP.
    const memo=new Map([[full,0]]);
    function suffix(s){if(memo.has(s))return memo.get(s);let best=Infinity;
      const liveWeight=keys.reduce((v,k,i)=>v+((s&(1<<i))&&keys.some((x,j)=>!(s&(1<<j))&&nodes[x].imports.includes(k))?w[i]:0),0);
      for(let i=0;i<n;i++)if(!(s&(1<<i))&&nodes[keys[i]].imports.every(k=>!idx.has(k)||(s&(1<<idx.get(k))))){best=Math.min(best,Math.max(liveWeight+w[i],suffix(s|(1<<i))));}
      memo.set(s,best);return best;
    }
    assert(suffix(0)===dp[full],"independent suffix DP");
    const lower=Math.max(...w.map((x,i)=>x+w.reduce((a,b,j)=>a+(deps[i]&(1<<j)?b:0),0)));
    assert(lower<=dp[full],"local allocation bound");
    return {nodes:n,ideals,transitions:edges,external_edges:boundary.length,local_lower_bound:lower,optimal_peak:dp[full],optimal_order:order,replay};
  }
  const sample={};
  for(const [edition,entry] of Object.entries(source.sampled)){
    const x=exact(entry.nodes),l=x.replay(entry.analysis.lexical.order),g=x.replay(entry.analysis.frontier.order);
    assert(l===entry.analysis.lexical.peak_source_bytes_proxy&&g===entry.analysis.frontier.peak_source_bytes_proxy,"baseline mismatch");
    const {replay,...result}=x;sample[edition]={...result,lexical_peak:l,greedy_peak:g};
  }
  // Source-inspected local obligations, unit cost; graph is a deliberately simplified read of the named `have` statements.
  const local={
    enough:{bytes:1,imports:[]},span:{bytes:1,imports:[]},family:{bytes:1,imports:["enough","span"]},
    rank_upper:{bytes:1,imports:["family"]},covolume:{bytes:1,imports:["family"]},
    index:{bytes:1,imports:["family","enough"]},long:{bytes:1,imports:["family","covolume","index"]},
    height:{bytes:1,imports:["rank_upper"]},cancel:{bytes:1,imports:["long","height"]},
    half:{bytes:1,imports:["family"]},positive:{bytes:1,imports:["enough","half"]},
    error:{bytes:1,imports:[]},final:{bytes:1,imports:["cancel","half","positive","error"]}
  };
  const {replay,...localResult}=exact(local);
  // Model a fixed linear boundary interface over F2. Exact quotient by all future observation vectors.
  const rank=rows=>{const b=[];for(let x of rows){while(x){const i=31-Math.clz32(x);if(b[i])x^=b[i];else{b[i]=x;break}}}return b.filter(Boolean).length};
  const dot=(a,b)=>{let x=a&b,p=0;for(;x;x&=x-1)p^=1;return p};
  const sig=(rows,x)=>rows.map(a=>dot(a,x)).join("");
  let pools=0,states=0,quotientPairs=0,selected=0,strictSavings=0,nonlinearControls=0;
  for(let d=1;d<=7;d++)for(let seed=0;seed<64;seed++){
    const rows=Array.from({length:2*d+3},(_,i)=>((seed*37+i*19+((i+seed)%3)*seed*5)%(1<<d)));
    const basis=[];for(const r of rows)if(rank([...basis,r])>basis.length)basis.push(r);
    const m=new Map(),fullSig=new Set();
    for(let x=0;x<(1<<d);x++){const a=sig(basis,x),b=sig(rows,x);
      assert(!m.has(a)||m.get(a)===b,"lost future observation");m.set(a,b);fullSig.add(b);states++}
    assert(m.size===fullSig.size&&m.size===(1<<basis.length)&&rank(rows)===basis.length,"quotient cardinality");
    for(let x=0;x<(1<<d);x++)for(let y=0;y<(1<<d);y++){assert((sig(basis,x)===sig(basis,y))===(sig(rows,x)===sig(rows,y)),"pair equivalence");quotientPairs++}
    pools++;selected+=basis.length;if(basis.length<d)strictSavings++;
  }
  // Rank coverage does not certify nonlinear/typed obligations: two states same x1, distinct x2 and x1 AND x2.
  assert(sig([1],1)===sig([1],3)&&((1&1)&&((1>>1)&1))!==((3&1)&&((3>>1)&1)),"nonlinear loss control");nonlinearControls++;
  // Equal rank does not imply equal observable subspace.
  assert(rank([1])===rank([2])&&sig([1],0)===sig([1],2)&&sig([2],0)!==sig([2],2),"equal rank obstruction");nonlinearControls++;
  // Union support misses row-space differences.
  assert(rank([3])===1&&rank([1,2])===2,"support obstruction");nonlinearControls++;
  return {schema:"rh-comp-grhc-v1",upstream_pin:source.pin,source_samples:sample,local_obligations:{scope:"manually abstracted source-level local named obligations, unit weights, ambient facts omitted",nodes:local,...localResult},linear_interface:{pools,states,quotientPairs,selected_basis_rows:selected,strict_bit_savings_pools:strictSavings,negative_controls:nonlinearControls},scope:"Exact synthetic no-recompute schedules on partial import graphs and local obligation abstraction; linear finite interface tests; no Lean/RSS replay."};
}
const source=JSON.parse(readFileSync(new URL('./source_receipt.json',import.meta.url),'utf8'));
console.log(JSON.stringify(study(source),null,2));
