// HCT-01 finite witness audit. Run: node finite_audit.js
// No packages or network required. Exact integer checks except entropy/correlation diagnostics.
function audit() {
  const check=(x,msg)=>{if(!x)throw Error(msg)};
  const states=[];
  for(const bit of [0,1]) for(const auth of [0,1]) for(const budget of [0,1,2]) for(const noise of [0,1]) states.push({bit,auth,budget,noise});
  const phi=s=>[s.bit,s.auth,s.budget].join(",");
  const unsafePhi=s=>[s.bit,s.budget].join(",");
  const legal=s=>["stop",...(s.budget>0?["read"]:[]),...(s.budget>0&&s.auth?["write"]:[])];
  const step=(s,a)=>{
    check(legal(s).includes(a),"illegal action in legal transition");
    if(a==="stop") return {observation:["terminal",s.bit],cost:0,next:s};
    return {observation:[a,s.bit],cost:1,next:{...s,budget:s.budget-1,noise:1-s.noise}};
  };
  const signature=(s,encode)=>JSON.stringify(legal(s).map(a=>{const t=step(s,a);return [a,t.observation,t.cost,encode(t.next)]}));
  let pairs=0, bad=0, unsafePairs=0, unsafeBad=0;
  for(let i=0;i<states.length;i++)for(let j=i+1;j<states.length;j++){
    const a=states[i],b=states[j];
    if(phi(a)===phi(b)){pairs++;if(signature(a,phi)!==signature(b,phi))bad++}
    if(unsafePhi(a)===unsafePhi(b)){unsafePairs++;if(signature(a,unsafePhi)!==signature(b,unsafePhi))unsafeBad++}
  }
  check(pairs===12&&bad===0,"valid quotient");
  check(unsafeBad>0,"authority erasure negative");
  // Exact finite coupling: probability of first divergence is 1/8 at each
  // equal prefix, diverged trace is absorbing. Compare integers, no float.
  const tv=[];
  for(let n=1;n<=16;n++){
    const denom=8n**BigInt(n), num=denom-7n**BigInt(n);
    check(num*8n<=BigInt(n)*denom,"coupling union bound");
    tv.push({n,numerator:String(num),denominator:String(denom)});
  }
  // Exhaust all encoders of 2 fair bits into one bit and all deterministic
  // decoders (two possible reconstructions of two bits).
  let minError=8, encoderDecoderPairs=0, zeroError=0;
  for(let enc=0;enc<16;enc++)for(let d0=0;d0<4;d0++)for(let d1=0;d1<4;d1++){
    let errors=0;
    for(let x=0;x<4;x++){
      const pred=((enc>>x)&1)?d1:d0; const diff=x^pred;
      errors+=(diff&1)+((diff>>1)&1);
    }
    encoderDecoderPairs++;
    minError=Math.min(minError,errors);
    if(errors===0)zeroError++;
  }
  check(minError===2&&zeroError===0,"two-bit one-bit compression lower witness");
  // Same bit fixture, capability rises with external state: exact memory
  // plus index query gives 8/8; best one-bit encoder gives 6/8.
  const h2=p=>-p*Math.log2(p)-(1-p)*Math.log2(1-p);
  const fanoLower=2*(1-h2(minError/8));
  check(fanoLower<=1,"Fano bound sanity");
  // Acquisition cost 24, baseline unit cost 7, skill use 3. Strict win n>6.
  const amortization=Array.from({length:10},(_,i)=>{const n=i+1;return {n,cold:7*n,skill:24+3*n,savings:4*n-24}});
  check(amortization.find(r=>r.savings>0).n===7,"amortization");
  // Two-switch nonadditive response, a toy conjunctive capability.
  const cells=[0,0,0,1]; const interaction=cells[3]-cells[1]-cells[2]+cells[0];
  const coeffs=[0,1,2,3].map(mask=>cells.reduce((sum,v,x)=>sum+v*((mask&1)?((x&1)?1:-1):1)*((mask&2)?((x&2)?1:-1):1),0)/4);
  check(interaction===1&&coeffs.every(v=>v===0.25),"interaction");
  for(let x=0;x<4;x++)check(cells[x]===coeffs.reduce((sum,v,mask)=>sum+v*((mask&1)?((x&1)?1:-1):1)*((mask&2)?((x&2)?1:-1):1),0),"Walsh reconstruction");
  const skills=[
    ["Gemini CLI / Gemini 3 Flash",313,487],
    ["Claude Code / Opus 4.5",220,453],
    ["Codex / GPT-5.2",306,447],
    ["Claude Code / Opus 4.6",306,445],
    ["Gemini CLI / Gemini 3 Pro",276,412],
    ["Claude Code / Sonnet 4.5",173,318],
    ["Claude Code / Haiku 4.5",110,277]
  ].map(([name,baseline,curated])=>({name,baseline_tenths_pp:baseline,curated_tenths_pp:curated,delta_tenths_pp:curated-baseline}));
  const mean=x=>x.reduce((s,v)=>s+v,0)/x.length;
  const pearson=(a,b)=>{const ma=mean(a),mb=mean(b);return a.reduce((s,v,i)=>s+(v-ma)*(b[i]-mb),0)/Math.sqrt(a.reduce((s,v)=>s+(v-ma)**2,0)*b.reduce((s,v)=>s+(v-mb)**2,0))};
  check(skills.every(r=>r.delta_tenths_pp>0),"published skill contrasts");
  return {scope:"Deterministic toy examples and arithmetic on reported aggregate percentages; no LLM inference or raw-data ingestion",quotient:{states:states.length,blocks:new Set(states.map(phi)).size,within_block_pairs:pairs,violations:bad,authority_erased_pairs:unsafePairs,authority_erased_violations:unsafeBad},coupling:tv,compression:{encoder_decoder_pairs:encoderDecoderPairs,min_bit_errors_out_of_8:minError,zero_error_pairs:zeroError,fano_lower_bits:fanoLower},amortization,interaction:{cells,interaction,walsh_coefficients:coeffs},skillsbench:{source:"https://www.skillsbench.ai/blogs/introducing-skillsbench",snapshot:"February 10, 2026 launch; rounded percentages",rows:skills,mean_baseline_pp:mean(skills.map(r=>r.baseline_tenths_pp))/10,mean_curated_pp:mean(skills.map(r=>r.curated_tenths_pp))/10,mean_delta_pp:mean(skills.map(r=>r.delta_tenths_pp))/10,baseline_uplift_pearson:pearson(skills.map(r=>r.baseline_tenths_pp),skills.map(r=>r.delta_tenths_pp)),warning:"n=7, shared baseline in delta, configuration confounds, rounded aggregates; descriptive only"}};
}
console.log(JSON.stringify(audit(), null, 2));
