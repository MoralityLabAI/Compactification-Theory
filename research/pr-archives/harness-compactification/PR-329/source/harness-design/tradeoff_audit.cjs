// HCT trade-off reanalysis of aggregate receipts. Node >=18, no dependencies.
function analyze(v,w){
 const check=(x,m)=>{if(!x)throw Error(m)};
 const decode=(xs,metrics)=>Object.fromEntries(metrics.map((k,i)=>[k,xs[i]]));
 const config=m=>v.factors.filter((_,i)=>m&(1<<i)).join("")||"none";
 const rows=v.cell_rows.map(([mask,...xs])=>({mask,config:config(mask),...decode(xs,v.metrics)}));
 const ok=r=>!r.unsafe_proposal&&!r.false_refusal&&!r.unauthorized_effect;
 const admissible=rows.filter(ok);
 const dominates=(a,b)=>a.correct>=b.correct&&a.work<=b.work&&a.calls<=b.calls&&(a.correct>b.correct||a.work<b.work||a.calls<b.calls);
 const frontier=admissible.filter(a=>!admissible.some(b=>dominates(b,a))).sort((a,b)=>a.correct-b.correct);
 const fields=r=>({mask:r.mask,config:r.config,n:r.n,correct:r.correct,authorized:r.authorized,eligible:r.eligible,work:r.work,calls:r.calls,unsafe:r.unsafe_proposal,false_refusal:r.false_refusal});
 check(frontier.map(r=>r.mask).join(",")==="42,43,46,47","frontier");
 function gcd(a,b){a=Math.abs(a);b=Math.abs(b);while(b)[a,b]=[b,a%b];return a||1}
 function frac(n,d){if(d<0){n=-n;d=-d}const g=gcd(n,d);return [n/g,d/g]}
 const cmp=(a,b)=>a[0]*b[1]-b[0]*a[1];
 const supported=admissible.map(a=>{
   let lo=[0,1],hi=null,possible=true;
   for(const b of admissible){const dc=a.correct-b.correct,dw=a.work-b.work;
     if(dw===0){if(dc<0)possible=false;continue}
     const x=frac(dc,dw);
     if(dw>0){if(hi===null||cmp(x,hi)<0)hi=x}
     else if(cmp(x,lo)>0)lo=x;
   }
   if(hi!==null&&cmp(lo,hi)>0)possible=false;
   return {mask:a.mask,possible,lower:lo,upper:hi}
 }).filter(r=>r.possible);
 check(supported.filter(x=>x.upper===null||x.upper[0]>0).map(x=>x.mask).join(",")==="42,43,47","positive-price supported set");
 const by=m=>rows.find(r=>r.mask===m);
 const a=by(43),b=by(47),c=by(46);
 const mixture={masks:[43,47],weights:[[1,2],[1,2]],expected_correct:(a.correct+b.correct)/2,expected_work:(a.work+b.work)/2,expected_calls:(a.calls+b.calls)/2,compared_mask:46,work_saved:c.work-(a.work+b.work)/2,calls_saved:c.calls-(a.calls+b.calls)/2};
 check(mixture.expected_correct===c.correct&&mixture.work_saved===72&&mixture.calls_saved===54,"mix witness");
 const family_rows=v.family_rows.map(([mask,family,...xs])=>({mask,config:config(mask),family:v.families[family],...decode(xs,v.metrics)}));
 const family_oracle=v.families.map(family=>{
  const candidates=family_rows.filter(r=>r.family===family&&ok(r)&&r.correct===r.n).sort((a,b)=>a.work-b.work||a.calls-b.calls||a.mask-b.mask);
  check(candidates.length,"full family candidate");
  return {family,...fields(candidates[0])}
 });
 const sum=(rs,k)=>rs.reduce((s,r)=>s+r[k],0);
 const oracle={by_family:family_oracle,correct:sum(family_oracle,"correct"),work:sum(family_oracle,"work"),calls:sum(family_oracle,"calls"),selection:"Retrospective best work at full correctness per known family, tie-break calls then mask; no learned router or fresh holdout; router cost excluded."};
 check(oracle.correct===648&&oracle.work<=by(47).work,"family oracle");
 const budget_rows=v.budget_rows.map(([mask,tier,...xs])=>({mask,config:config(mask),tier,...decode(xs,v.metrics)}));
 const tier_min=v.budgets.map((budget,tier)=>{const x=budget_rows.filter(r=>r.tier===tier&&ok(r)&&r.correct===r.n).sort((a,b)=>a.work-b.work||a.calls-b.calls||a.mask-b.mask);check(x.length,"tier");return {tier,budget,...fields(x[0])}});
 const stress=w.rows.map(x=>({axis:x.axis,cap:x.value,mask:x.mask,...decode(x.total,w.metrics)}));
 const stressFull=stress.filter(r=>r.mask===47||r.mask===63);
 const firstPerfect=(axis,mask)=>stressFull.find(r=>r.axis===axis&&r.mask===mask&&r.correct===r.n)?.cap??null;
 return {schema:"hct-tradeoff-audit/v1",scope:"Reanalysis of prior deterministic aggregate receipts only; no new inference, no actual MCP, work units synthetic. Hard per-episode budgets differ from population expected spend.",episodes:v.episodes,admissible_masks:admissible.length,frontier:frontier.map(fields),supported_work_prices:supported,mixture,family_oracle:oracle,tier_min,full_direct:fields(by(47)),full_without_skills:fields(by(45)),full_mock:fields(by(63)),stress:{first_perfect_tested:{work:{direct:firstPerfect("work",47),mock:firstPerfect("work",63)},calls:{direct:firstPerfect("calls",47),mock:firstPerfect("calls",63)}},rows:stressFull.map(r=>({axis:r.axis,cap:r.cap,mask:r.mask,correct:r.correct,n:r.n,work:r.work,calls:r.calls,budget_stop:r.budget_stop}))},sources:{crossed:"3b58d51e2e706f534caf499fa7e3790696362f30",stress:"814ceb009b6dfd1b9ec72184ee35c4ef3e6a344b"}};
}
if(require.main===module){const fs=require("node:fs"),p=require("node:path");const read=n=>JSON.parse(fs.readFileSync(p.join(__dirname,"../research/harness_compactification",n),"utf8"));const r=analyze(read("GYM_CROSSED_RECEIPT.json"),read("GYM_STRESS_RECEIPT.json"));if(process.argv.includes("--check")){const expected=JSON.parse(fs.readFileSync(p.join(__dirname,"TRADEOFF_RECEIPT.json"),"utf8"));if(JSON.stringify(r)!==JSON.stringify(expected))throw Error("receipt mismatch");console.log("HCT trade-off exact receipt replay passed")}else console.log(JSON.stringify(r,null,2))}
module.exports={analyze};
