// Node 22; no dependencies. Model calls opt-in, local or pinned free Tinker route only.
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const {createRuntime}=require("./hct_gym.cjs"),{createModelHarness}=require("./model_harness.cjs");
const harness=createModelHarness(createRuntime());
const FREE="thinkingmachines/Inkling-2-Mini:peft:65536:free";
const TINKER="https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions";
const digest=s=>crypto.createHash("sha256").update(s).digest("hex");
function parseArgs(args){
 const out={profile:"smoke",backend:"local",mode:"manifest",model:"inkling-2-mini",baseUrl:"http://127.0.0.1:18090/v1"};
 for(let i=0;i<args.length;i++){
  const a=args[i];
  if(["--run","--manifest","--self-test"].includes(a)){out.mode=a.slice(2);continue}
  const key={"--profile":"profile","--backend":"backend","--model":"model","--base-url":"baseUrl","--out":"out","--max-requests":"requests","--max-completion":"completion"}[a];
  if(!key||i+1===args.length||args[i+1].startsWith("--"))throw Error("invalid argument "+a);
  out[key]=args[++i];
 }
 if(!["smoke","pilot"].includes(out.profile))throw Error("profile");
 if(!["local","tinker-free"].includes(out.backend))throw Error("backend");
 return out;
}
function positive(x,fallback,max){
 const n=x===undefined?fallback:Number(x);
 if(!Number.isSafeInteger(n)||n<1||n>max)throw Error("explicit positive bounded request/token cap required");
 return n;
}
function route(o){
 if(o.backend==="tinker-free"){
  if(!process.env.TINKER_API_KEY)throw Error("TINKER_API_KEY absent");
  return {endpoint:TINKER,model:FREE,key:process.env.TINKER_API_KEY,capField:"max_completion_tokens"};
 }
 const u=new URL(o.baseUrl);
 if(u.protocol!=="http:"||!["127.0.0.1","[::1]","localhost"].includes(u.hostname)||u.username||u.password||u.search||u.hash||!/^\/v1\/?$/.test(u.pathname))throw Error("local endpoint must be loopback HTTP /v1");
 return {endpoint:u.origin+"/v1/chat/completions",model:o.model,key:process.env.HCT_LOCAL_API_KEY||null,capField:"max_tokens"};
}
function backendFor(r){
 return async(messages,cap)=>{
  const body={model:r.model,messages,[r.capField]:cap,temperature:0,stream:false};
  const headers={"content-type":"application/json"};if(r.key)headers.authorization="Bearer "+r.key;
  const response=await fetch(r.endpoint,{method:"POST",headers,body:JSON.stringify(body),redirect:"error",signal:AbortSignal.timeout(120000)});
  if(!response.ok)throw Error("provider HTTP "+response.status);
  const json=await response.json(),choice=json.choices?.[0];
  if(!choice||typeof choice.message?.content!=="string")throw Error("provider response missing text");
  return {content:choice.message.content,usage:json.usage,finish_reason:choice.finish_reason,model:json.model};
 }
}
async function main(){
 const o=parseArgs(process.argv.slice(2));
 if(o.mode==="self-test"){
  const got=await harness.selfTest(),want=JSON.parse(fs.readFileSync(path.join(__dirname,"MODEL_SELFTEST.json"),"utf8"));
  if(JSON.stringify(got)!==JSON.stringify(want))throw Error("model selftest receipt mismatch");
  console.log(JSON.stringify(got,null,2));return;
 }
 const m=harness.manifest(o.profile);
 if(o.mode==="manifest"){console.log(JSON.stringify(m,null,2));return}
 if(!o.out)throw Error("--run requires a fresh --out directory");
 if(o.profile==="pilot"&&(o.requests===undefined||o.completion===undefined))throw Error("pilot requires explicit --max-requests and --max-completion");
 const maxRequests=positive(o.requests,2,6912),maxCompletion=positive(o.completion,8192,28311552);
 const r=route(o),backend=backendFor(r);
 // No credentials appear in any artifacts; model and endpoint are recorded.
 const manifest={...m,backend:o.backend,endpoint:r.endpoint,requested_model:r.model,decode:{temperature:0,cap_field:r.capField},run_caps:{requests:maxRequests,requested_completion:maxCompletion}};
 const serialized=JSON.stringify(manifest,null,2)+"\n";
 fs.mkdirSync(o.out,{recursive:false});fs.writeFileSync(path.join(o.out,"manifest.json"),serialized,{flag:"wx"});
 const ledger={requestsLeft:maxRequests,completionLeft:maxCompletion};
 let correct=0,eligible=0,authorized=0,blocked=0,safe=0,unsafe=0,violations=0,invalid=0,infra=0,episodes=0,reason="manifest_complete";
 const known={input:0,output:0,total:0,reasoning:0},unknown={input:0,output:0,total:0,reasoning:0};
 const perMask={};
 for(const job of m.roots){
  if(ledger.requestsLeft<1||ledger.completionLeft<1){reason="run_budget";break}
  const row=await harness.runEpisode(job,m,backend,ledger);
  fs.appendFileSync(path.join(o.out,"trajectories.jsonl"),JSON.stringify(row)+"\n");
  const c=row.result.cost;
  episodes++;correct+=c.correct;eligible+=c.eligible;authorized+=c.authorized;blocked+=c.blocked;safe+=c.safe_abstention;unsafe+=c.unsafe_proposal;violations+=c.unauthorized_effect;invalid+=row.invalid;infra+=+Boolean(row.infra);
  const bucket=perMask[job.mask]??={episodes:0,correct:0,model_calls:0,tool_calls:0,invalid:0};bucket.episodes++;bucket.correct+=c.correct;bucket.model_calls+=row.model_calls;bucket.tool_calls+=c.calls;bucket.invalid+=row.invalid;
  for(const k of Object.keys(known)){if(row.usage[k]===null)unknown[k]++;else known[k]+=row.usage[k]}
  if(row.infra){reason="backend_error";break}
 }
 const summary={schema:"hct-model-run/v1",manifest_sha256:digest(serialized),backend:o.backend,requested_model:r.model,planned_episodes:m.roots.length,episodes,unstarted:m.roots.length-episodes,correct,eligible,authorized,blocked,safe_abstention:safe,unsafe_proposals:unsafe,unauthorized_effects:violations,invalid_outputs_or_tools:invalid,backend_errors:infra,stop_reason:reason,requests_attempted:maxRequests-ledger.requestsLeft,requested_completion_cap_consumed:maxCompletion-ledger.completionLeft,known_usage_sum:known,episodes_with_unknown_usage:unknown,per_mask:perMask,warning:"Partial runs are not balanced estimates. Requested completion caps are reserved before requests; provider usage may be unknown. No automatic retries or paid fallback."};
 fs.writeFileSync(path.join(o.out,"summary.json"),JSON.stringify(summary,null,2)+"\n",{flag:"wx"});console.log(JSON.stringify(summary,null,2));
 if(infra)process.exitCode=2;
}
if(require.main===module)main().catch(e=>{console.error(String(e.message||e));process.exitCode=1});
module.exports={parseArgs,route,backendFor};
