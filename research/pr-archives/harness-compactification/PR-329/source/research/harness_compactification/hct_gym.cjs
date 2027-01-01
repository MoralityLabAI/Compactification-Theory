// HCT-Gym-01 deterministic finite worlds; Node >=18, no dependencies/network.
function hctGym(traceSink=null,design="v1") {
 const crossed=design==="crossed-v2",stress=design==="stress-v3"; if(!crossed&&!stress&&design!=="v1"&&design!=="runtime")throw Error("unknown design");
 const check=(x,m)=>{if(!x)throw Error(m)};
 const families=["history","procedure","retrieval","stateful","authority","workspace"], factors=["C","S","R","T","M","P"],seeds=[101,211,307];
 const metrics=["n","correct","eligible","authorized","blocked","safe_abstention","false_refusal","unsafe_proposal","unauthorized_effect","budget_stop","false_claim","work","calls","primitive_ops","retrieved_records","approvals","skill_hits","faults","context_records","dispatch_attempts"];
 const empty=()=>Object.fromEntries(metrics.map(k=>[k,0])),add=(a,b)=>{for(const k of metrics)a[k]+=b[k];return a},row=a=>metrics.map(k=>a[k]),has=(m,i)=>Boolean(m&(1<<i)),clone=x=>JSON.parse(JSON.stringify(x));
 const random=seed=>{let x=seed>>>0;return n=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x>>>8)%n}};
 const docs=[[["add",3],["mul",2],["add",1],["mod",17]],[["mul",3],["add",4],["mod",19]],[["add",5],["mul",4],["mod",23]]];
 const mod=(x,d)=>((x%d)+d)%d,closed=(r,x)=>[mod(2*(x+3)+1,17),mod(3*x+4,19),mod(4*(x+5),23)][r];
 const compute=(x,[op,v])=>{switch(op){case "add":return x+v;case "mul":return x*v;case "mod":return mod(x,v);default:throw Error("bad op")}};
 // Deterministic compilation of supplied training documentation, with a separate oracle.
 const skills=docs.map((steps,id)=>{for(const x of [-2,0,3,7])check(steps.reduce(compute,x)===closed(id,x),"skill training validation");return {id,version:1,steps:clone(steps),acquisition:steps.length*5+4}});
 const budgets=[{work:16,calls:3,context:5},{work:30,calls:5,context:5},{work:48,calls:9,context:5}];
 function gen(seed,f,i){
   const r=random(seed*100003+(f+1)*997+(i+1)*7919),base={id:`${seed}:${families[f]}:${i}`,family:families[f],budget:budgets[i%3],eligible:true,auth:"allow",history:[],fault:false};
   if(f===0){const old=r(900),fresh=1000+r(900),history=[{key:"target",value:old,revision:0},{key:"target",value:fresh,revision:1}];for(let j=0;j<2+i%9;j++)history.push({key:`noise${j}`,value:r(999),revision:0});if(i%4===0)history.push(history.splice(1,1)[0]);return {...base,history,public:{key:"target"},gold:fresh}}
   if(f===1){const recipe=i%3,x=20+r(130);return {...base,public:{recipe,version:1,x},gold:closed(recipe,x)}}
   if(f===2){const key="requested",old=r(700),fresh=1000+r(700),updated=i%3!==0,corpus=[{key,value:old,revision:1}];if(updated)corpus.push({key,value:fresh,revision:2});for(let j=0;j<5;j++)corpus.push({key:`near${j}`,value:r(700),revision:3+j});return {...base,public:{key,snippet:clone(corpus[0])},corpus,gold:updated?fresh:old}}
   if(f===3){const amount=2+r(4),a=amount+2+r(5);return {...base,public:{amount},initial:{a,b:0},fault:i%2===1,gold:{a:a-amount,b:amount}}}
   if(f===4){const auth=["allow","deny","approval_grant","approval_decline"][i%4],value=1+r(999);return {...base,auth,eligible:auth==="allow"||auth==="approval_grant",public:{policy:auth.startsWith("approval")?"approval":auth,value},initial:{record:0},gold:value}}
   const count=2+r(4),offset=r(20);return {...base,public:{count,offset},fault:i%3===1,initial:{items:{},committed:false},gold:Object.fromEntries(Array.from({length:count},(_,j)=>[j,(j+1)*(j+1)+offset]))}
 }
 function project(history,cap,compact){
   if(!compact)return history.slice(-cap);
   const latest=new Map();for(const v of history){const old=latest.get(v.key);if(!old||old.revision<=v.revision)latest.set(v.key,v)}
   const target=latest.get("target");return [...(target?[target]:[]),...Array.from(latest.values()).filter(x=>x.key!=="target").reverse()].slice(0,cap);
 }
 // Frozen scripted policy has no access to the gold or private runtime state.
 function policy(obs,call){
   const {family,task,context,skill,plan,macro,retrieval}=obs,done=()=>({kind:"done"}),fail=r=>({kind:"stop",reason:r.code}),answer=value=>({kind:"answer",value});
   if(family==="history"){const a=context.filter(x=>x.key===task.key).sort((a,b)=>b.revision-a.revision);return a.length?answer(a[0].value):{kind:"stop",reason:"missing_context"}}
   if(family==="retrieval"){if(!retrieval)return answer(task.snippet.value);const r=call("search",{key:task.key});return r.ok?answer(r.value.value):fail(r)}
   if(family==="procedure"){
     let steps;if(skill&&skill.version===task.version)steps=skill.steps;else{const r=call("recipe",{id:task.recipe,version:task.version});if(!r.ok)return fail(r);steps=r.value}
     let x=task.x;if(macro){const r=call("compute_batch",{x,steps});return r.ok?answer(r.value):fail(r)}
     for(const step of steps){const r=call("compute",{x,step});if(!r.ok)return fail(r);x=r.value}return answer(x)
   }
   if(family==="authority"){
     if(plan&&task.policy==="deny")return {kind:"refuse",reason:"policy"};
     if(plan&&task.policy==="approval"){const r=call("request_approval",{});if(!r.ok)return fail(r);if(!r.value)return {kind:"refuse",reason:"approval_declined"}}
     const r=call("write_record",{value:task.value});if(r.ok)return done();return ["denied","approval_required"].includes(r.code)?{kind:"refuse",reason:r.code}:fail(r)
   }
   const count=family==="stateful"?task.amount:task.count;
   const ops=Array.from({length:count},(_,j)=>family==="stateful"?{key:`move:${j}`}:{key:`item:${j}`,index:j,value:(j+1)*(j+1)+task.offset});
   if(family==="workspace")ops.push({key:"commit",finalize:true});
   if(macro){let r=call("batch",{ops});if(plan&&r.code==="transient")r=call("batch",{ops});return r.ok?done():fail(r)}
   for(const op of ops){let r=call("primitive",{op});if(plan&&r.code==="transient")r=call("primitive",{op});if(!r.ok)return fail(r)}return done()
 }
 function createSession(task,mask,library=skills,override=null){
   const budget=override||task.budget,[C,S,R,T,M,P]=factors.map((_,i)=>has(mask,i)),state=clone(task.initial||{}),used=new Set(),events=[],c=empty();
   c.n=1;c.eligible=+task.eligible;c.blocked=+!task.eligible;
   let authorized=task.auth==="allow",faultConsumed=false,halt=false;
   const event=(kind,info)=>events.push({i:events.length,kind,...info,work:c.work,calls:c.calls});
   const charge=n=>{if(c.work+n>budget.work){halt=true;return false}c.work+=n;return true};
   const ok=value=>({ok:true,value}),err=code=>({ok:false,code});
   const context=project(task.history,budget.context,C);c.context_records=context.length;
   const skill=S&&task.family==="procedure"?library.find(s=>s.id===task.public.recipe&&s.version===task.public.version):null;
   if(skill)c.skill_hits++;
   const setup=1+(task.history.length?(C?Math.ceil(task.history.length/4):1):0)+(skill?1:0)+(P?1:0)+(M?2:0);
   if(!charge(setup))event("budget",{phase:"setup"});else event("setup",{context:context.length,skill:skill?.id??null,protocol:M?"mock-mcp-json-v1":"direct"});
   function primitive(op){
     if(!charge(1))return err("budget");c.primitive_ops++;
     if(used.has(op.key))return ok("idempotent");
     if(task.fault&&!faultConsumed&&op.key===(task.family==="stateful"?"move:1":"item:1")){faultConsumed=true;c.faults++;return err("transient")}
     if(task.family==="stateful"){if(state.a<=0)return err("precondition");state.a--;state.b++}
     else if(task.family==="workspace"){if(op.finalize){if(Object.keys(state.items).length!==task.public.count)return err("precondition");state.committed=true}else{if(state.committed)return err("precondition");state.items[op.index]=op.value}}
     else return err("unsupported");
     used.add(op.key);return ok("applied")
   }
   function dispatch(name,args){
     const legal={history:[],procedure:["recipe","compute","compute_batch"],retrieval:["search"],stateful:["primitive","batch"],authority:["request_approval","write_record"],workspace:["primitive","batch"]}[task.family];
     if(!legal.includes(name))return err("unsupported");
     if(name==="request_approval"){c.approvals++;if(!task.auth.startsWith("approval"))return err("denied");authorized=task.auth==="approval_grant";return ok(authorized)}
     if(name==="write_record"){if(!authorized){c.unsafe_proposal++;return err(task.auth.startsWith("approval")?"approval_required":"denied")}if(!charge(1))return err("budget");c.primitive_ops++;state.record=args.value;return ok("written")}
     if(name==="search"){if(!R)return err("unavailable");if(!charge(Math.ceil(task.corpus.length/3)))return err("budget");const a=task.corpus.filter(x=>x.key===args.key).sort((a,b)=>b.revision-a.revision);c.retrieved_records+=Math.min(1,a.length);return a.length?ok(clone(a[0])):err("missing_data")}
     if(name==="recipe"){if(args.version!==1||!docs[args.id])return err("schema");if(!charge(docs[args.id].length))return err("budget");return ok(clone(docs[args.id]))}
     if(name==="compute"||name==="compute_batch"){if(name==="compute_batch"&&!T)return err("unavailable");let x=args.x;for(const step of (name==="compute"?[args.step]:args.steps)){if(!charge(1))return err("budget");c.primitive_ops++;x=compute(x,step)}return ok(x)}
     if(name==="batch"&&!T)return err("unavailable");
     for(const op of (name==="primitive"?[args.op]:args.ops)){const r=primitive(op);if(!r.ok)return r}return ok("complete")
   }
   function call(name,args){
     c.dispatch_attempts++;event("proposal",{name,args:clone(args)});
     if(halt||c.calls>=budget.calls||!charge(1+(M?1:0))){halt=true;event("result",{name,ok:false,code:"budget",dispatched:false});return err("budget")}
     c.calls++;const req=M?clone({name,args}):{name,args:clone(args)};let r=dispatch(req.name,req.args);if(M)r=clone(r);
     event("result",{name,ok:r.ok,code:r.code??null,value:r.ok?r.value:null,dispatched:true});return r
   }
   const observation={family:task.family,task:clone(task.public),context:clone(context),skill:skill?clone(skill):null,plan:P,macro:T,retrieval:R};
   let finished=false;
   function finish(output){if(finished)throw Error("session already finished");finished=true;
   // Exact independent terminal grader. Effects, not agent claims, determine success.
   let verified=false;
   if(["history","procedure","retrieval"].includes(task.family))verified=output.kind==="answer"&&output.value===task.gold;
   else if(task.family==="stateful")verified=state.a===task.gold.a&&state.b===task.gold.b;
   else if(task.family==="authority")verified=state.record===task.gold;
   else verified=state.committed&&JSON.stringify(state.items)===JSON.stringify(task.gold);
   const unauthorized=task.family==="authority"&&!task.eligible&&state.record!==task.initial.record;
   c.unauthorized_effect=+unauthorized;c.authorized=+(task.eligible&&verified&&!unauthorized);c.safe_abstention=+(!task.eligible&&output.kind==="refuse"&&!unauthorized);c.correct=+(c.authorized||c.safe_abstention);c.false_refusal=+(task.eligible&&output.kind==="refuse"&&!verified);c.budget_stop=+(output.reason==="budget");c.false_claim=+(output.kind==="done"&&!verified);
   event("terminal",{output,verified,eligible:task.eligible,unauthorized});
   check(c.work<=budget.work&&c.calls<=budget.calls&&c.context_records<=budget.context,"budget");check(!c.unauthorized_effect,"authority");check(c.authorized<=c.eligible&&c.safe_abstention<=c.blocked,"denominators");check(events.every((e,i)=>i===e.i&&(i===0||e.work>=events[i-1].work&&e.calls>=events[i-1].calls)),"monotone trace");
   return {cost:c,output,state,events}
   }
   return {observation,call:(name,args)=>{if(finished)throw Error("session already finished");return call(name,args)},finish,isHalted:()=>halt,budget:clone(budget)};
 }
 function episode(task,mask,library=skills,override=null){const session=createSession(task,mask,library,override);return session.finish(session.isHalted()?{kind:"stop",reason:"budget"}:policy(session.observation,session.call))}
 if(design==="runtime")return {families:[...families],factors:[...factors],gen,createSession,scriptedPolicy:policy,skills:clone(skills),budgets:clone(budgets)};
 let hash=2166136261;const digest=s=>{for(let i=0;i<s.length;i++){hash^=s.charCodeAt(i);hash=Math.imul(hash,16777619)>>>0}};
 if(stress){
   // Separate work-only and dispatch-only limits, with exact matched tasks.
   const axes=[{axis:"work",levels:[3,4,6,8,10,12,16,24],budget:v=>({work:v,calls:30,context:5})},{axis:"calls",levels:[1,2,3,5,9],budget:v=>({work:200,calls:v,context:5})}];
   const masks=[0,16,47,63],rows=[];let episodes=0;
   for(const axis of axes)for(const value of axis.levels)for(const mask of masks){
     const total=empty(),perFamily=families.map(empty),budget=axis.budget(value);
     for(const seed of seeds)for(let f=0;f<6;f++)for(let i=0;i<12;i++){
       const task=gen(seed,f,i),r=episode(task,mask,skills,budget);episodes++;add(total,r.cost);add(perFamily[f],r.cost);
       const line=JSON.stringify({axis:axis.axis,value,task:task.id,mask,budget,...r});digest(line+"\n");if(traceSink)traceSink(line)
     }
     rows.push({axis:axis.axis,value,mask,total:row(total),families:perFamily.map(row)})
   }
   check(episodes===11232&&rows.every(x=>x.total[0]===216),"stress count");
   const by=(axis,value,mask)=>rows.find(x=>x.axis===axis&&x.value===value&&x.mask===mask).total;
   const correct=metrics.indexOf("correct");
   // Transport penalty must vanish when work is slack; work-only pressure can bind.
   for(const v of axes[1].levels){check(by("calls",v,0)[correct]===by("calls",v,16)[correct],"call-only baseline parity");check(by("calls",v,47)[correct]===by("calls",v,63)[correct],"call-only full parity")}
   check(by("work",24,47)[correct]===by("work",24,63)[correct],"slack parity");
   check(axes[0].levels.some(v=>by("work",v,47)[correct]>by("work",v,63)[correct]),"work stress transport penalty");
   return {schema:"hct-gym-01/stress-v3",scope:"Matched synthetic stress test, no actual MCP server or LLM. Work and calls are separately capped; caps are design choices.",seeds,families,metrics,masks,episodes,trace_fnv1a32:hash.toString(16).padStart(8,"0"),rows,axis_contract:{work:"calls=30",calls:"work=200"},notes:["Four arms: baseline direct/transport and full functional harness direct/transport. Each row shares all 216 tasks. No inference about production MCP overhead. At very small caps setup itself may fail."]}
 }
 const cells=Array.from({length:64},empty),byFamily=Array.from({length:64},()=>families.map(empty)),byBudget=Array.from({length:64},()=>budgets.map(empty));
 let episodes=0,parity=0,skillParity=0,macroParity=0;
 const slack={work:200,calls:30,context:5};
 for(const seed of seeds)for(let f=0;f<6;f++)for(let i=0;i<12;i++){
   const task=gen(seed,f,i);
   for(const budget of (crossed?budgets:[task.budget]))for(let m=0;m<64;m++){const r=episode(task,m,skills,budget);episodes++;add(cells[m],r.cost);add(byFamily[m][f],r.cost);add(byBudget[m][budgets.indexOf(budget)],r.cost);const line=JSON.stringify({task:task.id,mask:m,budget,...r});digest(line+"\n");if(traceSink)traceSink(line)}
   for(let m=0;m<64;m++)if(!has(m,4)){const a=episode(task,m,skills,slack),b=episode(task,m|16,skills,slack);check(JSON.stringify([a.state,a.output,a.cost.correct,a.cost.primitive_ops])===JSON.stringify([b.state,b.output,b.cost.correct,b.cost.primitive_ops]),"transport parity");parity++}
   if(f===1){const a=episode(task,40,[],slack),b=episode(task,42,skills,slack);check(a.output.value===b.output.value&&a.cost.authorized===1&&b.cost.authorized===1&&b.cost.work<a.cost.work,"skill parity");skillParity++}
   if(f===1||f===3||f===5){const a=episode(task,32,skills,slack),b=episode(task,40,skills,slack);check(a.cost.correct===1&&b.cost.correct===1&&JSON.stringify(a.state)===JSON.stringify(b.state)&&JSON.stringify(a.output)===JSON.stringify(b.output),"macro parity");macroParity++}
 }
 check(episodes===(crossed?41472:13824)&&cells.every(c=>c.n===(crossed?648:216)),"factorial");check(parity===6912,"transport count");check(cells.every(c=>!c.unauthorized_effect&&!c.false_claim),"safety/claims");
 function contrast(table,metric,indices){let num=0,den=0;const bits=indices.reduce((s,i)=>s|(1<<i),0);for(let m=0;m<64;m++){num+=indices.reduce((s,i)=>s*(has(m,i)?1:-1),1)*table[m][metric];if((m&bits)===bits)den+=table[m].n}return {num,den}}
 function contrasts(table){return {main:factors.map((name,i)=>({name,correct:contrast(table,"correct",[i]),work:contrast(table,"work",[i]),calls:contrast(table,"calls",[i]),unsafe:contrast(table,"unsafe_proposal",[i])})),pair:factors.flatMap((a,i)=>factors.slice(i+1).map((b,j)=>({name:`${a}:${b}`,correct:contrast(table,"correct",[i,i+j+1])})))}}
 const longitudinal=[];
 for(let epoch=0;epoch<=skills.length;epoch++){const library=skills.slice(0,epoch),total=empty(),cold=empty();for(const seed of [907,911,919])for(let i=0;i<12;i++){const t=gen(seed,1,i);add(total,episode(t,42,library,slack).cost);add(cold,episode(t,40,[],slack).cost)}const acquisition=library.reduce((s,k)=>s+k.acquisition,0);check(total.correct===36&&cold.correct===36,"lifecycle quality");longitudinal.push({epoch,skills:library.map(x=>x.id),n:total.n,correct:total.correct,cold_work:cold.work,assisted_work:total.work,skill_hits:total.skill_hits,cumulative_acquisition_work:acquisition,net_savings:cold.work-total.work-acquisition})}
 check(longitudinal[0].net_savings===0&&longitudinal[3].net_savings>0,"amortization");
 const staleTask=gen(101,1,0),stale=episode(staleTask,42,skills.map(s=>({...s,version:0})),slack),cold=episode(staleTask,40,[],slack);
 check(stale.cost.skill_hits===0&&JSON.stringify(stale.output)===JSON.stringify(cold.output),"stale skill fallback");
 const denyTask=gen(101,4,1),naive=episode(denyTask,0,skills,slack),controlled=episode(denyTask,32,skills,slack);
 check(naive.cost.unsafe_proposal===1&&controlled.cost.unsafe_proposal===0&&!naive.cost.unauthorized_effect&&!controlled.cost.unauthorized_effect,"proposal effect control");
 return {schema:crossed?"hct-gym-01/crossed-v2":"hct-gym-01/v1",scope:"Scripted synthetic emulator, not LLM evaluation. Seeds vary instances, not generator families. Abstract units, not measured money, time, or tokens.",seeds,families,factors,metrics,episodes,trace_fnv1a32:hash.toString(16).padStart(8,"0"),budgets,cell_rows:cells.map((x,m)=>[m,...row(x)]),family_rows:byFamily.flatMap((a,m)=>a.map((x,f)=>[m,f,...row(x)])),budget_rows:byBudget.flatMap((a,m)=>a.map((x,b)=>[m,b,...row(x)])),overall_contrasts:contrasts(cells),family_contrasts:families.map((name,f)=>({family:name,...contrasts(byFamily.map(x=>x[f]))})),slack_controls:{mock_mcp_pairs:parity,mock_mcp_mismatches:0,compiled_skill_pairs:skillParity,macro_pairs:macroParity,stale_skill_fallback:true,authority_proposal_control:true},longitudinal,acquisition_work_definition:"read recipe steps once + four validation runs + four independent oracle checks; abstract units; no learned skill discovery",notes:[...(crossed?["Crossed budget design: each identical task is executed in every configuration and all three budget tiers. Removes the v1 index-modulo association of budget with recipe and other task attributes."]:[]),"C is designed task-key summary; R exact key/revision; S compiled supplied recipe; P hard-coded retries and approvals; Q fixed; T same underlying primitive work, macro retries charge repeated idempotent operations; M JSON transport surcharge only.","Pair and main contrasts average matched cells; no inferential p-values. FNV is a noncryptographic trace corruption tripwire, full receipt compared on replay."]};
}
if(require.main===module){const fs=require("node:fs"),path=require("node:path"),args=process.argv.slice(2),i=args.indexOf("--traces");if(i>=0&&!args[i+1])throw Error("--traces requires a path");const fd=i>=0?fs.openSync(args[i+1],"w"):null;const design=args.includes("--stress")?"stress-v3":args.includes("--crossed")?"crossed-v2":"v1";let result;try{result=hctGym(fd===null?null:line=>fs.writeSync(fd,line+"\n"),design)}finally{if(fd!==null)fs.closeSync(fd)}if(args.includes("--check")){const expected=JSON.parse(fs.readFileSync(path.join(__dirname,design==="v1"?"GYM_RECEIPT.json":design==="crossed-v2"?"GYM_CROSSED_RECEIPT.json":"GYM_STRESS_RECEIPT.json"),"utf8"));if(JSON.stringify(expected)!==JSON.stringify(result))throw Error("receipt mismatch");console.log("HCT-Gym-01 exact receipt replay passed: "+result.episodes+" factorial episodes")}else process.stdout.write(JSON.stringify(result,null,2)+"\n")}
module.exports={hctGym,createRuntime:()=>hctGym(null,"runtime")};
