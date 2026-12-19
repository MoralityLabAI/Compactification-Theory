import fs from "node:fs";
import {fileURLToPath} from "node:url";
import path from "node:path";
export function schedule(audit) {
 const ok=(b,m)=>{if(!b)throw Error(m)};
 ok(audit.summary.complete_exported_graph,"require complete recognized exported graph");
 const rows=audit.rows,by=new Map(rows.map(r=>[r.id,r])),edges=new Map();
 ok(by.size===rows.length&&rows.length<=2000,"row bounds");
 for(const r of rows){
   const deps=new Set([...r.type.constants,...r.type.projection_types,...r.value.constants,...r.value.projection_types,...r.recursor_rules.constants,...r.recursor_rules.projection_types,...r.structural_links].map(x=>x.id));
   ok([...deps].every(x=>by.has(x)),"missing dependency");edges.set(r.id,[...deps].sort((a,b)=>a-b));
 }
 let next=0,stack=[],on=new Set(),idx=new Map(),low=new Map(),groups=[];
 function visit(v){
  idx.set(v,next);low.set(v,next++);stack.push(v);on.add(v);
  for(const w of edges.get(v)){if(!idx.has(w)){visit(w);low.set(v,Math.min(low.get(v),low.get(w)));}else if(on.has(w))low.set(v,Math.min(low.get(v),idx.get(w)));}
  if(low.get(v)===idx.get(v)){const group=[];let w;do{w=stack.pop();on.delete(w);group.push(w);}while(w!==v);groups.push(group.sort((a,b)=>a-b));}
 }
 for(const v of [...by.keys()].sort((a,b)=>a-b))if(!idx.has(v))visit(v);
 groups.sort((a,b)=>a[0]-b[0]);const n=groups.length;ok(n<=22,"exact DP group cap");
 const groupOf=new Map(groups.flatMap((g,i)=>g.map(x=>[x,i])));
 const weight=groups.map(g=>g.reduce((s,i)=>{const r=by.get(i);return s+r.type.expression_nodes+r.value.expression_nodes+r.recursor_rules.expression_nodes},0));
 const dep=groups.map((g,i)=>g.flatMap(x=>edges.get(x)).reduce((s,x)=>groupOf.get(x)===i?s:s|(1<<groupOf.get(x)),0));
 const child=groups.map((_,i)=>dep.reduce((s,x,j)=>x&(1<<i)?s|(1<<j):s,0));
 const full=(1<<n)-1;
 const live=s=>weight.reduce((a,w,i)=>a+((s&(1<<i))&&(child[i]&~s)?w:0),0);
 const ready=s=>groups.map((_,i)=>i).filter(i=>!(s&(1<<i))&&(dep[i]&s)===dep[i]);
 const peak=order=>{let s=0,p=0;for(const i of order){ok(ready(s).includes(i),"invalid order");p=Math.max(p,live(s)+weight[i]);s|=1<<i;}ok(s===full,"missing group");return p;};
 const dp=new Map([[0,{cost:0,prev:-1}]]);let transitions=0;
 for(let s=0;s<=full;s++){const v=dp.get(s);if(!v)continue;for(const i of ready(s)){transitions++;const t=s|(1<<i),c=Math.max(v.cost,live(s)+weight[i]);if(!dp.has(t)||c<dp.get(t).cost)dp.set(t,{cost:c,prev:i});}}
 const order=[];for(let s=full;s;){const i=dp.get(s).prev;order.unshift(i);s^=1<<i;}
 const lex=[],greedy=[];for(const [xs,greed] of [[lex,false],[greedy,true]]){let s=0;while(s!==full){const r=ready(s);if(greed)r.sort((i,j)=>Math.max(live(s)+weight[i],live(s|(1<<i)))-Math.max(live(s)+weight[j],live(s|(1<<j)))||i-j);const i=r[0];xs.push(i);s|=1<<i;}}
 const lb=Math.max(...weight.map((w,i)=>w+weight.reduce((a,v,j)=>a+(dep[i]&(1<<j)?v:0),0)));
 const optimum=dp.get(full).cost;ok(peak(order)===optimum&&lb<=optimum,"bound/witness");
 // Cross-check using an independently expressed backwards recurrence.
 const memo=new Map([[full,0]]);
 function suffix(s){if(memo.has(s))return memo.get(s);let p=Infinity;
  const l=groups.reduce((a,g,i)=>a+((s&(1<<i))&&groups.some((h,j)=>!(s&(1<<j))&&h.some(v=>edges.get(v).some(u=>g.includes(u))))?weight[i]:0),0);
  for(let i=0;i<n;i++)if(!(s&(1<<i))&&groups[i].every(v=>edges.get(v).every(u=>groupOf.get(u)===i||s&(1<<groupOf.get(u))))){p=Math.min(p,Math.max(l+weight[i],suffix(s|(1<<i))));}
  memo.set(s,p);return p;
 }
 ok(suffix(0)===optimum,"independent exact recurrence");
 return {schema:"grhc-export-schedule-v1",declarations:rows.length,groups:n,edges:[...edges.values()].reduce((a,x)=>a+x.length,0),group_edges:dep.reduce((s,x)=>{while(x){s++;x&=x-1}return s},0),reachable_ideals:dp.size,transitions,weight_total:weight.reduce((a,b)=>a+b,0),local_lower_bound:lb,lexical_peak:peak(lex),greedy_peak:peak(greedy),optimal_peak:optimum,optimal_group_order:order,groups_detail:groups.map((g,i)=>({id:i,weight:weight[i],names:g.map(x=>by.get(x).name),dependencies:groups.map((_,j)=>j).filter(j=>dep[i]&(1<<j))})),scope:"SCC-condensed recognized exported dependency graph; weights sum per-declaration expression traversal counts, counting shared nodes repeatedly across roots/categories. Abstract no-recompute allocation proxy, not Lean runtime memory."};
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){if(process.argv.length!==3)throw Error("usage: node grhc_export_schedule.mjs AUDIT.json");console.log(JSON.stringify(schedule(JSON.parse(fs.readFileSync(process.argv[2],"utf8"))),null,2));}
