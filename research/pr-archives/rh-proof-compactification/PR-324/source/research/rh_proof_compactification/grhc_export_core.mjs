export function core(){
 const need=(x,m)=>{if(!x)throw Error(m)};
 const id=x=>{need(Number.isInteger(x)&&x>=0&&x<0xffffffff,"invalid index "+x);return x};
 const obj=x=>x!==null&&typeof x==="object"&&!Array.isArray(x);
 const keys=(x,allowed)=>{need(obj(x)&&Object.keys(x).every(k=>allowed.includes(k)),"unexpected fields "+Object.keys(x??{}));};
 const ids=x=>{need(Array.isArray(x),"expected array");return x.map(id)};
 const one=x=>{need(obj(x),"expected object");return x};
 const arr=x=>Array.isArray(x)?x:[one(x)];
 function expression(x){
  const tags=["bvar","sort","const","app","lam","forallE","letE","proj","natVal","strVal","mdata"];
  keys(x,["ie",...tags]);const k=tags.filter(t=>Object.hasOwn(x,t));need(k.length===1,"expression tag");const t=k[0],v=x[t];let children=[],ref=null,projection=null;
  if(t==="const"){keys(v,["name","us"]);ref=id(v.name);ids(v.us);}
  else if(t==="app"){keys(v,["fn","arg"]);children=[id(v.fn),id(v.arg)];}
  else if(t==="lam"||t==="forallE"){keys(v,["name","type","body","binderInfo"]);id(v.name);need(["default","implicit","strictImplicit","instImplicit"].includes(v.binderInfo),"binder info");children=[id(v.type),id(v.body)];}
  else if(t==="letE"){keys(v,["name","type","value","body","nondep"]);id(v.name);need(typeof v.nondep==="boolean","let flag");children=[id(v.type),id(v.value),id(v.body)];}
  else if(t==="proj"){keys(v,["typeName","idx","struct"]);projection=id(v.typeName);id(v.idx);children=[id(v.struct)];}
  else if(t==="mdata"){keys(v,["expr","data"]);children=[id(v.expr)];need(obj(v.data),"mdata");}
  else if(t==="bvar"||t==="sort"){id(v);}
  else need(typeof v==="string","literal value");
  const i=id(x.ie);need(children.every(j=>j<i),"non-topological expression");return {id:i,children,ref,projection};
 }
 function declaration(x){
  const tags=["axiom","def","thm","opaque","quot","inductive","constructor","recursor"];
  keys(x,tags);const tag=tags.filter(t=>Object.hasOwn(x,t));need(tag.length===1,"declaration tag");
  const t=tag[0],v=x[t],group=[];
  function add(kind,z){
   one(z);let rules=[],links=[];
   const a=id(z.name),type=id(z.type);
   if(z.levelParams!==undefined)ids(z.levelParams);
   if(z.all!==undefined)links.push(...ids(z.all));
   if(z.ctors!==undefined)links.push(...ids(z.ctors));
   if(z.induct!==undefined)links.push(id(z.induct));
   const value=["def","thm","opaque"].includes(kind)?id(z.value):null;
   if(kind==="recursor"){need(Array.isArray(z.rules),"recursor rules");for(const r of z.rules){links.push(id(r.ctor));rules.push(id(r.rhs));}}
   group.push({id:a,kind,type,value,rules,links});
  }
  if(t==="inductive"){
   const old=["inductiveVals","constructorVals","recursorVals"],modern=["types","ctors","recs"];
   const fields=Object.hasOwn(v,"inductiveVals")?old:modern;keys(v,fields);
   for(let i=0;i<3;i++){need(Array.isArray(v[fields[i]]),"missing inductive group");for(const z of v[fields[i]])add(["inductive","constructor","recursor"][i],z);}
  }else for(const z of arr(v))add(t,z);
  need(group.length>0,"empty group");
  const members=group.map(z=>z.id);
  for(const z of group)z.links=[...new Set([...z.links,...members])].filter(n=>n!==z.id);
  return group;
 }
 function ingest(records,storage,expectedVersion){
  let meta=null,names=0,levels=0,exprs=0,decls=0,lines=0;
  for(const {value:x,offset} of records){
   lines++;one(x);
   if(lines===1){keys(x,["meta"]);meta=one(x.meta);need(["3.0.0","3.1.0"].includes(meta.format?.version),"unsupported export format");if(expectedVersion)need(meta.lean?.version===expectedVersion,"Lean version mismatch");continue;}
   if(Object.hasOwn(x,"in")){
    keys(x,["in","str","num"]);const n=id(x.in);need(n===names+1,"non-dense name index");const isStr=Object.hasOwn(x,"str");need(isStr!==Object.hasOwn(x,"num"),"name tag");
    const v=x[isStr?"str":"num"];keys(v,isStr?["pre","str"]:["pre","i"]);need(id(v.pre)<n,"name parent");if(isStr)need(typeof v.str==="string","name string");else id(v.i);
    storage.name(n,offset,v,isStr);names++;
   }else if(Object.hasOwn(x,"il")){
    keys(x,["il","succ","max","imax","param"]);const i=id(x.il);need(i===levels+1,"non-dense level index");
    const k=["succ","max","imax","param"].filter(t=>Object.hasOwn(x,t));need(k.length===1,"level tag");
    const v=x[k[0]];if(k[0]==="param")need(id(v)<=names,"level name");else if(k[0]==="succ")need(id(v)<i,"level child");else need(ids(v).length===2&&v.every(j=>j<i),"level children");
    levels++;
   }else if(Object.hasOwn(x,"ie")){
    const e=expression(x);need(e.id===exprs,"non-dense expr index");
    need([e.ref,e.projection].every(j=>j===null||j>0&&j<=names),"expression name");
    if(x.const)need(x.const.us.every(j=>j<=levels),"constant level");if("sort" in x)need(x.sort<=levels,"sort level");
    storage.expr(e);exprs++;
   }else{
    for(const d of declaration(x)){
      need(d.id>0&&d.id<=names,"decl name");
      need([d.type,...(d.value===null?[]:[d.value]),...d.rules].every(j=>j<exprs),"decl expr");
      need(d.links.every(j=>j>0&&j<=names),"decl group name");
      storage.decl(d);decls++;
    }
   }
  }
  need(meta!==null&&exprs>0&&decls>0,"empty export");return {meta,names,levels,expressions:exprs,declarations:decls,lines};
 }
 function references(storage,roots,limit){
  const seen=new Set(),stack=roots.slice(),refs=new Set(),projections=new Set();
  while(stack.length){const i=stack.pop();if(seen.has(i))continue;need(seen.size<limit,"expression visit cap");seen.add(i);
    const e=storage.getExpr(i);need(e&&e.id===i,"missing expression "+i);
    if(e.ref!==null)refs.add(e.ref);if(e.projection!==null)projections.add(e.projection);
    for(const j of e.children)stack.push(j);
  }
  return {refs:[...refs].sort((a,b)=>a-b),projections:[...projections].sort((a,b)=>a-b),visited:seen.size};
 }
 function audit(storage,rootNames,depth,maxDecls,maxExpr){
  const wanted=new Map(rootNames.map((s,i)=>[JSON.stringify(s.split(".").map(x=>["s",x])),i]));
  const found=new Array(rootNames.length).fill(null);
  for(const i of storage.declIds()){
   const j=wanted.get(JSON.stringify(storage.getName(i)));
   if(j!==undefined){need(found[j]===null,"duplicate root");found[j]=i;}
  }
  const missing=rootNames.filter((_,i)=>found[i]===null);
  const queue=found.filter(x=>x!==null).map(x=>[x,0]),scheduled=new Set(queue.map(x=>x[0])),rows=[];
  const boundary=new Set(),missingDecls=new Set();let work=0;
  for(let k=0;k<queue.length&&rows.length<maxDecls;k++){
   const [i,d]=queue[k],z=storage.getDecl(i);need(z,"missing selected declaration");
   const run=rs=>{const r=references(storage,rs,maxExpr-work);work+=r.visited;return r};
   const type=run([z.type]),value=run(z.value===null?[]:[z.value]),rules=run(z.rules);
   const ds=[...new Set([...type.refs,...type.projections,...value.refs,...value.projections,...rules.refs,...rules.projections,...z.links])];
   for(const j of ds){
    if(!storage.getDecl(j)){missingDecls.add(j);continue;}
    if(!scheduled.has(j)){if(d<depth){scheduled.add(j);queue.push([j,d+1]);}else boundary.add(j);}
   }
   const named=xs=>xs.map(id=>({id,parts:storage.getName(id)}));
   const group=r=>({constants:named(r.refs),projection_types:named(r.projections),expression_nodes:r.visited});
   rows.push({id:i,name:storage.getName(i),kind:z.kind,depth:d,type:group(type),value:group(value),recursor_rules:group(rules),structural_links:named(z.links)});
  }
  const visited=new Set(rows.map(r=>r.id));
  const omitted=new Set([...boundary,...queue.map(x=>x[0])].filter(i=>!visited.has(i)));
  return {root_names:rootNames,root_ids:found,missing_roots:missing,rows,summary:{visited_declarations:rows.length,expression_visits:work,boundary:[...omitted].sort((a,b)=>a-b),missing_declarations:[...missingDecls].sort((a,b)=>a-b),complete_exported_graph:missing.length===0&&omitted.size===0&&missingDecls.size===0,axiom_records:rows.filter(x=>x.kind==="axiom").map(x=>x.name)}};
 }
 function memory(){
  const names=new Map([[0,[]]]),exprs=new Map(),decls=new Map();
  return {name(i,o,v,s){names.set(i,[...names.get(v.pre),s?["s",v.str]:["n",v.i]])},expr(e){exprs.set(e.id,e)},decl(d){need(!decls.has(d.id),"duplicate declaration");decls.set(d.id,d)},
   getName:i=>{need(names.has(i),"missing name");return names.get(i)},getExpr:i=>exprs.get(i),getDecl:i=>decls.get(i),declIds:()=>decls.keys()};
 }
 return {expression,declaration,ingest,references,audit,memory};
}
