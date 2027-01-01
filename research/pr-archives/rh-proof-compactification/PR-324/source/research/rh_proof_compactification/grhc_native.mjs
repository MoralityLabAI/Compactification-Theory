function parseReceipt(stdout,roots,prefixes,depth,maxNodes){
 const rows=new Map();let end=null;
 for(const line of stdout.split(/\r?\n/)){
  if(line.startsWith("GRHDEP1\t")){
   if(end)throw Error("row after end");const x=JSON.parse(line.slice(8));
   if(typeof x.name!=="string"||rows.has(x.name)||!Number.isInteger(x.depth)||x.depth<0||x.depth>depth||typeof x.kind!=="string"||typeof x.has_value!=="boolean"||![x.type_refs,x.value_refs].every(z=>Array.isArray(z)&&z.every(v=>typeof v==="string")))throw Error("invalid row");
   if(!x.has_value&&x.value_refs.length)throw Error("invalid value status");
   rows.set(x.name,x);
  }else if(line.startsWith("GRHDEPEND\t")){if(end)throw Error("duplicate end");end=JSON.parse(line.slice(10));}
 }
 if(!end||typeof end.truncated!=="boolean"||typeof end.depth_limited!=="boolean"||end.visited!==rows.size||!Number.isInteger(end.queued)||end.queued<rows.size||end.truncated!==(end.queued>rows.size)||rows.size>maxNodes)throw Error("bad end record");
 for(const n of roots){const x=rows.get(n);if(!x||x.depth!==0||x.kind!=="theorem"||!x.has_value)throw Error("missing or non-proof root "+n);}
 const inScope=n=>prefixes.length===0||prefixes.some(p=>n.startsWith(p));
 let typeEdges=0,valueEdges=0,scopedBoundary=new Set(),external=new Set(),axioms=[];
 for(const x of rows.values()){
  if(x.kind==="axiom")axioms.push(x.name);
  typeEdges+=new Set(x.type_refs).size;valueEdges+=new Set(x.value_refs).size;
  for(const d of [...x.type_refs,...x.value_refs])if(!rows.has(d))(inScope(d)?scopedBoundary:external).add(d);
 }
 if(!end.truncated&&!end.depth_limited&&scopedBoundary.size)throw Error("claimed complete scoped graph with boundary");
 return {roots,rows:[...rows.values()],summary:{visited:rows.size,type_edges:typeEdges,value_edges:valueEdges,scoped_boundary:[...scopedBoundary].sort(),external_boundary:[...external].sort(),observed_axioms:axioms.sort(),truncated:end.truncated,depth_limited:end.depth_limited,full_constant_closure:!end.truncated&&!end.depth_limited&&!scopedBoundary.size&&!external.size&&prefixes.length===0}};
}

import {readFileSync,writeFileSync,existsSync,mkdtempSync,rmSync,statSync} from "node:fs";
import {resolve,join} from "node:path";
import {tmpdir} from "node:os";
import {spawnSync,execFileSync} from "node:child_process";
import {createHash} from "node:crypto";

const manifest=JSON.parse(readFileSync(new URL("./grhc_native_manifest.json",import.meta.url),"utf8"));
const probe=readFileSync(new URL("./GRHCProbe.lean",import.meta.url),"utf8");
const sha=s=>createHash("sha256").update(s).digest("hex");
const arg=process.argv.slice(2);
if(arg.length!==5)throw Error("usage: node grhc_native.mjs UPSTREAM readable|compact MAX_DEPTH MAX_NODES OUTPUT.json");
const [path,edition,depthText,nodesText,out]=arg;
const cfg=manifest.config[edition],depth=Number(depthText),maxNodes=Number(nodesText);
if(!cfg||!Number.isInteger(depth)||depth<0||depth>20||!Number.isInteger(maxNodes)||maxNodes<cfg.roots.length||maxNodes>10000)throw Error("bounded probe parameters");
const cwd=resolve(path,cfg.edition),up=resolve(path);
const git=(...args)=>execFileSync("git",["-C",up,...args],{encoding:"utf8",timeout:15000}).trim();
if(git("rev-parse","HEAD")!==manifest.pin||git("status","--porcelain","--untracked-files=no"))throw Error("pin or tracked source mismatch");
if(readFileSync(join(cwd,"lean-toolchain"),"utf8").trim()!==manifest.toolchain)throw Error("toolchain pin mismatch");
const lock=readFileSync(join(cwd,"lake-manifest.json"),"utf8");
if(!JSON.parse(lock).packages.some(p=>p.name==="mathlib"&&p.rev===manifest.mathlib))throw Error("mathlib pin mismatch");
const target=join(cwd,".lake/build/lib/lean",cfg.module.replaceAll(".","/")+".olean");
if(!existsSync(target))throw Error("prebuilt root .olean missing; no automatic builds/downloads");
const cg=readFileSync("/proc/self/cgroup","utf8").split("\n").find(x=>x.startsWith("0::"));
if(!cg)throw Error("cgroup v2 memory cap required");
const cgPath=resolve("/sys/fs/cgroup","."+cg.slice(3));
let cap=Infinity,swap=Infinity;
for(let p=cgPath;;p=resolve(p,"..")){
  for(const [file,key] of [["memory.max","cap"],["memory.swap.max","swap"]]){
    const loc=join(p,file);
    if(existsSync(loc)){const value=readFileSync(loc,"utf8").trim();if(value!=="max"){if(!/^\d+$/.test(value))throw Error("invalid cgroup limit");if(key==="cap")cap=Math.min(cap,Number(value));else swap=Math.min(swap,Number(value));}}
  }
  if(p==="/sys/fs/cgroup")break;
  if(!p.startsWith("/sys/fs/cgroup/"))throw Error("cgroup outside expected mount");
}
if(!Number.isFinite(cap)||cap>6*1024**3||!Number.isFinite(swap)||swap!==0)throw Error("hard memory <=6 GiB and no swap required for bounded probe");
const tmp=mkdtempSync(join(tmpdir(),"grhc-probe-"));
const dst=resolve(out);
if(existsSync(dst))throw Error("refusing to overwrite receipt");
const roots=cfg.roots.map(x=>"\x60"+x).join(", ");
const prefs=cfg.prefixes.map(x=>JSON.stringify(x)).join(", ");
const lean= "import "+cfg.module+"\n"+probe+"\nopen Lean Elab Command\nrun_cmd do\n  let env ← getEnv\n  liftIO <| GRHCProbe.emit env #["+roots+"] "+depth+" "+maxNodes+" #["+prefs+"]\n";
try{
 const source=join(tmp,"GRHCGenerated.lean");writeFileSync(source,lean);
 const version=execFileSync("lake",["env","lean","--version"],{cwd,encoding:"utf8",timeout:15000}).trim();
 if(!version.includes("version 4.35.0"))throw Error("unexpected actual Lean version");
 const start=Date.now();
 const r=spawnSync("lake",["env","lean",source],{cwd,encoding:"utf8",timeout:10*60*1000,maxBuffer:32*1024*1024});
 const elapsed=Date.now()-start;
 const meta={schema:"grhc-native-receipt-v1",pin:manifest.pin,edition,toolchain:version,manifest_sha256:sha(lock),probe_sha256:sha(lean),root_olean_sha256:sha(readFileSync(target)),root_olean_bytes:statSync(target).size,cap_bytes:cap,swap_bytes:swap,elapsed_ms:elapsed,depth,max_nodes:maxNodes,scope_prefixes:cfg.prefixes};
 if(r.error||r.status!==0){
   writeFileSync(dst,JSON.stringify({...meta,status:"probe_failed_or_censored",exit:r.status,signal:r.signal,error:r.error?.message,stderr:(r.stderr??"").slice(-8000),stdout_tail:(r.stdout??"").slice(-8000)},null,2)+"\n",{flag:"wx"});
   process.exitCode=1;
 }else{
   const parsed=parseReceipt(r.stdout,cfg.roots,cfg.prefixes,depth,maxNodes);
   writeFileSync(dst,JSON.stringify({...meta,status:"compiled_expression_inspection",...parsed},null,2)+"\n",{flag:"wx"});
 }
}finally{rmSync(tmp,{recursive:true,force:true})}
