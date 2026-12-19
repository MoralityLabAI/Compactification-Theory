import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import {createHash} from "node:crypto";
import {fileURLToPath} from "node:url";
import {core} from "./grhc_export_core.mjs";

const MIB=1024**2, GIB=1024*MIB, NONE=0xffffffff;
const check=(b,m)=>{if(!b)throw Error(m)};
const utf8=new TextDecoder("utf-8",{fatal:true});
function exactRead(fd,b,position){
 let n=0;while(n<b.length){const k=fs.readSync(fd,b,n,b.length-n,position+n);check(k>0,"short indexed read");n+=k;}return b;
}
function exactWrite(fd,b){
 let n=0;while(n<b.length){const k=fs.writeSync(fd,b,n,b.length-n);check(k>0,"short index write");n+=k;}
}
function table(file,stride,charge){
 const fd=fs.openSync(file,"wx+"),rowsPerPage=32768;
 const pending=Buffer.alloc(stride*rowsPerPage),pages=new Map();
 let count=0,fill=0,closed=false,sealed=false;
 function flush(){if(fill){exactWrite(fd,pending.subarray(0,fill*stride));fill=0;}}
 return {
  add(write){check(!sealed&&!closed,"index not writable");charge(stride);write(pending,fill*stride);fill++;count++;if(fill===rowsPerPage)flush();},
  seal(){flush();sealed=true;},
  get(i){check(sealed&&!closed&&Number.isInteger(i)&&i>=0&&i<count,"index bounds "+i);const p=Math.floor(i/rowsPerPage);let b=pages.get(p);
   if(b){pages.delete(p);pages.set(p,b);}else{const start=p*rowsPerPage,n=Math.min(rowsPerPage,count-start);b=exactRead(fd,Buffer.alloc(n*stride),start*stride);pages.set(p,b);if(pages.size>8)pages.delete(pages.keys().next().value);}
   const o=(i%rowsPerPage)*stride;return b.subarray(o,o+stride);
  },
  close(){if(!closed){closed=true;fs.closeSync(fd);}},
  count:()=>count
 };
}
export function diskStorage(rawFd,work,budget=3*GIB){
 let bytes=0;const charge=n=>{bytes+=n;check(bytes<=budget,"disk index budget exceeded");};
 const names=table(path.join(work,"names.bin"),12,charge),expr=table(path.join(work,"expr.bin"),20,charge);
 const decls=new Map(),cache=new Map([[0,[]]]);
 function getName(i){
  if(cache.has(i)){const x=cache.get(i);cache.delete(i);cache.set(i,x);return x;}
  const todo=[];let n=i;
  while(n!==0&&!cache.has(n)){
   check(todo.length<4096,"name depth cap");
   const row=names.get(n-1),pos=row.readDoubleLE(0),len=row.readUInt32LE(8);
   check(Number.isSafeInteger(pos)&&pos>=0&&len>0&&len<=8*MIB,"invalid name offset");
   const x=JSON.parse(utf8.decode(exactRead(rawFd,Buffer.alloc(len),pos)));
   check(x.in===n,"name index mismatch");
   const v=x.str??x.num;check(v&&v.pre<n,"invalid name parent");
   todo.push([n,x.str?["s",v.str]:["n",v.i]]);n=v.pre;
  }
  let out=n===0?[]:cache.get(n);
  for(let j=todo.length-1;j>=0;j--){const [key,part]=todo[j];out=[...out,part];cache.set(key,out);if(cache.size>8192)cache.delete(cache.keys().next().value);}
  return out;
 }
 return {
  name(i,loc){check(i===names.count()+1,"name sequence");names.add((b,o)=>{b.writeDoubleLE(loc.start,o);b.writeUInt32LE(loc.len,o+8);});},
  expr(e){check(e.id===expr.count(),"expr sequence");expr.add((b,o)=>{for(let j=0;j<3;j++)b.writeUInt32LE(e.children[j]??NONE,o+4*j);b.writeUInt32LE(e.ref??NONE,o+12);b.writeUInt32LE(e.projection??NONE,o+16);});},
  decl(d){check(!decls.has(d.id)&&decls.size<1000000,"duplicate or excess declarations");decls.set(d.id,d);},
  seal(){names.seal();expr.seal();},
  getName,
  getExpr(i){const b=expr.get(i),v=Array.from({length:5},(_,j)=>b.readUInt32LE(j*4));return {id:i,children:v.slice(0,3).filter(x=>x!==NONE),ref:v[3]===NONE?null:v[3],projection:v[4]===NONE?null:v[4]};},
  getDecl:i=>decls.get(i),declIds:()=>decls.keys(),indexBytes:()=>bytes,
  close(){names.close();expr.close();}
 };
}
export function* records(fd,hashes=[],chunkBytes=MIB){
 check(Number.isInteger(chunkBytes)&&chunkBytes>0&&chunkBytes<=8*MIB,"chunk size");
 let total=0,start=0,carry=Buffer.alloc(0);const chunk=Buffer.alloc(chunkBytes);
 const parse=(line,offset)=>{check(line.length>0&&line.length<=8*MIB,"empty/oversized NDJSON record");return {value:JSON.parse(utf8.decode(line)),offset:{start:offset,len:line.length}};};
 for(;;){
  const n=fs.readSync(fd,chunk,0,chunk.length,null);if(!n)break;
  const b=chunk.subarray(0,n);for(const h of hashes)h.update(b);total+=n;
  const block=carry.length?Buffer.concat([carry,b]):b;let prev=0;
  for(;;){const end=block.indexOf(10,prev);if(end<0)break;const line=block.subarray(prev,end);yield parse(line,start+prev);prev=end+1;}
  start+=prev;carry=Buffer.from(block.subarray(prev));check(carry.length<=8*MIB,"oversized line");
 }
 if(carry.length){yield parse(carry,start);start+=carry.length;}
 check(start===total,"byte accounting");
}
export function hardCap(){
 const line=fs.readFileSync("/proc/self/cgroup","utf8").split("\n").find(x=>x.startsWith("0::"));
 check(line,"cgroup v2 required");
 const root="/sys/fs/cgroup",loc=path.resolve(root,"."+line.slice(3));
 let cap=Infinity,swap=Infinity;
 for(let p=loc;;p=path.dirname(p)){
  check(p===root||p.startsWith(root+"/"),"unexpected cgroup path");
  for(const [f,k] of [["memory.max","cap"],["memory.swap.max","swap"]]){
   const file=path.join(p,f);if(fs.existsSync(file)){const v=fs.readFileSync(file,"utf8").trim();if(v!=="max"){check(/^\d+$/.test(v),"bad cgroup limit");if(k==="cap")cap=Math.min(cap,+v);else swap=Math.min(swap,+v);}}
  }
  if(p===root)break;
 }
 check(Number.isFinite(cap)&&cap<=6*GIB&&swap===0,"require hard memory <=6 GiB and zero swap");return {cap,swap};
}
export function scan(input,{expected,roots,depth=1,maxDecls=250,maxExpr=2000000,workParent=os.tmpdir(),testOnly=false,chunkBytes=MIB}){
 check(Number.isInteger(depth)&&depth>=0&&depth<=40&&Number.isInteger(maxDecls)&&maxDecls>=roots.length&&maxDecls<=2000&&Number.isInteger(maxExpr)&&maxExpr>0&&maxExpr<=2000000,"probe limits");
 check(Array.isArray(roots)&&roots.length>0&&new Set(roots).size===roots.length,"root list");
 const cap=testOnly?null:hardCap(),fd=fs.openSync(input,"r"),before=fs.fstatSync(fd);
 let work=null,store=null;
 try{
  check(before.isFile()&&before.size===expected.bytes,"input size mismatch");
  const hash=createHash("sha256"),blob=createHash("sha1").update("blob "+before.size+"\0");
  work=fs.mkdtempSync(path.join(workParent,"grhc-export-"));
  store=diskStorage(fd,work,testOnly?64*MIB:3*GIB);
  const c=core(),inv=c.ingest(records(fd,[hash,blob],chunkBytes),store,expected.lean??null);
  const sha=hash.digest("hex"),gitBlob=blob.digest("hex");
  check(expected.sha256?sha===expected.sha256:gitBlob===expected.blob,"uncompressed input hash mismatch");
  store.seal();
  const result=c.audit(store,roots,depth,maxDecls,maxExpr),after=fs.fstatSync(fd);
  check(before.size===after.size&&before.mtimeMs===after.mtimeMs&&before.ctimeMs===after.ctimeMs,"input changed while scanning");
  return {schema:"grhc-export-dependency-v1",status:result.missing_roots.length?"missing_requested_roots":"hash_pinned_export_inspection",input:{bytes:before.size,sha256:sha,git_blob:gitBlob},inventory:inv,limits:{depth,maxDecls,maxExpr,hard_cap:cap,index_bytes:store.indexBytes()},...result,scope:"Syntactic exported expression and group edges; not an independently checked proof, indispensability analysis, or complete kernel axiom audit."};
 }finally{if(store)store.close();fs.closeSync(fd);if(work)fs.rmSync(work,{recursive:true,force:true});}
}
function main(){
 const [input,edition,depth,nodes,maxExpr,output,workParent]=process.argv.slice(2);
 check(input&&edition&&output,"usage: node grhc_export_disk.mjs EXPORT.ndjson readable|compact DEPTH MAX_DECLS MAX_EXPR RECEIPT.json [scratch]");
 const manifest=JSON.parse(fs.readFileSync(new URL("./grhc_native_manifest.json",import.meta.url),"utf8"));
 const pin=manifest.external_exports[edition],cfg=manifest.config[edition];check(pin&&cfg,"edition");
 check(!fs.existsSync(output),"refusing to overwrite output");
 const result=scan(input,{expected:{bytes:pin.bytes_uncompressed,sha256:pin.sha256_uncompressed,lean:"4.35.0"},roots:cfg.roots,depth:+depth,maxDecls:+nodes,maxExpr:+maxExpr,workParent});
 fs.writeFileSync(output,JSON.stringify(result,null,2)+"\n",{flag:"wx"});
 if(result.missing_roots.length)process.exitCode=2;
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url))main();
