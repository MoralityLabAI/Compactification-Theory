import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {createHash} from "node:crypto";
import {scan} from "./grhc_export_disk.mjs";
const need=(b,m)=>{if(!b)throw Error(m)};
const dir=fs.mkdtempSync(path.join(os.tmpdir(),"grhc-export-test-"));
try {
 const rows=[
 {meta:{exporter:{name:"synthetic",version:"3.1.0"},format:{version:"3.1.0"},lean:{version:"4.35.0",githash:"fixture"}}},
 {in:1,str:{pre:0,str:"New"}},
 {in:2,str:{pre:1,str:"A"}},
 {in:3,str:{pre:1,str:"B"}},
 {in:4,str:{pre:1,str:"C"}},
 {in:5,str:{pre:1,str:"mk"}},
 {in:6,str:{pre:1,str:"rec"}},
 {in:7,str:{pre:0,str:"New.A"}},
 {il:1,succ:0},
 {ie:0,sort:1},
 {ie:1,const:{name:3,us:[]}},
 {ie:2,const:{name:4,us:[]}},
 {ie:3,proj:{typeName:4,idx:0,struct:1}},
 {ie:4,letE:{name:0,type:0,value:1,body:3,nondep:false}},
 {ie:5,mdata:{expr:4,data:{}}},
 {axiom:{name:3,type:0,levelParams:[],isUnsafe:false}},
 {inductive:{types:[{name:4,type:0,all:[4],ctors:[5]}],ctors:[{name:5,type:2,induct:4}],recs:[{name:6,type:2,all:[4],rules:[{ctor:5,rhs:1,nfields:0}]}]}},
 {thm:[{name:2,type:1,value:5,all:[2],levelParams:[]}]},
 {thm:{name:7,type:0,value:0,all:[7],levelParams:[]}}
 ];
 const bytes=Buffer.from(rows.map(x=>JSON.stringify(x)).join("\n")+"\n");
 const file=path.join(dir,"test.ndjson");fs.writeFileSync(file,bytes);
 const expected={bytes:bytes.length,sha256:createHash("sha256").update(bytes).digest("hex"),lean:"4.35.0"};
 const options={expected,roots:["New.A"],depth:12,maxDecls:10,maxExpr:10000,workParent:dir,testOnly:true,chunkBytes:13};
 const a=scan(file,options),r=a.rows[0];
 need(a.root_ids[0]===2&&a.summary.complete_exported_graph,"root or closure");
 need(a.summary.visited_declarations===5&&a.summary.axiom_records.length===1,"group closure");
 need(r.type.constants[0].id===3&&r.value.constants[0].id===3&&r.value.projection_types[0].id===4,"distinct edge categories");
 need(a.rows.find(x=>x.id===6).recursor_rules.constants[0].id===3,"recursor rule traversal");
 need(a.limits.index_bytes===7*12+6*20,"fixed index bytes");
 const missing=scan(file,{...options,roots:["Missing"]});need(missing.status==="missing_requested_roots"&&!missing.summary.complete_exported_graph,"missing root");
 const bounded=scan(file,{...options,depth:0,maxDecls:1});need(!bounded.summary.complete_exported_graph&&bounded.summary.boundary.length>0,"bounded closure");
 for(const opts of [{...options,expected:{...expected,sha256:"0".repeat(64)}},{...options,maxExpr:1},{...options,expected:{...expected,bytes:1}}]){
  let rejected=false;try{scan(file,opts)}catch{rejected=true;}need(rejected,"must reject");
 }
 need(fs.readdirSync(dir).length===1,"scratch cleanup");
 console.log(JSON.stringify({schema:"grhc-export-disk-test-v1",checks:11,status:"passed",inventory:a.inventory,index_bytes:a.limits.index_bytes},null,2));
}finally{fs.rmSync(dir,{recursive:true,force:true});}
