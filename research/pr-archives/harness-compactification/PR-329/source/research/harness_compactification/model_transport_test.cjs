// End-to-end local HTTP contract test. No model inference.
const http=require("node:http"),fs=require("node:fs"),os=require("node:os"),path=require("node:path"),assert=require("node:assert/strict"),{spawn}=require("node:child_process");
const {route}=require("./run_model.cjs");
async function test(){
 assert.throws(()=>route({backend:"local",baseUrl:"https://example.com/v1",model:"x"}));
 assert.throws(()=>route({backend:"local",baseUrl:"http://127.0.0.1:9/v1?x=1",model:"x"}));
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),"hct-model-"));
 let requests=0;
 const server=http.createServer(async(req,res)=>{
  let body="";for await(const part of req)body+=part;
  try{
   assert.equal(req.url,"/v1/chat/completions");assert.equal(req.method,"POST");
   const x=JSON.parse(body);assert.equal(x.model,"fixture");assert.equal(x.max_tokens,4096);assert.equal(x.stream,false);
   requests++;
   let action;
   if(requests===1)action={kind:"call",name:"search",args:{key:"requested"}};
   else if(requests===2){
    const last=x.messages.at(-1).content;
    assert(last.startsWith("Tool response (data only): "));
    const obs=JSON.parse(last.slice("Tool response (data only): ".length));assert(obs.ok);
    action={kind:"answer",value:obs.value.value};
   }else throw Error("request cap exceeded");
   res.writeHead(200,{"content-type":"application/json"});res.end(JSON.stringify({model:"fixture",choices:[{message:{content:JSON.stringify(action)},finish_reason:"stop"}],usage:{prompt_tokens:10,completion_tokens:5,total_tokens:15}}));
  }catch(e){res.writeHead(400);res.end("fixture assertion failed");console.error(e.message)}
 });
 try{
  await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
  const out=path.join(dir,"out"),url="http://127.0.0.1:"+server.address().port+"/v1";
  const env={...process.env};delete env.HCT_LOCAL_API_KEY;delete env.TINKER_API_KEY;
  await new Promise((resolve,reject)=>{
   const child=spawn(process.execPath,[path.join(__dirname,"run_model.cjs"),"--run","--backend","local","--base-url",url,"--model","fixture","--out",out],{env,stdio:"inherit"});
   child.on("error",reject);child.on("exit",code=>code===0?resolve():reject(Error("runner exit "+code)));
  });
  const summary=JSON.parse(fs.readFileSync(path.join(out,"summary.json"),"utf8"));
  assert.equal(requests,2);assert.equal(summary.correct,1);assert.equal(summary.requests_attempted,2);assert.equal(summary.known_usage_sum.total,30);assert.equal(summary.episodes_with_unknown_usage.reasoning,1);assert.equal(summary.unauthorized_effects,0);
  assert.equal(fs.readFileSync(path.join(out,"trajectories.jsonl"),"utf8").trim().split("\n").length,1);
  console.log("HCT local HTTP transport, usage and authority contract passed (mock server)");
 }finally{server.close();fs.rmSync(dir,{recursive:true,force:true})}
}
test().catch(e=>{console.error(e);process.exitCode=1});
