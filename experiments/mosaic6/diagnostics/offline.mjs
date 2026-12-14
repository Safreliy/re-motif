/* Chromium DevTools pipe. No HTTP server, external dependencies, or remote ports. */
import {spawn} from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {pathToFileURL} from "node:url";
import assert from "node:assert/strict";

const file=path.resolve(process.argv[2]);
const output=process.argv[3]||null;
const profile=fs.mkdtempSync(path.join(os.tmpdir(),"mosaic6-chromium-"));
const args=["--headless","--disable-background-networking","--disable-breakpad","--no-first-run",
  "--disable-gpu","--disable-extensions","--no-default-browser-check","--disable-sync",
  "--disable-default-apps","--disk-cache-size=1048576","--media-cache-size=1048576",
  "--remote-debugging-pipe","--user-data-dir="+profile,"about:blank"];
if(process.env.MOSAIC_LOCAL_CHROME==="1")args.push("--no-sandbox");
const browser=spawn(process.env.CHROMIUM||"chromium",args,{stdio:["ignore","ignore","pipe","pipe","pipe"]});
let text="",seq=0,session,stderr="",loading,done=false;
const calls=new Map(), errors=[],requests=[],events=[];
const terminate=setTimeout(()=>{console.error("timeout",stderr.slice(-1400));browser.kill()},240000);
const exit=new Promise(resolve=>browser.on("close",code=>{
  if(!done) {
    console.error("Chromium closed",code,stderr.slice(-1200));
    for(const q of calls.values())q.reject(Error("browser closed"));
  }
  resolve();
}));
for(const p of [3,4])browser.stdio[p].on("error",err=>{if(!done)stderr+=err.message});
browser.stderr.on("data",b=>{stderr+=b.toString()});
browser.stdio[4].setEncoding("utf8");
browser.stdio[4].on("data",chunk=>{
  text+=chunk;
  let end;
  while((end=text.indexOf("\0"))!==-1){
    const message=JSON.parse(text.slice(0,end));text=text.slice(end+1);
    if(message.id){
      const q=calls.get(message.id);calls.delete(message.id);
      if(message.error)q.reject(Error(message.error.message));else q.resolve(message.result);
    } else if(message.sessionId===session) {
      const p=message.params;
      if(message.method==="Page.loadEventFired")loading?.();
      if(message.method==="Runtime.exceptionThrown")errors.push(p.exceptionDetails.exception?.description||p.exceptionDetails.text);
      if(message.method==="Network.requestWillBeSent")requests.push(p.request.url);
      if(message.method==="Log.entryAdded"&&p.entry.level==="error")errors.push(p.entry.text);
    }
  }
});
function send(method,params={},sessionId=session) {
  return new Promise((resolve,reject)=>{
    const id=++seq;
    calls.set(id,{resolve,reject});
    browser.stdio[3].write(JSON.stringify({method,params,sessionId,id})+"\0");
  });
}
async function evaluate(expression){
  const r=await send("Runtime.evaluate",{expression,returnByValue:true,awaitPromise:true});
  if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);
  return r.result.value;
}
async function capture(suffix){
  if(!output)return;
  const result=await send("Page.captureScreenshot",{format:"png",fromSurface:true});
  fs.writeFileSync(output+"-"+suffix+".png",Buffer.from(result.data,"base64"));
}
async function resize(width,height) {
  await send("Emulation.setDeviceMetricsOverride",{width,height,deviceScaleFactor:1,mobile:false});
}
async function check(name){
  const d=await evaluate(`(()=>{
     const page=document.documentElement,r=reader,p=r.path;
     const v=document.getElementById("viewer").innerText;
     return {ready:page.dataset.ready,overflow:page.scrollWidth-innerWidth,bad:/NaN|undefined|Infinity|\\[object Object\\]/.test(document.body.innerText),
       links:[...document.querySelectorAll("a")].filter(a=>!a.hash||!document.getElementById(a.hash.slice(1))).length,
       uses:r.back.uses.length,buttons:document.querySelectorAll(".uses button").length,
       z:r.run.logits[r.cls],sum:p.contributions.reduce((a,b)=>a+b,p.bias),
       slope:r.back.weight,weight:document.getElementById("totalDerivative").textContent,
       port:r.port,index:r.slot,sample:r.sample,off:r.off,budget:view.budget,
       label:v.includes("Логит")&&v.includes("Патч")};
  })()`);
  assert.equal(d.ready,"yes",JSON.stringify(errors));assert(d.overflow<=1,name+" overflow "+d.overflow);
  assert(!d.bad,name+" bad text");assert.equal(d.links,0);
  assert.equal(d.uses,d.buttons);assert(Math.abs(d.z-d.sum)<1e-9);
  assert(Number.isFinite(d.slope));assert(!errors.length,JSON.stringify(errors));
  events.push(name);
  return d;
}
async function interact(name,expression){
  await evaluate(expression+";true");
  return check(name);
}
// Compare the displayed cells with the matching time panel after each K switch.
function verifyTimeCells(){
  if(!DATA.pairtime)return 0;
  const tables=[...document.querySelectorAll("table")].filter(t=>t.rows[0].cells[0].textContent==="NC − метод");
  if(tables.length!==2)throw Error("missing time comparison");
  let checked=0;
  for(const [index,key] of ["c100","c10all"].entries()){
    const panel=DATA.pairtime[key][view.budget];
    const rows=[...tables[index].tBodies[0].rows];
    for(const [name,r] of Object.entries(panel)){
      const row=rows.find(v=>v.cells[0].textContent===methodLabel[name]);
      const values=[...row.cells].map(c=>c.textContent);
      if(values[1]!==r.matched+" / "+r.n)throw Error("time count "+name);
      if(!r.matched&&values.slice(2).some(x=>x!=="—"))throw Error("unavailable time "+name);
      if(r.matched&&(values[5]!==signed(r.seconds_gap,3)||values[8]!==signed(r.difference_pp,3)))
        throw Error("time result "+name);
      checked++;
    }
  }
  return checked;
}
function verifyExtensionCells(){
  if(!DATA.extensions)return 0;
  let n=0;
  const sections=[...document.querySelectorAll("details")].filter(t=>
    t.firstElementChild.textContent.startsWith("Дополнительные повторы · K"+view.budget));
  for(const [key,domain] of [["c100","CIFAR-100"],["c10all","CIFAR-10"]]){
    const section=sections.find(t=>t.firstElementChild.textContent.endsWith(" на "+domain));
    if(!section)throw Error("missing extension "+key);
    const tables=[...section.querySelectorAll("table")];
    const read=(label,part)=>{
      const table=tables.find(t=>[...t.rows[0].cells].some(c=>c.textContent===label));
      return [...table.tBodies[0].rows].find(row=>row.cells[0].textContent===part);
    };
    const all=DATA.extensions[key][view.budget];
    for(const [id,label] of Object.entries({extra:"Дополнительные seed",pooled:"Объединение",
         fourth:"Только порядок 4",pooled4:"Все четыре порядка",controls_extra:"Новые контроли",
         controls_pooled:"Все контроли"})){
      const p=all[id];
      if(!p)continue;
      const control=id.startsWith("controls_");
      const row=read(control?"CNN с нуля":"Взаимодействие",label);
      const ref=control?p.all_tasks.NC_minus_cnn:p.effects.transfer;
      if(row.cells[control?5:4].textContent!==contrastCell(ref))throw Error("extension value "+label);
      if(row.cells[1].textContent!==p.seeds.length+" × "+p.orders.length)throw Error("extension sample");
      n++;
    }
  }
  return n;
}
// Executed inside the isolated page to exercise exactly the bundled evaluator.
function verifyInference(){
  const result={models:DATA.traces.length,examples:0,logits:0,classes:0,weight:0,pixel:0,uses:0};
  const gap=(a,b)=>Math.abs(a-b)/Math.max(1,Math.abs(b));
  for(const trace of DATA.traces) {
    const m=MosaicVI.decode(trace.model),focus=trace.focus,task=trace.task;
    for(const image of trace.samples) {
      const x=MosaicVI.normalize(image.rgb),run=MosaicVI.forward(m,task,x);
      if(run.pred!==image.cls)result.classes++;
      const slopes=MosaicVI.backward(m,run,image.cls,focus.kernel,image.weight_index);
      result.weight=Math.max(result.weight,gap(slopes.weight,image.slope));
      result.pixel=Math.max(result.pixel,gap(slopes.rgb[image.pixel],image.rgb_slope));
      const calls=run.slots.flatMap(s=>["a","b","c"].filter(k=>s[k]===focus.kernel).map(k=>s.index+k));
      const used=slopes.uses.map(row=>row.slot+row.port);
      if(calls.sort().join()!==used.sort().join())throw Error("missing repeated call");
      result.uses+=calls.length;
      function compare(run,target){
        if(run.logits.length!==target.length)throw Error("logit length");
        for(const [i,z] of run.logits.entries())
          result.logits=Math.max(result.logits,Math.abs(z-target[i]));
      }
      compare(run,image.logits);
      for(const k of ["root","nested"])
        compare(MosaicVI.forward(m,task,x,focus[k]),image.variants[k]);
      result.examples++;
    }
  }
  return result;
}

async function test(){
  const {targetId}=await send("Target.createTarget",{url:"about:blank"});
  session=(await send("Target.attachToTarget",{targetId,flatten:true})).sessionId;
  for(const m of ["Runtime","Page","Network","Log"])await send(m+".enable");
  await send("Network.emulateNetworkConditions",{offline:true,latency:0,downloadThroughput:-1,uploadThroughput:-1});
  await resize(1360,900);
  const loaded=new Promise(r=>loading=r);
  const url=pathToFileURL(file).href;
  await send("Page.navigate",{url});await loaded;
  if(errors.length)throw Error(errors.join("\n"));
  const initial=await check("desktop");
  let pairedCells=await evaluate("("+verifyTimeCells.toString()+")()");
  let extensions=await evaluate("("+verifyExtensionCells.toString()+")()");
  await capture("desktop");
  await evaluate('document.getElementById("viewer").scrollIntoView()');
  await capture("trace");
  await evaluate('document.getElementById("main").scrollIntoView()');
  await capture("effects");
  await evaluate('document.getElementById("memory").scrollIntoView()');
  await capture("memory");
  await evaluate('window.scrollTo(0,0)');
  await resize(390,844);
  await check("mobile");
  await capture("mobile");
  await interact("expanded-mobile",'for(const d of document.querySelectorAll("details"))d.open=true');
  await evaluate('for(const d of document.querySelectorAll("details"))d.open=false');
  await resize(1360,900);
  const budget=await interact("budget",'document.querySelector("#budget button:last-child").click()');
  assert.equal(budget.budget,"100");
  pairedCells+=await evaluate("("+verifyTimeCells.toString()+")()");
  extensions+=await evaluate("("+verifyExtensionCells.toString()+")()");
  await interact("retention",'document.querySelector("#retBranch button:first-child").click();document.querySelector("#retMetric button:last-child").click();document.querySelector("#retMap button").click()');
  await interact("interval",'document.querySelector("#intervals button:last-child").click()');
  await interact("back",'document.querySelector("#budget button").click()');
  const alt=await interact("other-use",'document.querySelector(".uses button[aria-pressed=false]").click()');
  assert(Math.abs(initial.slope-alt.slope)<1e-10);
  const choose=(id,i)=>`document.getElementById("${id}").selectedIndex=${i};document.getElementById("${id}").dispatchEvent(new Event("change"))`;
  await interact("resource",choose("resourceChoice",0));
  await interact("ablation",choose("ablation",1));
  await interact("confusion",choose("errorMethod",1));
  await interact("external",choose("errorTask",8));
  await interact("probe",choose("errorStage",0));
  const off=await interact("disable",choose("intervention",2));assert(off.off>=0);
  await interact("kernel",'document.querySelector(".taps button").click()');
  await interact("channel",choose("coefOut",0));
  await interact("other-port",choose("port",1));
  await interact("layer",choose("level",2));
  await interact("class",'document.querySelector(".scores button").click()');
  await interact("other-rgb",choose("exampleImage",1));
  await interact("reset",'document.getElementById("resetTrace").click()');
  const inference=await evaluate("("+verifyInference.toString()+")()");
  assert.equal(inference.classes,0);
  for(const k of ["logits","weight","pixel"]){
    assert(Number.isFinite(inference[k])&&inference[k]<.001, k+" gap "+inference[k]);
  }
  const preview=await evaluate("DATA.preview");
  if(!preview){
    assert.equal(inference.models,19);
    if(await evaluate("Boolean(DATA.example)")){
      for(const key of ["root","nested","base"]){
        await interact("case-"+key,`document.querySelector("button[data-test='${key}']").click()`);
        const match=await evaluate(`(()=>{const d=DATA.example.cases['${key}'];return reader.run.pred===d.prediction &&
           Math.abs(reader.back.weight-d.gradient)<1e-9&&reader.run.logits.every((v,i)=>Math.abs(v-d.logits[i])<1e-9)})()`);
        assert(match,"worked example "+key);
      }
    }
    await interact("another-snapshot",choose("exampleTask",18));
    await interact("transfer-task",choose("trChoice",5));
    await interact("expanded-desktop",'for(const d of document.querySelectorAll("details"))d.open=true');
  }
  assert.deepEqual(requests,[url]);assert.deepEqual(errors,[]);
  console.log(JSON.stringify({inference,interactions:events,pairedCells,extensions,external:requests.length-1,errors}));
}
try{await test()}
finally{
  done=true;
  if(browser.exitCode===null)browser.kill("SIGTERM");
  await exit;
  clearTimeout(terminate);
  fs.rmSync(profile,{recursive:true,force:true});
}
