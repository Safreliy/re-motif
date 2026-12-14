/* Recompute all edge contributions to one coefficient via the interactive routes. */
const fs=require("fs"), mvi=require("./engine.js"),assert=require("node:assert/strict");
const trace=require("./path.js");
const {payload,task,rgb,cls,kernel,weight,disable}=JSON.parse(fs.readFileSync(0,"utf8"));
const m=mvi.decode(payload),x=mvi.normalize(rgb),run=mvi.forward(m,task,x,disable);
const b=mvi.backward(m,run,cls,kernel,weight);
let edges=0, gap=0, term=0;
for(const u of b.uses){
  const n=run.slots[u.slot].side;
  let sum=0,count=0;
  const k=weight%9;
  for(let r=0;r<n;r++)for(let c=0;c<n;c++){
    if(r+Math.floor(k/3)<1||r+Math.floor(k/3)>n||c+k%3<1||c+k%3>n)continue;
    const path=trace(m,run,b,u.slot,u.port,weight,r,c,cls);
    assert(path.px>=0&&path.px<3072);
    assert(path.steps.filter(s=>s.mark).length===1);
    assert(path.steps.every(s=>Number.isFinite(s.value)&&Number.isFinite(s.factor??1)));
    assert(Math.abs(path.contributions.reduce((a,v)=>a+v,path.bias)-run.logits[cls])<1e-10);
    assert(Math.abs(path.sensitivity*path.selectedValue-path.term*
      path.steps.slice(0,path.steps.findIndex(s=>s.mark)+1).reduce(
        (a,s)=>a*(s.mark?path.selectedWeight:s.factor??1),1))<1e-10);
    sum+=path.edgeGradient;term+=path.term;count++;
  }
  assert.equal(count,u.positions);
  gap=Math.max(gap,Math.abs(u.sum-sum));
  edges+=count;
}
assert(gap<1e-10);
console.log(JSON.stringify({calls:b.uses.length,edges,gap,term,gradient:b.weight,logits:Array.from(run.logits)}));
