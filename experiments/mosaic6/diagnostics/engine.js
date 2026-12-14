/* Offline MVI1 evaluator. State is FP32, accumulation and differentiation FP64. */
const MosaicVI = (() => {
  const vec = n => new Float64Array(n);
  const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const range = (n,f=i=>i) => Array.from({length:n},(_,i)=>f(i));
  const sigmoid = x => 1/(1+Math.exp(-x));
  const silu = x => x*sigmoid(x);
  const slope = x => {const s=sigmoid(x);return s*(1+x*(1-s))};
  const require = cond => { if (!cond) throw Error("Некорректные данные VI") };
  function floats(value) {
    const v=new DataView(bytes(value).buffer);
    require(v.byteLength%4===0);
    return vec(v.byteLength/4).map((_,i)=>v.getFloat32(i*4,true));
  }
  function decode(payload) {
    const {config,defs,tasks}=payload;
    const {group:G,width:W,levels:L,skip,gain,pool,inner}=config;
    const groups=W/G, stride=G*G*9;
    const state=Object.fromEntries(Object.entries(payload.state).map(([k,v])=>[k,floats(v)]));
    const scale=1/Math.sqrt(1+skip**2);
    require(state.bank.length===16*stride && Number.isInteger(groups));
    const phi = inner==='identity'?x=>x:inner==='relu'?x=>Math.max(0,x):
      x=>(inner==='gate'?2:1)*x*sigmoid(gain*x);
    const derivative = inner==='identity'?()=>1:inner==='relu'?x=>+(x>0):
      x=>(inner==='gate'?2:1)*slope(gain*x);
    require(['identity','silu','gate','relu','silu_p','silu_q'].includes(inner));
    function norm(prefix) {
      const a=state[prefix+'.weight'].map((w,i)=>w/Math.sqrt(state[prefix+'.running_var'][i]+1e-5));
      const b=state[prefix+'.bias'].map((z,i)=>z-a[i]*state[prefix+'.running_mean'][i]);
      return {a,b};
    }
    const bn=[norm('patch.1'),...range(L,i=>norm('mix.'+i+'.1'))];
    const side = l=>l<Math.min(L-1,2)?16:8;
    const ports=q=>{
      const {left:p,right:c}=defs[q],{left:a,right:b}=defs[p];
      return {a,b,c,p,q};
    };
    const slots=task=>tasks[task].map.map((q,i)=>{
      const l=Math.floor(i/groups);
      return {...ports(q),l,g:i%groups,side:side(l),index:i};
    });
    const edges={};
    for (const n of [8,16]) edges[n]=range(9,k=>{
      const src=[],dst=[];
      for(let i=0;i<n*n;i++) {
        const x=i%n+(k%3)-1,y=Math.floor(i/n)+Math.floor(k/3)-1;
        if(x>=0&&x<n&&y>=0&&y<n){src.push(y*n+x);dst.push(i)}
      }
      return {src,dst};
    });
    return {G,W,L,skip,pool,inner,gain,groups,stride,state,defs,tasks,scale,phi,derivative,bn,side,slots,edges};
  }
  function patch(m,image) {
    const w=m.state['patch.0.weight'], z=vec(m.W*256), {a,b}=m.bn[0];
    for(let j=0;j<m.W;j++)for(let i=0;i<256;i++){
      const corner=64*(i>>4)+(i%16)*2;
      let sum=0;
      for(let t=0;t<12;t++)
        sum+=image[(t>>2)*1024+corner+(t&1)+(t&2)*16]*w[12*j+t];
      z[256*j+i]=a[j]*sum+b[j];
    }
    return z;
  }
  function average(x,W,n,size) {
    const step=n/size, y=vec(W*size*size);
    for (let i=0;i<x.length;i++) {
      const dst=Math.floor(i/(step*n))*size+Math.floor((i%n)/step);
      y[dst]+=x[i]/(step*step);
    }
    return y;
  }
  function unpool(g,W,n,size) {
    const step=n/size, x=vec(W*n*n);
    for (let i=0;i<x.length;i++)
      x[i]=g[Math.floor(i/(step*n))*size+Math.floor((i%n)/step)]/(step*step);
    return x;
  }
  function conv(m,slots,port,x,back=null) {
    const {G,W,state,edges,stride}=m, n=slots[0].side, S=n*n, result=vec(W*S);
    for(const s of slots) {
      const id=s[port],ch=s.g*G;
      for(let o=0;o<G;o++) for(let j=0;j<G;j++) for(let k=0;k<9;k++){
        const {src,dst}=edges[n][k], offset=(o*G+j)*9+k;
        const data=id*stride+offset, w=state.bank[data], start=(ch+j)*S, end=(ch+o)*S;
        if(!back) {
          for(let t=0;t<src.length;t++) result[end+dst[t]]+=w*x[start+src[t]];
        } else {
          let sum=0;
          for(let t=0;t<src.length;t++){
            const dy=back.dy[end+dst[t]];
            result[start+src[t]]+=w*dy;
            if(id===back.kernel && offset===back.coeff) sum+=x[start+src[t]]*dy;
          }
          if(id===back.kernel && offset===back.coeff)
            back.uses.push({slot:s.index,port,sum,positions:src.length});
        }
      }
    }
    return result;
  }
  function mix(m,l,q,x) {
    const W=m.W, matrix=m.state['mix.'+l+'.0.weight'], {a,b}=m.bn[l+1];
    const S=x.length/W, z=vec(x.length);
    for(let o=0;o<W;o++){
      for(let j=0;j<W;j++){
        const coeff=matrix[o*W+j];
        for(let k=0;k<S;k++) z[o*S+k]+=q[j*S+k]*coeff;
      }
      for(let k=0;k<S;k++) z[o*S+k]=x[o*S+k]+a[o]*z[o*S+k]+b[o];
    }
    return z;
  }
  function forward(m,task,image,disable=-1) {
    const {W,G,L,groups,scale,skip,phi,pool,state}=m;
    const slots=m.slots(task), patchZ=patch(m,image), layers=[];
    let x=patchZ.map(silu);
    for(let l=0;l<L;l++){
      const ss=slots.slice(l*groups,(l+1)*groups);
      const n=ss[0].side,S=n*n;
      if(x.length!==W*S) x=average(x,W,16,8);
      const merge=(v,i)=>scale*(skip*x[i]+v);
      const a=conv(m,ss,'a',x);
      const u=a.map((v,i)=>(m.inner==='silu_q'||ss[Math.floor(i/(G*S))].p===disable)?v:phi(v));
      const p=conv(m,ss,'b',u).map(merge);
      const v=p.map((z,i)=>(m.inner==='silu_p'||ss[Math.floor(i/(G*S))].q===disable)?z:phi(z));
      const q=conv(m,ss,'c',v).map(merge);
      const z=mix(m,l,q,x),out=z.map(silu);
      layers.push({x,a,u,p,v,q,z,out,ss,l,n,S});
      x=out;
    }
    const h=average(x,W,8,pool), head=state['heads.'+task+'.weight'];
    const logits=state['heads.'+task+'.bias'].map((b,c)=>{
      let z=b;
      for(let j=0;j<h.length;j++) z+=head[c*h.length+j]*h[j];
      return z;
    });
    const pred=logits.indexOf(Math.max(...logits));
    return {task,image,disable,patchZ,layers,slots,h,head,logits,pred};
  }
  function backward(m,run,cls,kernel,coeff) {
    const {W,G,state,derivative,scale,skip,pool}=m;
    const {head,h,layers,disable}=run;
    const dh=head.slice(cls*h.length,(cls+1)*h.length), uses=[], adj=[];
    let grad=unpool(dh,W,8,pool);
    for(let l=m.L-1;l>=0;l--){
      const {z,S,q,p,a,ss,u,v,x}=layers[l], {a:alpha}=m.bn[l+1];
      const matrix=state['mix.'+l+'.0.weight'];
      const dz=grad.map((dy,i)=>dy*slope(z[i])), dq=vec(q.length);
      for(let o=0;o<W;o++)for(let j=0;j<W;j++){
        const w=alpha[o]*matrix[o*W+j];
        for(let k=0;k<S;k++) dq[j*S+k]+=dz[o*S+k]*w;
      }
      const back=(port,t,dy)=>conv(m,ss,port,t,{dy,uses,kernel,coeff});
      const dc=dq.map(y=>scale*y);
      const dv=back('c',v,dc);
      const dp=dv.map((d,i)=>d*((m.inner==='silu_p'||ss[Math.floor(i/(G*S))].q===disable)?1:derivative(p[i])));
      const db=dp.map(y=>scale*y);
      const du=back('b',u,db);
      const da=du.map((d,i)=>d*((m.inner==='silu_q'||ss[Math.floor(i/(G*S))].p===disable)?1:derivative(a[i])));
      const dx=back('a',x,da).map((d,i)=>d+dz[i]+skip*(db[i]+dc[i]));
      adj[l]={x:dx,a:da,u:du,p:dp,v:dv,q:dq,z:dz,out:grad};
      grad=(l>0 && layers[l-1].S!==S)?unpool(dx,W,16,8):dx;
    }
    const rgb=vec(3072), weights=state['patch.0.weight'];
    for(let o=0;o<W;o++)for(let k=0;k<256;k++){
      const i=256*o+k, corner=64*(k>>4)+2*(k%16);
      const d=grad[i]*slope(run.patchZ[i])*m.bn[0].a[o];
      for(let t=0;t<12;t++) rgb[(t>>2)*1024+corner+(t&1)+(t&2)*16]+=weights[o*12+t]*d;
    }
    uses.sort((a,b)=>a.slot-b.slot||a.port.localeCompare(b.port));
    return {adj,rgb,uses,dh,weight:uses.reduce((v,e)=>v+e.sum,0)};
  }
  const normalize=b64=>Float64Array.from(bytes(b64),v=>(v-127.5)/127.5);
  return {decode,forward,backward,normalize,range,bytes};
})();
if(typeof module!=='undefined') module.exports=MosaicVI;
