/* Trace one valid route through the focus block. Prior and later layers use
   the derivative of the explicit residual; centre taps connect the children. */
function traceRoute(m,run,back,focus,port,wIndex,row,col,cls) {
  const rng=(n,f)=>Array.from({length:n},(_,i)=>f(i));
  const s=run.slots[focus], a=run.layers[s.l], G=m.G, W=m.W;
  const k=wIndex%9, input=Math.floor(wIndex/9)%G, output=Math.floor(wIndex/(9*G));
  const selected=["a","b","c"].indexOf(port);
  const xy=[row+Math.floor(k/3)-1,col+k%3-1];
  if(Math.min(...xy)<0||Math.max(...xy)>=s.side)throw Error("Вне поля");
  const idx=(o,j,t)=>(o*G+j)*9+t;
  const max=(n,f)=>{
    let best=0;
    for(let i=1;i<n;i++)if(Math.abs(f(i))>Math.abs(f(best)))best=i;
    return best;
  };
  const channels=Array(4), kernels=[s.a,s.b,s.c], taps=[4,4,4];
  const weight=(i,o,j,t)=>m.state.bank[kernels[i]*m.stride+idx(o,j,t)];
  taps[selected]=k;
  channels[selected]=input;channels[selected+1]=output;
  for(let i=selected-1;i>=0;i--)channels[i]=max(G,j=>weight(i,channels[i+1],j,4));
  for(let i=selected+1;i<3;i++)channels[i+1]=max(G,o=>weight(i,o,channels[i],4));
  const at=i=>i<=selected?xy:[row,col], ch=i=>s.g*G+channels[i];
  const pos=(i)=>ch(i)*a.S+at(i)[0]*a.n+at(i)[1];
  const steps=[], split=Math.min(m.L-1,2);
  let sensitivity=1;
  const add=(name,c,y,x,value,factor=null,mark=false)=>{
    if(factor!==null)sensitivity*=factor;
    steps.push({name,c,y,x,value,factor,mark});
  };
  let [y,x]=xy;
  const first=ch(0);
  if(s.l>=split){
    const b=run.layers[split-1].out;
    const child=max(4,t=>b[first*256+(2*y+(t>>1))*16+2*x+t%2]);
    y=2*y+(child>>1);x=2*x+child%2;
  }
  const patch=m.state["patch.0.weight"];
  const pixel=t=>(t>>2)*1024+(2*y+((t>>1)&1))*32+2*x+(t&1);
  const t=max(12,t=>patch[first*12+t]*run.image[pixel(t)]);
  const px=pixel(t);
  const sig=x=>1/(1+Math.exp(-x));
  const slope=x=>sig(x)*(1+x*(1-sig(x)));
  add("RGB",t>>2,(px>>5)%32,px%32,run.image[px]);
  const j=first*256+y*16+x;
  add("Патч · BN · SiLU",first,y,x,run.layers[0].x[j],
      patch[first*12+t]*m.bn[0].a[first]*slope(run.patchZ[j]));
  for(let l=0;l<s.l;l++){
    const z=run.layers[l],u=first*z.S+y*z.n+x;
    add("L"+(l+1)+" · пропуск",first,y,x,z.out[u],slope(z.z[u]));
    if(l+1===split){
      y>>=1;x>>=1;
      add("Среднее 2×2",first,y,x,run.layers[l+1].x[first*64+8*y+x],.25);
    }
  }
  let term=0;
  const selectedValue=[a.x,a.u,a.v][selected][pos(selected)];
  const selectedWeight=weight(selected,output,input,k);
  const local=selectedValue*selectedWeight;
  const adj=back.adj[s.l];
  const edgeGradient=selectedValue*[adj.a,adj.p,adj.q][selected][pos(selected+1)]*(selected?m.scale:1);
  for(let i=0;i<3;i++){
    const [r,c]=at(i+1),h=ch(i+1),ix=pos(i+1);
    const coeff=weight(i,channels[i+1],channels[i],taps[i]);
    const merged=[a.a,a.p,a.q][i][ix];
    const alpha=i?m.scale:1;
    if(i===selected)term=selectedValue*alpha;else if(i>selected)term*=coeff*alpha;
    add(["A","B → P","C → Q"][i]+" · K"+kernels[i],h,r,c,merged,coeff*alpha,i===selected);
    if(i!==2){
      const id=[s.p,s.q][i];
      const off=id===run.disable||m.inner===(i?"silu_p":"silu_q")||m.inner==="identity";
      const derivative=off?1:m.derivative(merged);
      if(i>=selected)term*=derivative;
      add((off?"id":"φ")+" · "+(i?"Q":"P")+id,h,r,c,[a.u,a.v][i][ix],derivative);
    }
  }
  const matrix=m.state["mix."+s.l+".0.weight"];
  const dest=max(W,o=>matrix[o*W+ch(3)]*m.bn[s.l+1].a[o]*adj.z[o*a.S+row*a.n+col]);
  let r=row,c=col;
  for(let l=s.l;l<m.L;l++){
    const z=run.layers[l],u=dest*z.S+r*z.n+c;
    const factor=slope(z.z[u])*(l===s.l?matrix[dest*W+ch(3)]*m.bn[l+1].a[dest]:1);
    term*=factor;
    add("L"+(l+1)+(l===s.l?" · слияние":" · пропуск"),dest,r,c,z.out[u],factor);
    if(l+1===split){
      r>>=1;c>>=1;term*=.25;
      add("Среднее 2×2",dest,r,c,run.layers[l+1].x[dest*64+r*8+c],.25);
    }
  }
  const step=8/m.pool,cell=Math.floor(r/step)*m.pool+Math.floor(c/step);
  const feat=dest*m.pool*m.pool+cell;
  add("Ячейка головы",dest,Math.floor(r/step),Math.floor(c/step),run.h[feat],1/step**2);
  term*=back.dh[feat]/step**2;
  add("Логит",cls,null,null,run.logits[cls],back.dh[feat]);
  const parts=run.h.map((v,i)=>v*back.dh[i]);
  const bias=m.state["heads."+run.task+".bias"][cls];
  const contributions=rng(m.pool*m.pool,k=>rng(W,i=>parts[i*m.pool*m.pool+k]).reduce((a,b)=>a+b,0));
  return {steps,px,sensitivity,term,local,selectedValue,selectedWeight,edgeGradient,channels,
          contributions,bias,feat,parts,at,ch,input,output,k,selected,cell};
}

if(typeof module!=="undefined") module.exports=traceRoute;
