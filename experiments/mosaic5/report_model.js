/* Pure JS hard executor for MB51/MT51. Every quantity in the viewer derives
   from the same deployable bytes as the independent PyTorch replay. */
const MosaicEngine = (() => {
  const ports = [[3,4,5],[1,4,7],[0,4,8],[2,4,6],[1,3,4,5,7],[0,2,4,6,8],[0,1,2,3,4,5,6,7,8],[0,1,2,3,4,5,6,7,8]];
  const dilations = [1,1,2,2,3,3];
  const gains = [1,-1,.25,-.25,.5,-.5,.75,-.75];
  const F = n => new Float64Array(n);
  const bytes = s => Uint8Array.from(atob(s), c=>c.charCodeAt(0));
  const check = x => {if(!x) throw Error("Повреждён архив Mosaic V")};
  const range = (n,f=i=>i) => Array.from({length:n},(_,i)=>f(i));
  function reader(b64, magic) {
    const u = bytes(b64), v = new DataView(u.buffer);
    check(String.fromCharCode(...u.slice(0,4))===magic);
    let bit=32;
    const get = n => {
      let x=0;
      for(let i=0;i<n;i++,bit++) x=2*x+((u[bit>>3]>>(7-bit%8))&1);
      return x;
    };
    const align=()=>{while(bit%8) check(get(1)===0)};
    const floats = n => {
      const out=F(n);
      for(let i=0;i<n;i++,bit+=32) out[i]=v.getFloat32(bit>>3,true);
      return out;
    };
    return {get,align,floats,done:()=>check(bit===u.length*8)};
  }
  function decode(bank,task){
    const b=reader(bank,'MB51'), t=reader(task,'MT51');
    const w=b.get(8)+256*b.get(8), flags=b.get(8), types=b.get(8), classes=t.get(8);
    const spatial=!!(flags&1),skip=!!(flags&4),unit=!!(flags&8);
    const pyramid=!!(flags&16), step=pyramid?2:4, inputs=3*step*step;
    const sides=range(7,l=>pyramid && l<3 ? 16:8), sizes=sides.map(s=>s*s);
    check(flags<32 && w%4===0);
    range(16,()=>t.get(8)); // bank association verified against SHA-256 in Python
    const defs=range(16,i=>({type:i,port:0,branches:[],parents:[],support:ports[i%8]}));
    for(let type=16;type<16+types;type++){
      const n=1+b.get(1);
      for(let port=0;port<n;port++){
        const branches=range(2,()=>({child:b.get(5),bind:range(9,()=>b.get(4)),gain:gains[b.get(3)]}));
        check(branches.every(q=>defs[q.child]?.type<type && q.bind.every(k=>k<9)));
        defs.push({type,port,branches});
      }
    }
    b.align();
    const taps=b.floats(16*9), mix=b.floats(6*w*w), patch=b.floats(inputs*w);
    const bn=range(7,()=>{
      const a=b.floats(w), bias=b.floats(w), mean=b.floats(w), variance=b.floats(w);
      for(let i=0;i<w;i++) { a[i]/=Math.sqrt(variance[i]+1e-5); bias[i]-=a[i]*mean[i] }
      return {a,bias};
    });
    b.done();
    const width=Math.ceil(Math.log2(defs.length));
    const ids=range(6*w*4,()=>t.get(width));
    t.align();
    const head=t.floats(4*w*classes), bias=t.floats(classes);
    t.done();
    for(let i=0;i<defs.length;i++){
      const d=defs[i], raw=F(9);
      d.origins=[i];
      if(i<16) for(const k of d.support) raw[k]=taps[i*9+k];
      for(const {child,bind,gain} of d.branches) {
        const x=defs[child];
        for(let k=0;k<9;k++) raw[bind[k]]+=gain*x.raw[k];
        d.origins.push(...x.origins);
      }
      d.raw=raw;
      const norm=Math.max(1e-12,Math.hypot(...raw));
      d.kernel=raw.map(v=>v/norm);
      d.fine=d.kernel.slice();
      if(!spatial){
        let v=d.kernel.reduce((a,b)=>a+b,0);
        d.kernel.fill(0);
        d.kernel[4]=unit?(v<0?-1:1):v;
      }
    }
    const stencil=(l,o,j)=>ids[(l*w+o)*4+Math.floor(j*4/w)];
    const coeff=(id,l)=>pyramid&&l<2?defs[id].fine:defs[id].kernel;
    const move=(l,p,k)=>shift(p,k,dilations[l],sides[l+1],pyramid&&!spatial&&l<2);
    const neighbors=range(6,l=>range(9,k=>{
      const dst=[],src=[];
      for(let p=0;p<sizes[l+1];p++){
        const r=move(l,p,k);
        if(r!==-1){ dst.push(p); src.push(r) }
      }
      return {dst,src};
    }));
    const filters=range(6,l=>range(w,o=>{
      const result=[];
      for(let j=0;j<w;j++){
        const id=stencil(l,o,j), d=defs[id], m=mix[(l*w+o)*w+j];
        for(let k=0;k<9;k++){
          const a=coeff(id,l)[k]*m;
          if(a) result.push({j,k,id,a});
        }
      }
      return result;
    }));
    return {w,spatial,skip,unit,classes,defs,ids,patch,taps,mix,bn,head,bias,filters,stencil,move,coeff,neighbors,step,inputs,pyramid,sides,sizes};
  }
  function shift(p,k,d,side,isolated) {
    const x=p%side+(k%3-1)*d, y=Math.floor(p/side)+((k/3|0)-1)*d;
    if(x<0||x>=side||y<0||y>=side) return -1;
    if(isolated&&(Math.floor(x/2)!==Math.floor(p%side/2)||Math.floor(y/2)!==Math.floor(p/side/2))) return -1;
    return y*side+x;
  }
  const quadrant=p=>Math.floor(p/32)*2+((p%8)>>2);
  const pixel=(p,i,s=4)=>Math.floor(i/(s*s))*1024+
    (Math.floor(p*s/32)*s+Math.floor(i/s)%s)*32+(p%(32/s))*s+i%s;
  const coarse=p=>Math.floor(p/32)*8+Math.floor((p%16)/2);
  const fine=p=>{const a=(p>>3)*32+(p%8)*2; return [a,a+1,a+16,a+17]};
  function pool(x){
    const y=F(x.length/4);
    for(let i=0;i<x.length;i++) y[(i>>8)*64+coarse(i%256)]+=x[i]/4;
    return y;
  }
  function scatter(x,y){
    for(let i=0;i<y.length;i++) y[i]+=x[(i>>8)*64+coarse(i%256)]/4;
  }
  function forward(m,rgb){
    const {w,bn,classes,neighbors,inputs,step,sizes,pyramid}=m;
    const x=Float64Array.from(rgb,u=>(u-127.5)/127.5);
    const acts=[], factors=[], pre=[], incoming=[];
    function activate(l,z){
      pre.push(z);
      const y=F(z.length), dy=F(z.length);
      for(let i=0;i<z.length;i++){
        const s=1/(1+Math.exp(-z[i]));
        y[i]=s*z[i];
        dy[i]=s*(1+z[i]*(1-s));
      }
      acts.push(y); factors.push(dy);
    }
    const cells=sizes[0], patch=F(w*cells);
    for(let o=0;o<w;o++) for(let p=0;p<cells;p++){
      let z=0;
      for(let i=0;i<inputs;i++) z+=x[pixel(p,i,step)]*m.patch[inputs*o+i];
      patch[o*cells+p]=bn[0].a[o]*z+bn[0].bias[o];
    }
    activate(0,patch);
    const skipInput=pyramid&&m.skip?pool(acts[0]):acts[0];
    for(let l=0;l<6;l++) {
      const n=sizes[l+1], prev=pyramid&&l===2?pool(acts[l]):acts[l], out=F(w*n), stat=bn[l+1];
      incoming.push(prev);
      for(let o=0;o<w;o++){
        const base=o*n;
        for(const edge of m.filters[l][o]){
          const {src,dst}=neighbors[l][edge.k], from=edge.j*n, a=edge.a;
          for(let i=0;i<src.length;i++) out[base+dst[i]]+=prev[from+src[i]]*a;
        }
        for(let p=base;p<base+n;p++)
          out[p]=stat.a[o]*out[p]+stat.bias[o]+prev[p]+(m.skip&&l===5?skipInput[p]:0);
      }
      activate(l+1,out);
    }
    const readout=F(w*4);
    for(let i=0;i<w*64;i++) readout[(i>>6)*4+quadrant(i%64)]+=acts[6][i]/16;
    const logits=m.bias.slice();
    for(let c=0;c<classes;c++)
      for(let i=0;i<readout.length;i++) logits[c]+=m.head[c*w*4+i]*readout[i];
    return {x,acts,incoming,skipInput,factors,pre,readout,logits,pred:logits.indexOf(Math.max(...logits))};
  }
  function backward(m,run,c) {
    const {w,step,sizes,inputs,neighbors,pyramid}=m, grad=sizes.map(n=>F(w*n)), delta=sizes.map(n=>F(w*n));
    const skipGrad=pyramid&&m.skip?F(w*64):grad[0];
    const rgb=F(3072);
    for(let i=0;i<w*64;i++)
      grad[6][i]=m.head[c*w*4+(i>>6)*4+quadrant(i%64)]/16;
    for(let l=5;l>=0;l--){
      const n=sizes[l+1], g=pyramid&&l===2?F(w*n):grad[l], d=delta[l+1], stat=m.bn[l+1];
      for(let i=0;i<w*n;i++){
        d[i]=grad[l+1][i]*run.factors[l+1][i];
        g[i]+=d[i];
        if(m.skip&&l===5) skipGrad[i]+=d[i];
      }
      for(let o=0;o<w;o++){
        const base=o*n;
        for(const edge of m.filters[l][o]){
          const {src,dst}=neighbors[l][edge.k], from=edge.j*n, a=edge.a*stat.a[o];
          for(let i=0;i<src.length;i++) g[from+src[i]]+=d[base+dst[i]]*a;
        }
      }
      if(pyramid&&l===2) scatter(g,grad[2]);
    }
    if(pyramid&&m.skip) scatter(skipGrad,grad[0]);
    for(let j=0;j<w*sizes[0];j++){
      const o=Math.floor(j/sizes[0]);
      delta[0][j]=grad[0][j]*run.factors[0][j];
      for(let i=0;i<inputs;i++) rgb[pixel(j%sizes[0],i,step)]+=delta[0][j]*m.bn[0].a[o]*m.patch[inputs*o+i];
    }
    return {rgb,grad,delta};
  }
  function transform(rgb, mode, orders) {
    if(mode==="base") return rgb;
    const out=F(3072);
    if(mode==="gray" || mode==="rb"){
      for(let p=0;p<1024;p++) for(let c=0;c<3;c++)
        out[c*1024+p]=mode==="rb"?rgb[(2-c)*1024+p]:(rgb[p]+rgb[1024+p]+rgb[2048+p])/3;
    } else {
      const tile=i=>Math.floor(i/32)*32+Math.floor(i%16/4)*8+Math.floor(i%32/16)*4+i%4;
      for(let p=0;p<64;p++) for(let i=0;i<48;i++)
        out[pixel(tile(p),i)]=rgb[pixel(tile(orders[mode][p]),i)];
    }
    return out;
  }
  // The scalar mix[l,o,j] is shared across all sites and taps of this kernel.
  // delta stores the selected logit's derivative before SiLU, including all consumers.
  function channelDerivative(m,run,back,l,o,j) {
    const n=m.sizes[l+1], kernel=m.coeff(m.stencil(l,o,j),l);
    let total=0;
    for(let k=0;k<9;k++) if(kernel[k]) {
      const {src,dst}=m.neighbors[l][k];
      for(let i=0;i<src.length;i++)
        total+=back.delta[l+1][o*n+dst[i]]*kernel[k]*run.incoming[l][j*n+src[i]];
    }
    return m.bn[l+1].a[o]*total;
  }
  function verify(payload) {
    let models=0, images=0, n=0, mismatch=0, gpuMismatch=0, logitError=0, gradError=0;
    for(const task of Object.values(payload.tasks)) for(const record of Object.values(task.maps)){
      const m=decode(payload.banks[record.bank],record.task);
      models++;
      task.examples.forEach((sample,i)=>{
        const rgb=bytes(sample.rgb), ref=record.ref[i];
        images++;
        for(const [mode,target] of Object.entries(ref.scores)){
          const out=forward(m,transform(rgb,mode,payload.orders));
          n++;
          if(target.indexOf(Math.max(...target))!==out.pred) mismatch++;
          target.forEach((v,j)=>{logitError=Math.max(logitError,Math.abs(v-out.logits[j]))});
          if(mode==="base"){
            if(out.pred!==record.gpu[i]) gpuMismatch++;
            const back=backward(m,out,out.pred);
            gradError=Math.max(gradError,Math.abs(ref.gradient-back.rgb[ref.index]));
          }
        }
      });
    }
    return {models,images,n,mismatch,gpuMismatch,logitError,gradError};
  }
  return {decode,forward,backward,bytes,shift,pixel,quadrant,range,dilations,transform,verify,coarse,fine,channelDerivative};
})();
