/* Trace one path without dropping any parallel branches from the actual score. */
const MosaicPaths = (() => {
  const {pixel,range,coarse,fine}=MosaicEngine;
  const at=(o,p)=>({o,p});
  function strongest(items, strength){
    let best, max=-1;
    for(const item of items){
      const value=Math.abs(strength(item));
      if(value>max){max=value;best=item}
    }
    return best;
  }
  function trace(m,run,back,selection) {
    const {w,bn,sizes,pyramid,inputs,step}=m, group=w/4, path=[], edge=[];
    let px=selection.px, start=0;
    const byValue=(l,e,p)=>run.incoming[l][e.j*sizes[l+1]+m.move(l,p,e.k)]*e.a;
    if(selection.level>=0){
      const {level,o,p,g,k}=selection;
      start=level+1;
      path[start]=at(o,p);
      for(let l=level;l>=0;l--){
        const dst=path[l+1], available=m.filters[l][dst.o].filter(e=>m.move(l,dst.p,e.k)>=0);
        const options=l===level ? available.filter(e=>(g===undefined||Math.floor(e.j/group)===g)&&(k===undefined||e.k===k)) : available;
        if(!options.length) return null;
        const e=strongest(options,e=>byValue(l,e,dst.p));
        const q=m.move(l,dst.p,e.k);
        path[l]=at(e.j,pyramid&&l===2?strongest(fine(q),r=>run.acts[l][e.j*256+r]):q);
        edge[l]=e;
      }
      const patch=path[0];
      const i=strongest(range(inputs),i=>m.patch[patch.o*inputs+i]*run.x[pixel(patch.p,i,step)]);
      px=pixel(patch.p,i,step);
    } else {
      const r=(px%1024)>>5, c=px%32, p=Math.floor(r/step)*m.sides[0]+Math.floor(c/step);
      const i=(px>>10)*step*step+(r%step)*step+c%step;
      path[0]=at(strongest(range(w),o=>m.patch[o*inputs+i]*bn[0].a[o]*back.delta[0][o*sizes[0]+p]),p);
    }
    for(let l=start;l<6;l++){
      const from=path[l];
      let max=-1;
      for(let o=0;o<w;o++){
        const id=m.stencil(l,o,from.o);
        for(let k=0;k<9;k++){
          const p=m.move(l,pyramid&&l===2?coarse(from.p):from.p,8-k);
          if(p<0) continue;
          const a=m.coeff(id,l)[k]*m.mix[(l*w+o)*w+from.o];
          const score=Math.abs(a*bn[l+1].a[o]*back.delta[l+1][o*sizes[l+1]+p]);
          if(a&&score>max){
            max=score;
            path[l+1]=at(o,p);
            edge[l]={id,j:from.o,k,a};
          }
        }
      }
      if(max<0) return null;
    }
    return {path,edge,px};
  }
  // Union of all paths ending at a selected scalar. For each (channel,position)
  // enumerate all nonzero input-group stencils, plus the residual.
  function ancestry(m,path,level){
    const {w,sizes,pyramid}=m, masks=sizes.map(n=>new Uint8Array(w*n)), v=path[level];
    masks[level][v.o*sizes[level]+v.p]=1;
    function spread(values,out) {
      for(let i=0;i<values.length;i++) if(values[i]) {
        const j=(i>>6)*256;
        for(const q of fine(i%64)) out[j+q]=1;
      }
    }
    for(let l=level-1;l>=0;l--){
      const n=sizes[l+1], up=masks[l+1], down=pyramid&&l===2?new Uint8Array(w*n):masks[l];
      if(l===5&&m.skip&&pyramid) spread(up,masks[0]);
      for(let i=0;i<up.length;i++) if(up[i]){
        down[i]=1;
        if(l===5&&m.skip&&!pyramid) masks[0][i]=1;
        const o=Math.floor(i/n), p=i%n;
        if(m.bn[l+1].a[o]!==0) for(const e of m.filters[l][o]){
          const q=m.move(l,p,e.k);
          if(q>=0) down[e.j*n+q]=1;
        }
      }
      if(pyramid&&l===2) spread(down,masks[2]);
    }
    return masks;
  }
  function strongestPlace(m,run,back,l,o,g){
    let p=-1,max=-1;
    const n=m.sizes[l+1];
    for(const e of m.filters[l][o]) if(Math.floor(e.j*4/m.w)===g) {
      for(let r=0;r<n;r++){
        const pos=m.move(l,r,e.k);
        if(pos<0) continue;
        const val=Math.abs(e.a*run.incoming[l][e.j*n+pos]*back.delta[l+1][o*n+r]);
        if(val>max){p=r;max=val}
      }
    }
    return p;
  }
  return {trace,ancestry,strongestPlace,strongest};
})();
