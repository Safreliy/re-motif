// The atlas ships individual NM3 v1 streams. No dense matrices or JSON weights.
function payloadBytes(m){
  return Uint8Array.from(atob(m.nm3),c=>c.charCodeAt(0));
}
function decodeNetwork(meta){
  const bytes=payloadBytes(meta),view=new DataView(bytes.buffer);
  function check(ok){if(!ok)throw Error('Недопустимая карта NM3 · '+meta.id)}
  const word=i=>view.getUint16(i,true), scalar=i=>view.getFloat32(i,true);
  check(bytes.length===meta.size&&word(0)===0x4d4e&&word(2)===0x0133);
  const W=word(4),L=word(6),C=word(8),K=word(10),M=word(12);
  check(W===meta.W&&L===meta.L&&C===meta.C&&word(14)===1&&bytes[18]===0);
  check(scalar(20)===127.5&&scalar(24)===-1&&scalar(28)===0);
  const route=['fixed','learned','random'][bytes[16]];
  const hier=!!bytes[17],train_head=!!bytes[19];
  check(route&&hier===!!M&&K>0&&bytes[17]<2&&bytes[19]<2);
  const seq=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
  let pos=32;
  function f32(){const v=scalar(pos);pos+=4;check(Number.isFinite(v));return v}
  function next(count,alphabet){
    const w=Math.ceil(Math.log2(alphabet));
    let bit=0;
    const codes=seq(count,()=>{
      let v=0;
      for(let i=0;i<w;i++,bit++)v|=((bytes[pos+(bit>>3)]>>(bit%8))&1)<<i;
      check(v<alphabet);
      return v;
    });
    check(bit%8===0||bytes[pos+(bit>>3)]>>bit%8===0);
    pos+=Math.ceil(bit/8);
    check(pos<=bytes.length);
    return codes;
  }
  const bank=seq(K,()=>[f32(),f32()]);
  const block=(a,n)=>[[a[n],a[n+1]],[a[n+2],a[n+3]]];
  let defs=null;
  if(hier){
    const ids=next(M*4,K);
    defs=seq(M,j=>block(ids,j*4));
  }
  const class_ids=next(C,256);
  check(new Set(class_ids).size===C);
  const head=seq(W,i=>seq(C,c=>train_head?f32():(i%C===c?Math.fround(1/Math.fround(Math.sqrt(Math.ceil((W-c)/C)))):0)));
  const bias=seq(C,()=>train_head?f32():0);
  const ids=next(L*W*(hier?1:4),hier?M:K);
  const indices=seq(L,l=>seq(W,i=>hier?ids[l*W+i]:block(ids,4*(l*W+i))));
  const codes=route==='fixed'?new Array(L*W).fill(0):next(L*W,4);
  const routes=seq(L,l=>codes.slice(l*W,(l+1)*W));
  check(pos===bytes.length);
  return {...meta,K,M,hier,route,train_head,bank,defs,class_ids,head,bias,indices,routes};
}
function saveNetwork(m){
  const url=URL.createObjectURL(new Blob([payloadBytes(m)],{type:'application/octet-stream'}));
  const link=document.createElement('a');
  link.href=url;
  link.download=m.id+'.nm3';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),5000);
}
