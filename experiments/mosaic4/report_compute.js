"use strict";
// Independent nested decoder. Scalar addresses are global within one 4×4 tile.
function compileAtlas(library, map) {
  const {lib, w} = library, rows = [], calls = new Map(), levels = Array(map.n).fill(0);
  function descend(g, path, input, id) {
    const call = {id, path, input, children: [], g, layer:1+Math.max(...input.map(i=>levels[i]))};
    calls.set(path.join('.'), call);
    if (g.nodes) {
      const local = input.slice();
      g.nodes.forEach(([child, src], i)=>{
        const c = descend(lib[child], [...path,i], src.map(j=>local[j]), child);
        call.children.push(c);
        local.push(...c.output);
      });
      call.output = g.out.map(i=>local[i]);
    } else {
      call.output = g.addr.map((addr,j)=>{
        const idx = levels.length;
        levels.push(call.layer);
        rows.push({addr, input, act:g.act[j], path, idx});
        return idx;
      });
    }
    return call;
  }
  const root = descend(map, [], levels.map((_,i)=>i), -1);
  return {root,calls,levels,w,rows};
}
function evaluateAtlas(program, example, mode, head) {
  const {rows,w,root} = program;
  const rgb = Uint8Array.from(atob(example.rgb),c=>c.charCodeAt(0));
  if (rgb.length !== 3072) throw Error('RGB length');
  for (let i=0; i<1024; i++) {
    if (mode==='bgr') [rgb[i],rgb[i+2048]] = [rgb[i+2048],rgb[i]];
    if (mode==='gray') rgb[i]=rgb[i+1024]=rgb[i+2048]=Math.round((rgb[i]+rgb[i+1024]+rgb[i+2048])/3);
  }
  const features = Array(head.length-1).fill(0);
  const values = Array.from({length:64},(_,tile)=>{
    const top=(tile>>3)*128+(tile%8)*4;
    const ports = Array.from({length:48},(_,i)=>{
      const raw=rgb[top+(i>>4)*1024+((i&15)>>2)*32+(i&3)];
      return (raw-127.5)/127.5;
    });
    for (const row of rows) {
      const a = w[row.addr];
      let z = a.at(-1);
      row.input.forEach((p,j)=>z+=a[j]*ports[p]);
      switch (row.act) {
        case 'relu': z=Math.max(0,z); break;
        case 'tanh': z=Math.tanh(z); break;
        case 'silu': z/=1+Math.exp(-z); break;
        case 'id': break;
        default: throw Error(row.act);
      }
      ports.push(z);
    }
    const offset = ((tile>>5)*2+((tile%8)>>2))*root.output.length;
    root.output.forEach((p,j)=>features[offset+j]+=ports[p]/16);
    return ports;
  });
  const logits = head.at(-1).map((b,c)=>features.reduce((s,x,j)=>s+x*head[j][c],b));
  const delta = Math.max(...logits.map((x,i)=>Math.abs(x-example[mode][i])));
  if (!Number.isFinite(delta)) throw Error('Invalid reference scores');
  return {rgb, values, features, logits, delta, top:logits.indexOf(Math.max(...logits))};
}
