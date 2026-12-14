"use strict";
// Layout uses local source positions. Edges always end at the specified port.
function atlasDrawing(program, call, values) {
  const g=call.g, entries=[], edges=[], points=[], layers=new Map();
  const primitive=!g.nodes, font=11;
  const heightStep=call.input.length>16?15:29;
  const labelWidth=primitive?130:92;
  for(let i=0; i<g.n; i++) points.push({layer:0,i,idx:call.input[i]});
  const nodes=primitive?g.addr.map((_,i)=>[null,call.input.map((_,j)=>j)]):g.nodes;
  nodes.forEach(([id,sources],i)=>{
    const refs=sources.map(x=>points[x]);
    const layer=1+Math.max(...refs.map(x=>x.layer));
    const outputs=primitive?[call.output[i]]:call.children[i].output;
    const item={i,id,layer,refs,outputs,h:Math.max(29,8*Math.max(outputs.length,refs.length)+8)};
    if(!layers.has(layer))layers.set(layer,[]);
    layers.get(layer).push(item);
    entries.push(item);
    item.ports=outputs.map((idx,j)=>({layer,owner:i,j,idx}));
    points.push(...item.ports);
  });
  const outs=primitive?points.slice(g.n):g.out.map(i=>points[i]);
  const depth=Math.max(0,...layers.keys());
  const column=labelWidth+55;
  const width=170+depth*column;
  const heights=Array.from(layers.values(),items=>items.reduce((h,e)=>h+e.h+10,0));
  const height=54+Math.max(140,heightStep*g.n,heightStep*outs.length,...heights);
  const spread=(i,n)=>(height+20)/2+(i-(n-1)/2)*heightStep;
  const text=(x,y,s,anchor='middle',cls='')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" class="'+cls+'">'+s+'</text>';
  const tip=t=>'<title>'+t+'</title>';
  const fmt=x=>x.toFixed(5).replace('.',',');
  const headers=[text(39,18,'Входы'),text(width-38,18,'Выходы')];
  const vertices=[];
  for(const p of points.slice(0,g.n)){
    p.x=70;p.y=spread(p.i,g.n);
    const label=call.path.length?'i'+p.i:'RGB'[p.i>>4]+(p.i%16);
    vertices.push('<g>'+tip('v'+p.idx+' = '+fmt(values[p.idx]))+text(58,p.y+4,label,'end')+
      '<circle cx="70" cy="'+p.y+'" r="3" class="source c'+(p.idx>>4)+'"/></g>');
  }
  function connect(p,x,y,i) {
    const mid=(x+p.x)/2;
    edges.push('<path data-src="'+(p.owner??-1)+'" data-dst="'+i+'" d="M'+p.x+' '+p.y+' C'+mid+' '+p.y+' '+mid+' '+y+' '+x+' '+y+'">'+
      tip('v'+p.idx+' = '+fmt(values[p.idx]))+'</path>');
  }
  for(const [layer,items] of layers){
    const x=110+(layer-1)*column;
    headers.push(text(x+labelWidth/2,18,'Уровень '+layer));
    let y=(height+20-items.reduce((h,e)=>h+e.h+10,0))/2+5;
    for(const e of items){
      const {i,refs,ports,h,id}=e;
      const child=primitive?null:call.children[i];
      const cls=primitive?'neuron':child.g.nodes?'macro':'basic';
      const label=primitive?g.act[i]+' · w'+g.addr[i]:i+' · T'+id+(child.g.nodes?' ＋':'');
      const desc=primitive?'v'+ports[0].idx+' = '+fmt(values[ports[0].idx]):
        'Вызов '+child.path.join('.')+' · '+refs.length+' → '+ports.length;
      const dots=[];
      refs.forEach((p,j)=>{
        const cy=y+h*(j+.5)/refs.length;
        connect(p,x,cy,i);
        dots.push('<circle cx="'+x+'" cy="'+cy+'" r="2.4"/>');
      });
      ports.forEach((p,j)=>{
        p.x=x+labelWidth;p.y=y+h*(j+.5)/ports.length;
        dots.push('<circle cx="'+p.x+'" cy="'+p.y+'" r="2.4"/>');
      });
      vertices.push('<g class="node '+cls+'" data-index="'+i+'" tabindex="0" role="button" aria-label="'+desc+'">'+
        tip(desc)+'<rect x="'+x+'" y="'+y+'" rx="5" width="'+labelWidth+'" height="'+h+'"/>'+
        text(x+labelWidth/2,y+h/2+4,label)+dots.join('')+'</g>');
      y+=h+10;
    }
  }
  outs.forEach((p,i)=>{
    const y=spread(i,outs.length);
    connect(p,width-71,y,-2);
    vertices.push('<g>'+tip('v'+p.idx+' = '+fmt(values[p.idx]))+
      '<circle cx="'+(width-71)+'" cy="'+y+'" r="3"/>'+text(width-61,y+4,'o'+i,'start')+'</g>');
  });
  return '<svg viewBox="0 0 '+width+' '+height+'" width="'+width+'" height="'+height+'" style="font-size:'+font+'px" aria-label="Скалярные связи">'+
      headers.join('')+'<g class="wires">'+edges.join('')+'</g>'+vertices.join('')+'</svg>';
}
