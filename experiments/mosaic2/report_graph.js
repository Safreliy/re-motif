// Each row of edges is [source, destination, slot, coefficient, weight, lag].
function trace(model, sample) {
  const x = model.x[sample];
  const levels = [x.map((value,i) => ({value, paths:new Map([[i,0]])}))];
  for (const layer of model.layers) {
    const row = layer.scale.map(scale => ({scale, sum:0, parts:[], paths:new Map()}));
    for (const [src,dst,slot,c,w,lag] of layer.edges) {
      const a = levels.at(-lag)[src], b = row[dst];
      b.sum += w*a.value;
      b.parts.push({src,slot,c,w,lag,input:a.value,part:w*a.value});
      for(const [i,d] of a.paths) b.paths.set(i, Math.min(d+1, b.paths.get(i)??Infinity));
    }
    for(const b of row)b.value=Math.tanh(b.sum*b.scale);
    levels.push(row);
  }
  const error=Math.max(...levels.at(-1).map((b,i)=>Math.abs(b.value-model.pred[sample][i])));
  if(!(error<0.0001))throw Error('Расхождение экспорта '+error);
  return levels;
}
function explorer(models) {
  const el = id => document.getElementById(id);
  const fmt = (n,d=4) => n.toFixed(d).replace('.',',').replace('-','−');
  const select = (id,labels) => el(id).replaceChildren(...labels.map((t,i)=>new Option(t,i)));
  let m,levels,kind,t,j;
  const inks=['#156e62','#c45024','#3f4a93','#91518c'];
  function chooseModel(){
    m=models[+el('model').value];
    select('sample',m.x.map((_,i)=>'Запрос '+(i+1)));
    const use=m.bank.map(()=>0);
    m.indices.forEach(k=>use[k]++);
    kind=use.indexOf(Math.max(...use));
    el('usage').innerHTML=use.map((count,k)=>
      '<button data-type="'+k+'" style="--pct:'+100*count/Math.max(...use)+'%" title="Тип '+k+'"><b>'+k+'</b> × '+count+'</button>').join('');
    t=1;
    const counts=m.layers[0].scale.map(()=>0);
    m.layers[0].edges.forEach(e=>counts[e[1]]++);
    j=counts.indexOf(Math.max(...counts));
    chooseSample();
  }
  function chooseSample(){
    levels=trace(m,+el('sample').value);
    select('level',levels.slice(1).map((row,i)=>'Уровень '+(i+1)));
    draw();
  }
  function draw(){
    el('level').value=t-1;
    select('column',levels[t].map((_,i)=>'Столбец '+i));
    el('column').value=j;
    const width=Math.max(...levels.map(l=>l.length)), W=Math.max(720,width*31+54);
    const X=(l,i)=>42+(W-60)*(i+0.5)/levels[l].length, Y=l=>28+90*l;
    const mode=el('mode').value;
    const lines=[[],[],[],[]], dots=[];
    levels.forEach((row,l)=>{
      dots.push('<text x="4" y="'+(Y(l)+4)+'">L'+l+'</text>');
      row.forEach((b,i)=>{
        const current=t===l&&j===i;
        const src=l===0&&levels[t][j].paths.has(i);
        const fill=current?'#c45024':src?'#156e62':'#fff';
        dots.push(`<g data-level="${l}" data-col="${i}"><title>L${l} · ${i} = ${fmt(b.value)}</title>
        <circle cx="${X(l,i)}" cy="${Y(l)}" r="12" fill="${fill}" stroke="${current?fill:'#465158'}"/>
        <text x="${X(l,i)}" y="${Y(l)+4}" text-anchor="middle" fill="${current||src?'white':'#233237'}">${i}</text></g>`);
        const mult=new Map();
        for(const a of b.parts??[]){
          const u=l-a.lag, x=X(u,a.src), y=Y(u), z=X(l,i), v=Y(l);
          const key=u+':'+a.src;
          const n=mult.get(key)||0;
          mult.set(key,n+1);
          const bend=a.lag===2?31:(n%2?1:-1)*(6+6*Math.floor(n/2));
          const k=m.indices[a.slot];
          const long=Math.abs((a.src+.5)/levels[u].length-(i+.5)/row.length)*m.x[0].length>2.01;
          const highlight=mode==='type'?k===kind:mode==='incoming'?current:mode==='long'?long:a.lag===2;
          const group=!highlight?0:mode==='incoming'?2:mode==='long'?3:1;
          lines[group].push(`<path d="M${x} ${y} Q${(x+z)/2+bend} ${(v+y)/2} ${z} ${v}" stroke="${group?inks[group-1]:'#65787f'}"
           opacity="${group?.95:.19}" stroke-width="${group?2.3:1.1}" fill="none" ${a.lag===2?'stroke-dasharray="5 3"':''}>
           <title>${k==null?'Пропуск':'Тип '+k+' · адрес '+a.slot} · L${u}[${a.src}] → L${l}[${i}] · w = ${fmt(a.w)}</title></path>`);
        }
      });
    });
    el('network').innerHTML=`<svg role="img" aria-label="Скалярные связи" viewBox="0 0 ${W} ${Y(levels.length-1)+28}" style="min-width:${W}px">${lines.flat().join('')}${dots.join('')}</svg>`;
    const b=levels[t][j];
    el('sum').textContent=`L${t}[${j}] = tanh(${fmt(b.sum,6)} × ${fmt(b.scale,6)}) = ${fmt(b.value,6)}`;
    el('parts').innerHTML=b.parts.map(a=>`<tr><td>L${t-a.lag}[${a.src}]</td><td>${a.slot<0?'пропуск':a.slot}</td>
      <td>${a.slot<0?'—':'<button data-type="'+m.indices[a.slot]+'">'+m.indices[a.slot]+' / '+a.c+'</button>'}</td>
      <td>${fmt(a.input)}</td><td>${fmt(a.w)}</td><td>${fmt(a.part,6)}</td></tr>`).join('');
    el('weights').textContent='Тип '+kind+'   [ '+m.bank[kind].map(v=>fmt(v)).join('   ')+' ]';
    for(const b of el('usage').children)b.setAttribute('aria-pressed',+b.dataset.type===kind);
    const output=levels.at(-1);
    const paths=output.flatMap(o=>Array.from(o.paths.values()));
    const size=output.length*levels[0].length;
    el('distance').textContent=`Доступно ${paths.length} из ${size} пар (${fmt(100*paths.length/size,1)} %). Длины кратчайших путей в рёбрах — ${[...new Set(paths)].sort((a,b)=>a-b).map(d=>d+' × '+paths.filter(v=>v===d).length).join(', ')}.`;
    el('reach').style.gridTemplateColumns='repeat('+levels[0].length+',1fr)';
    el('reach').innerHTML=output.map((o,h)=>levels[0].map((_,i)=>{
      const d=o.paths.get(i);
      return `<button data-out="${h}" title="Вход ${i} → выход ${h} · ${d??'нет пути'}" style="background:${d?'rgba(21,110,98,'+(.96-.55*d/levels.length)+')':'#e6e8e4'}">${d??''}</button>`;
    }).join('')).join('');
    const q=+el('sample').value;
    el('signals').innerHTML=output.map((o,i)=>`<tr><td>${i}</td><td>${fmt(m.x[q][i])}</td><td>${fmt(m.y[q][i])}</td><td>${fmt(o.value)}</td><td>${fmt(o.value-m.y[q][i])}</td></tr>`).join('');
  }
  select('model',models.map(m=>m.label));
  el('model').onchange=chooseModel;
  el('sample').onchange=chooseSample;
  el('mode').onchange=draw;
  function incoming(l,i){
    t=l;j=Math.min(i,levels[l].length-1);el('mode').value='incoming';draw();
  }
  el('level').onchange=e=>incoming(1+Number(e.target.value),j);
  el('column').onchange=e=>incoming(t,+e.target.value);
  el('lab').onclick=e=>{
    const type=e.target.closest('[data-type]'), node=e.target.closest('[data-level]'), out=e.target.closest('[data-out]');
    if(type){kind=+type.dataset.type;el('mode').value='type';draw()}
    if(node&&+node.dataset.level)incoming(+node.dataset.level,+node.dataset.col);
    if(out)incoming(levels.length-1,+out.dataset.out);
  };
  chooseModel();
}
