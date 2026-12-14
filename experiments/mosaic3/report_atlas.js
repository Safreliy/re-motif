"use strict";
// Independent scalar implementation. Each contribution reaches the shared nonlinearity once.
function ports(m,l,i) {
  const step=1<<(l%4), r=m.routes[l][i], offset=[step,step===1?2:1,m.W/4+1,m.W/2+1][r];
  return {r,step,j:(i+offset)%m.W,k:(i+step)%m.W};
}
function rows(m,l,i){
  const a=m.indices[l][i];
  return m.hier ? m.defs[a] : a;
}
function identity(m,l,i){
  return m.hier ? 'L2 #'+m.indices[l][i] : rows(m,l,i).flat().join('·');
}
function evaluate(m,example,drop='',l0=-1,i0=-1){
  let x=example.x;
  const trace=[];
  for(let l=0;l<m.L;l++){
    const next=Array(m.W).fill(0), layer=[];
    for(let i=0;i<m.W;i++){
      const {j,k}=ports(m,l,i), ids=rows(m,l,i);
      const input=[x[i], x[drop==='fixed'?k:j]];
      const selected=l===l0 && i===i0;
      const mute=typeof drop==='number' && !(drop & (1<<m.indices[l][i]))||selected && drop==='site'||drop==='type'&&identity(m,l,i)===identity(m,l0,i0);
      const dot=(a,b,stage,out)=>a.reduce((s,t,n)=>s+(selected&&drop===String(stage*4+out*2+n)?0:t*b[n]),0);
      const mid=ids[0].map((id,q)=>Math.tanh(dot(input,m.bank[id],0,q)));
      const parts=ids[1].map((id,q)=>mute?0:dot(mid,m.bank[id],1,q)*Math.SQRT1_2);
      next[i]+=parts[0]; next[k]+=parts[1];
      layer.push({input,mid,parts});
    }
    x=next.map(Math.tanh);
    trace.push({layer,out:x});
  }
  return {trace,logits:m.bias.map((b,j)=>x.reduce((s,v,i)=>s+v*m.head[i][j],b))};
}
// Exact leave-one-placement-out effects. Reuse the prefix through the
// selected layer, then re-evaluate every remaining nonlinearity.
function impactLayer(m,base,l,target){
  const layer=base.trace[l], W=m.W;
  const step=ports(m,l,0).step;
  const tail=[];
  for(let q=l+1;q<m.L;q++){
    tail.push(m.routes[q].map((_,i)=>{
      const {j,k}=ports(m,q,i);
      const [[a,b],[c,d]]=rows(m,q,i);
      return {j,k,a:m.bank[a],b:m.bank[b],c:m.bank[c],d:m.bank[d]};
    }));
  }
  return layer.layer.map((_,slot)=>{
    const next=(slot+step)%W;
    const prev=(slot+W-step)%W;
    let x=layer.out.slice();
    x[slot]=Math.tanh(layer.layer[prev].parts[1]);
    x[next]=Math.tanh(layer.layer[next].parts[0]);
    for(const nodes of tail){
      const y=new Float64Array(W);
      for(let i=0;i<W;i++){
        const {j,k,a,b,c,d}=nodes[i];
        const h=Math.tanh(a[0]*x[i]+a[1]*x[j]),z=Math.tanh(b[0]*x[i]+b[1]*x[j]);
        y[i]+=(c[0]*h+c[1]*z)*Math.SQRT1_2;
        y[k]+=(d[0]*h+d[1]*z)*Math.SQRT1_2;
      }
      for(let i=0;i<W;i++)y[i]=Math.tanh(y[i]);
      x=y;
    }
    const logits=m.bias.map((b,c)=>x.reduce((s,v,i)=>s+v*m.head[i][c],b));
    return {slot,delta:base.logits[target]-logits[target],label:logits.indexOf(Math.max(...logits))};
  });
}

function inputSensitivity(m,base){
  // Jacobian of the centered logits with the discrete program held fixed.
  const derivatives=[],energy=new Float64Array(m.W);
  for(let c=0;c<m.C;c++){
    let g=m.head.map(row=>row[c]-row.reduce((u,v)=>u+v,0)/m.C);
    for(let l=m.L-1;l>=0;l--){
      const prev=new Float64Array(m.W), trace=base.trace[l];
      const slope=g.map((v,i)=>v*(1-trace.out[i]**2)*Math.SQRT1_2);
      for(let i=0;i<m.W;i++){
        const {j,k}=ports(m,l,i);
        const [a,b]=rows(m,l,i);
        const mid=trace.layer[i].mid;
        for(let h=0;h<2;h++){
          const d=(m.bank[b[0]][h]*slope[i]+m.bank[b[1]][h]*slope[k])*(1-mid[h]**2);
          prev[i]+=m.bank[a[h]][0]*d;
          prev[j]+=m.bank[a[h]][1]*d;
        }
      }
      g=prev;
    }
    derivatives.push(g);
    for(let j=0;j<m.W;j++)energy[j]+=g[j]**2;
  }
  const sum=energy.reduce((s,v)=>s+v,0);
  const n=sum===0?0:sum**2/energy.reduce((s,v)=>s+v*v,0);
  return {derivatives,energy,n};
}

// A path through a block must cross a nonzero edge of each primitive.
// The layers before and after the selected site are traversed in opposite orders.
function structuralPaths(m,layer,site){
  const marks=m.routes.map(r=>r.map(()=>''));
  function local(l,i,visit){
    const {j,k}=ports(m,l,i), [a,b]=rows(m,l,i);
    for(let p=0;p<2;p++)for(let q=0;q<2;q++){
      if(a.some((id,h)=>m.bank[id][p]!==0&&m.bank[b[q]][h]!==0))visit(p?j:i,q?k:i);
    }
  }
  let inputs=new Set(),outputs=new Set();
  local(layer,site,(p,q)=>{inputs.add(p);outputs.add(q)});
  for(let l=layer-1;l>=0;l--){
    const prev=new Set();
    for(let i=0;i<m.W;i++){
      local(l,i,(p,q)=>{if(inputs.has(q)){marks[l][i]='before';prev.add(p)}});
    }
    inputs=prev;
  }
  for(let l=layer+1;l<m.L;l++){
    const next=new Set();
    for(let i=0;i<m.W;i++){
      local(l,i,(p,q)=>{if(outputs.has(p)){marks[l][i]='after';next.add(q)}});
    }
    outputs=next;
  }
  const classes=m.bias.map((_,c)=>[...outputs].some(p=>m.head[p][c]!==0)).filter(Boolean).length;
  return {marks,inputs,outputs,classes};
}

// Compile the same addresses once for all masks, avoiding per-site traces.
function maskMargins(m,e,rival){
  const plan=m.indices.map((layer,l)=>layer.map((type,i)=>{
    const {j,k}=ports(m,l,i);
    const [[a,b],[c,d]]=m.defs[type];
    return {bit:1<<type,j,k,a:m.bank[a],b:m.bank[b],c:m.bank[c],d:m.bank[d]};
  }));
  const values=new Float64Array(256);
  let x=new Float64Array(m.W),y=new Float64Array(m.W);
  for(let mask=0;mask<256;mask++){
    x.set(e.x);
    for(const layer of plan){
      y.fill(0);
      for(let i=0;i<m.W;i++){
        const p=layer[i];
        if(!(p.bit&mask))continue;
        const h=Math.tanh(p.a[0]*x[i]+p.a[1]*x[p.j]);
        const z=Math.tanh(p.b[0]*x[i]+p.b[1]*x[p.j]);
        y[i]+=(p.c[0]*h+p.c[1]*z)*Math.SQRT1_2;
        y[p.k]+=(p.d[0]*h+p.d[1]*z)*Math.SQRT1_2;
      }
      for(let i=0;i<m.W;i++)y[i]=Math.tanh(y[i]);
      const tmp=x;x=y;y=tmp;
    }
    let right=m.bias[e.y],other=m.bias[rival];
    for(let i=0;i<m.W;i++){
      right+=m.head[i][e.y]*x[i];
      other+=m.head[i][rival]*x[i];
    }
    values[mask]=right-other;
  }
  return values;
}

// Exact Shapley values of one fixed logit contrast. Mask zero leaves only bias.
function marginParts(m,e,scores){
  if(!m.hier||m.M!==8)throw Error('Expected eight macro types');
  const runner=scores.reduce((a,v,c)=>c!==e.y&&(a<0||v>scores[a])?c:a,-1);
  const choose=[1,7,21,35,35,21,7,1];
  const values=maskMargins(m,e,runner);
  const parts=m.defs.map((_,type)=>{
    const bit=1<<type;
    let value=0;
    for(let a=0;a<256;a++)if(!(a&bit)){
      let n=0;
      for(let t=a;t;t&=t-1)n++;
      value+=(values[a|bit]-values[a])/(8*choose[n]);
    }
    const hits=m.indices.flat().filter(k=>k===type).length;
    return {type,value,hits,alone:values[255]-values[255^bit]};
  });
  return {parts,runner,start:values[0],end:values[255]};
}

function bootAtlas(data) {
  const $=id=>document.getElementById(id), range=n=>Array.from({length:n},(_,i)=>i);
  const option=(id,label)=>'<option value="'+id+'">'+label+'</option>';
  const fixed=(v,n=3)=>v.toFixed(n).replace('.',',').replace('-','−');
  const best=v=>v.indexOf(Math.max(...v));
  const labels={ff:'1 · Плоская, фикс.',fl:'2 · Плоская, обуч.',hf:'3 · L2, фикс.',hl:'4 · L2, обуч.'};
  const tint=v=>v>=0?'#036b69':'#b6393a';
  const names=['шаг слоя','ближняя','мост ¼','мост ½'];
  const tasks=[...new Set(data.map(m=>m.title))];
  let m,e,base,l=0,i=0;
  $('task').innerHTML=tasks.map((v,id)=>option(id,v)).join('');
  function selectTask(){
    const method=$('method').value;
    const available=data.filter(x=>x.title===tasks[+$('task').value]);
    $('method').innerHTML=Object.keys(labels).filter(k=>available.some(x=>x.method===k)).map(k=>option(k,labels[k])).join('');
    if(available.some(x=>x.method===(method||'hl'))) $('method').value=method||'hl';
    selectModel();
  }
  function selectModel(){
    m=data.find(x=>x.title===tasks[+$('task').value]&&x.method===$('method').value);
    $('layer').innerHTML=range(m.L).map(k=>option(k,k+1)).join('');
    $('site').innerHTML=range(m.W).map(k=>option(k,k)).join('');
    l=Math.min(l,m.L-1); i=Math.min(i,m.W-1);
    $('sample').innerHTML=m.examples.map((z,k)=>option(k,(best(z.logits)===z.y?'Верно':'Ошибка')+' · '+m.labels[z.y]+' · №'+z.id)).join('');
    $('origin').textContent=m.id+'  /  W'+m.W+' L'+m.L+'  /  '+(m.direct?'дополнительная серия  /  ':'')+(m.source?'отложенная часть train':m.shot+' на класс')+'  /  '+m.size+' Б  /  SHA-256 библиотеки '+m.library.slice(0,12)+'…';
    $('saveNetwork').onclick=()=>saveNetwork(m);
    $('saveNetwork').textContent='Скачать NM3 · '+m.size+' Б';
    $('modelDigest').textContent='SHA-256 файла '+m.model_sha;
    selectExample();
  }
  function showMargin(){
    const panel=$('marginPanel');
    panel.hidden=!m.hier||m.M!==8;
    if(panel.hidden||!panel.open)return;
    const {parts,runner,start,end}=marginParts(m,e,base.logits);
    const delta=parts.reduce((total,x)=>total+x.value,0);
    $('marginText').textContent='Логит «'+m.labels[e.y]+'» минус логит «'+m.labels[runner]+'». Соперник выбран в полной сети и остаётся тем же при отключениях. Разность смещений '+fixed(start,4)+', сумма вкладов '+fixed(delta,4)+', итог '+fixed(end,4)+'.';
    const scale=Math.max(...parts.map(x=>Math.abs(x.value)))||1;
    $('marginGrid').innerHTML='<table><thead><tr><th>Тип</th><th>Мест</th><th>Вклад Шепли</th><th>С удалением</th></tr></thead><tbody>'+
      parts.sort((a,b)=>Math.abs(b.value)-Math.abs(a.value)).map(x=>{
        const w=Math.abs(x.value)*68/scale, pos=x.value>=0;
        const bar='<svg width="140" height="16" aria-hidden="true"><path d="M70 0v16" stroke="#526779"/><rect x="'+(pos?70:70-w)+'" y="3" width="'+w+'" height="10" fill="'+(pos?'#00796b':'#b54124')+'"/></svg>';
        return '<tr><td><button data-macro="'+x.type+'" '+(x.hits?'':'disabled')+'>#'+x.type+'</button></td><td>'+x.hits+'</td><td>'+bar+' '+fixed(x.value,4)+'</td><td>'+fixed(x.alone,4)+'</td></tr>';
      }).join('')+'</tbody></table>';
    $('marginGrid').querySelectorAll('button').forEach(b=>b.onclick=()=>{
      const type=+b.dataset.macro;
      l=m.indices.findIndex(layer=>layer.includes(type));
      i=m.indices[l].indexOf(type);
      $('highlight').value='repeat';draw();$('type').scrollIntoView({block:'center'});
    });
  }
  $('marginPanel').ontoggle=showMargin;
  function selectExample(){
    e=m.examples[+$('sample').value];
    base=evaluate(m,e);
    showMargin();
    displayHead(m,e,base.logits,fixed);
    $('infer').textContent='python experiments/mosaic3/export_infer.py '+m.id+'.nm3 --dataset '+m.dataset+' --data DATA --id '+e.id+(m.official?' --official':'')+' --sha256 '+m.model_sha;
    $('original').src=e.raw; $('original').alt=m.labels[e.y];
    const grid=$('pooled'),ctx=grid.getContext('2d');
    grid.height=2**Math.floor(Math.log2(m.W)/2); grid.width=m.W/grid.height;
    e.x.forEach((v,j)=>{
      const t=Math.round((v+1)*127.5); ctx.fillStyle='rgb('+[t,t,t].join(',')+')';
      ctx.fillRect(j%grid.width,j/grid.width|0,1,1);
    });
    const {energy,n}=inputSensitivity(m,base);
    const max=Math.max(...energy)||1;
    const canvas=$('sensitivityImage'),ink=canvas.getContext('2d');
    canvas.width=grid.width;canvas.height=grid.height;
    energy.forEach((v,j)=>{
      const u=Math.sqrt(v/max);
      ink.fillStyle='rgb('+[20+232*u,35+186*u,61+40*u].map(Math.round).join(',')+')';
      ink.fillRect(j%grid.width,j/grid.width|0,1,1);
    });
    $('sensitivityCount').textContent='Эффективных входов '+fixed(n,1)+' из '+m.W+'.';
    const b=best(base.logits);
    const family=data.filter(z=>z.title===m.title);
    if(m.paired_readout)family.push(data.find(z=>z.id===m.paired_readout));
    $('sameImage').innerHTML=family.length===1?'':'<table><thead><tr><th>Один снимок №'+e.id+'</th><th>Прогноз</th><th>Второй вариант</th><th>Разрыв логитов</th></tr></thead><tbody>'+
      family.map(z=>{
        const scores=z===m?base.logits:evaluate(z,e).logits;
        const [a,b]=range(z.C).sort((a,b)=>scores[b]-scores[a]);
        return '<tr'+(z===m?' class="selectedRow"':'')+'><td>'+labels[z.method]+(m.paired_readout?(z.train_head?' · голова FP32':' · чтение по формуле'):'')+'</td><td class="'+(a===e.y?'positive':'negative')+'">'+z.labels[a]+'</td><td>'+z.labels[b]+'</td><td>'+fixed(scores[a]-scores[b])+'</td></tr>';
      }).join('')+'</tbody></table>';
    $('readout').textContent=!m.paired_readout?'':(m.train_head?'Последняя строка показывает тот же вариант с фиксированным чтением.':'Последняя строка показывает тот же вариант с обучаемой головой.')+' Обе карты собраны заново с одной библиотекой и поддержкой. При фиксированном чтении канал i относится к классу i mod 5, сумма каналов делится на корень из их числа. Смещения нулевые. Обучаются только дискретные решения.';
    $('prediction').innerHTML='<b class="'+(b===e.y?'positive':'negative')+'">'+m.labels[b]+'</b> · метка '+m.labels[e.y];
    draw();
  }
  function overview(){
    const mode=$('highlight').value;
    const id=identity(m,l,i),counts=new Map();
    for(const other of data.filter(o=>o.library===m.library)){
      const hits=other.indices.map((a,y)=>a.reduce((s,_,j)=>s+(identity(other,y,j)===id),0));
      if(hits.some(Boolean)) counts.set(other.title,hits);
    }
    $('repeats').innerHTML=[...counts].map(([task,hits])=>'<div><button data-title="'+tasks.indexOf(task)+'">'+task+'</button> '+
      hits.map((n,j)=>'<button data-hit="'+tasks.indexOf(task)+','+j+'" '+(!n?'disabled':'')+' title="Слой '+(j+1)+'">'+n+'</button>').join('')+'</div>').join('');
    $('repeats').querySelectorAll('button').forEach(b=>b.onclick=()=>{
      const [task,y]=(b.dataset.hit||b.dataset.title).split(',');
      $('task').value=task; selectTask();
      l=y===undefined?counts.get(m.title).findIndex(Boolean):+y;
      i=m.indices[l].findIndex((_,j)=>identity(m,l,j)===id);
      draw();
    });
    const hits=counts.get(m.title);
    $('type').textContent=id+' · '+hits.reduce((s,a)=>s+a,0)+' мест · '+hits.filter(Boolean).length+' из '+m.L+' слоёв';
    const path=mode==='path'?structuralPaths(m,l,i):null;
    $('pathBox').hidden=!path;
    if(path){
      const cols=m.W===64?8:16;
      $('pathBox').innerHTML='<div class="pathGrid" style="--cols:'+cols+'">'+
        range(m.W).map(u=>'<span class="'+(path.inputs.has(u)?'lit':'')+'" title="Вход '+u+'"></span>').join('')+
        '</div><div><b>Через это место могут проходить пути от '+path.inputs.size+' из '+m.W+
        ' входов к '+path.outputs.size+' из '+m.W+' каналов перед головой.</b>'+
        '<p class="caption">Слева выделены ячейки усреднённого входа. Внизу бирюзовые блоки ведут к выбранному месту, фиолетовые получают его выход. Через ненулевые веса доступны '+path.classes+
        ' из '+m.C+' логитов. Путь может дать малый или нулевой вклад из-за насыщения или взаимной компенсации.</p></div>';
    }
    $('tiles').classList.toggle('wide',m.W>64);
    $('tiles').style.setProperty('--cols',m.W>64?64:32);
    $('tiles').innerHTML=m.routes.map((rr,y)=>'<div class="tileRow"><span>'+(y+1)+'</span><div>'+rr.map((r,j)=>{
      const same=identity(m,y,j)===id, changed=r!==m.initial_routes[y][j];
      const color=path?path.marks[y][j]:mode==='bridge'?r>=2?'far':'':mode==='change'?changed?'hot':'':same?'same':'';
      return '<button data-pos="'+y+','+j+'" aria-label="Слой '+(y+1)+', место '+j+'" title="'+identity(m,y,j)+' · '+names[r]+' · '+j+'" class="'+color+(y===l&&j===i?' here':'')+'"></button>';
    }).join('')+'</div></div>').join('');
    $('tiles').querySelectorAll('button').forEach(b=>b.onclick=()=>{
      [l,i]=b.dataset.pos.split(',').map(Number);draw();
    });
  }
  function wiring(){
    const {j,k,r}=ports(m,l,i);
    const width=800, x=n=>20+(width-40)*n/(m.W-1);
    const paths=[],axis=[];
    for(let a=0;a<m.W;a++){
      const p=ports(m,l,a);
      const active=i===a;
      const color=active?'#ffdb66':p.r>=2?'#f38d7b':'#8dbccd';
      const line=(s,t,y,z)=>'<path d="M'+x(s)+' '+y+' C'+x(s)+' '+(y+28)+' '+x(t)+' '+(z-28)+' '+x(t)+' '+z+'"/>';
      paths.push('<g stroke="'+color+'" opacity="'+(active?1:(p.r>=2?.55:.33)*64/m.W)+'" stroke-width="'+(active?3:1)+'">'+
        line(a,a,31,107)+line(p.j,a,31,107)+line(a,a,107,183)+line(a,p.k,107,183)+'</g>');
      for(const y of [31,107,183]){
        const chosen=y===31?(a===i||a===j):y===107?a===i:(a===i||a===k);
        axis.push('<circle cx="'+x(a)+'" cy="'+y+'" r="'+(chosen?5:2.5*64/m.W)+'" fill="'+(chosen?'#ffdb66':'#ebf3f7')+'"/>');
      }
    }
    paths.push(paths.splice(i,1)[0]);
    $('wiring').innerHTML='<svg viewBox="0 0 800 216" role="img" aria-label="Пути выбранного слоя"><g fill="none">'+paths.join('')+'</g>'+axis.join('')+
      '<g fill="white" font-size="13"><text x="18" y="17">Входы · '+i+' и '+j+'</text><text x="18" y="207">Выходы · '+i+' и '+k+'</text></g></svg>';
    $('wiringLabel').textContent='Слой '+(l+1)+' · место '+i+' · '+names[r]+' · было «'+names[m.initial_routes[l][i]]+'»';
  }
  function detail(){
    const a=base.trace[l], site=a.layer[i], {j,k,step}=ports(m,l,i), ids=rows(m,l,i);
    const list=[site.input,site.mid,site.parts], X=[67,330,593];
    let edges='', nodes='', table='';
    for(let s=0;s<3;s++) for(let v=0;v<2;v++){
      const x=X[s],y=60+v*140;
      nodes+='<rect x="'+(x-53)+'" y="'+(y-28)+'" width="106" height="56" rx="9" fill="#eef2f4" stroke="#c1c9d7"/>'+
        '<text x="'+x+'" y="'+(y-6)+'" font-size="13">'+(s===0?'x'+[i,j][v]:s===1?'tanh · '+v:'к узлу '+[i,k][v])+'</text>'+
        '<text x="'+x+'" y="'+(y+15)+'" fill="'+tint(list[s][v])+'">'+fixed(list[s][v])+'</text>';
      if(s===0)continue;
      const row=ids[s-1][v], weights=m.bank[row];
      for(let u=0;u<2;u++){
        const w=weights[u],index=(s-1)*4+v*2+u,x0=X[s-1]+53,y0=60+140*u;
        edges+='<path d="M'+x0+' '+y0+' L'+(x-53)+' '+y+'" stroke="'+tint(w)+'" stroke-width="'+(1+Math.min(6,Math.abs(w)*2))+'"/>';
        const lx=(x0+x-53)*.5, ly=u===v?y-9:y*.72+y0*.28;
        nodes+='<text x="'+(u===v?lx:lx+31)+'" y="'+ly+'" font-size="14" fill="'+tint(w)+'" stroke="#fff" stroke-width="5" paint-order="stroke">'+fixed(w,2)+'</text>';
        table+='<tr><td>'+(s===1?'A':'B')+' · '+u+' → '+v+'</td><td>#'+row+'['+u+']</td><td>'+fixed(w,4)+'</td><td>'+fixed(w*list[s-1][u],4)+'</td><td><button data-edge="'+index+'">Убрать</button></td></tr>';
      }
    }
    $('expanded').innerHTML='<svg viewBox="0 0 660 243" text-anchor="middle" role="img" aria-label="Восемь скалярных весов">'+edges+nodes+'</svg>';
    $('weights').innerHTML=table;
    $('weights').querySelectorAll('button').forEach(b=>b.onclick=()=>{$('drop').value=b.dataset.edge; counterfactual()});
    $('merge').innerHTML=[i,k].map((q,z)=>{
      const other=z? k:(i+m.W-step)%m.W;
      return '<div>Выход '+q+' = tanh('+fixed(site.parts[z])+' + ('+fixed(a.layer[other].parts[1-z])+')) = <b>'+fixed(a.out[q])+'</b> · сосед '+other+'</div>';
    }).join('');
    $('primitive').textContent='A · строки '+ids[0].join(', ')+'   →   tanh   →   B · строки '+ids[1].join(', ');
  }
  function counterfactual(){
    const action=$('drop').value;
    const alt=evaluate(m,e,action,l,i).logits;
    const change=alt[e.y]-base.logits[e.y];
    $('effect').innerHTML='После вмешательства <b>'+m.labels[best(alt)]+'</b> · изменение логита истинного класса <b>'+(change>0?'+':'')+fixed(change,4)+'</b>';
    $('logits').innerHTML=m.labels.map((label,c)=>'<tr><td>'+(c===e.y?'✓ ':'')+label+'</td><td>'+fixed(base.logits[c])+'</td><td>'+fixed(alt[c])+'</td></tr>').join('');
  }
  function impact(){
    const values=impactLayer(m,base,l,e.y);
    const ranked=values.slice().sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta));
    const scale=Math.max(Math.abs(ranked[0].delta),1e-12);
    const changed=values.filter(v=>v.label!==best(base.logits)).length;
    $('sensitivity').innerHTML='<p>Из '+m.W+' отключений прогноз изменили <b>'+changed+'</b>. Самое сильное изменение логита истинного класса даёт место <b>'+ranked[0].slot+'</b>.</p>'+
      '<div class="impactGrid">'+values.map(v=>'<button data-site="'+v.slot+'" style="background:'+tint(v.delta)+';opacity:'+(.36+.64*Math.abs(v.delta)/scale)+'" class="'+(v.slot===i?'selected':'')+'" title="Место '+v.slot+' · '+fixed(v.delta,4)+' · '+m.labels[v.label]+'" aria-label="Место '+v.slot+'"></button>').join('')+'</div>'+
      '<div class="scroll"><table><thead><tr><th>Место</th><th>Конструкция</th><th>Потеря логита</th><th>Новый прогноз</th></tr></thead><tbody>'+
      ranked.slice(0,5).map(v=>'<tr><td><button data-site="'+v.slot+'">'+v.slot+'</button></td><td>'+identity(m,l,v.slot)+'</td><td style="color:'+tint(v.delta)+'">'+fixed(v.delta,4)+'</td><td>'+m.labels[v.label]+'</td></tr>').join('')+'</tbody></table></div>';
    $('sensitivity').querySelectorAll('[data-site]').forEach(b=>b.onclick=()=>{
      i=+b.dataset.site;$('drop').value='site';draw();
    });
  }
  function draw(){
    $('layer').value=l; $('site').value=i;
    overview();wiring();detail();counterfactual();
    if($('impactPanel').open)impact();
  }
  $('impactPanel').ontoggle=()=>{if($('impactPanel').open)impact()};
  $('task').onchange=selectTask; $('method').onchange=selectModel; $('sample').onchange=selectExample;
  $('layer').onchange=()=>{l=+$('layer').value;draw()};
  $('site').onchange=()=>{i=+$('site').value;draw()};
  $('highlight').onchange=overview;
  $('drop').innerHTML+=range(8).map(n=>option(n,(n<4?'A':'B')+' · '+(n%2)+' → '+(n%4>>1))).join('');
  $('drop').onchange=counterfactual;
  selectTask();
}
