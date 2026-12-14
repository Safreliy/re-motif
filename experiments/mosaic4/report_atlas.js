"use strict";
function mountAtlas(data) {
  const el=id=>document.getElementById('a-'+id);
  const maps=data.maps, programs={}, usage={};
  const format=(x,p=4)=>x.toLocaleString('ru-RU',{maximumFractionDigits:p,minimumFractionDigits:p});
  const options=(items)=>items.map(([key,name])=>'<option value="'+key+'">'+name+'</option>').join('');
  const heading=(cols)=>'<thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead>';
  const tr=(cells)=>'<tr>'+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>';
  for(const [id,m] of Object.entries(maps)){
    const p=programs[id]=compileAtlas(data.libraries[m.library],m.graph);
    const index=usage[m.library]??={};
    for(const call of p.calls.values()){
      if(call.id<0)continue;
      (index[call.id]??=[]).push({id,path:call.path.join('.'),layer:call.layer});
    }
  }
  let id=Object.keys(maps)[0], path='', sample=0, ev;
  let entry, program, library, index;
  const tile=()=>Number(el('tile').value);
  function load(id_,dest=''){
    if(id!==id_)sample=0;
    id=id_;
    entry=maps[id];program=programs[id];index=usage[entry.library];
    library=data.libraries[entry.library];
    el('task').value=id;
    el('type').innerHTML=options([['','Вся карта'],...library.lib.map((g,t)=>[t,'T'+t+' · G'+g.gen+' · '+g.n+'→'+(g.act||g.out).length+' · '+(index[t]?.length||0)+' выз.']).reverse()]);
    const info=entry.info;
    el('size').textContent=info.calls+' выз. · '+info.scalars+' скаляров на патч · глубина '+info.depth+' · '+format(info.mac,0)+' MAC/кадр';
    el('gallery').innerHTML=entry.examples.map((e,i)=>'<button data-sample="'+i+'" aria-label="Кадр '+e.index+'" class="'+(e.truth===e.gpu?'hit':'miss')+'"><canvas width="32" height="32"></canvas><span>'+(e.truth===e.gpu?'✓':'×')+'</span></button>').join('');
    el('gallery').querySelectorAll('button').forEach((button,i)=>{
      renderImage(button.querySelector('canvas'),Uint8Array.from(atob(entry.examples[i].rgb),c=>c.charCodeAt(0)));
      button.onclick=()=>{sample=i;updateExample()};
    });
    path=dest;
    updateExample();
  }
  function renderImage(canvas,rgb){
    const context=canvas.getContext('2d'), pixels=context.createImageData(32,32);
    for(let i=0;i<1024;i++)pixels.data.set([rgb[i],rgb[1024+i],rgb[2048+i],255],i*4);
    context.putImageData(pixels,0,0);
  }
  function updateExample(){
    const e=entry.examples[sample],mode=el('color').value;
    ev=evaluateAtlas(program,e,mode,entry.head);
    el('gallery').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===sample)));
    renderImage(el('image'),ev.rgb);
    const name=i=>entry.classes[i],c=ev.top, scores=ev.logits;
    const verdict=c===e.truth?'hit':'miss';
    el('example').innerHTML='<div class="mono">№ '+e.index+' · '+name(e.truth)+'</div><div class="decision '+verdict+'">'+(verdict==='hit'?'✓ ':'× ')+name(c)+'</div>'+
        '<small>RTX на RGB · '+name(e.gpu)+'<br>max |JS − CPU| = '+ev.delta.toExponential(2)+'</small>';
    const max=Math.max(.000001,...scores.map(Math.abs));
    el('pred').innerHTML=scores.map((x,i)=>({x,i})).sort((a,b)=>b.x-a.x).map(({x,i})=>
      '<div class="bar"><span>'+name(i)+'</span><i><b style="width:'+49*Math.abs(x)/max+'%;'+(x<0?'right':'left')+':50%"></b></i><span>'+format(x,3)+'</span></div>').join('');
    const parts=ev.features.map((v,i)=>({i,amount:v*entry.head[i][c]})).sort((a,b)=>Math.abs(b.amount)-Math.abs(a.amount));
    el('head').innerHTML='<p>Класс '+name(c)+'. Номер квадранта и выходного порта, произведение среднего значения на вес. Все '+parts.length+' слагаемых по модулю.</p>'+
      '<div class="scroll"><table>'+heading(['Область','Порт','Вклад'])+'<tbody>'+
      tr(['Смещение','—',format(entry.head.at(-1)[c])])+
      parts.map(({i,amount})=>tr([Math.floor(i/entry.graph.out.length),i%entry.graph.out.length,format(amount)])).join('')+'</tbody></table></div>';
    show(path);
  }
  function show(dest){
    const call=program.calls.get(dest);
    if(!call)throw Error('Unknown call '+dest);
    path=dest;
    const seq=dest?dest.split('.'):[];
    el('type').value=call.id<0?'':String(call.id);
    el('path').innerHTML=['',...seq.map((_,i)=>seq.slice(0,i+1).join('.'))].map(k=>
      '<button data-go="'+k+'">'+(k?'T'+program.calls.get(k).id+' ['+k+']':'Карта '+id)+'</button>').join(' › ');
    el('path').querySelectorAll('button').forEach(b=>b.onclick=()=>show(b.dataset.go));
    describe(call.id);
    draw();
  }
  function describe(type){
    const list=index[type]||[];
    el('use').innerHTML=options(list.length?list.map(({id,path,layer})=>[id+'/'+path,id+' · '+path+' · ур. '+layer]):[['','—']]);
    el('use').disabled=!list.length;
    if(list.length)el('use').value=id+'/'+path;
    if(type<0){
      el('gene').textContent='T — тип, G — поколение. Зелёные блоки раскрываются до дочерних вызовов, светлые — до скаляров.';
      return;
    }
    const g=library.lib[type];
    const parents=g.nodes?g.nodes.map(([t])=>'T'+t).join(' · '):'строки весов '+g.addr.join(', ');
    const nTasks=new Set(list.map(x=>x.id)).size;
    el('gene').innerHTML='<b>T'+type+' · G'+g.gen+'</b> ← '+parents+'<br>'+
      list.length+' выз. × 64 патча · задач '+nTasks+' · исполнений '+list.length*64+' на одном кадре каждой карты.'+
      (list.length?'':' Тип не встретился. Ниже показана корневая карта.');
  }
  function draw(){
    const call=program.calls.get(path),t=tile(),x=t%8,y=t>>3;
    el('box').style.transform='translate('+x*100+'%,'+y*100+'%)';
    el('xy').textContent='('+x+', '+y+')';
    const values=ev.values[t];
    el('svg').innerHTML=atlasDrawing(program,call,values);
    const wires=el('svg').querySelectorAll('path');
    const highlight=i=>wires.forEach(w=>{
      w.classList.toggle('incoming',w.dataset.dst===i);
      w.classList.toggle('outgoing',w.dataset.src===i);
    });
    el('svg').querySelectorAll('.node').forEach(node=>{
      const i=node.dataset.index;
      node.onmouseenter=node.onfocus=()=>highlight(i);
      node.onmouseleave=node.onblur=()=>highlight('');
      node.onclick=()=>{
        if(call.children.length)show(call.children[+i].path.join('.'));
        else el('rows').querySelectorAll('.equation')[+i].scrollIntoView({block:'nearest'});
      };
      node.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();node.onclick()}};
    });
    const label=p=>p<48?'RGB'[p>>4]+'('+(x*4+(p&3))+', '+(y*4+((p&15)>>2))+')':'v'+p;
    const info=ports=>ports.map(p=>label(p)+' = '+format(values[p])).join(' · ');
    if(call.children.length){
      el('rows').innerHTML='<details><summary>Порты текущего графа и значения на патче</summary><p>Входы · '+info(call.input)+'</p><p>Выходы · '+info(call.output)+'</p></details>';
    }else{
      el('rows').innerHTML=call.output.map((p,i)=>{
        const {addr,act}=program.rows[p-48],w=program.w[addr];
        let z=w.at(-1);
        const parts=call.input.map((source,j)=>{
          const a=values[source]*w[j];
          z+=a;
          return tr([label(source),format(values[source]),format(w[j]),format(a)]);
        });
        return '<div class="equation"><b>v'+p+' = '+act+'('+format(z)+') = '+format(values[p])+' · w'+addr+'</b><div class="scroll"><table>'+
          heading(['Источник','Значение','Вес','Вклад'])+'<tbody>'+parts.join('')+
          tr(['Смещение','1','—',format(w.at(-1))])+'</tbody></table></div></div>';
      }).join('');
    }
  }
  el('task').innerHTML=options(Object.entries(maps).map(([key,m])=>[key,(key.startsWith('dag-')?'DAG · '+key.slice(4):'SP · '+key)+' · '+m.name]));
  el('task').onchange=e=>load(e.target.value);
  el('tile').oninput=draw;
  el('color').onchange=updateExample;
  el('image').onclick=e=>{
    const r=e.target.getBoundingClientRect(),axis=n=>Math.max(0,Math.min(7,Math.floor(n*8)));
    el('tile').value=axis((e.clientY-r.top)/r.height)*8+axis((e.clientX-r.left)/r.width);
    draw();
  };
  el('type').onchange=e=>{
    const type=e.target.value;
    if(type==='')return show('');
    const uses=index[type];
    if(!uses){show('');el('type').value=type;describe(+type);return}
    const pick=uses.find(x=>x.id===id)||uses[0];
    if(pick.id===id)show(pick.path); else load(pick.id,pick.path);
  };
  el('use').onchange=e=>{
    const [next,dest]=e.target.value.split('/');
    if(next===id)show(dest);else load(next,dest);
  };
  load(id);
}
