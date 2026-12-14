/* DOM bindings for the offline RGB reader. */
function mosaicReader(payload) {
  const $=id=>document.getElementById(id);
  const {decode,bytes,transform,forward,backward,range,quadrant,dilations,coarse,fine}=MosaicEngine;
  const {trace,ancestry,strongest,strongestPlace}=MosaicPaths;
  const q=x=>x.toFixed(4).replace('.',',').replace('-','−');
  const sign=x=>(x>0?'+':'')+q(x);
  const xy=(p,s=8)=>'('+Math.floor(p/s)+', '+p%s+')';
  const title={local_static:'Локальная база',frequency_modal:'Рост',static_modal:'База',frequency:'Рост',trunk:'Усиленное вложение',local_frequency:'Локальный рост',grow:'Рост',static:'База',local:'Локальная база',local_grow:'Локальный рост'};
  const options=(sel,a)=>{sel.replaceChildren(...a.map(([v,t])=>new Option(t,v)))};
  const button=(where,text,fn,cls='')=>{
    const b=document.createElement('button'); b.className=cls;
    b.textContent=text; b.onclick=fn; where.appendChild(b);
    return b;
  };
  const relative=(e,n)=>[e.offsetX/e.currentTarget.clientWidth,e.offsetY/e.currentTarget.clientHeight]
    .map(v=>Math.min(n-1,Math.max(0,Math.floor(v*n))));
  const heat=(x,scale)=>'rgba('+(x>=0?'0,126,111':'214,70,34')+','+(.06+.94*Math.sqrt(Math.abs(x)/(scale||1)))+')';
  const maps={}, order=Object.keys(payload.tasks);
  const getMap=(key,mode)=>{
    const record=payload.tasks[key].maps[mode];
    if(!maps[record.sha]) maps[record.sha]=decode(payload.banks[record.bank],record.task);
    return maps[record.sha];
  };
  let m, task, sample, record, image, run, back, route, focus=5, cls, example=0, selectedType;
  const name=id=>'T'+m.defs[id].type+'·'+m.defs[id].port;
  const badge=type=>'T'+type;
  function drawInput() {
    const context=$('picture').getContext('2d');
    const sensitivity=$('sens').checked;
    const peak=Math.max(...back.rgb.map(Math.abs));
    context.fillStyle='#f2f5ef';context.fillRect(0,0,512,512);
    for(let p=0;p<1024;p++){
      const x=(p%32)*16,y=(p>>5)*16;
      context.fillStyle=sensitivity?heat(back.rgb[p+1024*(route.px>>10)],peak)
        :'rgb('+[image[p],image[p+1024],image[p+2048]].join(',')+')';
      context.fillRect(x,y,16,16);
    }
    context.lineWidth=1;
    const stride=16*m.step;
    for(let k=stride;k<512;k+=stride){
      context.strokeStyle=k===256?'#ffffffac':'#ffffff3c';
      context.beginPath();context.moveTo(k,0);context.lineTo(k,512);
      context.moveTo(0,k);context.lineTo(512,k);context.stroke();
    }
    const {px,path}=route;
    $('knockoutNote').textContent='Заменить 48 входов патча на средний серый и повторить расчёт.';
    $('knockout').onclick=()=>{
      const changed=Float64Array.from(image);
      const tile=Math.floor(px%1024/128)*8+Math.floor(px%32/4);
      for(let i=0;i<48;i++) changed[MosaicEngine.pixel(tile,i)]=127.5;
      const result=forward(m,changed);
      $('knockoutNote').textContent='Без патча '+xy(tile)+' модель выбирает «'+task.labels[result.pred]+
        '». Изменение логита «'+task.labels[cls]+'» '+sign(result.logits[cls]-run.logits[cls])+'.';
    };
    context.lineWidth=4;context.strokeStyle='#f5fc83';
    context.strokeRect((path[0].p%m.sides[0])*stride+2,Math.floor(path[0].p/m.sides[0])*stride+2,stride-4,stride-4);
    context.strokeStyle='#14253d'; context.strokeRect((px%32)*16,(px%1024>>5)*16,16,16);
    context.strokeStyle='#fff'; context.lineWidth=2;context.strokeRect((px%32)*16+2,(px%1024>>5)*16+2,12,12);
    $('color').value=px>>10;
    const offset=(px>>10)*m.step*m.step+((px%1024>>5)%m.step)*m.step+px%m.step;
    $('pixel').innerHTML='('+((px%1024)>>5)+', '+px%32+') · '+('RGB'[px>>10])+' = '+Number(image[px].toFixed(1))+
      '<br>Вход '+q(run.x[px])+' × '+q(m.patch[m.inputs*path[0].o+offset])+
      '<br>∂логит / ∂вход '+sign(back.rgb[px]);
  }
  function drawFilm(){
    const {path}=route, masks=ancestry(m,path,focus+1);
    $('film').replaceChildren();
    $('resolution').textContent=m.pyramid?'16 × 16 → 8 × 8':'8 × 8 позиций';
    for(let l=0;l<=6;l++){
      const side=m.sides[l], n=m.sizes[l];
      const {o,p}=path[l], a=run.acts[l], g=back.grad[l], begin=o*n;
      const values=range(n,i=>a[begin+i]*g[begin+i]);
      const scale=Math.max(...values.map(Math.abs));
      const cell=document.createElement('div');cell.className='frame'+(l===focus+1?' active':'');
      const label=l===0?'Патч':'L'+l;
      const header=button(cell,label,()=>{focus=Math.max(0,l-1);selectEdge()});
      header.title=l===0?'Начальный отклик':'Показать входы уровня '+l;
      const canvas=document.createElement('canvas');canvas.width=canvas.height=30*side;
      const ctx=canvas.getContext('2d');
      for(let i=0;i<n;i++){
        const x=i%side*30, y=Math.floor(i/side)*30;
        ctx.fillStyle=heat(values[i],scale);
        ctx.fillRect(x+1,y+1,28,28);
        if(l<=focus && masks[l][begin+i]){
          ctx.fillStyle='#233253';ctx.fillRect(x+4,y+4,5,5);
        }
        if(i===p){
          ctx.strokeStyle='#192433';ctx.lineWidth=5;ctx.strokeRect(x+3,y+3,24,24);
          ctx.strokeStyle='#f5fc83';ctx.lineWidth=3;ctx.strokeRect(x+6,y+6,18,18);
        }
      }
      canvas.onclick=e=>{
        const [x,y]=relative(e,side);
        if(l===0) return fromPixel((route.px>>10)*1024+(m.step*y+m.step/2)*32+m.step*x+m.step/2);
        fromNode({level:l-1,o,p:y*side+x});
      };
      canvas.title='Выберите позицию, канал '+o;
      cell.appendChild(canvas);
      const info=document.createElement('div');info.innerHTML='к'+o+' · '+xy(p,side)+'<br>'+q(a[begin+p]);
      cell.appendChild(info);
      $('film').appendChild(cell);
    }
    const last=path[6], quadrantId=quadrant(last.p);
    const pooled=document.createElement("div"); pooled.className="frame";
    pooled.innerHTML='<div class="poolTitle">Среднее</div>';
    const tile=document.createElement('div'); tile.className='poolTile';
    const feature=last.o*4, values=run.readout.slice(feature,feature+4);
    const prod=values.map((v,i)=>v*m.head[cls*4*m.w+feature+i]);
    for(let i=0;i<4;i++){
      const el=document.createElement('span');tile.appendChild(el);
      el.style.background=heat(prod[i],Math.max(...prod.map(Math.abs)));
      if(i===quadrantId) el.className='selected';
      el.title='Среднее '+q(values[i])+' × вес '+q(m.head[cls*4*m.w+feature+i]);
    }
    const desc=document.createElement('div');
    desc.innerHTML='к'+last.o+' · Q'+(quadrantId+1)+'<br>'+q(values[quadrantId]);
    pooled.append(tile,desc);$('film').appendChild(pooled);
    const ribbon=$('ribbon');ribbon.replaceChildren();
    function point(top,bottom,level){
      const node=document.createElement(level===undefined?'div':'button');
      const body=document.createElement('span');body.textContent=bottom;
      const head=document.createElement('b');head.textContent=top;
      if(level!==undefined){
        if(level===focus) node.className='active';
        node.onclick=()=>{focus=level;selectEdge()};
      }
      node.append(head,body);ribbon.appendChild(node);
    }
    point('RGB · '+'RGB'[route.px>>10],q(run.x[route.px]));
    point('Патч '+m.step+'×'+m.step,'к'+path[0].o);
    route.edge.forEach((e,l)=>{
      if(m.pyramid && l===2) point('Среднее 2×2',q(run.incoming[2][e.j*64+coarse(path[2].p)]));
      point('L'+(l+1)+' · '+name(e.id),sign(e.a),l);
    });
    point('Среднее','Q'+(quadrantId+1)+' × '+q(m.head[cls*4*m.w+feature+quadrantId]));
    point('Логит',q(run.logits[cls]));
    const count=range(m.sizes[0],p=>range(m.w,o=>masks[0][o*m.sizes[0]+p]).some(Boolean)).filter(Boolean).length;
    $('pathNote').textContent='Для выбранного узла L'+(focus+1)+' достижимо '+count+' из '+m.sizes[0]+' патчей по всем каналам. На сетках отмечены предки в показанном канале. Под каждой сеткой — канал, позиция и значение.';
  }
  function scores(){
    const ok=sample.truth===run.pred;
    $('result').textContent=ok?'Верно':'Ошибка';
    $('result').className=ok?'pos':'neg';
    $('scores').replaceChildren();
    const scale=Math.max(...run.logits.map(Math.abs));
    for(const i of range(m.classes).sort((a,b)=>run.logits[b]-run.logits[a])){
      const line=button($('scores'),'',()=>{cls=i;changeClass()},cls===i?'chosen':'');
      const v=run.logits[i], color=v<0?'#db6a4d':'#168477';
      line.innerHTML='<span>'+task.labels[i]+(sample.truth===i?' ✓':'')+'</span><b>'+q(v)+'</b>'+
        '<i style="background:'+color+';width:'+(100*Math.abs(v)/(scale||1))+'%"></i>';
    }
    const winner=run.pred;
    const other=ok?range(m.classes).filter(i=>i!==winner).sort((a,b)=>run.logits[b]-run.logits[a])[0]:sample.truth;
    const gap=run.logits[winner]-run.logits[other];
    const delta=[0,0,0,0];
    run.readout.forEach((v,i)=>{delta[i%4]+=v*(m.head[winner*4*m.w+i]-m.head[other*4*m.w+i])});
    const area=['верхней левой','верхней правой','нижней левой','нижней правой'];
    const top=delta.indexOf(Math.max(...delta));
    const effect=delta[top]>0?'Самое большое слагаемое в пользу победителя даёт чтение из '+area[top]+' четверти ('+sign(delta[top])+').':
      'Ни одна четверть не дала положительной разницы. Выбор определил сдвиг головы.';
    $('decisionHeading').textContent=ok?'Верный ответ «'+task.labels[winner]+'»':'Вместо «'+task.labels[other]+'» выбрано «'+task.labels[winner]+'»';
    $('decisionNote').textContent='Отрыв от '+(ok?'ближайшего класса «'+task.labels[other]+'»':'истинного класса')+
      ' равен '+q(gap)+'. '+effect+' Разница сдвигов '+sign(m.bias[winner]-m.bias[other])+'. '+
      (m.spatial?'В этих признаках уже смешаны разные области исходного изображения.':'В этой ветви каждый патч обработан отдельно.');
    const sum=[0,0,0,0];
    run.readout.forEach((v,i)=>{sum[i%4]+=v*m.head[cls*4*m.w+i]});
    $('pooling').innerHTML='Четверти · '+task.labels[cls]+'<div class="quads">'+sum.map(x=>'<span class="'+(x>=0?'pos':'neg')+'">'+sign(x)+'</span>').join('')+
      '</div>Сдвиг '+sign(m.bias[cls])+'<br>Итог '+q(run.logits[cls]);
  }
  function showEdge(){
    const {path,edge}=route, l=focus;
    const {o,p}=path[l+1], {id,j,k,a}=edge[l], d=dilations[l], f=m.defs[id];
    const n=m.sizes[l+1], side=m.sides[l+1], kernel=m.coeff(id,l);
    const from=m.pyramid&&l===2?coarse(path[l].p):path[l].p, src=j*n+from, dst=o*n+p;
    const v=run.incoming[l][src], w=m.mix[(l*m.w+o)*m.w+j], bn=m.bn[l+1];
    $('routeLabel').textContent='L'+(l+1)+' · шаг '+d+' · '+name(id);
    $('stencil').replaceChildren();
    for(let i=0;i<9;i++){
      const pos=m.move(l,p,i), weight=kernel[i];
      const b=button($('stencil'),pos<0?'вне':q(weight),
        ()=>fromNode({level:l,o,p,k:i,g:Math.floor(4*j/m.w)}),i===k?'pick':'');
      b.disabled=pos<0||!weight;
      b.title=pos<0?'За границей':xy(pos,side)+' · коэффициент '+weight.toFixed(8);
      if(!b.disabled && i!==k) b.style.background=heat(weight,1).replace(/,[.0-9]+\)$/,',0.16)');
    }
    $('routeMath').innerHTML='к'+j+' '+xy(from,side)+' → к'+o+' '+xy(p,side)+'<br>Вход '+q(v)+
      '<br>Трафарет × вес канала<br>'+q(kernel[k])+' × '+q(w)+' = '+q(a)+
      '<br>Слагаемое до BN '+sign(a*v)+'<br>После масштаба BN '+sign(bn.a[o]*a*v);
    const slope=MosaicEngine.channelDerivative(m,run,back,l,o,j);
    const local=back.delta[l+1][dst]*bn.a[o]*kernel[k]*v;
    const precise=x=>x.toPrecision(5).replace('.',',').replace('-','−');
    const panel=$('weightMath');
    panel.dataset.slope=String(slope);
    panel.innerHTML='<b>Влияние веса канала на логит «'+task.labels[cls]+'»</b><br>'+
      '∂логит / ∂вес = '+precise(slope)+' по всем смещениям и позициям. '+
      'Слагаемое выбранного ребра '+precise(local)+'. '+
      'Оценка изменения логита при увеличении веса на 0,001 равна '+precise(slope*.001)+
      '. Это локальная производная при фиксированной карте.';
    const residual=run.incoming[l][dst], z=run.pre[l+1][dst], skip=m.skip&&l===5?run.skipInput[dst]:0;
    $('nodeMath').innerHTML='Весь узел · SiLU('+q(residual)+' '+sign(z-residual-skip)+(skip?' '+sign(skip):'')+
      ') = <b>'+q(run.acts[l+1][dst])+'</b><br><span class="small">Остаточная связь плюс сумма входов после нормализации'+(skip?' и пропуск от патча':'')+'. В сетке слева можно выбрать другое смещение.</span>';
    if(m.pyramid&&l===2){
      const values=fine(from).map(r=>q(run.acts[2][j*256+r]));
      $('nodeMath').innerHTML+='<br>Сетка 16 × 16 → 8 × 8. Среднее из '+values.join(' / ')+' равно '+q(v)+'.';
    }
    const html=node=>{
      const x=m.defs[node];
      return '<li><button data-type="'+x.type+'">'+name(node)+'</button> '+(node<16 ?
        x.support.length+' входов' : '<ul>'+x.branches.map(b=>'<li>× '+q(b.gain)+' · порты '+b.bind.join('')+
        '<ul>'+html(b.child)+'</ul></li>').join('')+'</ul>')+'</li>';
    };
    $('typeTitle').textContent=name(id);
    $('lineage').innerHTML='<ul>'+html(id)+'</ul>';
    $('lineage').querySelectorAll('button').forEach(b=>b.onclick=()=>{
      selectedType=Number(b.dataset.type);drawReuse();
    });
    $('lineageHint').textContent=id<16?'Базовый порт. Нажатие на тип выделяет все прямые и вложенные вызовы.':
      'T — тип, после точки — порт. Привязки адресов 0…8 идут слева направо и сверху вниз. Нормируется выход всей композиции.';
  }
  function drawReuse(){
    const type=selectedType, width=m.w;
    $('port').value=type;
    $('tiles').textContent=m.pyramid?'на 256 позициях на L1–L2 и на 64 позициях на L3–L6':'на 64 позициях';
    $('lineage').querySelectorAll('button').forEach(b=>b.classList.toggle('marked',Number(b.dataset.type)===type));
    $('routeMap').replaceChildren();
    const uses=m.defs.map(d=>d.origins.filter(i=>m.defs[i].type===type).length);
    const direct=m.defs.map(d=>d.type===type);
    let n=0, nested=0, active=0;
    for(let l=0;l<6;l++){
      let count=0;
      const line=document.createElement('div');
      const caption=document.createElement('span');
      caption.textContent='L'+(l+1)+' · ×'+dilations[l];
      line.appendChild(caption);
      const canvas=document.createElement('canvas');
      const stride=Math.max(6,Math.ceil(1024/width));
      canvas.width=width*stride;canvas.height=64;
      const ctx=canvas.getContext('2d');
      for(let o=0;o<width;o++) for(let g=0;g<4;g++){
        const id=m.ids[(l*width+o)*4+g];
        const selected=l===focus && o===route.path[l+1].o && g===Math.floor(route.edge[l].j*4/width);
        if(direct[id]) n++;
        else nested+=uses[id];
        count+=uses[id];
        ctx.fillStyle=direct[id]?'#008574':uses[id]?'#965eb4':'#dae2df';
        ctx.fillRect(o*stride,g*16,stride-1,14);
        if(selected){
          ctx.strokeStyle='#182539';ctx.lineWidth=4;
          ctx.strokeRect(o*stride+1,g*16+1,stride-2,12);
          ctx.strokeStyle='#eff580';ctx.lineWidth=2;
          ctx.strokeRect(o*stride+2,g*16+2,stride-4,10);
        }
      }
      const locate=e=>[Math.min(width-1,Math.floor(e.offsetX/canvas.clientWidth*width)),Math.min(3,Math.floor(e.offsetY/canvas.clientHeight*4))];
      canvas.onmousemove=e=>{
        const [o,g]=locate(e);
        canvas.title='L'+(l+1)+' · канал '+o+' · группа '+g+' · '+name(m.ids[(l*width+o)*4+g]);
      };
      canvas.onclick=e=>{
        const [o,g]=locate(e), p=strongestPlace(m,run,back,l,o,g);
        if(p>=0) fromNode({level:l,o,p,g});
      };
      const num=document.createElement('span');num.textContent=count;
      line.append(canvas,num);$('routeMap').appendChild(line);
      if(count) active++;
    }
    $('reuseCounts').textContent=badge(type)+' · прямых '+n+' · вложенных '+nested+' · уровней '+active+' из 6';
    $('reuseText').textContent='Столбцы — '+width+' выходных каналов. Строки внутри полосы — четыре группы входов. Выберите ячейку, чтобы увидеть соответствующую связь. Один и тот же набор весов используется на всех позициях. Внизу показаны суммы вызовов в картах с тем же банком.';
    $('otherTasks').replaceChildren();
    for(const key of order){
      const mode=$('method').value, other=payload.tasks[key].maps[mode];
      if(other.bank!==record.bank) continue;
      const total=getMap(key,mode).ids.reduce((s,id)=>s+uses[id],0);
      const b=button($('otherTasks'),key+' · '+total,()=>{
        $('case').value=key;example=0;load();
        selectedType=type;
        drawReuse();
      },key===$('case').value?'marked':'');
      b.title=payload.tasks[key].title;
    }
  }
  function selectEdge(){
    selectedType=m.defs[route.edge[focus].id].type;
    drawInput();drawFilm();showEdge();drawReuse();
  }
  function fromPixel(px){
    const next=trace(m,run,back,{px});
    if(next){route=next;selectEdge()}
  }
  function fromNode(spec){
    const next=trace(m,run,back,spec);
    if(next){route=next;focus=spec.level;selectEdge()}
  }
  function changeClass(){
    back=backward(m,run,cls);
    scores();
    const px=strongest(range(3072),i=>back.rgb[i]*run.x[i]);
    fromPixel(px);
  }
  function load(){
    const key=$('case').value, mode=$('method').value;
    task=payload.tasks[key];record=task.maps[mode];sample=task.examples[example];
    m=getMap(key,mode);
    const types=[...new Set(m.defs.map(d=>d.type))];
    options($('port'),types.map(t=>[t,badge(t)+(t<16?' · база':' · составной')]));
    image=transform(bytes(sample.rgb),$('variant').value,payload.orders);
    run=forward(m,image);
    $('samples').replaceChildren();
    task.examples.forEach((s,i)=>{
      const b=button($('samples'),'',()=>{example=i;load()},i===example?'active':'');
      const can=document.createElement('canvas');
      can.width=can.height=32;
      const ctx=can.getContext('2d'), data=ctx.createImageData(32,32), rgb=bytes(s.rgb);
      for(let j=0;j<1024;j++) data.data.set([rgb[j],rgb[j+1024],rgb[j+2048],255],4*j);
      ctx.putImageData(data,0,0);
      const copy=document.createElement('span');
      copy.innerHTML='<b>'+task.labels[s.truth]+'</b><br>№ '+s.id;
      b.append(can,copy);
    });
    cls=run.pred;
    $('traceMeta').textContent='Банк '+record.bank+' · карта '+record.sha+' · '+record.raw+
      ' · исходный прогноз RTX для № '+sample.id+' — '+task.labels[record.gpu[example]]+'.';
    changeClass();
  }
  $('traceIntro').textContent=(payload.split==='validation'?'Проверочные примеры из train':'Примеры из официального теста')+
    ', K100, банк 0, поддержка 0. Выберите фотографию или измените её. Модель пересчитает решение прямо на странице. Галочка у класса отмечает верную метку.';
  options($('case'),order.map(key=>[key,payload.tasks[key].title]));
  options($('method'),payload.methods.map(key=>[key,title[key]||key]));
  $('case').onchange=()=>{example=0;load()};
  $('method').onchange=$('variant').onchange=()=>load();
  $('color').onchange=()=>fromPixel(1024*Number($('color').value)+route.px%1024);
  $('sens').onchange=drawInput;
  $('port').onchange=()=>{selectedType=Number($('port').value);drawReuse()};
  $('picture').onclick=e=>{const [x,y]=relative(e,32);fromPixel(1024*(route.px>>10)+32*y+x)};
  $('picture').onkeydown=e=>{
    const move={ArrowUp:-32,ArrowDown:32,ArrowLeft:-1,ArrowRight:1}[e.key];
    if(!move) return;
    e.preventDefault();
    const p=route.px%1024;
    if((move===-1&&p%32===0)||(move===1&&p%32===31)||p+move<0||p+move>=1024) return;
    fromPixel(route.px+move);
  };
  $('traceReset').onclick=()=>{
    $('method').selectedIndex=$('variant').selectedIndex=$('case').selectedIndex=example=0;
    $('sens').checked=false; focus=5; load();
  };
  if(payload.tasks.c10all?.maps.local_frequency && payload.tasks.c10all.examples[0].id===21){
    $('mixExample').hidden=false;
    $('showMix').onclick=()=>{
      $('case').value='c10all'; $('method').value='local_frequency'; $('variant').value='base';
      example=0; focus=0; $('sens').checked=false; load();
      fromNode({level:0,o:6,p:strongestPlace(m,run,back,0,6,0),g:0});
      $('weightMath').scrollIntoView({block:'center'});
    };
  }
  for(const jump of document.querySelectorAll('.exampleJump')) jump.onclick=()=>{
    $('case').value=jump.dataset.task;
    $('method').selectedIndex=$('variant').selectedIndex=0;
    example=+jump.dataset.example;
    focus=5; $('sens').checked=false; load();
    $('trace').scrollIntoView({block:'start'});
  };
  load();
  return {load, get state(){return {m,run,route,cls,back,focus,selectedType}}};
}
