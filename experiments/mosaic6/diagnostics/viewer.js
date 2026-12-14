/* Interactive decomposition. Every number on a route is derived from the
   selected model, sample, task-specific head, and optional intervention. */
const precise=x=>Number.isFinite(x)?(x===0?"0":Number(x.toPrecision(5)).toString().replace(".",",").replaceAll("-","−")):"—";
function raster(canvas,data,n,focus=-1,scale=1,isRGB=false) {
  const side=Math.max(1,Math.floor(256/n));
  canvas.width=canvas.height=side*n;
  const c=canvas.getContext("2d");
  const color=(i)=>{
    if(isRGB)return [0,1,2].map(k=>Math.round(127.5*(data[k*n*n+i]+1)));
    const t=Math.min(1,Math.abs(data[i])/scale), end=data[i]<0?[167,57,27]:[0,93,92];
    return end.map((z,j)=>Math.round((1-t)*[243,241,232][j]+t*z));
  };
  for(let i=0;i<n*n;i++){
    c.fillStyle="rgb("+color(i).join(",")+")";
    c.fillRect(i%n*side,Math.floor(i/n)*side,side,side);
  }
  if(focus>=0){
    const x=focus%n*side,y=Math.floor(focus/n)*side;
    for(const [stroke,width] of [["#162332",6],["#f7df54",3]]){
      c.strokeStyle=stroke;c.lineWidth=width;
      c.strokeRect(x+1,y+1,side-2,side-2);
    }
  }
}
function coverArt(trace) {
  const m=MosaicVI.decode(trace.model), x=MosaicVI.normalize(trace.samples[0].rgb), f=MosaicVI.forward(m,trace.task,x);
  const s=f.slots[trace.focus.index],a=f.layers[s.l],h=s.g*m.G*a.S;
  put("coverArt",`<canvas id="art" width="1000" height="720" aria-label="Изображение и отклик трёх последовательных этапов"></canvas>
  <p>${esc(trace.task)} №${trace.samples[0].id} · L${s.l+1} · группа ${s.g} · первый канал</p>`);
  const ctx=$("art").getContext("2d");
  ctx.imageSmoothingEnabled=false;
  const block=(arr,n,x,y,width,label,rgb=false)=>{
    const tmp=document.createElement("canvas");
    const norm=Math.max(.00001, ...Array.from(arr,Math.abs));
    raster(tmp,arr,n,-1,norm,rgb);
    ctx.fillStyle="#254651";ctx.fillRect(x-9,y-9,width+18,width+18);
    ctx.drawImage(tmp,x,y,width,width);
    ctx.fillStyle="#e2eeed";ctx.font="25px monospace";ctx.fillText(label,x,y+width+46);
  };
  function arrow(x,y,x2,y2){
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x2,y2);ctx.strokeStyle="#8fcabc";ctx.lineWidth=4;ctx.stroke();
    const t=Math.atan2(y2-y,x2-x);
    ctx.save();ctx.translate(x2,y2);ctx.rotate(t);ctx.fillStyle="#8fcabc";ctx.beginPath();
    ctx.moveTo(0,0);ctx.lineTo(-19,-11);ctx.lineTo(-19,11);ctx.fill();ctx.restore();
  }
  ctx.strokeStyle="#48717b";ctx.lineWidth=2;ctx.beginPath();ctx.roundRect(312,20,664,654,26);ctx.stroke();
  ctx.strokeStyle="#74b2aa";ctx.beginPath();ctx.roundRect(338,100,300,550,16);ctx.stroke();
  ctx.font="bold 28px monospace";ctx.fillStyle="#98e4cb";ctx.fillText("Q"+s.q+"   /   вложенный вызов",350,71);
  ctx.fillText("P"+s.p,367,145);
  block(x,32,18,246,204,"32×32 RGB",true);
  block(a.a.slice(h,h+a.S),s.side,386,180,168,"A · K"+s.a);
  block(a.p.slice(h,h+a.S),s.side,386,410,168,"P · K"+s.b);
  block(a.q.slice(h,h+a.S),s.side,705,266,212,"Q · K"+s.c);
  arrow(244,323,370,277);arrow(585,301,585,438);arrow(652,458,689,419);
  ctx.fillStyle="#a7c7ca";ctx.font="28px monospace";ctx.fillText("φ",598,391);
  ctx.fillText("φ",658,410);
}
const reader={
  index:0,sample:0,slot:0,port:"a",coefficient:0,row:3,column:3,cls:0,off:-1,
  load(index,sample=0) {
    const trace=DATA.traces[index];
    this.index=index;this.sample=sample;this.trace=trace;this.image=trace.samples[sample];
    this.m=MosaicVI.decode(trace.model);
    this.x=MosaicVI.normalize(this.image.rgb);
    this.base=MosaicVI.forward(this.m,trace.task,this.x);
    this.cls=this.base.pred;
    this.slot=trace.focus.index;this.coefficient=this.image.weight_index;
    this.port="a";this.off=-1;this.cache=null;
    this.center();
    const labels=DATA.names[trace.task].labels;
    put("viewer",`<div class="box"><div class="controls">
      ${choices("exampleTask","Снимок модели",DATA.traces.map((r,i)=>[i,r.label]),index)}
      ${choices("exampleImage","Пример",trace.samples.map((r,i)=>[i,"№"+r.id+" · "+labels[r.truth]+(r.truth===r.cls?" · верно":" · ошибка")]),sample)}
      <button id="resetTrace">Сбросить выбор</button></div>
      <div id="prediction"></div>
      </div>
      <h3>Один путь внутри программы</h3>
      <div id="routeControls"></div><div id="program"></div><div id="routeSteps"></div>
      <h3>Один вес во всех местах вызова</h3>
      <div id="weight"></div>
      <h3>Откуда взялся этот блок</h3><div id="family"></div>
      <details><summary>Как прочитать расчёт</summary>
      <p>Отсчёт координат, каналов и групп начинается с нуля, уровней — с единицы. Каждое ядро K — общий тензор G × G × 3 × 3. Активации между вызовами действуют до внешнего слияния. Режим BN фиксирован. Изменения прогноза при отключении рассчитываются заново для той же карты и головы.</p>
      <p>В таблице пути показан один из многих маршрутов с ненулевой структурной связью. До и после выбранного уровня берём явные пропуски, внутри него проходим три свёртки. На выбранном ребре используем указанный вес. В соседних свёртках выбираем наиболее сильный по модулю центральный коэффициент для связанного канала. При переходе через усреднение показываем один вход. Эта ветвь не обязана определять решение целиком.</p>
      <p>Значения включают и другие слагаемые. Локальные множители производной по одному пути перемножаются, а по разным путям складываются. Полная производная вычислена обратным проходом, по всем пространственным позициям и повторным ссылкам. Нулевое дополнение за границей не даёт вклада в производную веса. Направление локальной производной не предсказывает эффект крупного вмешательства.</p>
      <p>В браузере веса берутся из архива без потерь, арифметика использует 64 бита. Последние разряды могут отличаться от расчёта на RTX в 32 битах.</p>
      <p class="mono">MVI1 · ${trace.model.sha256}</p></details>`);
    change("exampleTask",i=>this.load(+i));
    change("exampleImage",i=>this.load(index,+i));
    $("resetTrace").onclick=()=>this.load(index,sample);
    this.refresh();
  },
  center(){
    const side=this.base.slots[this.slot].side;
    this.row=this.column=Math.floor(side/2);
  },
  bound(){
    const k=this.coefficient%9, n=this.base.slots[this.slot].side;
    const clamp=(i,d)=>Math.max(0,-d,Math.min(n-1,n-1-d,i));
    this.column=clamp(this.column,k%3-1);
    this.row=clamp(this.row,Math.floor(k/3)-1);
  },
  refresh(){
    this.bound();
    const {m,base,slot,coefficient,cls,row,column,off,port,x,trace}=this;
    const s=base.slots[slot], kernel=s[port];
    if(off<0)this.run=base;
    else {
      if(this.cache?.disable!==off)this.cache=MosaicVI.forward(m,trace.task,x,off);
      this.run=this.cache;
    }
    const run=this.run;
    this.back=MosaicVI.backward(m,run,cls,kernel,coefficient);
    this.path=traceRoute(m,run,this.back,slot,port,coefficient,row,column,cls);
    this.drawResults();
    this.drawRoute(s);
    this.drawWeight(s);
    this.drawFamily(s);
  },
  drawResults(){
    const {image,run,base,trace,path,cls,off,x}=this, labels=DATA.names[trace.task].labels;
    const bars=join(labels,(label,i)=>{
      const v=run.logits[i],b=base.logits[i];
      const max=Math.max(...Array.from(base.logits,Math.abs),...Array.from(run.logits,Math.abs),.001);
      const rect=(z,color)=>`<i style="left:${50+Math.min(0,z)*50/max}%;width:${Math.abs(z)*50/max}%;background:${color}"></i>`;
      return `<button class="logit" data-cls="${i}" aria-pressed="${cls===i}">
        <span>${esc(label)}${run.pred===i?" ✓":""}</span>
        <span class="track">${rect(b,"#bfc9c9")}${rect(v,"#198d7c")}</span>
        <span>${fmt(b,3)}</span><span>${fmt(v,3)}</span></button>`;
    });
    put("prediction",`<div class="prediction">
    <div><canvas id="rgb" class="rgb" aria-label="RGB с отмеченным пикселем"></canvas>
    <p class="small">Истина · <b>${esc(labels[image.truth])}</b><br>Ответ · <b>${esc(labels[run.pred])}</b></p></div>
    <div class="scores"><h4>Логиты · выберите класс для производной</h4>
    <div class="logit head"><span>Класс</span><span></span><span>Исходно</span><span>Сейчас</span></div>
    ${bars}${note("Галочка отмечает максимальный логит. Красным и зелёным на картах ниже показаны отрицательные и положительные значения.")}</div></div>
    <div class="notice"><b>${off<0?"Показана исходная модель":"Тождественное отображение в "+this.m.defs[off].kind+off}</b> · логит «${esc(labels[cls])}» ${fmt(base.logits[cls],4)} → ${fmt(run.logits[cls],4)} · Δ ${signed(run.logits[cls]-base.logits[cls],4)}</div>`);
    raster($("rgb"),x,32,path.px%1024,1,true);
    for(const b of document.querySelectorAll(".scores button")) b.onclick=()=>{this.cls=+b.dataset.cls;this.refresh()};
  },
  drawRoute(s){
    const {m,run,base,slot,port,path,off,row,column}=this;
    const {G,groups}=m, a=run.layers[s.l], b=base.layers[s.l];
    const mode=m.inner, bypass=id=>id===off||mode==="identity"||mode===(m.defs[id].kind==="P"?"silu_q":"silu_p");
    const title=id=>bypass(id)?"id":mode==="relu"?"ReLU":mode==="gate"?"затвор":"SiLU";
    const levels=rng(m.L,i=>[i,"L"+(i+1)+" · "+m.side(i)+"×"+m.side(i)]);
    const sg=rng(groups,g=>[g,"№"+g+" · Q"+run.slots[s.l*groups+g].q]);
    const calls=["a","b","c"].map(k=>[k,k.toUpperCase()+" · K"+s[k]]);
    const intervention=[[-1,"Исходно"],[s.p,"Без φ в P"+s.p],[s.q,"Без φ в Q"+s.q]];
    if(off!==-1 && off!==s.p && off!==s.q)intervention.push([off,"Без φ в "+m.defs[off].kind+off]);
    put("routeControls",`<div class="controls">${choices("level","Уровень",levels,s.l)}
      ${choices("group","Группа и тип",sg,s.g)}${choices("port","Общий фильтр",calls,port)}
      ${choices("intervention","Все вызовы выбранного типа",intervention,off)}</div>`);
    const jump=i=>{this.slot=i;this.off=-1;this.center();this.refresh()};
    change("level",v=>jump(+v*groups+s.g));change("group",v=>jump(s.l*groups+(+v)));
    change("port",v=>{this.port=v;this.refresh()});change("intervention",v=>{this.off=+v;this.refresh()});
    const maps=[["x","Вход x",0],["a","A · K"+s.a,1],["u",title(s.p)+"(A)",1],
                ["p","P"+s.p+" · K"+s.b,2],["v",title(s.q)+"(P)",2],["q","Q"+s.q+" · K"+s.c,3]];
    const fields=maps.map(([key,label,i])=>{
      const [r,c]=path.at(i),ch=path.ch(i),ix=r*a.n+c;
      const extract=z=>z[key].subarray(ch*a.S,(ch+1)*a.S);
      return {key,label,r,c,ch,ix,array:extract(a),original:extract(b)};
    });
    const extent=Math.max(.0001,...fields.flatMap(f=>Array.from(f.array,Math.abs)),...fields.flatMap(f=>Array.from(f.original,Math.abs)));
    put("program",`<div class="box">
      <div class="formula">
       <span>P${s.p}(x) = ${fmt(m.scale,3)} · (${fmt(m.skip,2)}x + K${s.b}(${title(s.p)}(K${s.a}(x))))</span>
       <span>Q${s.q}(x) = ${fmt(m.scale,3)} · (${fmt(m.skip,2)}x + K${s.c}(${title(s.q)}(P${s.p}(x))))</span>
      </div>
      <div class="film">${join(fields,f=>`<div>
        <b>${esc(f.label)}</b><canvas id="map-${f.key}" aria-label="${esc(f.label)}, канал ${f.ch}"></canvas>
        <span class="mono">${fmt(f.array[f.ix],4)}</span>
        <span class="small">канал ${f.ch}<br>(${f.r}, ${f.c})</span>
        ${off<0?"":`<span class="small">Δ ${signed(f.array[f.ix]-f.original[f.ix],4)}</span>`}</div>`)}</div>
      <div class="between"><span class="small">Цветовая шкала общая · ±${fmt(extent,2)}. Нажмите на последнюю карту, чтобы сменить координаты.</span>
        <div class="controls">${choices("row","Строка",rng(a.n,i=>[i,i]),row)}
        ${choices("col","Столбец",rng(a.n,i=>[i,i]),column)}</div></div>
      </div>`);
    for (const f of fields) raster($("map-"+f.key),f.array,a.n,f.ix,extent);
    const move=(r,c)=>{this.row=r;this.column=c;this.refresh()};
    change("row",v=>move(+v,column));change("col",v=>move(row,+v));
    $("map-q").onclick=e=>{
      const rect=e.target.getBoundingClientRect();
      move(Math.floor((e.clientY-rect.top)/rect.height*a.n),Math.floor((e.clientX-rect.left)/rect.width*a.n));
    };
    const contributions=path.contributions.map((v,i)=>[`Ячейка ${i}${path.cell===i?" · путь":""}`,signed(v,5)]);
    contributions.push(["Сдвиг головы",signed(path.bias,5)],["Логит",signed(run.logits[this.cls],5)]);
    const prev=$("routeSteps").querySelector("details")?.open;
    put("routeSteps",`<div class="columns"><div>
       <h4>Выбранная связь</h4>
       <p>Фильтр K${s[port]} получает ${precise(path.selectedValue)}. После умножения на общий вес ${precise(path.selectedWeight)} в сумму до нормировки входит <b>${precise(path.local)}</b>.</p>
       <p>Выделен канал ${"RGB"[Math.floor(path.px/1024)]} исходного пикселя (${Math.floor(path.px/32)%32}, ${path.px%32}). Производная логита по нормированному каналу через этот маршрут равна ${precise(path.sensitivity)}, по всем маршрутам — <b>${precise(this.back.rgb[path.px])}</b>.</p>
       ${note("Координаты указаны как (строка, столбец). Позиции у края с нулевым дополнением сдвигаются к ближайшей допустимой связи.")}</div>
       <div><h4>Сумма вкладов в логит</h4>${table(["Пространство","Вклад всех каналов"],contributions)}</div></div>
       ${details("Проследить весь путь от пикселя до логита",table(["Этап","Канал","Позиция","Значение","Множитель производной"],path.steps.map(t=>
          [(t.mark?"◆ ":"")+t.name,t.c,t.y===null?"—":t.y+", "+t.x,precise(t.value),precise(t.factor)]))+
         note("◆ Выбранное ребро. Указанные множители относятся к одному пути и не включают производные по параллельным ветвям."))}`);
    $("routeSteps").querySelector("details").open=!!prev;
  },
  drawWeight(s){
    const {m,path,port,coefficient,run,back,slot}=this, {G}=m;
    const kernel=s[port], inputs=rng(G,i=>[i,"j"+i]), outputs=rng(G,i=>[i,"o"+i]);
    const taps=(o,j,i)=>(o*G+j)*9+i;
    const values=rng(9,i=>m.state.bank[kernel*m.stride+taps(path.output,path.input,i)]);
    const max=Math.max(.00001,...values.map(Math.abs));
    const edge=back.uses.find(u=>u.slot===slot&&u.port===port);
    const count=back.uses.reduce((a,e)=>a+e.positions,0);
    put("weight",`<div class="columns"><div class="box">
      <div class="controls"><h4>K${kernel} · 3×3</h4>${choices("coefIn","Вход",inputs,path.input)}${choices("coefOut","Выход",outputs,path.output)}</div>
      <div class="taps">${join(values,(v,i)=>`<button aria-pressed="${path.k===i}" data-coeff="${i}" style="${shade(Math.abs(v)/max,v<0)}">${fmt(v,4)}</button>`)}</div>
      ${note("Смещение ("+(Math.floor(path.k/3)-1)+", "+(path.k%3-1)+"). Номер веса в тензоре фильтра "+coefficient+".")}</div>
      <div><h4>Производная выбранного логита</h4>
       ${table(["Где суммируем","∂ логита / ∂ веса"],[
         ["Одно ребро, один маршрут",precise(path.term)],
         ["Это ребро, все продолжения",precise(path.edgeGradient)],
         ["Этот вызов, все позиции",precise(edge.sum)],
         ["Все вызовы фильтра",`<b id="totalDerivative">${precise(back.weight)}</b>`]])}
       <p>Вес <strong>${precise(path.selectedWeight)}</strong> обслуживает ${back.uses.length} вызовов и ${fmt(count,0)} связей без нулевых краёв. При прибавке 0,001 к весу линейная оценка сдвига логита равна ${precise(.001*back.weight)}.</p></div></div>
      <h4>Все вызовы K${kernel} в текущей карте</h4>
      <div class="uses">${join(back.uses,u=>{
        const z=run.slots[u.slot];
        return `<button data-slot="${u.slot}" data-port="${u.port}" aria-pressed="${u.slot===slot&&port===u.port}">
          <b>L${z.l+1} · g${z.g} · ${u.port.toUpperCase()}</b><br>${u.positions} связей<br><span class="mono">${precise(u.sum)}</span></button>`;
      })}</div>
      ${note("Выберите другую ссылку на тот же коэффициент. Если одна группа обращается к фильтру несколько раз, каждое обращение показано отдельно. Все числа относятся к текущему примеру и выбранному логиту.")}`);
    const pick=(o,j,i)=>{this.coefficient=taps(o,j,i);this.refresh()};
    change("coefIn",j=>pick(path.output,+j,path.k));
    change("coefOut",o=>pick(+o,path.input,path.k));
    for(const b of document.querySelectorAll(".taps button"))b.onclick=()=>pick(path.output,path.input,+b.dataset.coeff);
    for(const b of document.querySelectorAll(".uses button"))b.onclick=()=>{
      this.slot=+b.dataset.slot;this.port=b.dataset.port;this.center();this.refresh();
      $("routeControls").scrollIntoView({block:"start"});
    };
  },
  drawFamily(s){
    const {m,trace}=this;
    const phi=m.inner==="identity"?"id":"SiLU";
    const program=id=>{
      const d=m.defs[id];
      return `<div class="generation"><span class="tag">Q${id}</span>
        <b>${esc(d.born==="source"?"Источник":d.born)}</b>
        <span>вход → K${m.defs[d.left].left} → ${phi} → K${m.defs[d.left].right} → P${d.left} → ${phi} → K${d.right} → Q${id}</span></div>`;
    };
    const ids=[];
    for(let q=s.q;q!==undefined;q=m.defs[q].parent){
      if(ids.includes(q))throw Error("Цикл родословной");
      ids.unshift(q);
    }
    const kernel=s[this.port];
    const rows=Object.keys(m.tasks).map(task=>{
      const sites=m.slots(task), sel=id=>sites.filter(u=>u.q===id).length;
      const refs=sites.reduce((n,u)=>n+["a","b","c"].filter(k=>u[k]===kernel).length,0);
      return [task===trace.task?"◆ "+task:task,...ids.map(sel),sites.filter(u=>u.p===s.p).length,refs];
    });
    put("family",`<div class="box">${join(ids,program)}</div>
      ${note("Стрелки показывают последовательность детей, пропуски указаны в формуле выше. Номер Q меняется при создании определения. После создания новый тип может быть назначен нескольким группам, а его дети могут сохранять ссылки на прежние веса.")}
      ${table(["Карта",...ids.map(i=>"Q"+i),"P"+s.p,"K"+kernel],rows)}
      ${note("Число вызовов до умножения на площадь сетки. ◆ Текущая задача. Порядок строк соответствует истории добавления голов. В таблице сравниваются адреса, сами численные веса могли обновляться между задачами или иметь сохранённые версии. Перенос качества проверяется отдельно.")}
      ${weightTimeline(trace,kernel,this.coefficient,s.q)}`);
  }
};

function workedExample(){
  const d=DATA.example;
  if(!d)return;
  const t=DATA.traces[0], f=d.focus, labels=DATA.names[t.task].labels;
  const q=t.model.defs[f.root], p=t.model.defs[f.nested];
  const row=(caseName,what)=>{
    const z=d.cases[caseName];
    return [what,labels[z.prediction],fmt(z.logits[d.cls],5),fmt(z.gradient,7),fmt(z.central,7),
      '<button type="button" data-test="'+caseName+'">Показать</button>'];
  };
  const map=t.model.tasks[d.task].map;
  const nQ=map.filter(id=>id===f.root).length;
  const nP=map.filter(id=>t.model.defs[id].left===f.nested).length;
  put("worked",details("Разобранный пример · "+d.task+" №"+d.id+" · "+labels[d.target],
    `<p>На задаче ${q.born} от Q${q.parent} произошёл Q${f.root}. В карте ${d.task} он сохранил ${nQ} адреса. Подпрограмма P${f.nested} встречается в ${nP} группах. Вход проходит через K${p.left}, затем через K${p.right} и снова K${q.right}. Первое и последнее обращения используют один тензор.</p>
    <p>Коэффициент №${d.index} ядра K${f.kernel} равен ${precise(d.value)}. Во всей карте он участвует в ${d.cases.base.calls} вызовах и ${fmt(d.cases.base.edges,0)} связях внутри поля. Суммируем вклады всех этих связей для исходного логита «${labels[d.cls]}» и сверяем результат центральной разностью с шагом 10⁻⁵.</p>`+
    table(["Вариант","Класс","Логит","Производная","Разность¹","Открыть"],[
      row("base","Без изменений"),row("root","Без φ в Q"+f.root),row("nested","Без φ в P"+f.nested)])+
    note("¹ Производная при одновременном изменении одного и того же веса по всем ссылкам. Удаление каждой активации также действует сразу во всех вызовах выбранного типа. Варианты различаются числом затронутых мест. Таблица относится только к этому примеру.")));
  for(const button of $("worked").querySelectorAll('button[data-test]'))button.onclick=()=>{
    reader.load(0);
    reader.off=d.cases[button.dataset.test].disable??-1;
    reader.refresh();
    $("viewer").scrollIntoView({block:"start"});
  };
}
