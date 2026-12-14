"use strict";
function renderDevice(d){
  const g=d.device;
  const o=g.overall, samples=g.samples, q=g.queues;
  const el=id=>document.getElementById(id);
  const fmt=(x,n=1)=>x==null?'—':x.toLocaleString('ru-RU',{minimumFractionDigits:n,maximumFractionDigits:n});
  const time=t=>new Date(t*1000).toISOString().slice(11,19);
  const label=m=>d.labels[m]?.[0]||({grow:'Рост',static:'База',grow_2:'Рост · 2 раунда',grow_4:'Рост · 4 раунда',static_2:'База · 2 раунда',static_4:'База · 4 раунда'})[m]||m;
  function table(cols,rows){
    return '<div class="scroll"><table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+
      '</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
  }
  const form=items=>items.map(([value,label])=>'<option value="'+value+'">'+label+'</option>').join('');
  const peak=Math.max(...samples.map(v=>v[2]))/1024;
  el('timeline-caption').innerHTML='<b>'+time(g.start)+' — '+time(g.end)+' UTC.</b> '+fmt(o.seconds/60,2)+' мин в журнале. '+fmt(samples.length,0)+' отсчётов покрывают '+fmt(o.coverage*100,4)+'% времени. Ниже 10% загрузки зафиксировано '+fmt(o.below10_s,1)+' с. Промежутки между очередями занимают '+fmt(g.idle_s,2)+' с. Запущенная очередь может ожидать CPU или ввод данных.';
  el('gpu-metrics').innerHTML=[
    [fmt(o.means[0],2)+'%','Средняя загрузка'],
    [fmt(peak,2)+' ГиБ','Пик памяти nvidia-smi'],
    [fmt(o.means[2])+' Вт','Средняя мощность'],
    [fmt(o.observed*o.means[2]/3600000,3)+' кВт·ч','Оценка энергии GPU']
  ].map(([n,v])=>'<div><strong>'+n+'</strong><small>'+v+'</small></div>').join('');
  el('gpu-queue').innerHTML=form([[-1,'Весь журнал'],...q.map((r,i)=>[i,r.name+' · '+r.label])]);
  const canvas=el('gpu-chart'),ctx=canvas.getContext('2d');
  let fraction=.5;
  function chart(){
    const view=q[+el('gpu-queue').value]||g;
    const start=view.start,stop=view.end,len=stop-start;
    const axis=+el('gpu-axis').value;
    const selected=samples.filter(s=>s[0]>=start&&s[0]<=stop);
    const width=Math.floor(canvas.getBoundingClientRect().width),height=246;
    const ratio=Math.min(window.devicePixelRatio||1,2);
    canvas.width=width*ratio;canvas.height=height*ratio;ctx.scale(ratio,ratio);
    const units=['','%',' МиБ',' Вт',' °C'];
    const top=axis===1?100:Math.max(1,Math.ceil(Math.max(...samples.map(s=>s[axis]))/10)*10);
    const left=58,right=width-31,px=t=>left+(t-start)/len*(right-left);
    const py=v=>211-v/top*184;
    ctx.font='11px monospace';ctx.textBaseline='middle';
    if(view===g)q.forEach((r,i)=>{
      if(i%2===0){ctx.fillStyle='#edf3ed';ctx.fillRect(px(r.start),26,px(r.end)-px(r.start),186)}
    });
    for(let i=0;i<=4;i++){
      const y=py(i*top/4);
      ctx.fillStyle='#516260';ctx.textAlign='right';ctx.fillText(fmt(i*top/4,0),left-8,y);
      ctx.strokeStyle='#d0dcd6';ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();
    }
    const ticks=width<620?2:6;
    for(let i=0;i<=ticks;i++){
      const t=start+len*i/ticks;
      ctx.textAlign='center';ctx.fillStyle='#516260';ctx.fillText(time(t),px(t),231);
    }
    ctx.lineWidth=1.65;ctx.strokeStyle='#006b5a';ctx.beginPath();
    selected.forEach((s,i)=>{
      if(!i||s[0]-selected[i-1][0]>8)ctx.moveTo(px(s[0]),py(s[axis]));
      else ctx.lineTo(px(s[0]),py(s[axis]));
    });
    ctx.stroke();
    if(!selected.length){
      el('gpu-readout').textContent='В интервале нет отсчётов. Время очереди '+fmt(len,2)+' с.';
      return;
    }
    const wanted=start+fraction*len;
    const close=selected.reduce((a,b)=>Math.abs(a[0]-wanted)<Math.abs(b[0]-wanted)?a:b);
    const job=q.find(r=>r.start<=close[0]&&r.end>=close[0]);
    const x=px(close[0]),y=py(close[axis]);
    ctx.lineWidth=1;ctx.strokeStyle='#b24625';ctx.fillStyle='#b24625';
    ctx.beginPath();ctx.moveTo(x,25);ctx.lineTo(x,211);ctx.stroke();
    ctx.beginPath();ctx.arc(x,y,4,0,2*Math.PI);ctx.fill();
    ctx.fillStyle='#92321b';ctx.textAlign='center';
    ctx.fillText(fmt(close[axis],axis===3?1:0)+units[axis],Math.max(46,Math.min(width-46,x)),12);
    el('gpu-readout').textContent=time(close[0])+' UTC · '+(job?job.name+' / '+job.label:'между очередями')+
      ' · '+fmt(close[1],0)+'% · '+fmt(close[2],0)+' МиБ · '+fmt(close[3])+' Вт · '+fmt(close[4],0)+' °C';
  }
  function pointer(e){
    fraction=Math.max(0,Math.min(1,(e.offsetX-58)/(canvas.clientWidth-89)));
    chart();
  }
  canvas.onpointermove=canvas.onpointerdown=pointer;
  canvas.onkeydown=e=>{
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault();fraction=Math.max(0,Math.min(1,fraction+(e.key==='ArrowLeft'?-.02:.02)));chart();
    }
  };
  el('gpu-axis').onchange=chart;el('gpu-queue').onchange=()=>{fraction=.5;chart()};
  new ResizeObserver(chart).observe(canvas);chart();
  el('gpu-jobs').innerHTML=table(['Очередь','Назначение','UTC','Секунды','GPU, %','МиБ','Вт','Покрытие, %','Код'],
    q.map(r=>[r.name,r.label,time(r.start),fmt(r.seconds,2),fmt(r.means?.[0]),fmt(r.means?.[1],0),fmt(r.means?.[2]),fmt(r.coverage*100,1),r.code]));
  const rates=g.throughput;
  const series=[...new Set(rates.map(r=>r.series))];
  el('gpu-series').innerHTML=form([['all','Все серии'],...series.map(s=>[s,s])]);
  function speed(){
    const series=el('gpu-series').value;
    el('gpu-rates').innerHTML=table(['Серия','Метод','K','Запуски','Шаги','с суммарно','с медиана','Изобр./с','Карт/ч','Пик МиБ'],
      rates.filter(r=>series==='all'||r.series===series).map(r=>[r.series,label(r.method),(r.k||((r.series==='c10')?'все':'—')),r.runs,r.steps_per_run||'—',fmt(r.seconds,2),fmt(r.median_s,3),
        fmt(r.images_s,0),r.candidates?fmt(r.candidates_h,0):'—',fmt(r.peak_bytes/1048576,0)]));
  }
  if(series.includes('c100'))el('gpu-series').value='c100';
  el('gpu-series').onchange=speed;speed();
  const batches=[...new Set(g.latency.map(r=>r.batch))];
  el('gpu-batch').innerHTML=form(batches.map(n=>[n,n]));
  function latency(){
    const b=+el('gpu-batch').value;
    el('gpu-latency').innerHTML=table(['Карта','Метод','CUDA Graph','мс / пакет','Изобр./с','Создание, мс','Захват, мс','Пик МиБ'],
      g.latency.filter(r=>r.batch===b).map(r=>[r.checkpoint,label(r.method),r.capture?'Да':'Нет',
        fmt(1000*r.batch/r.images_s,4),fmt(r.images_s,0),fmt(1000*r.init_s,3),fmt(1000*r.setup_s,3),fmt(r.peak_bytes/1048576,0)]));
  }
  el('gpu-batch').onchange=latency;latency();
}
renderDevice(dataset);
