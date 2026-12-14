function resourcePlots({samples,budgets}){
  const $=name=>document.getElementById(name);
  const fmt=(v,n=0)=>v.toLocaleString('ru-RU',{maximumFractionDigits:n,minimumFractionDigits:n});
  const chart=$('gpuSeries'),time=$('gpuTime'),mode=$('measure');
  const units=['','%',' МиБ',' Вт',' °C'];
  const start=samples[0][0],duration=samples.at(-1)[0]-start;
  let xmax=0;
  function draw(){
    const index=+time.value,i=+mode.value;
    const data=samples.map(s=>s[i]),u=units[i],avg=data.reduce((a,b)=>a+b)/data.length;
    const peak=Math.max(...data),max=[0,100,Math.ceil(peak/1024)*1024,Math.ceil(peak/50)*50,100][i]||1;
    const h=chart.clientHeight,w=chart.clientWidth,d=window.devicePixelRatio||1;
    chart.width=Math.round(w*d);chart.height=Math.round(h*d);
    const ctx=chart.getContext('2d');ctx.scale(d,d);
    const left=52,top=16,bottom=h-32;
    xmax=w-left-16;
    const x=s=>left+(s[0]-start)*xmax/duration;
    const y=v=>bottom-v*(bottom-top)/max;
    const line=(x1,y1,x2,y2,c)=>{
      ctx.strokeStyle=c;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();
    };
    ctx.font='12px system-ui';ctx.fillStyle='#456568';ctx.textAlign='right';
    for(let j=0;j<=4;j++){
      const v=max*j/4;
      line(left,y(v),left+xmax,y(v),'#d4e0da');ctx.fillText(fmt(v),left-6,y(v)+4);
    }
    ctx.textAlign='center';
    const labels=w<500?3:8;
    for(let j=0;j<=labels;j++){
      ctx.fillText(fmt(duration*j/labels/60),left+j*xmax/labels,bottom+20);
    }
    ctx.fillText('мин',left-21,bottom+20);
    ctx.strokeStyle='#007962';ctx.lineWidth=1.35;ctx.beginPath();
    samples.forEach((s,j)=>{
      if(!j || s[0]-samples[j-1][0]>10)ctx.moveTo(x(s),y(s[i]));
      else ctx.lineTo(x(s),y(s[i]));
    });
    ctx.stroke();
    const s=samples[index],px=x(s),py=y(s[i]);
    line(px,top,px,bottom,'#c15935');
    ctx.fillStyle='#c15935';ctx.beginPath();ctx.arc(px,py,4,0,2*Math.PI);ctx.fill();
    $('gpuHint').textContent='Среднее '+fmt(avg,1)+u+' · максимум '+fmt(peak,1)+u;
    $('gpuValues').textContent=fmt((s[0]-start)/60,2)+' мин · '+new Date(s[0]*1000).toISOString().slice(11,19)+' UTC · '+
      fmt(s[1])+'% · '+fmt(s[2])+' МиБ · '+fmt(s[3],1)+' Вт · '+fmt(s[4])+' °C';
  }
  function seek(e){
    const t=start+duration*(e.offsetX-52)/xmax;
    let lo=0,hi=samples.length-1;
    while(lo<hi){let mid=(lo+hi)>>1;if(samples[mid][0]<t)lo=mid+1;else hi=mid;}
    if(lo&&t-samples[lo-1][0]<samples[lo][0]-t)lo--;
    time.value=lo;draw();
  }
  chart.onpointermove=seek;chart.onclick=seek;
  time.oninput=mode.onchange=draw;
  new ResizeObserver(draw).observe(chart);draw();

  const slider=$('costSlider'),domain=$('costDomain');
  function update(){
    const n=+slider.value,r=budgets[domain.value],names=[...document.querySelectorAll('[data-cost]')];
    const max=Math.max(...names.map(el=>{const m=r[el.dataset.cost];return m.personal+m.shared/n}));
    names.forEach(el=>{
      const m=r[el.dataset.cost],shared=m.shared/n;
      el.querySelector('i:first-child').style.width=100*shared/max+'%';
      el.querySelector('i:last-child').style.width=100*m.personal/max+'%';
      el.querySelector('b').textContent=fmt(m.personal+shared);
      el.title='Общие на задачу '+fmt(shared,1)+' · личные '+fmt(m.personal,1);
    });
    $('costN').textContent='N = '+n;
    $('costDiff').textContent='Разница роста с базой '+fmt(r.spatial_growth.personal-r.spatial_static.personal+
       (r.spatial_growth.shared-r.spatial_static.shared)/n,1)+' бит на задачу.';
  }
  slider.oninput=domain.onchange=update;update();
}
