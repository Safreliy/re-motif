"use strict";
function renderReport(d) {
  const get=id=>document.getElementById(id);
  const put=(id,html)=>get(id).innerHTML=html;
  const num=(n,p=2)=>n==null?'—':Number(n).toLocaleString('ru-RU',{minimumFractionDigits:p,maximumFractionDigits:p});
  const signed=n=>(n>0?'+':'')+num(n);
  const pct=n=>num(n)+'%';
  const interval=(r,adj=false)=>{
    const q=adj?'_adj':'';
    return r['lo'+q]==null?'—':'['+num(r['lo'+q])+' … '+num(r['hi'+q])+']';
  };
  const options=(pairs)=>pairs.map(([v,l])=>'<option value="'+v+'">'+l+'</option>').join('');
  const name=m=>d.labels[m]?.[0]||m;
  const domain=k=>k==='c100'?'CIFAR-100':'CIFAR-10';
  const table=(cols,rows)=>'<div class="scroll"><table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+
      '</tr></thead><tbody>'+rows.map(([cls,...cells])=>'<tr class="'+cls+'">'+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
  const stats=d.stats, main=d.primary, target=stats.split==='test';
  const serie=(ds,k)=>stats.methods.filter(x=>x.dataset===ds&&x.k===k);
  const primary=serie('c100',100);
  const a=primary.find(x=>x.method==='free_grow'),b=primary.find(x=>x.method==='free_static');
  const ratio=main.ratio?.n16;
  put('metrics',[[signed(main.mean)+' п.п.','Рост минус база · '+main.n+' пар'],
                 [pct(a.mean),'С ростом · база '+pct(b.mean)],
                 [ratio==null?'—':num(ratio,3)+' ×','Размер относительно базы · N = 16']]
    .map(([v,c])=>'<div><strong>'+v+'</strong><small>'+c+'</small></div>').join(''));
  put('verdict','<p><b>'+(target?'Официальный тест':'Только validation на train')+'.</b> Средняя разность '+signed(main.mean)+
    ' п.п. Парный 95% интервал '+interval(main)+', после поправки 97,5% '+interval(main,true)+' п.п.</p>'+
    '<p>Для успеха требовалось получить минимум +2 п.п. с нижней границей выше нуля и размером до 110% базы или сэкономить минимум 25% при нижней границе выше −1 п.п. Размер считается на задачу при общей библиотеке для 16 задач.</p>');
  const domains=Array.from(new Set(stats.methods.map(row=>row.dataset))).sort().reverse();
  const supportName=k=>k===0?'весь train':k;
  const caps=ds=>Array.from(new Set(stats.methods.filter(x=>x.dataset===ds).map(x=>x.k))).sort((a,b)=>a===100?-1:b===100?1:b-a);
  // Categorical budgets (whole train is a separate treatment).
  const strokes=['#006b5a','#395caa','#af4127','#76449d','#77734d','#252f3f'];
  const plots=['free_grow','free_static','dag_grow','head_only','cnn','cnn_aug'];
  function chart(ds){
    const ks=caps(ds).sort((x,y)=>(x||Infinity)-(y||Infinity));
    const X=i=>45+i*475/Math.max(ks.length-1,1),Y=y=>240-3*y;
    let svg='<svg viewBox="0 0 557 280" width="100%" aria-label="'+domain(ds)+' · точность по числу изображений на класс" role="img">';
    for(let v=0;v<=70;v+=10){
      svg+='<path stroke="#d2dcd6" d="M45 '+Y(v)+'H520"/><text x="34" y="'+(Y(v)+4)+'" text-anchor="end">'+v+'</text>';
    }
    ks.forEach((k,i)=>{
      svg+='<text x="'+X(i)+'" y="265" text-anchor="middle">'+(k||'все')+'</text>';
    });
    for(const [j,key] of plots.entries()){
      const points=ks.map((k,i)=>({k,i,r:serie(ds,k).find(m=>m.method===key)})).filter(p=>p.r);
      const line=points.map(({i,r})=>X(i)+','+Y(r.mean)).join(' ');
      svg+='<polyline stroke="'+strokes[j]+'" fill="none" stroke-width="2.3" '+(j%2?'stroke-dasharray="6 4"':'')+' points="'+line+'"/>';
      for(const {k,i,r} of points)svg+='<circle cx="'+X(i)+'" cy="'+Y(r.mean)+'" fill="'+strokes[j]+'" r="3.5"><title>'+name(key)+' · '+supportName(k)+' · '+pct(r.mean)+'</title></circle>';
    }
    return '<figure><strong>'+domain(ds)+'</strong>'+svg+'</svg></figure>';
  }
  put('curves','<div class="grid">'+domains.map(chart).join('')+'</div>'+
      '<div class="plot-legend">'+plots.map((m,i)=>'<span><i style="border-top:3px '+(i%2?'dashed':'solid')+' '+strokes[i]+'"></i>'+name(m)+'</span>').join('')+'</div>');

  const order=Object.keys(d.labels);
  const byMethod=(a,b)=>order.indexOf(a.method)-order.indexOf(b.method);
  put('domain',options(domains.map(k=>[k,domain(k)])));
  put('cost-series',options(domains.flatMap(ds=>caps(ds).map(k=>[ds+'-'+k,domain(ds)+' · K = '+supportName(k)]))));
  function changeDomain(){
    put('support',options(caps(get('domain').value).map(k=>[k,supportName(k)])));
    changeSupport();
  }
  function changeSupport(){
    const ds=get('domain').value,k=+get('support').value;
    put('highlight',options(serie(ds,k).sort(byMethod).map(x=>[x.method,name(x.method)])));
    get('cost-series').value=ds+'-'+k;
    changeTables();changeCost();
  }
  function changeTables(){
    const ds=get('domain').value,k=+get('support').value,chosen=get('highlight').value;
    const series=serie(ds,k).sort(byMethod), names=series.map(x=>x.method);
    put('accuracy',table(['Метод','Ячейки','Top-1','Шкала 0–100%','95% интервал'],series.map(x=>[
      x.method===chosen?'main':'',name(x.method),x.n,pct(x.mean),
      '<div class="track"><i style="width:'+x.mean+'%"></i>'+
      (x.lo==null?'':'<b style="left:'+x.lo+'%;width:'+(x.hi-x.lo)+'%"></b>')+'</div>',interval(x)])));
    const pairs=stats.pairs.filter(x=>x.dataset===ds&&x.k===k);
    const selected=pairs.filter(x=>x.a===chosen||x.b===chosen);
    const pairRows=selected.length?selected:pairs;
    put('contrast',pairRows.length?table(['Пара','Ячейки','Разность','95% интервал','Без пары A / B'],pairRows.map(x=>[
      x.a==='free_grow'&&x.b==='free_static'?'main':'',name(x.a)+' − '+name(x.b),x.n,signed(x.mean),interval(x),
      (x.a_unmatched??'—')+' / '+(x.b_unmatched??'—')])):'<p>Парных оценок для этой серии нет.</p>');
    const ts=stats.tasks.filter(x=>x.k===k&&d.tasks[x.task].dataset===ds);
    const ids=Array.from(new Set(ts.map(x=>x.task))).sort();
    const methods=[chosen,...names.filter(m=>m!==chosen)];
    put('tasks',table(['Задача',...methods.map(name)],ids.map(id=>['',id+' · '+d.tasks[id].name,
      ...methods.map(m=>{
        const item=ts.find(x=>x.task===id&&x.method===m);
        if(!item)return '—';
        return '<span title="'+item.n+' ячеек">'+pct(item.mean)+'</span>';
      })])));
    put('methodnotes','<dl>'+names.map(m=>'<dt>'+name(m)+'</dt><dd><code>'+m+'</code> · '+(d.labels[m]?.[1]||'Дополнительная серия')+'</dd>').join('')+'</dl>');
  }
  function changeCost(){
    const [ds,k]=get('cost-series').value.split('-');
    const series=serie(ds,+k).sort(byMethod);
    const raw=get('cost-format').value==='raw';
    put('bits',table(['Метод','Учтено','S','T','N = 1','N = 16','N = 100','MAC / живые'],series.map(x=>{
      const c=raw?x.bits.raw:x.bits;
      return [x.method==='free_grow'?'main':'',name(x.method),x.bits.priced+' / '+x.n,...['shared','task','n1','n16','n100'].map(i=>num(c?.[i],0)),num(x.bits.mac,0)+' / '+num(x.bits.live_mac,0)];
    })));
  }
  get('domain').onchange=changeDomain;get('support').onchange=changeSupport;
  get('highlight').onchange=changeTables;
  get('cost-series').onchange=get('cost-format').onchange=changeCost;
  changeDomain();
  const contrasts=d.pairGrid;
  const filter=(prefix,size)=>options([['*','Все'],...Array.from({length:size},(_,i)=>[i,prefix+i])]);
  put('pair-group',options(contrasts.map((s,i)=>[i,domain(s.dataset)+' · K = '+s.k+' · '+(s.method==='free_grow'?'SP':'DAG')])));
  put('pair-seed',filter('s = ',5));
  put('pair-support',filter('r = ',3));
  function pairTable(){
    const s=contrasts[+get('pair-group').value];
    const cells=s.cells.filter(c=>['seed','support'].every(key=>{
      const value=get('pair-'+key).value;
      return value==='*'||Number(value)===c[key];
    }));
    const totals=list=>{
      const sum=k=>list.reduce((total,c)=>total+c[k],0);
      const n=sum('n'),gain=sum('gain'),loss=sum('loss'),different=sum('different');
      return {n,gain,loss,different,delta:100*(gain-loss)/n,
              a:100*sum('x')/n,b:100*sum('y')/n};
    };
    const all=totals(cells);
    const wins=cells.filter(c=>c.gain>c.loss).length;
    const losses=cells.filter(c=>c.gain<c.loss).length;
    const ties=cells.length-wins-losses;
    put('pair-summary','<b>'+signed(all.delta)+' п.п.</b> · победы / ничьи / поражения — '+wins+' / '+ties+' / '+losses+
       '. Ответов в каждой ветви — '+num(all.n,0)+', разных ответов — '+num(all.different,0)+'. Исправлено ошибок базы — '+num(all.gain,0)+
       ', добавлено — '+num(all.loss,0)+'. Разных ответов с двумя неверными классами — '+num(all.different-all.gain-all.loss,0)+'.');
    const ids=[...new Set(cells.map(c=>c.task))];
    const groups=ids.map(task=>[task+' · '+d.tasks[task].name,totals(cells.filter(c=>c.task===task))]);
    if(ids.length>1)groups.push(['Все категории',all]);
    const limit=Math.max(1,Math.ceil(Math.max(...groups.map(a=>Math.abs(a[1].delta)))));
    put('pair-results',table(['Категория','Рост','База','Δ, п.п.','−'+limit+' … +'+limit+' п.п.','Исправлено','Добавлено'],
      groups.map(([title,m],i)=>{
        const width=50*Math.abs(m.delta)/limit;
        return [i===groups.length-1?'main':'',title,pct(m.a),pct(m.b),signed(m.delta),
          '<div class="pair-track"><i style="width:'+width+'%;'+(m.delta>=0?'left:50%;background:var(--teal)':'right:50%;background:var(--red)')+'"></i></div>',num(m.gain,0),num(m.loss,0)];
      })));
  }
  for(const field of ['pair-group','pair-seed','pair-support'])get(field).onchange=pairTable;
  pairTable();

  const rate=d.rate;
  if(rate){
    const keys=['free_grow','free_static','random','head_only'];
    const grouped=[...new Set(rate.methods.map(r=>r.dataset+'-'+r.cap))];
    put('rate','<p>Бюджет при N = 16 и K = 100. Библиотека и карта заморожены. Без обращения к меткам выбирается первый поместившийся формат головы в порядке FP32, FP16, Q15…Q2. Ячейка показывает точность или долю моделей, уложившихся в лимит.</p>'+
      table(['Данные','Байты',...keys.map(name),'Рост − база, п.п.','95% интервал'],grouped.map(key=>{
        const [ds,n]=key.split('-'),cap=+n;
        const pair=rate.pairs.find(x=>x.dataset===ds&&x.cap===cap&&x.b==='free_static');
        return ['',domain(ds),num(cap,0),...keys.map(m=>{
          const r=rate.methods.find(x=>x.dataset===ds&&x.cap===cap&&x.method===m);
          if(!r)return '—';
          return r.accuracy?'<span title="'+num(r.bytes,1)+' Б в среднем">'+pct(r.accuracy.mean)+'</span>':r.fits+' / '+r.total;
        }),pair?signed(pair.mean):'—',pair?interval(pair):'—'];
      })));
  }else put('rate','Данные для этого сравнения отсутствуют.');
  put('color-table',table(['Данные','Метод','Кадры','RGB','R↔B · смена','Δ п.п.','Серый · смена','Δ п.п.'],
    d.colors.map(x=>['',domain(x.dataset),name(x.method),num(x.n,0),pct(100*x.correct/x.n),
      ...['bgr','gray'].flatMap(m=>[pct(100*x[m].changed/x.n),signed(100*(x[m].correct-x.correct)/x.n)])])));
  put('duplicates','<h3>Совпадения по всем 3 072 байтам</h3>'+table(['Подвыборки','Исходные пары','После фильтра'],Object.entries(d.duplicates.raw.pairs).map(([key,n])=>['',
      key.replaceAll('c100_','CIFAR-100 ').replaceAll('c10_','CIFAR-10 ').replace('+',' × '),n,d.duplicates.filtered.pairs[key]]))+
    '<p class="note">Внутри train CIFAR-100 до фильтра было 14 одинаковых пар, после — 0. Внутри test сохранены 2 такие пары. После фильтра в train осталось 49 975 кадров CIFAR-100 и 49 999 CIFAR-10.</p>');
  put('verify','<p>Официальный журнал серии содержит '+num(stats.records,0)+' записей и '+num(stats.predictions,0)+' решений. Независимый декодер проверил '+num(d.replay.n,0)+' решений из '+num(d.replay.records,0)+' файлов задач. Расхождений top-1 с RTX — <strong>'+num(d.replay.disagree,0)+'</strong>.</p>'+
      '<p>SHA-256 манифеста <code>'+stats.manifest+'</code></p><p>SHA-256 индекса прогнозов <code>'+stats.predictions_sha+'</code></p>');
  const candidates=Object.entries(d.atlas.maps).filter(([id])=>!id.startsWith('dag-'));
  const quilt=get('quilt');
  for(let i=0;i<Math.min(12,6*candidates.length);i++){
    const [id,map]=candidates[i%candidates.length];
    const j=(Math.floor(i/candidates.length)+(i%2)*3)%map.examples.length;
    const e=map.examples[j],ok=e.truth===e.gpu;
    const button=document.createElement('button');
    button.className=ok?'hit':'miss';
    button.title=map.name+' · '+map.classes[e.truth]+' → '+map.classes[e.gpu];
    button.setAttribute('aria-label',button.title);
    button.innerHTML='<canvas width="32" height="32"></canvas><span>'+(ok?'✓':'×')+'</span>';
    const context=button.querySelector('canvas').getContext('2d');
    const rgb=Uint8Array.from(atob(e.rgb),c=>c.charCodeAt(0)),image=context.createImageData(32,32);
    for(let k=0;k<1024;k++)image.data.set([rgb[k],rgb[k+1024],rgb[k+2048],255],k*4);
    context.putImageData(image,0,0);
    button.onclick=()=>{
      get('a-task').value=id;get('a-color').value='scores';
      get('a-task').dispatchEvent(new Event('change'));
      get('a-gallery').children[j].click();get('atlas').scrollIntoView();
    };
    quilt.append(button);
  }
}
mountAtlas(atlas);
renderReport(dataset);
