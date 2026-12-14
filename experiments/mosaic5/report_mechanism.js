function mechanism(data) {
  const $=id=>document.getElementById(id);
  const q=(n,d=3)=>Number(n).toFixed(d).replace('.',',').replace('-','−');
  const tiny=n=>n===0?'0':Math.abs(n)<1e-4?n.toExponential(2).replace('.',','):q(n,5);
  const pct=(n,d)=>q(100*n/d,2)+'%';
  const level=k=>k==='patch'?'Патч':k==='pool'?'Среднее':k==='readout'?'Голова':'L'+(Number(k.slice(5))+1);
  const keys=['static','local'];
  const titles=['Между патчами','Внутри патча'];
  const modes={base:'Оригинал',within:'Внутри четвертей',across:'По всему полю',rb:'Красный ↔ синий',gray:'Без цвета'};
  function map(record,i){
    const area=$('diagArea').value;
    const z=record[area].levels[$('diagLevel').value], a=z.patch_l1.flat();
    const max=Math.max(...a)||1;
    const cells=a.map((v,p)=>{
      const t=Math.log1p(1000*v/max)/Math.log(1001);
      const label=(p>>3)+', '+(p%8)+' · '+tiny(v);
      return '<i style="background:rgba(0,130,111,'+(.04+t*.96)+')" title="'+label+'"></i>';
    }).join('');
    const caption=(name,value)=>'<div><span>'+name+'</span><b>'+value+'</b></div>';
    return '<article><div class="labTitle">'+titles[i]+'<span>['+z.node.join(', ')+']</span></div>'+
      '<div class="nodePanel"><div class="matrix '+area+'">'+cells+'<b>A</b><b>B</b></div>'+
      '<div class="measures">'+caption('Достижимы',z.reachable+' / 3072')+caption('∇ ≠ 0',z.input_nonzero+' / 3072')+
      caption('Норма ∇A',tiny(z.gradient_a))+caption('Норма ∇B',tiny(z.gradient_b))+
      caption('Δ вместе',tiny(z.mixed))+'</div></div>'+
      '<div class="outcomes">'+['Исходно','Без A','Без B','Без A, B'].map((label,j)=>'<div>'+label+'<b>'+q(z.f[j],4)+'</b></div>').join('')+'</div></article>';
  }
  function render(){
    const plan=$('diagPlan').value, task=$('diagTask').value;
    const pair=keys.map(k=>data[plan][k+'_'+task]);
    const levels=Object.keys(pair[0].patches.levels);
    const previous=$('diagLevel').value;
    $('diagLevel').replaceChildren(...levels.map(k=>new Option(level(k),k)));
    $('diagLevel').value=levels.includes(previous)?previous:'level5';
    $('diagHint').textContent='CIFAR-100 · '+task+' · train № '+pair[0].id+' · банк 0 · поддержка 0 · '+(plan==='a27_frequency'?'с ростом':'без роста')+' · '+
      (plan==='a02'?'ранний пилот до фиксации режима вычислений':'детерминированный режим p03');
    $('diagMaps').innerHTML=pair.map(map).join('');
    function cells(v){
      const flip=pct(v.changed,v.n),acc=pct(v.correct,v.n);
      return '<td>'+acc+'</td><td><span class="changeBar" style="--amt:'+100*v.changed/v.n+'%">'+v.changed+' · '+flip+'</span></td>';
    }
    $('diagChanges').innerHTML='<table><thead><tr><th></th>'+titles.map(t=>'<th colspan="2">'+t+'</th>').join('')+
      '</tr><tr><th>Вход</th>'+titles.map(()=>'<th>Точность</th><th>Смены</th>').join('')+'</tr></thead><tbody>'+
      Object.entries(modes).map(([k,t])=>'<tr><th>'+t+'</th>'+pair.map(r=>cells(r.decisions[k])).join('')+'</tr>').join('')+'</tbody></table>';
    const delta=pair[0].decisions.base.correct-pair[1].decisions.base.correct;
    $('diagCaution').textContent='В этой категории на исходных данных пространственная ветвь дала на '+Math.abs(delta)+' верных ответов '+(delta>0?'больше':'меньше')+
      '. Сам факт смены решений не гарантирует выигрыша. При сворачивании смещений в центр меняется также норма суммы коэффициентов.';
    const probes=pair.map(r=>r.relation_hard.both);
    const rows=Object.keys(probes[0]).filter(k=>k!=='readout').map(k=>'<div class="probeLine"><b>'+level(k)+'</b>'+
      probes.map(report=>'<div><i style="width:'+100*report[k].accuracy+'%"></i><span>'+pct(report[k].accuracy,1)+'</span></div>').join('')+'</div>').join('');
    $('diagRelations').innerHTML='<div class="probeLine"><span></span>'+titles.map(t=>'<b>'+t+'</b>').join('')+'</div>'+rows+
      '<div class="probeLine"><span></span>'+probes.map(r=>'<strong>'+Math.round(r.readout.complete*208)+' / 208 полных четвёрок</strong>').join('')+'</div>';
  }
  $('quartet').innerHTML=['0011','1100','0101','1010'].map(s=>'<div>'+[...s].map(k=>'<i class="tile'+k+'"></i>').join('')+'</div>').join('')+'<b>Строки</b><b>Столбцы</b>';
  for(const k of ['diagPlan','diagTask','diagArea','diagLevel']) $(k).onchange=render;
  render();
}
