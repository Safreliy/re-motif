function weightTimeline(trace,kernel,coeff,q){
  if(!trace.lineage)return "";
  const chain=DATA.traces.filter(r=>r.method===trace.method).sort((a,b)=>a.position-b.position);
  function weight(r){
    const bytes=MosaicVI.bytes(r.model.state.bank),offset=4*(kernel*144+coeff);
    return new DataView(bytes.buffer).getFloat32(offset,true);
  }
  const rows=chain.map((r,i)=>{
    const data=r.lineage, m=r.model, map=m.tasks[r.task].map;
    const ref=map.filter(t=>t===q).length;
    const bornAt=m.defs[q]?.born;
    const calls=map.reduce((sum,t)=>{
      const root=m.defs[t], inner=m.defs[root.left];
      return sum+[inner.left,inner.right,root.right].filter(x=>x===kernel).length;
    },0);
    const fresh=data.birth;
    return [r===trace?"◆ "+r.task:r.task,
      fresh?"Q"+m.defs[fresh].parent+" → Q"+fresh:"—",
      data.spots.map(i=>"L"+(1+Math.floor(i/16))+"g"+(i%16)).join(", ")||"—",
      bornAt?ref:"—",calls,precise(weight(r)),i?signed(weight(r)-weight(chain[i-1]),6):"—",
      data.drift==null?"—":precise(data.drift),"<code>"+data.bank.slice(0,10)+"</code>"];
  });
  const heads=["Снимок","Рождение","Где","Q"+q,"K"+kernel,"Значение","Изменение","RMS банка","SHA банка"];
  return `<h4>Как менялся вес K${kernel} №${coeff} · ${trace.method}</h4>
   ${table(heads,rows)}
   ${note("Каждая строка относится к карте новой задачи в момент её адаптации. Q и K — число вызовов в этой карте. Прочерк у Q означает, что его ещё нет в библиотеке. Изменение — с предыдущего снимка. RMS — корень из среднего квадрата изменений всех 2 304 весов банка. Последний столбец — начало SHA-256 тензора.")}
   ${details("Проверка цепочки и полный SHA-256 выбранного банка",
     `<p>При декодировании проверяем неизменность всех прежних определений, карт и малых голов. Новая программа должна изменить только одного ребёнка своего родителя и занять до двух последних его адресов. Полные хеши моделей в формате MVI1 и хеши банка вычисляются раздельно. В таблицу попадают только снимки одного режима и порядка.</p>
       <p class="mono">${trace.lineage.bank}</p>`)}`;
}
