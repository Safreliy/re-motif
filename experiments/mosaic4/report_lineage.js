function renderLineage(data){
  const el=id=>document.getElementById(id);
  const cell=x=>'<td>'+x+'</td>';
  const options=items=>items.map(([v,label])=>'<option value="'+v+'">'+label+'</option>').join('');
  const table=(cols,rows)=>'<div class="scroll"><table><thead><tr>'+cols.map(s=>'<th>'+s+'</th>').join('')+
    '</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(cell).join('')+'</tr>').join('')+'</tbody></table></div>';
  const sum=levels=>Object.values(levels||{}).reduce((a,b)=>a+b,0);
  const total=tasks=>Object.values(tasks||{}).reduce((a,b)=>a+sum(b),0);
  const split=()=>el('l-split').value;
  const types=()=>data[el('family').value].filter(t=>t.seed===+el('l-seed').value);
  function detail(){
    const row=types().find(t=>t.id===+el('l-type').value);
    const keys=Object.keys(row.usage[split()]||{}).sort();
    const pos=keys.map(k=>[k,
      Object.entries(row.usage[split()][k]).map(([level,n])=>'L'+level+' × '+n).join(' · '),
      sum(row.direct?.[split()]?.[k]),sum(row.nested?.[split()]?.[k]),64*sum(row.usage[split()][k])]);
    el('l-detail').innerHTML='<p>Источник '+row.source_task+' · позиция '+row.source_pos+
      ' · операция <code>'+row.op+'</code> · T'+row.id+'</p>'+
      (pos.length?table(['Задача','Уровни и число вызовов','Прямые','Внутри','С патчами'],pos):'<p>В этом срезе тип не вызван.</p>');
    const family=el('family').value,seed=row.seed;
    const sites=dataset.sites[family+'/'+seed+'/'+row.id][split()]||[];
    if(sites.length!==total(row.usage[split()]))throw Error('Site count mismatch');
    if(!sites.length)return;
    const groups=new Map();
    const prefix=family==='dag'?'dag-':'';
    for(const [task,rep,level,path] of sites){
      const label=task+' · '+(split()==='source'?'фаза ':'r = ')+rep;
      if(!groups.has(label))groups.set(label,[]);
      const jump=split()==='k100'&&seed===0&&rep===0;
      const title='['+path+'] L'+level;
      groups.get(label).push(jump?'<button data-id="'+prefix+task+'" data-path="'+path+'">'+title+'</button>':title);
    }
    el('l-detail').insertAdjacentHTML('beforeend','<details id="l-sites"><summary>Все адреса вызовов · '+sites.length+
      '</summary><p>В квадратных скобках указан индекс вызова в карте, начиная с нуля. Точка отделяет индекс вложенного вызова. L обозначает уровень входа. На исходных задачах указана фаза обучения после включения поколения. Для s = r = 0 и K = 100 кнопки открывают реальную карту.</p>'+
      table(['Задача и повтор','Позиции в карте'],Array.from(groups,([label,items])=>[label,items.join(' · ')]))+'</details>');
    for(const button of el('l-sites').querySelectorAll('button')){
      button.onclick=()=>{
        const set=(id,value)=>{
          const field=el(id);
          field.value=value;
          if(field.value!==value)throw Error('Missing '+id+' '+value);
          field.dispatchEvent(new Event('change'));
        };
        const {id,path}=button.dataset;
        set('a-task',id);
        set('a-type',String(row.id));
        set('a-use',id+'/'+path);
        el('atlas').scrollIntoView();
      };
    }

  }
  const operation={
    extract:'выделение',rewire:'переподключение',fork_merge:'ветвление и слияние',
    duplicate:'дублирование',delete_edge:'удаление связи',redirect:'замена адреса',swap_output:'перестановка выходов'
  };
  const round=()=>+el('l-round').value;
  function alternatives(){
    const key=el('family').value+'/'+el('l-seed').value;
    const list=dataset.proposals[key].filter(x=>x.generation===round());
    const fmt=n=>n.toFixed(3).replace('.',',');
    const markup=list.map(x=>[
      x.rank,x.identity!=null?'<button data-accepted="'+x.identity+'">T'+x.identity+'</button>':x.duplicate?'Повтор':'Вне квоты',
      operation[x.op],x.donor,
      '<details><summary>'+x.nodes.map(([id])=>'T'+id).join(' + ')+'</summary>'+
      x.nodes.map(([id,src])=>'T'+id+' ← ['+src.join(', ')+']').join('<br>')+
      '<br>Выходы ['+x.out.join(', ')+']</details>',x.calls,x.bits,x.mac,fmt(x.score),fmt(x.delta)
    ]);
    el('l-candidates').innerHTML=table(['Место','Решение','Изменение','Источник','Дочерние вызовы','Вызовы','Биты¹','MAC','Оценка','Δ'],markup);
    for(const button of el('l-candidates').querySelectorAll('button')){
      button.onclick=()=>{
        el('l-type').value=button.dataset.accepted;
        detail();
        el('l-detail').scrollIntoView({block:'center'});
      };
    }
  }

  function refresh(){
    alternatives();
    const list=types();
    const selected=+el('l-type').value;
    el('l-table').innerHTML=table(['Поколение','Дочерние типы → новый тип','Δ','Задачи','Прямые','Внутри','Всего'],
      list.map(t=>['G'+t.gen,t.parents.map(v=>'T'+v).join(' + ')+' → T'+t.id,
      t.delta_penalized_pp.toFixed(3).replace('.',','),Object.keys(t.usage[split()]||{}).length,
      total(t.direct?.[split()]),total(t.nested?.[split()]),total(t.usage[split()])]));
    el('l-type').innerHTML=options(list.map(t=>[t.id,'T'+t.id]));
    if(list.some(t=>t.id===selected))el('l-type').value=selected;
    detail();
  }
  el('l-seed').innerHTML=options([...new Set(data.spatial.map(t=>t.seed))].map(x=>[x,'s = '+x]));
  el('l-split').innerHTML=options([['k100','Перенос K = 100'],['k20','Перенос K = 20'],['source','Исходные задачи']]);
  for(const k of ['family','l-seed','l-split'])el(k).onchange=refresh;
  el('l-type').onchange=detail;
  el('l-round').onchange=alternatives;
  refresh();
}
if(dataset.lineage)renderLineage(dataset.lineage);
