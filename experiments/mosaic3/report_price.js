function bootPrice(){
  const get=id=>document.getElementById(id);
  const data=JSON.parse(get('priceData').textContent);
  const fmt=(v,n=2)=>v.toLocaleString('ru-RU',{minimumFractionDigits:n,maximumFractionDigits:n});
  const name=i=>i===5?'Голова':'№'+i;
  function render(){
    const n=+get('amortize').value,m=+get('priceMethod').value;
    const rows=data.filter(r=>m===0||m===r.method).map(r=>({...r,total:r.shared+n*r.cost,mean:r.shared/n+r.cost}));
    const lo=Math.floor(Math.min(...rows.map(r=>r.mean))/1000),hi=Math.ceil(Math.max(...rows.map(r=>r.mean))/1000)+.2;
    const a=Math.floor(Math.min(...rows.map(r=>r.value)))-.2,b=Math.ceil(Math.max(...rows.map(r=>r.value)))+.2;
    const X=x=>60+(x/1000-lo)*575/(hi-lo),Y=y=>254-220*(y-a)/(b-a);
    let svg='<svg viewBox="0 0 680 306" role="img" aria-label="Точность в зависимости от полных битов на задачу">';
    for(let i=0;i<=5;i++){
      const v=a+(b-a)*i/5, t=lo+(hi-lo)*i/5;
      svg+='<path d="M56 '+Y(v)+'H650" stroke="#d0d9e0"/><text x="47" y="'+(Y(v)+5)+'" text-anchor="end">'+fmt(v,1)+'</text>';
      svg+='<text x="'+X(t*1000)+'" y="277" text-anchor="middle">'+fmt(t,1)+'</text>';
    }
    svg+='<text x="54" y="18">Точность, %</text><text x="650" y="301" text-anchor="end">тыс. бит / задача</text>';
    const lines=[];
    for(const i of [...new Set(rows.map(r=>r.method))]){
      const series=rows.filter(r=>r.method===i).sort((a,b)=>a.mean-b.mean), color=series[0].color;
      const path=series.map(r=>X(r.mean)+','+Y(r.value)).join(' ');
      svg+='<polyline stroke="'+color+'" fill="none" stroke-width="2" points="'+path+'"/>';
      for(const r of series){
        svg+='<circle cx="'+X(r.mean)+'" cy="'+Y(r.value)+'" r="5.8" stroke="#fff" fill="'+color+'"><title>'+name(i)+' · '+r.group+' · '+fmt(r.value)+' % · '+fmt(r.mean)+' бит</title></circle>';
      }
      lines.push('<b style="color:'+color+'">'+name(i)+'</b>');
    }
    get('pricePlot').innerHTML=svg+'</svg>';get('priceLegend').innerHTML=lines.join(' &nbsp; · &nbsp; ');
    get('priceTable').innerHTML='<div class="scroll"><table><thead><tr><th>Серия</th><th>Вариант</th><th>Точность, %</th><th>Общие</th><th>Карта</th><th>На задачу, бит</th><th>Всего, бит</th></tr></thead><tbody>'+
      rows.map(r=>'<tr><td>'+r.group+'</td><td style="color:'+r.color+'">'+name(r.method)+'</td><td>'+fmt(r.value)+'</td><td>'+fmt(r.shared,0)+'</td><td>'+fmt(r.cost,0)+'</td><td>'+fmt(r.mean)+'</td><td>'+fmt(r.total,0)+'</td></tr>').join('')+'</tbody></table></div>';
  }
  get('priceMethod').onchange=get('amortize').onchange=render;
  render();
}
if(document.getElementById('priceData'))bootPrice();
