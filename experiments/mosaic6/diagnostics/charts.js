"use strict";
const DATA=JSON.parse(document.getElementById("evidence").textContent);
const $=id=>document.getElementById(id), put=(id,s)=>{$(id).innerHTML=s};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const rng=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
const join=(xs,f)=>xs.map(f).join("");
const fmt=(v,k=2)=>v===null||v===undefined?"—":Number.isFinite(v)?
  (Math.abs(v)<.5*10**(-k)?0:v).toLocaleString("ru-RU",{minimumFractionDigits:k,maximumFractionDigits:k}).replace("-","−"):"—";
const signed=(x,k=2)=>(x>=.5*10**(-k)?"+":"")+fmt(x,k);
const interval=(v,k=2)=>v?"["+signed(v[0],k)+"; "+signed(v[1],k)+"]":"—";
const pc=(v,k=2)=>v==null?"—":fmt(v,k)+"%";
const classes=["LR","LC","NR","NC"];
const names={LR:"Identity · сброс",LC:"Identity · накопление",NR:"Активация · сброс",NC:"Активация · накопление"};
const colors={LR:"#617d9a",LC:"#414880",NR:"#ca662f",NC:"#007264"};
const effects={inner:"Внутренняя активация",transfer_probe:"Перенос до обновления",transfer:"Перенос после адаптации",
  interaction:"Взаимодействие",forget_LC:"Забывание LC",forget_NC:"Забывание NC",
  transfer_L:"Перенос в L",transfer_N:"Перенос в N",transfer_probe_L:"Перенос до обновления в L",
  transfer_probe_N:"Перенос до обновления в N",inner_R:"Активация при сбросе",
  inner_C:"Активация с накоплением",interaction_probe:"Взаимодействие на пробе"};
const effNames=["inner","transfer_probe","transfer","interaction","forget_LC","forget_NC"];
const key=m=>`<span class="key"><i class="dot" style="--color:${colors[m]}"></i>${m} · ${names[m]}</span>`;
const table=(heads,rows,caption="")=>`<div class="scroll" tabindex="0"><table>${caption?"<caption>"+caption+"</caption>":""}<thead><tr>${join(heads,s=>"<th scope='col'>"+s+"</th>")}</tr></thead>
<tbody>${join(rows,([first,...rest])=>`<tr><th scope="row">${first}</th>${join(rest,s=>"<td>"+s+"</td>")}</tr>`)}</tbody></table></div>`;
const details=(title,content)=>`<details><summary>${title}</summary>${content}</details>`;
const note=s=>`<p class="note">${s}</p>`;
const choices=(id,label,items,value)=>`<label>${label}<select id="${id}">${join(items,([v,s])=>`<option value="${esc(v)}" ${String(value)===String(v)?"selected":""}>${esc(s)}</option>`)}</select></label>`;
const change=(id,fn)=>{$(id).onchange=e=>fn(e.target.value)};
function buttons(id,items,value,set) {
  const root=$(id);
  root.innerHTML=join(items,([v,s])=>`<button type="button" data-key="${esc(v)}" aria-pressed="${String(value)===String(v)}">${esc(s)}</button>`);
  root.onclick=e=>{
    const b=e.target.closest("button");
    if(!b||b.getAttribute("aria-pressed")==="true")return;
    for (const u of root.children) u.setAttribute("aria-pressed",u===b);
    set(b.dataset.key);
  };
}
const text=(x,y,s,anchor="start",attrs="")=>`<text x="${x}" y="${y}" text-anchor="${anchor}" ${attrs}>${esc(s)}</text>`;
const line=(a,b,x,y,color="#d4dfdd",w=1,attrs="")=>`<line x1="${a}" x2="${x}" y1="${b}" y2="${y}" stroke="${color}" stroke-width="${w}" ${attrs}/>`;
function svg(w,h,title,content,cls="") {
  return `<div class="scroll" tabindex="0"><svg class="plot ${cls}" role="img" aria-label="${esc(title)}" viewBox="0 0 ${w} ${h}"><title>${esc(title)}</title>${content}</svg></div>`;
}
function forest(records,keys,field) {
  const all=keys.flatMap(k=>records[k][field]);
  const mx=Math.max(3,Math.ceil(Math.max(...all.map(Math.abs))));
  const w=960,h=54*keys.length+48, x=v=>449+v*192/mx;
  let body="";
  for(const z of [-mx,0,mx]) {
    body+=line(x(z),30,x(z),h-10,z?"#d3dbdb":"#57696d",z?1:1.6)+text(x(z),19,signed(z,0),"middle");
  }
  if(mx>2) body+=line(x(2),30,x(2),h-10,"#bc683d",1,'stroke-dasharray="4 4"')+text(x(2),19,"+2","middle");
  body+=text(0,19,"Контраст, п.п.")+text(735,19,"Оценка","end")+text(w-3,19,field==="adjusted"?"С поправкой":field==="ci95"?"95% интервал":"95% по цепочкам","end");
  keys.forEach((k,i)=>{
    const row=records[k], [a,b]=row[field], v=row.mean, y=56+i*54;
    const col=k.startsWith("forget")?"#6a5995":"#007264";
    body+=line(0,y+23,w,y+23,"#e3e9e7")+text(0,y+5,effects[k],"start",'style="font-size:15px"');
    body+=line(x(a),y,x(b),y,col,3)+line(x(a),y-5,x(a),y+5,col,2)+line(x(b),y-5,x(b),y+5,col,2);
    body+=`<circle cx="${x(v)}" cy="${y}" r="6.5" fill="${col}" stroke="white" stroke-width="1.7"/>`;
    body+=text(735,y+5,signed(v),"end",'style="font-weight:bold;font-size:16px"')+
      text(w-3,y+5,interval([a,b]),"end",'style="font-size:16px"');
  });
  return svg(w,h,"Парные разности и интервалы",body,"forest");
}
function graph(series,labels,{title="",unit="",zero=false,precision=1,tickEvery=1}={}) {
  const w=870,h=268, top=20, bottom=218, left=74, right=826;
  const vals=series.flatMap(s=>s.values).filter(Number.isFinite);
  if(!vals.length)return note("Нет наблюдений.");
  const mx=Math.max(...vals), mn=Math.min(...vals);
  let hi=mx+Math.max(0.05,(mx-mn)*.16), lo=mn-Math.max(.05,(mx-mn)*.16);
  if(zero){hi=Math.max(hi,0);lo=Math.min(lo,0)}
  const x=i=>left+(right-left)*i/Math.max(1,labels.length-1), y=v=>bottom-(v-lo)*(bottom-top)/(hi-lo);
  let body="";
  for(let i=0;i<5;i++){
    const v=lo+(hi-lo)*i/4;
    body+=line(left,y(v),right,y(v))+text(left-10,y(v)+4,fmt(v,precision),"end");
  }
  if(zero)body+=line(left,y(0),right,y(0),"#516367",1.5);
  labels.forEach((v,i)=>{if(i%tickEvery===0)body+=text(x(i),bottom+28,v,"middle")});
  for(const s of series) {
    const values=s.values.map((v,i)=>({v,i})).filter(r=>Number.isFinite(r.v));
    const points=values.map(({v,i})=>x(i)+","+y(v)).join(" ");
    body+=`<polyline points="${points}" fill="none" stroke="${s.color}" stroke-width="2.5" ${s.dash?'stroke-dasharray="7 5"':""}/>`;
    body+=join(values,({v,i})=>`<circle cx="${x(i)}" cy="${y(v)}" r="5" fill="${s.color}" stroke="white" stroke-width="1.4"><title>${esc(s.name+" · "+labels[i]+" · "+fmt(v,precision+1)+" "+unit)}</title></circle>`);
  }
  return `<figure class="chart"><h4>${title}</h4><div class="keys">${join(series,s=>`<span class="key"><i class="dot" style="--color:${s.color}"></i>${esc(s.name)}</span>`)}</div>
  ${svg(w,h,title,body)}${details("Числа на графике",table(["Серия",...labels],series.map(s=>[s.name,...s.values.map(v=>fmt(v,precision+1))])))}</figure>`;
}
function shade(t,negative=false) {
  const bright=[245,246,241], dark=negative?[156,61,19]:[0,94,90], frac=Math.min(1,Math.max(0,t));
  const channel=dark.map((c,i)=>Math.round(c*frac+bright[i]*(1-frac)));
  return `--tone:rgb(${channel.join(",")});--text:${frac>.62?"#fff":"#102b33"}`;
}
function heat(id,rows,labels,title,paint,format,onFocus) {
  const cell=(v,i,j)=>v==null?'<td></td>':`<td class="${i===j?"diag":""}"><button aria-label="${esc(labels[i]+" × "+labels[j]+", "+format(v))}" style="${paint(v,i,j)}" data-i="${i}" data-j="${j}">${format(v)}</button></td>`;
  const header=join(labels,s=>`<th scope="col">${esc(s)}</th>`);
  put(id,`<div class="scroll" tabindex="0"><table class="heat" aria-label="${esc(title)}"><thead><tr><th></th>${header}</tr></thead>
  <tbody>${join(rows,(row,i)=>`<tr><th scope="row">${esc(labels[i])}</th>${join(row,(v,j)=>cell(v,i,j))}</tr>`)}</tbody></table></div>`);
  const handler=e=>{if(e.target.tagName==="BUTTON")onFocus(+e.target.dataset.i,+e.target.dataset.j)};
  $(id).onfocusin=handler; $(id).onpointerover=handler; $(id).onclick=handler;
}
