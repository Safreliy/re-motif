const view={budget:"20",ci:"adjusted",memory:"NC",metric:"accuracy",transfer:"transfer",series:"position",threshold:"40"};
const group=(domain="c100")=>DATA.summary[domain][view.budget];
function conclusions() {
  const first=DATA.summary.c100["20"];
  const cards=["inner","transfer","interaction"].map(k=>{
    const {mean,adjusted}=first.effects[k];
    return `<div class="stat"><h4>${effects[k]}</h4><strong>${signed(mean)} п.п.</strong>
      <span class="small">${interval(adjusted)} с поправкой</span></div>`;
  });
  put("verdict",`<div class="eyebrow" style="margin-bottom:18px">Первичный итог · K20 · задачи T2…T8</div>
   <div class="grid3">${cards.join("")}</div>
   <div class="notice">${verdictText(first)}</div>
   ${note("Для проверки практической пользы заранее выбрали 2 п.п. Это 10 дополнительных верных ответов на задачу из 500 примеров. Тестовые изображения уже участвовали в оценках IV и V.")}`);
}
function methodTable(data,external=false) {
  return table(["Ветвь","Проба","Адаптация",...(external?[]:["Финал","Забывание, п.п.","BWT, п.п."])],
    classes.map(m=>{
      const r=data.methods[m];
      return [key(m),pc(r.probe),pc(r.adapt),...(external?[]:[pc(r.final),signed(r.forget),signed(r.bwt)])];
    }));
}
function effectTable(data,keys) {
  return table(["Парный контраст","П.п.","95% ДИ","95% по цепочкам"],keys.map(k=>{
    const row=data.effects[k];
    return [effects[k],signed(row.mean),interval(row.ci95),interval(row.chain95)];
  }));
}
function effectsPanel() {
  const d=group();
  $("scopeNote").textContent=view.budget==="20"?"Основной опыт · 20 на класс":"Устойчивость · 100 на класс";
  put("effects",`<div class="box"><div class="between"><h4>Изменение точности · K${view.budget}</h4>
    <div class="switch" id="intervals" role="group" aria-label="Интервалы"></div></div>
    <div id="forest"></div><p class="small">Отрезок показывает интервал, точка — парную оценку. Для первых трёх строк положительный знак означает выигрыш. Для забывания положительное число означает потерю. Пунктир отмечает порог +2 п.п.</p></div>`);
  const draw=()=>put("forest",forest(d.effects,effNames,view.ci));
  buttons("intervals",[["adjusted","С поправкой"],["ci95","95%"],["chain95","95% по цепочкам"]],view.ci,k=>{view.ci=k;draw()});
  draw();
  const more=Object.keys(d.effects);
  put("table",methodTable(d)+note(`Проба и адаптация усреднены по T1…T8. Финал — среднее восьми задач после T8. Сброс хранит каждую адаптацию отдельно. В расчёте ${d.seeds.length} seed и ${d.orders.length} порядка. Повторы одного изображения не считаем независимыми задачами.`)+
    details("Все разности и чувствительность к перевыбору задач",effectTable(d,more)+
      note("Последний столбец сохраняет цепочки целиком, без перевзвешивания отдельных задач. Для K100 те же контрасты служат проверкой устойчивости."))+
    extensionView("c100")+pairedBudget()+sensitivityTable()+details("Разброс по seed банка и поддержки",
      table(["Эффект",...d.seeds.map(s=>"s"+s)],effNames.map(k=>[effects[k],...d.effects[k].by_seed.map(v=>signed(v))]))));
}
function retention() {
  const d=group(), matrix=d.methods[view.memory].matrix;
  const f=view.metric==="change";
  const values=matrix.map((row,i)=>row.map((v,j)=>v===null?null:f?v-matrix[j][j]:v));
  const limit=Math.max(2,...classes.flatMap(k=>d.methods[k].matrix.flatMap((row,i)=>
    row.map((v,j)=>v===null?0:Math.abs(v-d.methods[k].matrix[j][j])))));
  const scale=v=>f?shade(Math.abs(v)/limit,v<0):shade((v-25)/55);
  put("retention",`<div class="between">
  <div class="switch" id="retBranch" role="group" aria-label="Ветвь матрицы"></div>
  <div class="switch" id="retMetric" role="group" aria-label="Значение в ячейке"></div></div>
  <div class="heatLayout"><div id="retMap"></div><aside>
    <h4>${key(view.memory)}</h4><p class="small">${f?"Изменение к первой оценке, п.п.":"Точность, % · темнее при росте"}</p>
    <div class="keys">${f?signed(-limit,1):"≤25"}<i class="ramp" style="background:linear-gradient(90deg,${f?"#9c3d13,":""}#f5f6f1,#005e5a)"></i>${f?signed(limit,1):"≥80"}</div>
    <div id="retRead" aria-live="polite"></div></aside></div>
  ${note("Строка — завершённый шаг. Столбец — позиция оцениваемой задачи. На каждой позиции в разных порядках могут быть разные классы. Выберите ячейку, чтобы увидеть детали.")}
  ${details("Как соотносятся забывание и обратный перенос",
    "<p>Для каждой старой задачи сравниваем лучшую точность до T8 с точностью после T8. Разность усредняем по T1…T7, seed и порядкам. Пик ищем в каждой отдельной цепочке до усреднения, поэтому из средней карты забывание точно не восстановить. BWT — разность между последней и первой точностью на тех же задачах. Чем больше BWT, тем лучше.</p>")}`);
  buttons("retBranch",classes.map(k=>[k,k]),view.memory,k=>{view.memory=k;retention()});
  buttons("retMetric",[["accuracy","Точность"],["change","Изменение"]],view.metric,k=>{view.metric=k;retention()});
  function describe(i,j){
    const delta=matrix[i][j]-matrix[j][j];
    put("retRead",`<div class="notice"><b>Задача T${j+1} после T${i+1}</b><p style="font:32px var(--serif);margin:8px 0">${pc(matrix[i][j])}</p>
    <p>${signed(delta)} п.п. к первому результату ${pc(matrix[j][j])}.</p><p class="small">По порядкам · ${d.sequences.map(seq=>seq[j]).join(" / ")}</p></div>`);
  }
  heat("retMap",values,rng(matrix.length,i=>"T"+(i+1)),"Матрица сохранения",scale,v=>f?signed(v,1):fmt(v,1),describe);
  describe(matrix.length-1,0);
}
function transferPanel() {
  const d=group();
  const keys=["transfer_probe","transfer","transfer_L","transfer_N","interaction","inner"];
  put("transfer",`<div class="controls">${choices("trChoice","Контраст",keys.map(k=>[k,effects[k]]),view.transfer)}</div>
    <div id="trGraph"></div><div id="trOrders"></div>
    ${note("T1 исключена из прямого переноса. На T1 сброс и накопление одной архитектуры должны совпадать. Порядок меняет и состав задач в конкретной позиции, и предшествующий опыт.")}`);
  function draw(){
    const r=d.effects[view.transfer], labels=r.by_position.slice(1).map((_,i)=>"T"+(i+2));
    const series=d.orders.map((order,i)=>({name:"Порядок "+(order+1),color:["#73729e","#c56730","#638bab","#c29c45"][i],values:r.by_order_position[i].slice(1),dash:true}));
    series.push({name:"Среднее",color:"#00695e",values:r.by_position.slice(1)});
    put("trGraph",graph(series,labels,{title:effects[view.transfer]+", п.п.",unit:"п.п.",zero:true}));
    put("trOrders",table(["Порядок","Последовательность","П.п."],d.orders.map((o,i)=>
      [o+1,d.sequences[i].join(" → "),signed(r.by_order[i])]))+positionDetails(d,r));
  }
  change("trChoice",v=>{view.transfer=v;draw()});
  draw();
}
function learning(d,container) {
  const series=classes.map(k=>({name:k,color:colors[k],values:d.methods[k].curve.map(q=>q.mean)}));
  const steps=d.methods.LR.curve.map(q=>q.step);
  const unique=d.k*(container==="externalCurve"?10:5);
  put(container,graph(series,steps,{title:"Точность по шагам адаптации, %",unit:"%"})+
    note(`На каждой точке VI уже использованы все ${unique} уникальных размеченных примеров, по ${d.k} на класс. Шаг 0 — после ${d.probe_steps} обновлений головы на всей поддержке, то есть ${fmt(unique*d.probe_steps,0)} предъявлений кэшированных признаков. Далее исходную карту и ${d.candidates} правок оцениваем на тех же примерах. При адаптации по ${d.batch} примеров на шаг число повторных предъявлений в точках графика равно ${steps.map(i=>fmt(i*d.batch,0)).join(" / ")}. Минимальное число уникальных примеров для заданной точности между двумя K не измерено. Порог достигнут при первой зарегистрированной точке не ниже него. Между точками не интерполируем.`)+
    table(["Ветвь","Достигли 40%","Шагов¹","Достигли 50%","Шагов¹","При равном времени","Охват"],
      classes.map(k=>{const {thresholds:t,equal_time:b}=d.methods[k];return [k,...[40,50].flatMap(x=>[pc(t[x].fraction*100,1),fmt(t[x].mean_step_hit,1)]),pc(b.accuracy),pc(100*b.coverage,1)]}))+
    note("¹ Среднее только среди достигших. При равном времени используем последний шаг, который успевает завершиться до минимального полного времени в четвёрке. Показываем долю доступных сравнений.")+
    details("Доля задач, не достигших порога",table(["Ветвь","Ниже 40%","Ниже 50%"],classes.map(k=>[k,...[40,50].map(target=>pc(100*(1-d.methods[k].thresholds[target].fraction),2))]))+
      note("Доля случаев, когда ни в одной точке кривой не достигли заданной точности. Все задачи получают полную поддержку. В данных нет промежуточных K между 20 и 100."))+
    details("Длительность и число показов до порога",table(["Ветвь","Бюджет, с","Занято, с","Шагов","Показов до 40%¹","Показов до 50%¹"],
      classes.map(k=>{const {thresholds:t,equal_time:b}=d.methods[k];return [k,fmt(b.budget,3),fmt(b.seconds,3),fmt(b.steps,1),...[40,50].map(x=>t[x].mean_step_hit==null?"—":fmt(t[x].mean_step_hit*d.batch,0))]}))+
    note("Показы при адаптации исключают пробу и отбор программ. Число уникальных доступных примеров остаётся фиксированным на всей кривой.")));
}
function updateResults(){
  effectsPanel();retention();transferPanel();learning(group(),"curves");
  const d=group("c10all");
  if(d){
    put("external",methodTable(d,true)+extensionView("c10all")+effectTable(d,effNames.slice(0,4))+
      note("Один и тот же сброс на seed может участвовать в нескольких сравнениях по порядкам. Доверительные интервалы описательные.")+
      details("Кривая обучения и пороги на CIFAR-10",'<div id="externalCurve"></div>'));
    learning(d,"externalCurve");
  } else put("external",note("Для выбранного K оценка недоступна."));
}
