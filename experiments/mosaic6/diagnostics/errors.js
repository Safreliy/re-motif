const errorView={task:"c12",stage:"adapt",branch:"NC"};
function errorsPanel(){
  const d=DATA.datasets?.[view.budget];
  if(!d)return;
  const tasks=Object.keys(d.c100.confusion.NC).concat(Object.keys(d.c10all.confusion.NC));
  const task=errorView.task=tasks.includes(errorView.task)?errorView.task:tasks[0];
  const stage=errorView.stage, m=errorView.branch;
  const which=task==="c10all"?"c10all":"c100";
  const {confusion,switches}=d[which], labels=DATA.names[task].labels;
  const combinations=["L","N"].flatMap(f=>["probe","adapt"].map(k=>[f,k]));
  const changes=(selector)=>table(["Сравнение C с R","Потеряны","Исправлены","Ошибка → ошибка","Все смены","Итог, п.п."],
    combinations.map(([f,k])=>{
      const r=switches[f][selector]?.[k];
      if(!r)return [f+" · "+k,"—","—","—","—","—"];
      return [f+(k==="probe"?" · проба":" · адаптация"),fmt(r.lost,0),fmt(r.gained,0),fmt(r.changed_wrong,0),
        pc(100*(r.lost+r.gained+r.changed_wrong)/r.n),signed(100*(r.gained-r.lost)/r.n)];
    }));
  put("errorData",`<p class="intro">Небольшая разность точности может скрывать множество смен класса. Сопоставляем ответы на одних и тех же изображениях при накоплении и сбросе.</p>
   <div class="controls">
    ${choices("errorTask","Задача",tasks.map(t=>[t,t+" · "+DATA.names[t].title]),task)}
    ${choices("errorStage","Момент",[["probe","Проба"],["adapt","После адаптации"]],stage)}
    ${choices("errorMethod","Ветвь",classes.map(k=>[k,k+" · "+names[k]]),m)}
   </div>
   <div class="heatLayout"><div id="errorMap"></div><aside><h4>${esc(DATA.names[task].title)} · ${m}</h4>
     <div id="errorRead" aria-live="polite"></div><p class="small">${join(labels,(s,i)=>esc((i+1)+". "+s)+(i===labels.length-1?"":" · "))}</p></aside></div>
   ${note("Строка задаёт истинный класс, столбец — ответ. Ячейки показывают доли от числа ответов для класса по всем повторениям, включая T1. Номер в таблице — местный индекс плюс один. Выберите ячейку, чтобы увидеть число ответов.")}
   <h4>${which==="c100"?"Парные переходы по CIFAR-100 · T2…T8":"Парные переходы на внешней задаче CIFAR-10"}</h4>
   ${changes("all")}
   ${note("Записаны события предсказания, поэтому одно изображение может встречаться много раз. Ошибка → ошибка означает выбор другого неверного класса. Итог равен разности исправлений и потерь, делённой на все парные ответы.")}
   ${which==="c100"?details("Переходы только на "+task+" после T1",changes(task)):""}`);
  for(const [id,attr] of [["errorTask","task"],["errorStage","stage"],["errorMethod","branch"]])
    change(id,v=>{errorView[attr]=v;errorsPanel()});
  const raw=confusion[m][task][stage], a=raw.map(r=>r.map(v=>100*v/r.reduce((x,y)=>x+y,0)));
  function info(i,j){
    const n=raw[i].reduce((x,y)=>x+y,0);
    put("errorRead",`<div class="notice"><b>${esc(labels[i])} → ${esc(labels[j])}</b>
      <p style="font:29px var(--serif);margin:8px 0">${pc(a[i][j])}</p>
      <p>${fmt(raw[i][j],0)} из ${fmt(n,0)} ответов</p></div>`);
  }
  heat("errorMap",a,labels.map((_,i)=>String(i+1)),"Матрица ответов по классам",
       (v,i,j)=>shade(v/100,i!==j),v=>fmt(v,1),info);
  const wrong=a.flatMap((r,i)=>r.map((v,j)=>({i,j,v}))).filter(e=>e.i!==e.j).sort((a,b)=>b.v-a.v)[0];
  info(wrong.i,wrong.j);
}
