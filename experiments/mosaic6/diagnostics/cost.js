const methodLabel={
  LR:"LR",LC:"LC",NR:"NR",NC:"NC",frozen_L:"Замороженный L",frozen_N:"Замороженный N",
  nogrowth_LR:"Без роста · LR",nogrowth_LC:"Без роста · LC",nogrowth_NR:"Без роста · NR",nogrowth_NC:"Без роста · NC",
  plain_R:"Без композиции · R",plain_C:"Без композиции · C",cnn:"CNN с аугментацией"
};
function controlsTable(){
  if(!DATA.controls)return "";
  const d=DATA.controls.c100[view.budget], costs=DATA.controlCosts[view.budget];
  const exp=DATA.controls.c10all[view.budget];
  const rows=Object.keys(methodLabel).filter(k=>d.methods[k]);
  const stationary=table(["Метод","Проба","Адаптация","Финал","Забывание, п.п.","Секунд¹","Хранение, КиБ"],
    rows.map(k=>{
      const r=d.methods[k], c=costs[k];
      return [methodLabel[k],k==="cnn"?"—":pc(r.probe),pc(r.adapt),pc(r.final),signed(r.forget),
        fmt(c.fit_s,3),fmt(c.storage/1024,1)];
    }));
  const ext=table(["Метод","Проба","Адаптация"],rows.map(k=>{
    const r=exp.methods[k];return [methodLabel[k],k==="cnn"?"—":pc(r.probe),pc(r.adapt)];
  }));
  return `<h3>Сопоставимые контроли</h3>
    <p>Первые три seed и три порядка. Сопоставляем одинаковые задачи и поддержки. Усредняем все позиции, включая T1. Для основных ветвей эта таблица использует сокращённую выборку.</p>
    ${stationary}
    <div class="notice"><b>NC против CNN после адаптации.</b> Разность ${contrastCell(d.all_tasks.NC_minus_cnn)} п.п. с обычным 95% интервалом. В общей точке по времени остаётся ${pc(d.methods.NC.equal_time.coverage*100,1)} сравнений. NC успевает выполнить пробу и в среднем ${fmt(d.methods.NC.equal_time.steps,1)} шага адаптации, CNN — ${fmt(d.methods.cnn.equal_time.steps,1)} шагов. Предобучение в этот лимит не входит.</div>
    ${note("¹ Адаптация одной задачи без предобучения и проверок. Хранение включает доступ к восьми пройденным задачам. Для CNN нет линейной пробы, обучение с нуля длится 400 шагов, 25 600 предъявлений. На шаге 0 её веса случайны. Батчи выбираются с возвращением, поэтому число уже использованных уникальных изображений CNN в промежуточной точке нельзя приравнять к размеру поддержки.")}
    ${details("Условия сравнения и вычислительные бюджеты",
      "<p>Замороженный банк не меняет ни общие веса, ни карту. В контроле без роста веса обновляются, но вместо создания нового типа доступно переназначение существующего. Обычная раздельная свёрточная сеть без композиции использует те же уровни, по одной пространственной свёртке на канал, без поиска определений. CNN с аугментацией обучается отдельно с нуля. Контроли без фабрики не несут затрат на поиск программ.</p>"+
      table(["Метод","Источник, с","Шагов пробы","Адаптация, шагов","Показов¹","Итого на задачу, с²"],rows.map(k=>{
        const c=costs[k];
        return [methodLabel[k],fmt(c.source.fit_s,2),c.probe_steps,c.steps,fmt(c.steps*c.batch,0),
          fmt(c.position.at(-1).amortized_s,3)];
      }))+note("¹ Только шаги адаптации. ² С распределением полного обучения источника на восемь задач."))}
    ${controlEffects(d)}
    ${details("Точность контролей при общем лимите времени",equalPanel(d,methodLabel)+note("Бюджет задаёт самый быстрый из 13 методов для данной задачи, порядка и seed. Если хотя бы один метод не успевает завершить пробу, ячейку исключаем у всех. При нулевом охвате результат не определён. Сравнение четырёх ветвей выше использует свой бюджет."))}
    ${details("Те же контроли на CIFAR-10",ext+equalPanel(exp,methodLabel))}
    ${pairTime()}${independentPanel()}${counterPanel()}`;
}
function costsPanel(){
  const panel=DATA.datasets?.[view.budget]?.c100;
  if(!panel)return;
  const costs=panel.costs, arch=DATA.architectures;
  const metrics={
    fit_s:["Адаптация очередной задачи, с",3],
    retained_bytes:["Для вывода на всех виденных задачах, КиБ",1,1024],
    resume_bytes:["С учётом следующего старта, КиБ",1,1024],
    amortized_s:["На одну задачу с учётом предобучения, с",2],
    cumulative_s:["Накопленное время адаптации, с",2],
    probe_s:["До завершения пробы, с",3]
  };
  const architectureNames={identity:"L · общие веса",silu:"N · общие веса",plain:"Без композиции",cnn:"CNN с нуля",
    deep:"Три свёртки на канал",untied:"Независимые веса"};
  const header=`<p class="intro">Один источник оплачиваем один раз за цепочку. В базовом сравнении время адаптации включает чтение состояния, пробу, выбор программы и обновления. Оценки на проверочных данных и запись результатов исключены.</p>
    ${table(["Ветвь","Источник, с","Проба, с","Адаптация¹, с","σ, с","С источником², с","Состояния, КиБ"],
      classes.map(k=>{
        const r=costs[k];
        return [k,fmt(r.source.fit_s),fmt(r.position.reduce((a,b)=>a+b.probe_s,0)/r.position.length,3),
          fmt(r.fit_s,3),fmt(r.fit_sd,3),fmt(r.position.at(-1).amortized_s,3),fmt(r.storage/1024,2)];
      }))}
    ${note("¹ Включает пробу. σ по задачам, seed и порядкам описывает разброс времени, не ошибку оценки. ² Средняя адаптация плюс полное обучение источника, делённое на восемь. Состояния — все сохранённые модели, необходимые для вывода после T8.")}
    <div class="controls">${choices("resourceChoice","Что измеряем",Object.entries(metrics).map(([k,v])=>[k,v[0]]),"retained_bytes")}</div>
    <div id="expenseGraph"></div>
    <p>При сбросе R для старых задач нужны отдельные обученные экземпляры, хотя одинаковые запуски в разных порядках считались один раз. Для продолжения работы в R также нужен исходный банк. Накопление C обслуживает старые задачи из последнего состояния. Накладные расходы файлов PT включены. Исследовательские снимки и сжатые архивы отчёта учитываются отдельно.</p>`;
  const count=table(["Архитектура","Общие веса¹","Голова","Параметры²","Млн MAC","Внутренние φ","B1, мс","B64, изобр./с"],
    Object.keys(architectureNames).filter(k=>arch[k]&&(DATA.depth||!["deep","untied"].includes(k))).map(k=>{
      const r=arch[k], times=r.measurements;
      return [architectureNames[k],fmt(r.shared,0),fmt(r.head,0),fmt(r.one_task,0),fmt(r.mac/1e6,3),
        fmt(r.inner_scalars,0),fmt(times["1"]?.ms,3),fmt(times["64"]?.images_s,0)];
    }));
  const timing=DATA.latency;
  const description=`<h3>Цена одного прямого прохода</h3>
    ${count}
    ${note("¹ Между задачами. У CNN с нуля собственный экстрактор признаков. ² Признаки и одна голова на пять классов. Число MAC включает свёртки с нулевым краем и линейный слой. Две арифметические операции на MAC дают приближение FLOPs без нормировок, функций активации, сложений пропусков и усреднения.")}
    <p>В VI сами 16 фильтров содержат ${fmt(arch.silu.bank,0)} параметра. В общей части также есть проекция RGB, поканальная нормировка и матрицы смешивания. Исходная голова на 50 выходов хранит ещё ${fmt(arch.silu.source_head,0)} параметров. Внешняя голова на 10 классов содержит 2 570.</p>
    ${timing?details("Как измеряли задержку на RTX 5070 Ti",`<p>Реальная поддержка c12, K20, seed 0. Пакеты из одного и 64 изображений уже находятся в памяти GPU. Модель в режиме оценки FP32, TF32 выключен. После ${timing.config.warm} разогревочных проходов порядок моделей циклически меняется, перед каждым блоком ещё три прохода. Приведена медиана средних по ${timing.config.repeats} повторов. При B1 синхронизация после каждого вызова. Для B64 синхронизация ограничивает весь блок. Загрузка модели, перенос данных и смена задачи исключены.</p>`+
    table(["Граф","B1, диапазон мс","B64, диапазон мс"],Object.keys(timing.models).map(k=>
      [architectureNames[k],...["1","64"].map(b=>{const r=arch[k].measurements[b].samples_ms;return fmt(Math.min(...r),3)+"…"+fmt(Math.max(...r),3)})]))):""}`;
  put("resources",header+description+controlsTable());
  function draw(field){
    const [title,precision,divisor=1]=metrics[field];
    const series=classes.map(k=>({name:k,color:colors[k],values:costs[k].position.map(p=>p[field]/divisor)}));
    put("expenseGraph",graph(series,series[0].values.map((_,i)=>"T"+(i+1)),{title,precision}));
  }
  change("resourceChoice",draw);draw("retained_bytes");
}

function equalPanel(d,labels) {
  const rows=Object.keys(labels).filter(k=>d.methods[k]).map(k=>{
    const a=d.methods[k].equal_time;
    return [labels[k],pc(a.accuracy),fmt(a.budget,3),fmt(a.seconds,3),fmt(a.steps,1),pc(100*a.coverage,2)];
  });
  return table(["Вариант","Точность","Бюджет, с","Занято, с","Шагов","Охват"],rows);
}
function contrastCell(record){
  return signed(record.mean)+" "+interval(record.ci95);
}
function controlEffects(d){
  const first=table(["После адаптации по T1…T8","L · п.п. [95%]","N · п.п. [95%]"],
    [["nogrowth_","C − C без роста"],["frozen_","C − заморозка"],["plain_C","C − обычная сеть с переносом"],["cnn","C − CNN с нуля"]].map(([id,title])=>
      [title,...["L","N"].map(m=>contrastCell(d.all_tasks[m+"C_minus_"+id+(id==="nogrowth_"?m+"C":id==="frozen_"?m:"")]))]));
  const transfers=table(["C − R по T2…T8","Проба · п.п. [95%]","После адаптации · п.п. [95%]"],
    [["main_L","L с ростом"],["nogrowth_L","L без роста"],["growth_effect_L","Разность переносов L"],
     ["main_N","N с ростом"],["nogrowth_N","N без роста"],["growth_effect_N","Разность переносов N"],
     ["plain","Без композиции"]].map(([id,name])=>[name,...["probe","adapt"].map(k=>contrastCell(d.transfers[id+"_"+k]))]));
  return details("Меняет ли рост пользу переноса",transfers+
    note("Разность переносов равна (C − R) с рождением типов минус (C − R) с переназначением существующих. Это эффект процедуры с ростом относительно конкретного контроля. Возможны разные пути последующей оптимизации.")+first+
    note("Три seed, три порядка. Интервалы вторичных сравнений без поправки на множественность."));
}
function counterPanel() {
  if(!DATA.counter||view.budget!=="20")return "";
  const names=[["L_probe","L · проба"],["N_probe","N · проба"],["L_adapt","L · адаптация"],["N_adapt","N · адаптация"]];
  function counter(domain){
    const group=DATA.counter[domain];
    return table(["Ветвь","R","S","C","S − R · п.п. [95%]","C − S · п.п. [95%]"],
      names.map(([id,t])=>[t,...group.means_reset_longer_cum[id].map(v=>pc(v)),
        contrastCell(group.effects[id+"_longer_minus_reset"]),contrastCell(group.effects[id+"_cum_minus_longer"])]));
  }
  return `<h3>Что объясняет дополнительное обучение</h3>
    <p>K20 · три seed и три порядка. В варианте S исходный банк получает ещё 120 × (i − 1) шагов на данных источника перед переходом к позиции i. Так у S и C совпадает число обновлений общих весов. Дополнительные шаги выполняются с батчем 64.</p>
    <h4>CIFAR-100 · T2…T8</h4>${counter("c100")}
    ${details("CIFAR-10 · после восьми задач либо 960 дополнительных шагов",counter("c10all"))}
    ${note("У R исходное предобучение без продления. У C за плечами другие целевые задачи. Контроль не выравнивает работу временных голов и поиска на них. Сравнение C − S объединяет смену данных, историю маршрутов и специализацию. Интервалы описательные.")}`;
}
function independentPanel(){
  if(!DATA.depth)return "";
  const k=view.budget,d=DATA.depth.c100[k], costs=DATA.depthCosts[k];
  const bases={silu:"Общий банк",untied:"Отдельные веса",deep:"Три свёртки по каналам"};
  const labels={};
  for(const [key,name] of Object.entries(bases))for(const mode of ["R","C"])
      labels[key+"_"+mode]=name+" · "+mode;
  const results=table(["Вариант","Проба","Адаптация","Финал","Забывание, п.п.","Источник, с","Адаптация, с","КиБ"],
    Object.entries(labels).map(([id,name])=>{
      const x=d.methods[id];
      return [name,pc(x.probe),pc(x.adapt),pc(x.final),signed(x.forget),fmt(costs[id].source.fit_s),fmt(costs[id].fit_s,3),fmt(costs[id].storage/1024,1)];
    }));
  const external=DATA.depth.c10all[k];
  function contrasts(group,title){
    return table([title,"Проба C − R, п.п. [95%]","Адаптация C − R, п.п. [95%]"],
      Object.entries(bases).map(([id,name])=>[name,contrastCell(group.transfers[id+"_probe"]),contrastCell(group.transfers[id+"_adapt"])]));
  }
  const profile=DATA.depthProfile?
    "<h4>Задержка при фиксированных картах</h4>"+
    table(["Вариант","B1, мс","B64, мс","B64, изобр./с"],Object.entries(bases).map(([id,name])=>{
      const r=DATA.depthProfile[id];
      return [name,fmt(r["1"].ms,3),fmt(r["64"].ms,3),fmt(r["64"].images_s,0)];
    }))+note("Отдельное измерение p08 на тех же RGB c12 при K20, что и p07. В p07 у N разрешён рост."):"";
  return details("Отдельные веса и контроль глубины без роста",
    "<p>Карты фиксированы, поиска и роста нет. В первом контроле 288 мест получают собственные фильтры с теми же начальными значениями, что у 16 общих. Они могут расходиться уже при обучении источника. В другом контроле на каждом уровне работают три последовательные поканальные свёртки с двумя SiLU. Глубина одинакова, различаются связи, число весов и MAC.</p>"+results+
    table(["Контраст · T1…T8","Разность, п.п. [95%]"],
      [["Общий банк − отдельные веса, C",contrastCell(d.all_tasks.tied_minus_untied)],
       ["Общий банк − три свёртки, C",contrastCell(d.all_tasks.tied_minus_deep)]])+
    contrasts(d,"CIFAR-100 · T2…T8")+equalPanel(d,labels)+profile+
    "<h4>CIFAR-10</h4>"+table(["Вариант","Проба","Адаптация"],Object.entries(labels).map(([id,name])=>
      [name,pc(external.methods[id].probe),pc(external.methods[id].adapt)]))+contrasts(external,"CIFAR-10")+
    table(["Контраст после адаптации","Разность, п.п. [95%]"],
      [["Общий банк − отдельные веса, C",contrastCell(external.all_tasks.tied_minus_untied)],
       ["Общий банк − три свёртки, C",contrastCell(external.all_tasks.tied_minus_deep)]])+
    note("Три seed и три порядка, обычные 95% интервалы. На CIFAR-10 сравнение относится к одной внешней задаче."));
}
function pairTime(){
  if(!DATA.pairtime)return "";
  function at(domain){
    const data=DATA.pairtime[domain][view.budget];
    return table(["NC − метод","Пары","Лимит, с","NC, шагов","Метод, шагов","Δ секунд¹","NC","Метод","П.п."],
      Object.entries(data).map(([name,r])=>[methodLabel[name],r.matched+" / "+r.n,
        fmt(r.budget,3),fmt(r.NC.steps,1),fmt(r.other.steps,1),signed(r.seconds_gap,3),
        pc(r.NC.accuracy),pc(r.other.accuracy),signed(r.difference_pp,3)]));
  }
  return details("Одинаковый лимит для пары методов",
    "<p>Дополнительная проверка чувствительности. Для каждого соперника заново определяем лимит для пары по меньшему времени полного обучения. Выбираем последнюю успевшую точку. Одной и той же NC в разных строках может достаться разное число обновлений.</p>"+
    "<h4>CIFAR-100 · T1…T8</h4>"+at("c100")+"<h4>CIFAR-10 · отдельно</h4>"+at("c10all")+
    `<p>В CIFAR-100 для CNN осталось ${DATA.pairtime.c100[view.budget].cnn.matched} из 72 пар. При одинаковом лимите NC заняла в среднем на ${fmt(DATA.pairtime.c100[view.budget].cnn.seconds_gap,3)} с больше. Для CIFAR-10 ни одна пара с CNN не уложилась в лимит. Прочерк означает, что сравнение недоступно.</p>
    <p>Выпали все сопоставления c12 и c10all. Остальные семь задач вошли целиком. При полном числе шагов сохраняются результаты всех задач. У CNN после 120 шагов следующая точка лишь на шаге 200. Из этого сравнения нельзя заключить, что NC быстрее.</p>`+
    details("Почему выпали именно эти задачи",
      "<p>Измеряем время с запуска подготовки модели до шага 0. По три независимых запуска CNN на задачу сравниваются с тремя порядками. Учитываем один и тот же запуск при каждом порядке.</p>"+
      table(["Задача","Минимум, мс","Максимум, мс","Исключённые пары"],Object.entries(DATA.startup[view.budget]).map(([id,r])=>
        [id,fmt(1000*r.first_cnn_min),fmt(1000*r.first_cnn_max),r.excluded+" / "+r.logical]))+
      "<p>Тренер запускается как скрипт. Модуль CNN импортирует его повторно, создавая отдельный кэш изображений. Первая задача каждого набора читает архив заново. Стоимость самого чтения отдельно не замеряли. Время сохранено без вычитания предполагаемой задержки.</p>")+
    note("¹ Разница фактически использованного времени на последней доступной точке, NC минус соперник. Шаги адаптации не включают 40 шагов головы. CNN стартует с нуля. Предобучение и оценка на запросах не входят во время. Это дополнительный анализ после открытия оценок."));
}
