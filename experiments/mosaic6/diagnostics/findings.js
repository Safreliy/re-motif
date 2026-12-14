function verdictText(d) {
  if(DATA.preview)return DATA.verdict;
  const decisions=DATA.summary.decisions, tests=decisions.contrasts, f=decisions.forgetting;
  const e=d.effects;
  function estimate(name) {
    return signed(e[name].mean)+" п.п. "+interval(e[name].adjusted);
  }
  function conclusion(name){
    const [lo,hi]=e[name].adjusted;
    if(tests[name].effect)return "Достигнут заданный порог выигрыша.";
    if(hi<0)return "Оценка указывает на ухудшение.";
    if(hi<2&&lo>0)return "Есть небольшая прибавка, ниже заданного порога.";
    if(lo>0)return "Интервал выше нуля, точечный выигрыш меньше заданного.";
    if(hi<2)return "Заданный выигрыш не поддерживается интервалом.";
    return "Интервал допускает и нулевой эффект, и заметную пользу.";
  }
  const interaction=tests.interaction.effect?(e.interaction.mean>0?
    "Нелинейность усилила прямой перенос.":"Нелинейность ослабила прямой перенос."):
    "Взаимодействие не прошло заданную проверку величины эффекта и неопределённости.";
  const limit=f.forget_LC&&f.forget_NC?"Обе ветви уложились в допуск по забыванию.":
    "Верхняя граница забывания превышает допуск в "+[!f.forget_LC?"LC":"",!f.forget_NC?"NC":""].filter(Boolean).join(" и ")+".";
  const c=DATA.datasets["20"].c100.costs;
  const costs=k=>signed(100*(c[k+"C"].fit_s/c[k+"R"].fit_s-1),1)+"%";
  const moves=["L","N"].map(k=>{
    const r=DATA.datasets["20"].c100.switches[k].all.adapt;
    return pc(100*(r.lost+r.gained+r.changed_wrong)/r.n,1);
  });
  return `<p><b>Внутренняя SiLU.</b> ${conclusion("inner")}</p>
    <p><b>Опыт прежних задач.</b> На пробе до изменения банка ${estimate("transfer_probe")}. ${conclusion("transfer_probe")} После адаптации ${estimate("transfer")}. ${conclusion("transfer")} ${limit}</p>
    <p><b>Последние две задачи.</b> После адаптации T7 и T8 перенос в среднем составил ${signed(e.transfer.last_two)} п.п. На всех T2…T8 класс менялся в ${moves[0]} пар у L и в ${moves[1]} у N. Это включает исправления и переходы между ошибками.</p>
    <p><b>Совместный эффект.</b> ${interaction}</p>
    <p><b>Цена.</b> При одинаковых K и шагах изменение среднего времени адаптации C к R составило ${costs("L")} для L и ${costs("N")} для N. Для доступа ко всем восьми задачам NC использует ${fmt(c.NC.storage/1024,1)} КиБ, NR — ${fmt(c.NR.storage/1024,1)} КиБ.</p>`;
}

function sensitivityTable(){
  const a=DATA.sensitivity?.[view.budget];
  if(!a)return "";
  const span=arr=>interval([Math.min(...arr),Math.max(...arr)]);
  return details("Что меняется при исключении одной задачи, порядка или seed",
    table(["Контраст","Оценка","Задачи поровну","Без задачи¹","Без порядка","Без seed","Seed − / 0 / +"],
      effNames.map(k=>{
        const r=a[k];
        return [effects[k],signed(r.primary),signed(r.task_equal),interval(r.omit_task_range),
          span(Object.values(r.omit_order)),interval(r.omit_seed_range),r.seed_sign_counts.join(" / ")];
      }))+
    note("¹ Диапазон после исключения оценок одной задачи. Её воздействие на остальные шаги сохранено. Аналогично убираем один порядок или seed. Эти диапазоны не являются доверительными интервалами. В исходном среднем задачи, попавшие на T1 в одном из порядков, реже участвуют в прямом переносе."));
}
function positionDetails(d,r) {
  if(!r.by_task)return "";
  const tasks=Object.entries(r.by_task);
  return `<div class="notice">T7 и T8 в среднем · <b>${signed(r.last_two)} п.п.</b> &nbsp; Разброс по seed (σ выборки) · ${fmt(r.seed_sd)} п.п.</div>
   ${details("Перенос и активация по задачам",table(["Задача","Группа","Порядков","Выбранная разность","L · C−R","N · C−R"],
    tasks.map(([key,v])=>[key,DATA.names[key].title,v.n_orders,signed(v.mean),
      ...["transfer_L","transfer_N"].map(code=>signed(d.effects[code].by_task[key].mean))]))+
    note("Правые столбцы — перенос после адаптации при любой настройке графика. Единица измерения — процентный пункт. T1 исключена."))}`;
}

function extensionView(domain){
  const groups=DATA.extensions?.[domain]?.[view.budget];
  if(!groups)return "";
  const text={extra:"Дополнительные seed",pooled:"Объединение",fourth:"Только порядок 4",
    pooled4:"Все четыре порядка",controls_extra:"Новые контроли",controls_pooled:"Все контроли"};
  const rows=[],control=[],comparisons=[];
  for(const k of Object.keys(text)){
    const g=groups[k];
    if(!g)continue;
    const base=[text[k],g.seeds.length+" × "+g.orders.length];
    if(g.effects)rows.push([...base,...effNames.slice(0,4).map(m=>contrastCell(g.effects[m]))]);
    else {
      control.push([...base,...["growth_effect_L_adapt","growth_effect_N_adapt","plain_adapt"].map(m=>contrastCell(g.transfers[m]))]);
      comparisons.push([...base,...["nogrowth_NC","frozen_N","plain_C","cnn"].map(m=>contrastCell(g.all_tasks["NC_minus_"+m]))]);
    }
  }
  if(!rows.length&&!control.length)return "";
  const full=groups.pooled4||groups.pooled, ext=domain==="c10all";
  const absolute=full?table(["Метод","Проба","Адаптация",...(ext?[]:["Финал","Забывание, п.п. [95%]"])],
    classes.map(code=>{
      const d=full.methods[code];
      return [code,pc(d.probe),pc(d.adapt),...(ext?[]:[pc(d.final),code.endsWith("C")?
        contrastCell(full.effects["forget_"+code]):signed(d.forget)])];
    })):"";
  return details("Дополнительные повторы · K"+view.budget+(domain==="c100"?" на CIFAR-100":" на CIFAR-10"),
    (full?"<p><b>Все "+full.seeds.length+" seed × "+full.orders.length+" порядка.</b> "+
      (ext?"Отдельный переход на CIFAR-10.":"Точность по T1…T8, контрасты переноса и активации по T2…T8.")+"</p>"+absolute:"")+
    (rows.length?table(["Часть","Seed × порядки","Активация","Перенос пробы","После адаптации","Взаимодействие"],rows):"")+
    (groups.fourth?note("Дополнительный порядок · c16 → c13 → c19 → c14 → c17 → c12 → c18 → c15. Сбросы совпадают с ранее измеренными."):"")+
    (control.length?table(["Часть","Seed × порядки","Рост и перенос L","Рост и перенос N","Перенос без композиции"],control):"")+
    (comparisons.length?"<h4>NC минус соперник после адаптации"+(ext?"":" по T1…T8")+"</h4>"+
      table(["Часть","Seed × порядки","Без роста · NC","Замороженный N","Без композиции · C","CNN с нуля"],comparisons):"")+
    note("По плану до фиксации при наличии ресурсов разрешены дополнительные повторы. Разности в п.п. с 95% интервалами без поправки. Объединённые оценки включают первичные повторы и не являются независимым подтверждением. Выбор гипотез и первичных строк остаётся прежним."));
}

function pairedBudget(){
  const pair=DATA.paired_k;
  if(!pair)return "";
  const d=pair.effects;
  const labels=["K20","K100","K100 минус K20"];
  const series=["k20","k100","delta"].map((id,i)=>({name:labels[i],color:[colors.NC,colors.LC,colors.NR][i],
    values:d[id].by_position.slice(1)}));
  return details("Меняется ли перенос с числом примеров · общие 32 seed × 3 порядка",
    "<p>Описательное сравнение после открытия теста. Для каждой пары берём перенос после адаптации, усредняем L и N. Сопоставляем T2…T8 в одних и тех же порядках. Дополнительный четвёртый порядок K20 сюда не входит.</p>"+
    table(["Перенос","П.п. [95%]","Прямой","Обратный","Третий"],
      ["k20","k100","delta"].map((id,i)=>[labels[i],signed(d[id].mean,3)+" "+interval(d[id].ci95,3),
        ...d[id].by_order.map(x=>signed(x,3))]))+
    graph(series,pair.positions.map(i=>"T"+i),{title:"Перенос после адаптации и его изменение, п.п.",unit:"п.п.",zero:true})+
    note("В каждой из 256 поддержек K20 входит в K100. При перевыборе seed, задач и порядков пары сохранены. На K100 потеря меньше, но точечный эффект остаётся отрицательным. Изменилось количество примеров на всей цепочке, поэтому нельзя разделить вклад лучшего обучения предшественников и большей поддержки новой задачи. Интервалы без поправки."));
}
