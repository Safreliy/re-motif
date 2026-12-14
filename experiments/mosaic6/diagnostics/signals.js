function causalTable(data){
  const defs=[
    ["transfer","Проба C − сброс"],
    ["routes","Вклад новых маршрутов · O − H"],
    ["shared","Остаток · H − R"],
    ["fixed","Замена с прежней головой · O − F"],
    ["head","Повторная подгонка · H − F"]
  ];
  function cell(id,s){
    const r=data.effects[id+"_"+s];
    const primary=id==="transfer"&&s==="mean";
    const ci=primary?DATA.summary.c100["20"].effects.transfer_probe.adjusted:r.ci95;
    return signed(r.mean,3)+" "+interval(ci,3)+(primary?"¹":"");
  }
  return `<h3>Что именно перешло на новую задачу</h3>
    <p>До обновления банка на K20 одновременно заменяем все унаследованные новые Q исходными предками по всей цепочке родителей. Выше после адаптации вмешивались в один тип и возвращали только ближайшего родителя. Признаки меняются, поэтому проверяем и старую голову пробы, и заново подогнанную на той же поддержке. Во всех позициях T2…T8 сохраняем случаи без новых типов.</p>
    ${table(["Ветвь","Проб","С активным наследованием","Адресов с новыми Q","Доля от всех адресов"],["L","N"].map(key=>{
      const a=data.counts[key];
      return [key,a.cells,a.active,fmt(a.sites,0),pc(100*a.sites/(96*a.cells))];
    }))}
    <div class="notice"><b>Голова меняет вывод.</b> С неизменной головой исходные маршруты дают ${signed(data.effects.fixed_mean.mean,3)} п.п. к замене предками. После подгонки головы при тех же шагах и примерах разность равна ${signed(data.effects.routes_mean.mean,3)} п.п., интервал включает ноль. Чувствительность головы к изменённым признакам сама по себе не доказывает полезность новых Q для следующей задачи.</div>
    ${table(["Разность, п.п. и ДИ","L","N","В среднем","Различие N − L"],defs.map(([key,title])=>
      [title,...["L","N","mean","interaction"].map(s=>cell(key,s))]))}
    ${lineageTable(DATA.routeAudit)}
    ${note("¹ Для среднего переноса на пробе — первичный интервал с поправкой на шесть сравнений. Все остальные интервалы в таблице — обычные 95%, описательные. O — проба накопительной модели. F — замена с её неизменной головой. H — после повторной подгонки головы. R — сброс к источнику. Вклад маршрутов O − H и остаток H − R в сумме дают перенос O − R. Остаток сохраняет влияние прежних решений на обучение общих весов. Одна голова с фиксированными параметрами может завышать урон замены из-за смены распределения признаков.")}`;
}
function mechanism(){
  const block=DATA.mechanism.cum;
  const architectures=Object.keys(block);
  const rows=[];
  for(const inner of architectures){
    const d=block[inner];
    for(const type of ["p","q"]){
      const m=d.calls[type], a=m.affine,j=m.jacobian;
      const value=x=>precise(x.median)+" ["+precise(x.q10)+"; "+precise(x.q90)+"]";
      rows.push([inner+" · "+type.toUpperCase(),fmt(a.n,0),value(a),value(j),precise(m.max_gap.max)]);
    }
  }
  const definition=`<div class="columns">
    <div><h4>Неаддитивность A</h4><p>Берём две карты x, y с реального входа компонента f. Повторяем вызов на сумме и на нуле. Поправка f(0) убирает вклад постоянного сдвига.</p>
    <div class="formula"><span>Δ = f(x + y) − f(x) − f(y) + f(0)</span>
    <span>A = ‖Δ‖ / (‖f(x) − f(0)‖ + ‖f(y) − f(0)‖ + ε)</span></div></div>
    <div><h4>Изменение якобиана D</h4><p>В обеих точках распространяем назад один и тот же ненулевой вектор v. Меняющаяся производная свидетельствует о нелинейности. Одна нулевая проекция её не исключает.</p>
    <div class="formula"><span>g(z) = J(z)ᵀv</span>
    <span>D = ‖g(x) − g(y)‖ / (‖g(x)‖ + ‖g(y)‖ + ε)</span></div></div>
    </div>`;
  const stat=[];
  const layerNames={a:"A до φ",u:"φ(A)",p:"P до φ",v:"φ(P)",q:"Q до смешивания"};
  for(const inner of architectures)for(const port of ["a","u","p","v","q"]){
    const r=block[inner].signals[port];
    if(!r)continue;
    stat.push([inner+" · "+layerNames[port],fmt(r.mean,3),fmt(r.std,3),pc(100*r.negative,1),
      fmt(r.constant,0)+" / "+fmt(r.channels,0),fmt(r.insensitive,0)+" / "+fmt(r.channels,0)]);
  }
  const use=architectures.map(inner=>{
    const r=block[inner], p=r.paths;
    return [inner,fmt(r.addresses,0),fmt(r.distinct.mean,2),fmt(r.entropy.mean,2),
      ...["0","1","2"].map(k=>fmt(p[k],0)),pc(100*p["2"]/(p["0"]+p["1"]+p["2"]),1)];
  });
  const silu=block.silu;
  const perType=architectures.flatMap(inner=>{
    const groups={};
    for(const event of block[inner].transferred){
      if(event.operation!=="ancestor")continue;
      (groups[event.type]??=[]).push(event);
    }
    return Object.entries(groups).map(([id,rows])=>{
      const values=rows.map(e=>e.damage_pp);
      const net=values.reduce((a,b)=>a+b,0)/values.length;
      return [inner,"Q"+id,rows[0].born,rows.length,values.filter(v=>v>0).length,values.filter(v=>v<0).length,
        signed(net),signed(Math.min(...values))+" … "+signed(Math.max(...values))];
    });
  });
  const inherited=architectures.flatMap(inner=>block[inner].transferred.filter(r=>r.operation==="ancestor").map(r=>
    [inner,r.task,"Q"+r.type,r.born,"Q"+r.ancestor,r.address_count,r.lost,r.gained,r.flips,signed(r.delta_ce,4)]));
  put("mechanismData",`<p class="intro">Проверка K20 на фиксированной панели · seed 0, прямой порядок, обе накопительные ветви. В каждой задаче берём первые десять изображений каждого класса. Эти наблюдения описывают вызовы в обученных моделях. Для оценки точности всей процедуры служат парные сравнения выше.</p>
    ${silu?`<p class="notice">В полном Q с SiLU медиана отклонения от аддитивности — ${fmt(silu.calls.q.affine.median,3)}, изменения производной — ${fmt(silu.calls.q.jacobian.median,3)}. Признаки нелинейны внутри блока. Полезность этого свойства проверяют оценки точности независимых ветвей L и N.</p>`:""}
    ${definition}
    ${table(["Вызов","Пар карт","A · медиана [10%; 90%]","D · медиана [10%; 90%]","Макс. расхождение"],rows)}
    ${note("В каждой группе x и y соответствуют первому и последнему примерам в чередующейся по классам выборке. Нормы евклидовы, ε = 10⁻¹². Последний столбец сравнивает выходы отдельных вызовов с их значениями в быстром исполнении. Входы зафиксированы до внешней активации уровня.")}
    ${details("Сигналы и вырождение каналов",table(["Узел","Среднее","σ","Ниже нуля","Почти постоянны","Не реагируют на RGB"],stat)+
      note("Один узел — канал внутри конкретной группы, уровня и снимка. Первый критерий — σ ≤ 10⁻⁴ по всему пакету и пространству. Второй — корень из средней пространственной дисперсии по изображениям ≤ 10⁻⁴ при фиксированных координатах. Малое значение не доказывает бесполезность на других данных."))}
    ${details("Адреса и глубина нелинейности",
      table(["Банк","Адресов","Разных Q¹","Энтропия¹, бит","0 φ","1 φ","2 φ","Доля 2 φ"],use)+
      note("¹ Среднее на карту. Путь внутри Q выбирает обход или основную ветвь при каждом слиянии. Прямой обход Q не включает φ. Обход P внутри полной Q включает одну, последовательный путь через A, B, C — две. Каналы и пространственные смещения не размножают пути в этом счётчике. Это структурная доля до общего слияния."))}
    ${details("Дополнительные проверки на фиксированных картах",table(
      ["Банк","Набор","Вызов","Медиана A","Медиана D","Медиана ‖f(0)‖","Медиана суммы норм¹"],
      [["cum","Последовательность"],["reset","Сброс на T8"],["external","CIFAR-10"]].flatMap(([key,title])=>
        Object.entries(DATA.mechanism[key]||{}).flatMap(([inner,d])=>["p","q"].map(port=>{
          const r=d.calls[port];
          return [inner,title,port.toUpperCase(),precise(r.affine.median),precise(r.jacobian.median),
            precise(r.bias_norm.median),precise(r.vjp_norm.median)];
       }))))+note("¹ Сумма ‖g(x)‖ + ‖g(y)‖ по контрольному направлению. ID задач и режимы оценки зафиксированы. В последних двух группах по одному снимку на архитектуру. Сумма карт может лежать за пределами наблюдаемых активаций. Градиент сравнивается в двух самих наблюдаемых точках."))}
    <h3>Вмешательства после адаптации</h3>
    <p>За один раз меняем один тип сразу во всех его вызовах. Положительная разность точности означает, что исходное определение помогало уже обученной модели. Масштаб и распределение сигналов могут измениться. Голову и статистики нормировки не переобучаем.</p>
    <div class="controls">${choices("ablation","Воздействие",[["ancestor","Заменить предком"],["identity","Убрать внутреннюю φ"],["zero","Занулить выход"]],"ancestor")}</div>
    <div id="ablationValues"></div>
    ${perType.length?details("Где помогала замена предком после адаптации",table(
      ["Банк","Тип","Рождение","Новых задач","Хуже","Лучше","Урон, п.п.","Мин. … макс."],perType)+
      note("По одной проверке на каждой последующей задаче, в которой Q остался активным. Столбцы «Хуже» и «Лучше» относятся к точности после замены. Один ответ из 50 соответствует 2 п.п. Различия между задачами могут иметь разные знаки.")):""}
    ${inherited.length?details("Какие новые типы пережили смену задачи",table(["Ветвь","Задача","Тип","Рождён","Замена","Групп","Потери","Исправл.","Смены","ΔCE"],inherited)+
      note("Только активные унаследованные определения. Сравнение с их родителем после адаптации. Нумерация локальна для каждой цепочки. Повторные измерения на тех же изображениях зависимы.")):""}
    ${DATA.decomposition?causalTable(DATA.decomposition):""}`);
  const labels={P_source:"P исходные",Q_source:"Q исходные",Q_new:"Q этой задачи",Q_inherited:"Q унаследованные"};
  function draw(op){
    const records=[];
    for(const inner of architectures)for(const [kind,description] of Object.entries(labels)){
      const r=block[inner].effects[kind]?.[op];
      if(!r)continue;
      records.push([inner+" · "+description,fmt(r.n,0),r.worse+" / "+r.same+" / "+r.better,
        pc(100*r.flips/r.trials,2),signed(r.mean_pp,3),signed(r.delta_ce,4)]);
    }
    put("ablationValues",table(["Типы","Замен","Хуже / равно / лучше","Смена ответа","Урон, п.п.","ΔCE"],records)+
      note("Одна замена — один тип в одном снимке. Урон равен точности до минус точность после. ΔCE — ошибка после минус ошибка до. Для исходных P и Q предок — левый ребёнок, для новых Q — записанный родитель. Строки не суммируются в общий вклад."));
  }
  change("ablation",draw);draw("ancestor");
}

function lineageTable(groups){
  if(!groups)return "";
  const rows=Object.entries(groups).map(([name,row])=>[name,
      ...[1,2,3].map(i=>fmt(row.lineage_lengths[i]||0,0)),
      pc(100*row.total.changes_fixed/(500*row.total.n)),
      pc(100*row.total.changes_refit/(500*row.total.n))]);
  const byPosition=groups.L.positions.map((lin,j)=>{
    const pair=[lin,groups.N.positions[j]];
    return ["T"+(2+j),...pair.map(q=>pc(100*q.active/q.sites)),
      ...pair.map(q=>signed(q.fixed_pp,3)),...pair.map(q=>signed(q.refit_pp,3))];
  });
  return details("Глубина родословной и эффект отката по позициям",
    table(["Ветвь","1 изменение","2 изменения","3 изменения","Смены класса F","Смены класса H"],rows)+
    note("Первые три числа — адреса с указанным количеством последовательных изменений Q от исходного предка. Внутри самого блока глубина вычисления одинакова. Доли смены класса считаются относительно O по всем запросам, включая неизменившиеся случаи.")+
    table(["Позиция","Адреса L","Адреса N","O − F · L","O − F · N","O − H · L","O − H · N"],byPosition)+
    note("Доля адресов с унаследованными блоками и разность точностей в п.п. на 60 переходах в каждой позиции и ветви. Связь с номером позиции нельзя отделить от различий состава задач."));
}
