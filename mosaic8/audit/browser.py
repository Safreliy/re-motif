"""Self-contained reader of precomputed paired estimates. No reranking or fitting."""
import json
from pathlib import Path


def compact(record):
    def stats(metric):
        row=record[metric]
        return [row[k] for k in ('candidate','control','delta','ci95','candidate_seeds','wins','losses')]
    return [record['queries'],stats('ndcg10'),stats('recall50')]


def rows(ce, acceleration):
    out = []
    for domain,label in [('pg','PostgreSQL'),('fiqa','FiQA')]:
        for series, source in [('C/E',ce['domains'][domain]['comparisons']),
                               ('D',acceleration['comparisons'])]:
            for name,data in source.items():
                slices = data['scores'] if series=='C/E' else data[domain]
                for segment,record in slices.items():
                    if segment!='all' and domain=='fiqa':
                        continue
                    segment_label = label if segment=='all' else label+' · '+segment.upper()
                    candidate,control = name.split(' vs ')
                    out.append([series,segment_label,candidate,control,*compact(record)])
    return out


def panel(ce, acceleration):
    data=rows(ce,acceleration)
    payload = json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    script = Path(__file__).with_name('browse.js').read_text(encoding='utf8')
    return ('''<details id="reader"><summary>Сравнить варианты C/E и D на выбранном срезе</summary>
    <p>Это просмотр уже рассчитанных пар. Набор методов определён до открытия теста.
    Чтобы найти модель, введите часть имени, например <code>axes</code>, <code>lora</code>
    или <code>pg5r</code>. Показано изменение относительно указанного справа контроля.
    Интервалы парные, без поправки за просмотр множества сравнений.</p>
    <div class="filters">
      <label>Серия<select id="series"><option>C/E</option><option>D</option></select></label>
      <label>Запросы<select id="segment"><option>PostgreSQL</option><option>PostgreSQL · EN</option>
        <option>PostgreSQL · RU</option><option>FiQA</option></select></label>
      <label>Метрика<select id="metric"><option>nDCG@10</option><option>Recall@50</option></select></label>
      <label>Фильтр имён<input id="filter" type="search" placeholder="Все варианты"></label>
    </div>
    <p id="used" aria-live="polite"></p>
    <div class="scroll" tabindex="0"><table><thead><tr>
      <th>Метод</th><th>Оценка</th><th>Контроль</th><th>Оценка</th><th>Δ</th>
      <th>95% интервал</th><th>+ / −</th><th>По seed</th>
    </tr></thead><tbody id="comparison"></tbody></table></div>
    <p class="muted">В столбце «По seed» указаны оценки метода в порядке 81–83 для
    C/E и 17–19 для D. Одна оценка означает единственный прогон. Счётчики + / −
    относятся к вопросам. Методы C/E и D сравниваются каждый со своим эталоном.</p>
    <noscript>Для фильтрации нужен JavaScript. Основные сравнения доступны в таблицах выше.</noscript>
    </details>'''
    + f'<script type="application/json" id="rows">{payload}</script><script>{script}</script>')
