"""Assemble a self-contained offline VI report from verified summaries and model traces."""
import argparse
import hashlib
import json
from pathlib import Path

from .codec import browser
from .replay import verify
from .mechanism import by_architecture

HERE = Path(__file__).resolve().parent
DOCS = Path("docs/mosaic6")
DIAGNOSTICS = DOCS/"diagnostics"
LABELS = {
    "c10": "Ландшафты|облако|лес|гора|равнина|море",
    "c11": "Крупные животные|верблюд|крупный рогатый скот|шимпанзе|слон|кенгуру",
    "c12": "Млекопитающие среднего размера|лиса|дикобраз|опоссум|енот|скунс",
    "c13": "Беспозвоночные|краб|омар|улитка|паук|червь",
    "c14": "Люди|младенец|мальчик|девочка|мужчина|женщина",
    "c15": "Рептилии|крокодил|динозавр|ящерица|змея|черепаха",
    "c16": "Мелкие млекопитающие|хомяк|мышь|кролик|землеройка|белка",
    "c17": "Деревья|клён|дуб|пальма|сосна|ива",
    "c18": "Транспорт I|велосипед|автобус|мотоцикл|пикап|поезд",
    "c19": "Транспорт II|газонокосилка|ракета|трамвай|танк|трактор",
    "c10all": "CIFAR-10|самолёт|автомобиль|птица|кошка|олень|собака|лягушка|лошадь|корабль|грузовик"
}


def read(path):
    return json.loads(Path(path).read_bytes())


def names():
    tasks = read("docs/mosaic5/splits.json")['tasks']
    out = {}
    for key,words in LABELS.items():
        title,*labels = words.split('|')
        classes = tasks[key]['classes']
        if len(labels)!=len(classes):
            raise ValueError(key)
        out[key] = dict(title=title,labels=labels,classes=classes)
    return out


def traces(paths):
    result = []
    for path in paths:
        for job in read(path)['jobs']:
            if 'trace' not in job:
                continue
            task = job['task']
            record = job['trace']
            blob = (path.parent/record['archive']).read_bytes()
            checks = verify(job,path.parent)
            if not checks or max(r['max_abs'] for r in checks)>1e-3:
                raise ValueError("logit mismatch "+job['path'])
            result.append(dict(**record, task=task, checks=checks,
                               model=browser(blob,task), snapshot=job['path'],
                               label=task+" · "+job["config"]["inner"]+" · "+job["path"]))
    return result


def combine(files):
    return '\n'.join((HERE/f).read_text(encoding='utf8') for f in files)


def render(data):
    scripts = ['engine.js','charts.js','findings.js','results.js','design.js','signals.js','cost.js','errors.js','history.js','path.js','timeline.js','viewer.js','start.js']
    js = combine(scripts)
    styles = combine(['report.css','viewer.css'])
    if '</script' in js.lower() or '</style' in styles.lower():
        raise ValueError("unsafe inline asset")
    payload = json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    template = combine(['report.html'])
    return (template.replace('@@CSS@@',styles).replace('@@JS@@',js)
            .replace('@@DATA@@',payload.replace('<',r'\u003c')).encode('utf8'))


def preview(summary, jobs):
    from .preview_only import charts
    sample = read(summary)
    for variants in sample.values():
        if '100' not in variants:
            variants['100'] = dict(variants['20'],k=100)
    return dict(preview=True,**charts(),summary=sample,traces=traces(jobs),names=names(),
                mechanism=dict(cum=by_architecture(read(jobs[0])['jobs'])),
                verdict='<b>Тест интерфейса.</b> Сводные числа искусственные. Встроенная трасса — проверка на development.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture',type=Path,help="UI development only, output restricted to scratch/")
    parser.add_argument('--jobs',type=Path,nargs='+',help="UI development traces")
    parser.add_argument('--output',type=Path,default=Path("REPORT-MOSAIC-6.html"))
    parser.add_argument('--recount',action='store_true',help="Reaggregate class streams and check hashes")
    parser.add_argument('--check',action='store_true',help="Rebuild and compare; do not write")
    args = parser.parse_args()
    if args.fixture:
        if not args.jobs or args.recount or not args.output.resolve().is_relative_to(Path("scratch").resolve()):
            raise ValueError("fixture requires --jobs and output inside scratch/")
        data=preview(args.fixture,args.jobs)
    else:
        from .build import assemble
        if args.jobs:
            raise ValueError("official build uses only the frozen trace panel")
        data=assemble(traces,names,args.recount)
    raw=render(data)
    if args.check:
        if args.output.read_bytes()!=raw:
            raise ValueError("stored HTML differs from the current data or rendering code")
    else:
        args.output.write_bytes(raw)
    print(args.output,len(raw),hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    main()
