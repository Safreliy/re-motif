"""Extract selected pilot metrics from reviewed local summaries."""
from pathlib import Path
import json
import math
import hashlib
import sys

ROOT = Path(__file__).resolve().parent


def replay(d):
    rows = d['rows']
    if d['fields']!=['routed','layer_update_bf16','layer_output']:
        raise ValueError('field order')
    for src,n,label in [('data',4,'техника 4'),('data',17,'техника 17'),('prose/data',4,'проза 4')]:
        ref = [r for r in rows if r['source']==src and r['model']=='teacher'][:n]
        ids = {r['doc']:r for r in ref}
        if len(ids)!=n:
            raise ValueError('teacher docs')
        for model in sorted({r['model'] for r in rows}-{'teacher'}):
            subset = [r for r in rows if r['model']==model and r['source']==src and r['doc'] in ids]
            if len(subset)!=n or len({r['doc'] for r in subset})!=n:
                raise ValueError('unpaired replay')
            for r in subset:
                if any(r[k]!=ids[r['doc']][k] for k in ('token_sha','n','norm2')):
                    raise ValueError('teacher mismatch')
            for i,field in enumerate(d['fields']):
                value = math.fsum(r['err2'][i] for r in subset)/math.fsum(r['norm2'][i] for r in subset)
                if model=='repeat' and value!=0:
                    raise ValueError('identity mismatch')
                yield 'B',label,'dev',model,field,value,'NMSE'


def extract(d):
    if isinstance(d,dict) and 'inventory' in d and 'sources' in d and 'prose' in d:
        if len(d['inventory'])!=426 or sum(math.prod(v) for v in d['inventory'].values())!=2796027904:
            raise ValueError('dense inventory')
        for name,part in [('pilot',d),('prose',d['prose'])]:
            for method in ('bank40','io','internal','dense4'):
                m=[x['metrics'][method] for x in part['rows']]
                yield 'E',name,'dev',method,'PPL',math.exp(math.fsum(x['nll'] for x in m)/sum(x['targets'] for x in m)),'PPL'
    elif isinstance(d,dict) and '0' in d and 'packed_nmse' in d['0']:
        for layer,r in d.items():
            for f in ('packed_nmse','control_nmse','delta','payload'):
                yield 'E',f"L{int(layer):02d}",'dev','DP6',f,r[f],('байт' if f=='payload' else 'NMSE')
    elif 'memory' in d and 'token_sha_i32' in d:
        for bits,mem in d['memory'].items():
            mode = 'q'+bits
            if mem['packed_bytes']!=160003584*(16*int(bits)+2):
                raise ValueError('PLE bytes')
            for field in ('packed_bytes','peak_allocated','peak_reserved','physical_used'):
                yield 'E','PLE','—',mode,field,mem[field],'байт'
            for layer in (1,2,3):
                part = [r for r in d['rows'] if r['bits']==int(bits) and r['layer']==layer]
                if len(part)!=8 or {str(r['doc']) for r in part}!=set(d['token_sha_i32']):
                    raise ValueError('PLE coverage')
                for a,b,field in [('error','power','NMSE выхода'),('overlap','slots','Совпадение top8')]:
                    yield 'E',f'L{layer:02}','dev',mode,field,math.fsum(r[a] for r in part)/math.fsum(r[b] for r in part),'доля'
    elif 'order' in d and 'train_unique' in d:
        if len(d['dev'])!=17 or set(d['order'])!=set(range(16)):
            raise ValueError('PLE heads')
        for method,size in d['bytes'].items():
            yield 'E','PLE dev17','dev',method,'Бюджет',size,'байт'
            for field in ('out','overlap','unchanged'):
                yield 'E','PLE dev17','dev',method,field,math.fsum(r['metrics'][method][field] for r in d['dev'])/17,'доля'
    elif 'token_sha_i32' in d and 'rows' in d:
        for layer,model in sorted({(r['layer'],r['model']) for r in d['rows']}):
            for label,ids in [('техника',range(300000,300004)),('проза',range(350000,350004))]:
                part = [r for r in d['rows'] if r['layer']==layer and r['model']==model and r['doc'] in ids]
                if len(part)!=4 or {r['doc'] for r in part}!=set(ids):
                    raise ValueError('propagation docs')
                for f,g,name in [('error','power','NMSE выхода'),('x_error','x_power','NMSE входа экспертов'),('overlap','n','Совпадение top8')]:
                    val = math.fsum(r[f] for r in part)/math.fsum(r[g] for r in part)
                    yield 'B',f'L{layer:02} '+label,'dev',model,name,val,'доля'
    elif 'train_unique' in d and 'docs' in d:
        docs = [r for r in d['docs'] if r.get('split','dev')=='dev']
        if sorted(r['doc'] for r in docs)!=list(range(300000,300004)):
            raise ValueError('PLE docs')
        for method,metrics in docs[0]['metrics'].items():
            for field in metrics:
                yield 'E','PLE L01','dev',method,field,math.fsum(r['metrics'][method][field] for r in docs)/4,'доля'
            yield 'E','PLE L01','dev',method,'Бюджет',d['bytes'][method],'байт'
    elif isinstance(d,dict) and '0' in d and isinstance(d['0'],list) and len(d['0'])==256:
        yield 'B','40 слоёв','calibration','DP6','Нулевые эксперты',sum(v.count(0) for v in d.values()),'карт'
    elif isinstance(d,dict) and '0' in d and 'bits' in d['0'] and 'calibration_sha256' in d['0']:
        yield 'B','40 слоёв','calibration','DP6','Тензоры',sum(r['payload'] for r in d.values()),'байт'
    elif 'captures' in d:
        yield 'A','40 слоёв','dev','Реестр','Файлы',len(d['captures']),'файл'
    elif '0' in d and 'payload' in d['0'] and 'dev' in d['0']:
        yield 'B','40 слоёв','dev','B7' if d['0']['path'].endswith('_B7.pt') else 'K176','Файлы',sum(x['bytes'] for x in d.values()),'байт'
    elif 'winner' in d and 'scores' in d:
        for k,v in d['scores'].items():
            yield 'B','4 слоя','dev','K'+k,'Геометрическое среднее',v,'NMSE'
    elif 'payload_by_dtype' in d:
        shards=d['shards']
        if [r['path'] for r in shards]!=[f'model/model-{i:05}-of-00033.safetensors' for i in range(1,34)]:
            raise ValueError('incomplete shards')
        for key in ('sha256','header_sha256'):
            if len({bytes.fromhex(r[key]) for r in shards if len(r[key])==64})!=33:
                raise ValueError(key)
        if sum(r['keys'] for r in shards)!=d['keys'] or sum(r['bytes']-r['header_bytes'] for r in shards)!=sum(d['payload_by_dtype'].values()):
            raise ValueError('inventory mismatch')
        for key,n in d['payload_by_dtype'].items():
            yield 'E','FP8','dev','Инвентарь',key,n,'байт'
    elif 'energy' in d and 'counts' in d and 'order' in d:
        if d['depth']!=40 or d['split']!='calibration' or sum(r['tokens'] for r in d['docs'])!=5376:
            raise ValueError('energy inputs')
        for rank in ('energy','counts'):
            for measure in ('energy','counts'):
                fractions=[]
                for i in range(40):
                    ids=sorted(range(256),key=lambda j:-d[rank][i][j])[:138]
                    values=d[measure][i]
                    if sum(d['counts'][i])!=5376*8:
                        raise ValueError('assignments')
                    fractions.append(sum(values[j] for j in ids)/sum(values))
                yield 'A','138 из 256','calibration',rank,measure,sum(fractions)/40,'доля'
    elif 'contrasts' in d and 'summary' in d:
        for pair,c in d['contrasts'].items():
            kl=math.fsum(x['direct_kl_sum'][pair] for x in d['rows'])/c['targets']
            if not math.isclose(kl,c['kl'],abs_tol=1e-9):
                raise ValueError('direct KL')
            yield 'B',f"40 слоёв, n={c['targets']}",'dev',pair,'KL',kl,'нат/цель'
        yield from extract({k:v for k,v in d.items() if k!='contrasts'} | {'tokenizer':None})
    elif 'summary' in d and 'tokenizer' in d and 'rows' in d:
        if d.get('prose'):
            for a,scope,*rest in extract(dict(d['prose'],tokenizer=d['tokenizer'])):
                yield a,'Проза '+scope,*rest
        for method,r in (d.get('sql') or {}).items():
            if sum(x['pred']==x['gold'] for x in r['rows'])!=r['correct']:
                raise ValueError('SQL score')
            yield 'D','SQL','dev',method,'Точность',r['correct']/r['n'],'доля'
        rows=d['rows']
        if len({r['id'] for r in rows})!=len(rows):
            raise ValueError('duplicate documents')
        for method,total in d['summary'].items():
            ds=[r['metrics'][method] for r in rows]
            n=sum(x['targets'] for x in ds)
            if n!=total['targets']:
                raise ValueError('target count')
            for field,val in [('ppl',math.exp(math.fsum(x['nll'] for x in ds)/n)),('kl',math.fsum(x['kl_sum'] for x in ds)/n),('accuracy',sum(x['correct'] for x in ds)/n)]:
                if not math.isclose(val,total[field],abs_tol=1e-9):
                    raise ValueError(field)
                yield 'E',f'40 слоёв, n={n}','dev',method,field,val,field
    elif 'refit' in d and 'extra' in d and 'sha' in d:
        for name in ('initial','extra','refit'):
            docs=d[name]['docs']
            if set(docs)!=set('0123'):
                raise ValueError('refit documents')
            for i,key in [(0,'expert_nmse'),(2,'moe_nmse')]:
                ratio=sum(x[i] for x in docs.values())/sum(x[i+1] for x in docs.values())
                if not math.isclose(ratio,d[name][key],rel_tol=1e-5):
                    raise ValueError('refit totals')
                yield 'B','L20 после замены L00 и L03','dev',name,key,d[name][key],'NMSE'
    elif 'selected_ci_82_minus_8' in d:
        for n,r in d['runs'].items():
            if int(min(r['calibration'],key=r['calibration'].get))!=r['selected_step']:
                raise ValueError('calibration selection')
            for step,v in r['calibration'].items():
                yield 'B','L20 size','calibration','train'+n,step,v,'NMSE'
            for key in ('selected','last'):
                yield 'B','L20 size','dev','train'+n,key,r[key]['moe_nmse'],'NMSE'
    elif 'maps' in d and 'inputs' in d and '176' in d['maps']:
        for k,variants in d['maps'].items():
            for name,r in variants.items():
                for field in ('S4','prune'):
                    yield 'A','L20 dev17','dev',f'K{k} {name}',field,r[field],'RelL2'
    elif 'depth' in d and 'docs' in d and 'max_abs' in d['docs'][0]:
        for r in d['docs']:
            if len(r['max_abs'])!=d['depth'] or not r['equal'] or r['metrics']['teacher']!=r['metrics']['stream']:
                raise ValueError('replay mismatch')
            yield 'E',f"depth={d['depth']}",'dev',str(r['doc']),'max_abs',max(r['max_abs']),'абс.'
    elif 'depth' in d and 'docs' in d:
        for r in d['docs']:
            if len(r['layers'])!=d['depth'] or not r['mixer_equal'] or not all(x['equal'] for x in r['layers']):
                raise ValueError('official mismatch')
            yield 'E',f"depth={d['depth']}",'dev',str(r['doc']),'max_abs',max(x['max_abs'] for x in r['layers']),'абс.'
    elif 'rows' in d and 'token_sha_i32' in d['rows'][0]:
        rows = d['rows']
        starts = (0,256,1024,2048,3072,4096)
        if len(rows)!=24 or {(r['doc'],r['start']) for r in rows}!={(i,s) for i in range(350000,350004) for s in starts}:
            raise ValueError('context pairs')
        if any(r['history']!=r['reset'] for r in rows if not r['start']):
            raise ValueError('context identity')
        for start in (*starts,None):
            part = [r for r in rows if (r['start']==start if start is not None else r['start']>0)]
            scope = str(start) if start is not None else 'все с префиксом'
            yield 'B',scope,'dev','Top8','Пересечение',math.fsum(r['overlap'] for r in part)/len(part),'доля'
            for model in ('176','192'):
                for mode in ('history','reset'):
                    err = math.fsum(r[mode][model]['err2'] for r in part)
                    ref = math.fsum(r[mode]['norm2'] for r in part)
                    yield 'B',scope,'dev',model+' '+mode,'NMSE суммы',err/ref,'доля'
    elif 'rows' in d and 'windows' in d['rows'][0]:
        windows = {}
        for r in d['rows']:
            expected = 0
            for w in r['windows']:
                if w['start']!=expected or w['slots']!=8*(w['stop']-expected):
                    raise ValueError('long route count')
                windows.setdefault(expected,[]).append(w)
                expected = w['stop']
            if expected!=r['tokens']:
                raise ValueError('long route coverage')
        for start,subset in windows.items():
            for model in sorted(subset[0]['errors']):
                err = math.fsum(w['errors'][model] for w in subset)
                ref = math.fsum(w['ref'] for w in subset)
                yield 'B',str(start),'dev',model,'NMSE суммы',err/ref,'доля'
    elif 'fields' in d:
        yield from replay(d)
    elif isinstance(d,dict) and d.get('kind')=='verified_download':
        yield 'E','Шард 32','—','LFS','Файл',d['bytes'],'байт'
    elif 'lfs_sha256' in d:
        yield 'E','Шард 32','—','LFS','Страницы',d['pages'],'шт.'
        yield 'E','Шард 32','—','LFS','Проверено',d['bytes'],'байт'
    elif isinstance(d,list) and isinstance(d[0],dict) and {'bank','dev','docs','layer'}<=d[0].keys():
        for r in d:
            docs=list(r['docs'].values())
            val=sum(x['excluded_energy'] for x in docs)/sum(x['energy'] for x in docs)
            yield 'B',f"L{r['layer']:02}",'dev','Точные центры','Обнуление',val,'NMSE'
    elif isinstance(d,list) and isinstance(d[0],list):
        if any(len(h)!=64 or b<=a for a,b,h in d) or any(u[1]>v[0] for u,v in zip(sorted(d),sorted(d)[1:])):
            raise ValueError('invalid ranges')
        yield 'E','Шард 32','—','Range','Диапазоны',len(d),'шт.'
        yield 'E','Шард 32','—','Range','Загружено',sum(b-a for a,b,h in d),'байт'
    elif 'parts' in d and 'dev_total' in d:
        for r in d['metrics']:
            key = ('E','PLE 0–11','dev','q'+str(r['bits']))
            yield (*key,'L2 строк',r['relative_l2'],'доля')
            yield (*key,'Размер частей',r['bytes'],'байт')
            yield (*key,'Кодирование',r['seconds'],'с')
    elif 'variants' in d and 'inputs_sha256' in d:
        for name,r in d['variants'].items():
            if sum(r['payload'].values())!=r['bytes']:
                raise ValueError('brick storage')
            tag = 'w'+str(d['config']['width'])
            yield 'B',tag,'dev',name,'NMSE суммы',r['metrics']['dev']['ridge']['moe_nmse'],'доля'
            yield 'B',tag,'dev',name,'Размер',r['bytes'],'байт'
    elif 'bank_sha256' in d and 'timings' in d:
        for r in d['timings']:
            key = ('E',f"L00 n={r['tokens']}",'dev','Packed')
            yield (*key,'NMSE суммы',r['nmse'],'доля')
            yield (*key,'Медиана',r['median_ms'],'мс')
            yield (*key,'Относительная L2',r['rel_l2'],'доля')
    elif 'rows' in d and 'cap' in d['rows'][0]:
        for r in d['rows']:
            n,e,calls,tokens = map(math.fsum,zip(*r['docs'].values(),strict=True))
            if not math.isclose(n/e,r['moe_nmse']) or not math.isclose(calls/tokens,r['calls']):
                raise ValueError('cap totals')
            method = {None:'naive',0:'union'}.get(r['cap'],'cap'+str(r['cap']))
            key = ('C',f"K{d['k']} n={r['tokens']}",'dev',method)
            yield (*key,'NMSE суммы',r['moe_nmse'],'доля')
            yield (*key,'Вызовы',r['calls'],'на токен')
            yield (*key,'Время на '+str(r['n_timed']),r['full']['ms'],'мс')
    elif 'rows' in d and 'median_ms' in d['rows'][0]:
        import statistics
        for r in d['rows']:
            for k,v in r['ms'].items():
                yield 'E',f"L00 n={r['n']}",'dev','ABBA K'+k,'Медиана',statistics.median(v),'мс'
    elif isinstance(d,list) and 'packed_nmse' in d[0]:
        for r in d:
            yield 'E','L00','dev',r['method'],'Packed NMSE',r['packed_nmse'],'доля'
            yield 'E','L00','dev',r['method'],'Упаковано',r['bytes'],'байт'
    elif isinstance(d,list):
        for rec in d:
            if len(rec['counts'])!=256 or sum(rec['counts'])!=8*rec['tokens']:
                raise ValueError('route count')
            key = ('A',f"L{rec['layer']:02d}",rec['split'],'Учитель')
            for field,unit in [('tokens','ток.'),('docs','док.'),('identity_max_abs','абс.')]:
                yield (*key,field,rec[field],unit)
    elif 'train_cal_nmse' in d:
        for label,v in zip(['prior','ridge'],d['dev_nmse'],strict=True):
            yield 'D','L00','dev',label,'NMSE суммы',v,'доля'
    elif 'trace' in d and 'splits' in d:
        for r in d['splits']:
            yield 'A','L00',r['split'],'Аудит FP8','Выборки',len(r['samples']),'шт.'
    elif 'tasks' in d:
        yield 'D','SQL','dev','Spider','Задачи',len(d['tasks']),'шт.'
        yield 'D','SQL','dev','Spider','Токены',sum(r['length'] for r in d['tasks']),'шт.'
    elif 'dev' in d and 'cuda' in d['dev']:
        for split,checks in d.items():
            for mode,rec in checks.items():
                if mode!='sha256':
                    yield 'A','L00',split,mode,'Расхождения',rec['mismatch'],'ток.'
    elif 'union_rel' in d:
        for field in ('moe_nmse','expert_nmse','union_rel','moe_nmse_abs_delta'):
            yield 'B','L00','dev','Аудит банка',field,d[field],'доля'
    elif 'bf16_no_reduced' in d:
        for mode in ['bf16','bf16_no_reduced','fp32']:
            for field in ['total','fixed_values_fp32','fixed_values_fp64']:
                yield 'C','L00','dev',mode,field,d[mode][field],'L2'
    elif 'domain' in d and 'dev' in d:
        for key,values in d['dev'].items():
            for option,v in values.items():
                yield 'D',d['domain'],'dev',key+' '+option,'L2 MoE',v,'доля'
    elif '128' in d:
        for k,r in d.items():
            for field in ['S4','dense']:
                yield 'A','L00','dev','K'+k+' '+field,'L2 исключённых',r['all'][field],'доля'
    elif 'modeling_sha256' in d:
        if d['expected']!=d['actual'] or d['missing'] or d['extra']:
            raise ValueError('checkpoint keys differ')
        yield 'E','text-only','—','Индекс','Совпавшие ключи',d['actual'],'шт.'
    elif 'gpu' in d and 'pid' in d and 'rows' in d:
        for r in d['rows']:
            n = r['n']*512*2048
            if r['payload']!=n*r['bits']//8+2*n//r['group']:
                raise ValueError('packed size mismatch')
            yield 'E','L00 '+r['matrix'],'—',f"q{r['bits']} g{r['group']}",'Ошибка Фробениуса',r['relative_frobenius'],'доля'
    elif 'trained' in d:
        args = d['args']
        scope = f"L{args['layer']:02d} K{args['k']} S{args['s']} R{args['rank']}"
        for method in ('identity','pruned','unquantized','quant_pruned','initial','trained','trained_no_sharing','trained_diagonal'):
            if method not in d:
                continue
            r = d[method]
            n,e,m,t = map(math.fsum,zip(*r['docs'].values(),strict=True))
            for field,ratio in [('expert_nmse',n/e),('moe_nmse',m/t)]:
                if not math.isclose(ratio,r[field],rel_tol=2e-5,abs_tol=1e-12):
                    raise ValueError('bank document totals mismatch')
                yield 'B',scope,'dev',method,field,r[field],'доля'
        yield 'B',scope,'dev','trained','Тензоры',sum(d['payload'].values()),'байт'
        yield 'B',scope,'dev','trained','Файл',d['bytes'],'байт'
        yield 'B',scope,'train','trained','Обучение',d['train_seconds'],'с'
    elif 'maps' in d and 'pairs' in d:
        for name, (cal, dev) in sorted(d['maps'].items()):
            for split, v in [('calibration', cal), ('dev', dev)]:
                yield 'A', d['layer'], split, name, 'L2 экспертов с весом p²', v, 'доля'
        for name, pair in sorted(d['pairs'].items()):
            yield 'A',d['layer'],'dev',name,'L2 пар, общая',pair['pooled'],'доля'
            yield 'A',d['layer'],'dev',name,'L2 пар, p95',pair['p95'],'доля'
    elif 'source_sha' in d and 'rows' in d:
        for r in d['rows']:
            method = 'исходная' if r['penalty'] is None else f"λ={r['penalty']}"
            yield 'C',d['tag'],'dev',method,'L2 MoE',r['moe'],'доля'
            yield 'C',d['tag'],'dev',method,'Вызовы',r['calls'],'на токен'
    elif 'table_bytes' in d:
        for r in d['rows']:
            key = ('C',f"L00 n={r['n']}",'dev',r['mode'])
            yield (*key,'Медиана времени',r['full']['ms'],'мс')
            yield (*key,'Временная память',r['full']['delta'],'байт')
            yield (*key,'Вызовы',r['calls'],'на токен')
    elif 'graph' in d and 'rows' in d:
        for row in d['rows']:
            key = ('C',f"n={row['n']}",'dev',row['backend']+' '+row['mode'])
            yield (*key, 'Медиана времени', row['full']['ms'], 'мс')
            yield (*key, 'Вызовы', row['calls'], 'на токен')
            for field in ('vs_teacher','vs_naive'):
                if field in row:
                    yield (*key, 'L2 '+field, row[field], 'доля')
    else:
        raise ValueError('unsupported summary')


def extract_lines(records):
    if not records:
        raise ValueError('empty input')
    if all(r.get('kind')=='verified_download' for r in records):
        by_path={r['path']:r for r in records}
        for x in json.loads((ROOT/'sources/network/ops_source.json').read_bytes())['shards']:
            if any(x[k]!=by_path[x['path']][k] for k in ('sha256','bytes')):
                raise ValueError('registry mismatch')
        yield 'E','LFS','dev','Реестр','Шарды',33,'файл'
    elif any(r.get('event')=='forced' for r in records):
        import statistics
        a = records[0]['args']
        if records[-1]['event']!='partial' or len({r['pid'] for r in records})!=1:
            raise ValueError('mixed or incomplete profile')
        if [r['layer'] for r in records if r['event']=='layer']!=list(range(a['depth'])):
            raise ValueError('missing profile layer')
        if a.get('check_attn'):
            checks = [r for r in records if r['event']=='attn_check']
            if not checks:
                raise ValueError('no comparisons')
            yield 'E',f"depth={a['depth']}",'train','QSA','max_abs',max(r['max_abs'] for r in checks),'абс.'
        for n in a['contexts']:
            for chunk in a['profile_chunks']:
                samples = [r for r in records if r['event']=='forced' and r['chunk']==chunk and r['context']==n]
                if sorted(r['rep'] for r in samples)!=list(range(-1,a['repeats'])) or any(r['seen']!=n+a['decode'] for r in samples):
                    raise ValueError('forced count mismatch')
                measured = [r for r in samples if r['rep']>=0]
                for key,unit in [('prefill','с'),('step_ms','мс'),('peak_allocated','байт'),('peak_reserved','байт')]:
                    agg = max if unit=='байт' else statistics.median
                    yield 'E',f"depth={a['depth']} n={n}",'train',f"chunk {chunk}",key,agg(r[key] for r in measured),unit
    elif records[0].get('event')=='prompt':
        import statistics
        if len({(r['pid'],r['depth']) for r in records})!=1:
            raise ValueError('mixed continuations')
        for n in (2048,8192):
            batch = [r for r in records if r['event']=='continuation' and r['n']==n]
            if sorted(r['rep'] for r in batch)!=[-1,0,1,2] or any(r['seen']!=n+8 for r in batch):
                raise ValueError('incomplete timing')
            timed = [r for r in batch if r['rep']>=0]
            key = ('E',f"depth={records[0]['depth']} n={n}",'train','q2/1/4')
            for f,unit in [('prefill_s','с'),('step_ms','мс')]:
                yield (*key,f,statistics.median(r[f] for r in timed),unit)
            for f in ('peak_allocated','peak_reserved','physical_used'):
                yield (*key,f,max(r[f] for r in timed),'байт')
            yield (*key,'WDDM dedicated',max(r['wddm']['dedicated'] for r in timed),'байт')
            yield (*key,'Кэш CUDA',max(r['storage']['cuda:0'] for r in timed),'байт')
    elif any(r.get('event')=='compare' for r in records):
        for r in records:
            if r['event']=='compare' and r['layer']==3:
                yield 'E',f"L03 {r['start']}–{r['end']}",'—',r['case'],'rel_max',r['rel_max'],'L2'
            elif r['event']=='cache_detail':
                if any(int(x['path'].split('.')[2])<4 for x in r['cpu']):
                    raise ValueError('live cache CPU entries')
    elif records[0].get('event')=='start' and records[0]['args']['depth']==40:
        import statistics
        a=records[0]['args']
        name=a['tag']
        def events(label):
            return [r for r in records if r['event']==label]
        if [x['layer'] for x in events('layer')]!=list(range(40)) or len({x['pid'] for x in records})!=1:
            raise ValueError('layer or PID mismatch')
        loaded,=events('loaded')
        for f in ('registered_cuda','registered_cpu','ple_cpu_bytes','experts_bytes'):
            yield 'E','40 слоёв','—',name,f,loaded[f],'байт'
        for total in events('total'):
            ds=[x for x in events('dev') if x['corpus']==total['corpus']]
            n=sum(x['targets'] for x in ds)
            val=math.exp(sum(x['nll'] for x in ds)/n)
            if n!=total['targets'] or not math.isclose(val,total['ppl']):
                raise ValueError('network ppl')
            yield 'E',total['corpus'],'dev',name,'PPL',val,'PPL'
        for s in events('sql'):
            yield 'D','SQL','dev',name,'Точность',s['correct']/s['n'],'доля'
        for n in a['contexts']:
            group=[r for r in events('bench') if r['context']==n]
            if sorted(r['rep'] for r in group)!=list(range(a['repeats'])) or any(r['cache_tokens']!=n+a['decode'] or len(r['generated'])!=1+a['decode'] for r in group):
                raise ValueError('decode counts')
            key='E',f'Контекст {n}','train',name
            for field in ('prefill','ttft','decode_ms'):
                yield (*key,field,statistics.median(r[field] for r in group),'мс' if field=='decode_ms' else 'с')
            for field in ('peak_allocated','peak_reserved','physical_used'):
                yield (*key,field,max(r[field] for r in group),'байт')
            for field in ('dedicated','shared'):
                yield (*key,field,max(r['wddm'][field] for r in group),'байт')
            yield (*key,'cache',max(r['cache_storage']['cuda:0'] for r in group),'байт')
    elif records[0].get('event')=='start' and records[0]['args']['depth']==4:
        last = max(i for i,r in enumerate(records) if r['event']=='start')
        attempt = records[last:]
        if len({r['pid'] for r in attempt})!=1 or attempt[-1]['event']!='partial':
            raise ValueError('incomplete cache probe')
        loaded = next(r for r in attempt if r['event']=='loaded')
        cache = next(r for r in attempt if r['event']=='cache_probe')
        ple = attempt[0]['args']['ple']
        label = f'q2, PLE q{ple}' if ple else 'q2, PLE CPU'
        if attempt[0]['args'].get('dp'):
            label = 'DP6, PLE CPU'
        if attempt[0]['args'].get('ple_head') is not None:
            label += ' head '+str(attempt[0]['args']['ple_head'])
        if attempt[0]['args'].get('hot'):
            label += ' hot'
        for f in ('registered_cuda','ple_cpu_bytes','peak_allocated','peak_reserved'):
            yield 'E','L00–03','—',label,f,loaded[f],'байт'
        for f in ('first_rel_max','second_rel_max','decode_rel'):
            yield 'E','L00–03','—','Кэш',f,cache[f],'L2'
    elif records[0].get('event')=='start':
        if records[0]['args']['depth']!=1 or records[-1]['event']!='partial':
            raise ValueError('expected depth 1 partial')
        loaded = next(r for r in records if r['event']=='loaded')
        for field in ('registered_cuda','registered_cpu','experts_bytes','peak_allocated','peak_reserved','total'):
            yield 'E','L00','—',records[0]['args'].get('bank') or 'q2 + dense q4',field,loaded[field],'байт'
    elif 'bank_sha256' in records[0]:
        for r in records:
            for f in ('delta','low','high'):
                yield 'B','L00','dev',r['a']+' минус '+r['b'],f,r['moe'][f],'NMSE'
    elif 'options' in records[0]:
        scope = 'L%02d' % records[0]['options']['layer']
        for r in records[1:]:
            if r['mode']=='cache':
                yield 'D',scope,'dev','cache','Подготовка',r['seconds'],'с'
                continue
            key = ('D',scope,'dev',f"{r['mode']} ({r['target']})")
            for i,label in enumerate(['Эксперты','MoE']):
                yield (*key,label+' L2',r['dev_relative_l2'][i],'доля')
            for field,unit in [('trainable','парам.'),('bytes','байт'),('fit_s','с')]:
                yield (*key,field,r[field],unit)
    else:
        for r in records:
            if r['split']!='dev':
                raise ValueError('expected controls dev only')
            key = ('B',f"L{r['layer']:02d}",'dev',r['method'])
            n,d,m,t = map(math.fsum,zip(*r['docs'].values(),strict=True))
            for field,ratio in [('expert_nmse',n/d),('moe_nmse',m/t)]:
                if not math.isclose(ratio,r[field],rel_tol=2e-5,abs_tol=1e-12):
                    raise ValueError('document totals mismatch')
                yield (*key,field,r[field],'доля')
            yield (*key,'Расчёт хранения',r['bytes'],'байт')


def main():
    target = ROOT/'evidence.jsonl'
    rows = [json.loads(line) for line in target.read_text('utf8').splitlines()]
    for arg in sys.argv[1:]:
        path = Path(arg).resolve()
        source = path.relative_to(ROOT/'sources')
        raw = path.read_bytes()
        run = source.with_suffix('').as_posix()
        if any(row['run']==run for row in rows):
            raise ValueError('run already present')
        if path.suffix=='.csv' and path.name.startswith('ops_nvml_'):
            import csv
            job,tag=('172','q214') if '217_14216' in path.name else ('273','chosenple1')
            if path.stem.count('_')==2:
                job=path.stem.split('_')[-1]
                tag={'274':'dp6ple1','275':'b7ple1','276':'chosenple0','277':'dp6ple0','278':'b7ple0','303':'mix96','309':'ordered176','310':'ordered176d3','313':'ordered176compact','320':'chosenple0cap8','326':'dp6compact','328':'ordered176compacthot','331':'dp6_m8_compacthot'}[job]
            peak=max(int(r['used_B']) for r in csv.DictReader(raw.decode().splitlines()) if r['job']==job)
            metrics=[('E','40 слоёв','—',tag,'NVML',peak,'байт')]
        elif source.parent.name in ('composition','domain') and path.suffix=='.csv':
            import csv
            metrics=[('C' if source.parent.name=='composition' else 'A','Сводка','—',path.stem,'Строки',len(list(csv.DictReader(raw.decode().splitlines()))),'строк')]
        elif path.name.startswith('routes_'):
            docs=json.loads(raw)
            metrics=[('C','40 слоёв','dev',path.stem,key,sum(r[key] for r in docs)/sum(r['tokens'] for r in docs),'на токен')
                     for key in ('naive','union','live','cap8')]
        elif path.suffix=='.jsonl':
            metrics = list(extract_lines([json.loads(line) for line in raw.splitlines()]))
        else:
            metrics = list(extract(json.loads(raw)))
        if not metrics:
            raise ValueError('empty summary')
        for area,scope,split,method,metric,value,unit in metrics:
            if source.name.startswith('packed_bank_L'):
                scope = scope.replace('L00',source.stem.split('_')[2])
            if source.name.startswith(('router_L','audit_bank_L')):
                scope = scope.replace('L00',next(x for x in source.stem.split('_') if x.startswith('L')))
            if source.name.startswith(('projection_L','audit_L')):
                scope = scope.replace('L00',source.stem.split('_')[1])
            rows.append(dict(area=area,stage='audit' if source.name.startswith(('ops_source','ops_official_','ops_replay','preflight','audit_','router_','verified_pages','targeted','shard32')) else 'pilot',run=run,scope=scope,split=split,
                             method=method,metric=metric,value=value,unit=unit,
                             source=path.relative_to(ROOT).as_posix(),
                             sha256=hashlib.sha256(raw).hexdigest()))
    target.write_bytes(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows).encode())


if __name__=='__main__':
    main()
