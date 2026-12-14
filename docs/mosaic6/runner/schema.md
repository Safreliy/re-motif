# VI · Формат адаптации
На каждую задачу адаптации одна тройка planname/name.{json,npz,pt}. Путь name без расширения глобально уникален вместе с планом. В JSON обязательные ключи
```
{"name":"a01/s0","parent":"a00/source0","parent_sha":"sha256 PT",
 "pt_sha":"sha256 PT","npz_sha":"sha256 NPZ","method":"growth","inner":"silu",
 "mode":"cum","order":0,"pos":1,"task":"c10","seed":0,"k":20,"phase":"hold",
 "support_sha":"sha256 по compact json вложенных списков индексов",
 "steps":[0,30,60,90,120],"times":[0.05,0.2,0.4,0.6,0.8],
 "accuracy":[44,45,46,47,48],"matrix":{"c10":48},"bytes":160000,
 "probe":40,"batch":64,"seconds":1.5}
```
mode reset (order=-1,pos=1, по строке на задачу без повторов) или cum (order с нуля, pos с 1, c10all pos=9). phase hold, confirm или test. Ветка method growth в основной матрице. Кривая включает probe до отбора кандидата на шаге 0. Accuracy в процентах. Matrix по всем виденным задачам, для reset и c10all только текущая. times накопительно в секундах, пропуская запросы и сохранение. PT = dict(model=m.export(),phase=phase,seed=seed,k=k).
NPZ без pickle, ключи support_id [N] по классам, logits [len(steps),Q,C] в float32, labels [Q] локальные, ids [Q] индексы query, для каждой старой задачи из matrix дополнительно logits_c10 [Q,C], labels_c10, ids_c10 и аналогично по имени задачи. Сохраняем порядок классов и ID из V.
