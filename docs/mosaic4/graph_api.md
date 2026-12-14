# Исполнение IV · API v1

Файлы импортируются из experiments/mosaic4 на PYTHONPATH.

```python
import torch, graph, library, search
lib,w = library.base(seed=123)
maps = [library.make_map(lib,i,mode="free") for i in range(8)]
f = graph.Program(lib,maps).to(x.device)(x,w.to(x.device))
# x standardized float NCHW [B,3,32,32], f [8,B,F]
lib,w,history = search.fit_source(tasks,123,x.device,grow=True)
# tasks list of tuples (xtrain,ytrain,xselect,yselect), on device, y long 0..4
m,head,log = search.adapt(lib,w,x,y,5,42,mode="free",candidates=32)
torch.save(dict(lib=lib,w=w,map=m,head=head),"model.pt")
pred = graph.predict(graph.Program(lib,[m]).to(x.device)(x,w)[0],head)
```

lib — список в топологическом порядке, ID типа равен индексу. Адреса строк матрицы w размера [R,K+1] целые с нуля. Для входной арности n берём первые n столбцов и последний (bias). Строки переиспользуются. У каждой вершины локальный список источников, сначала входы графа 0..n−1, затем все порты всех предыдущих вызовов по порядку. out перечисляет источники, которые становятся выходными портами графа. Поколение gen нужно для определения типа, у карты задачи его нет.

```python
lib = [
 dict(n=2,act=['relu','id'],addr=[0,1],gen=0),
 dict(n=1,act=['relu'],addr=[2],gen=0),
 dict(n=2,nodes=[[0,[0,1]],[1,[2]],[0,[4,3]]],out=[5,6],gen=1)
]
m = dict(n=3,nodes=[[2,[0,1]],[0,[3,2]]],out=[4,5,6])
```

Карта на RGB получает 48 входов (CHW внутри 4×4, неперекрывающиеся патчи, 8×8 позиций). Признаки головы упорядочены по областям 2×2, затем по портам. Последняя строка head формы [F+1,C] — bias.
