"""Embedded accessible SVG plots from validated runs. No network or JS."""
from html import escape
from statistics import mean

INK='#182a37'
GREEN='#007469'
ORANGE='#b44b20'


def caption(x,y,s,anchor='start',size=14,fill=INK):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{fill}">{escape(str(s))}</text>')


def box(x,y,w,h,fill,r=4):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'


def svg(title,w,h,body):
    return (f'<div class="plot"><svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{escape(title)}" '
            f'viewBox="0 0 {w} {h}"><title>{escape(title)}</title>{"".join(body)}</svg></div>')


def architecture():
    p=['<defs><marker id="tip" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto">'
       '<path d="M0 0L6 3L0 6Z" fill="#466776"/></marker></defs>']
    def route(d):
        p.append(f'<path d="{d}" fill="none" stroke="#466776" stroke-width="2" marker-end="url(#tip)"/>')
    def module(x,y,w,label,detail,color=INK):
        p.extend((box(x,y,w,62,color,8),caption(x+w/2,y+25,label,'middle',16,'white'),
                  caption(x+w/2,y+46,detail,'middle',13,'white')))
    module(4,110,115,'Вход x','512')
    module(166,5,170,'Роутер','два из четырёх',ORANGE)
    module(166,110,170,'Банк Mid','12 × 160 · SiLU',GREEN)
    module(166,214,170,'Личные группы','4 × 168')
    module(395,110,158,'Узел h₁','SiLU T(B₀ + B₁)',GREEN)
    module(610,110,158,'Узел h₂','SiLU T(h₁ + B₂)',GREEN)
    module(395,5,373,'Рецепты с поправками A','24 коэффициента для каждой из двух ветвей',ORANGE)
    module(824,110,164,'Общая смесь','B₈ + h₁, B₉ + h₂',GREEN)
    module(824,214,164,'Проекция','2 592 → 512')
    for d in ('M119 141H166','M140 141V36H166','M140 141V245H166',
              'M336 36H395','M336 141H395','M553 141H610','M768 141H824',
              'M768 36H906V110','M906 172V214','M336 245H824',
              'M356 141V86H689V110','M474 172V193H796V158H824'):
        route(d)
    p.append(caption(489,229,'Веса T общие, входы различаются','start',14,GREEN))
    return svg('Общий банк одного слоя и две нелинейные композиции',995,285,p)


def evolution(run):
    p=[]
    n=len(run['snapshots'])
    for j,s in enumerate(run['snapshots']):
        x=j*246+32
        p.append(caption(x,20,f"Шаг {s['step']:,}".replace(',',' '),size=16))
        prev=set(run['snapshots'][j-1]['edges'][0]) if j else set()
        for i in range(48):
            cx=x+(i%12)*17
            cy=51+(i//12)*19
            if i<12:
                p.append(caption(cx+7,44,i,'middle',11))
            if i%12==0:
                p.append(caption(cx-7,cy+12,'R'+str(i//12),'end',12))
            color=GREEN if i in prev else ORANGE if i in s['edges'][0] else '#dfe9eb'
            p.append('<g><title>Рецепт %d · группа %d · ID %d</title>%s</g>' %
                     (i//12,i%12,i,box(cx,cy,14,16,color,2)))
        live=sum(len(a) for a in s['edges'])
        p.append(caption(x,150,f'{live} связей во всей сети',size=13))
    return svg('Состояния поправок первого слоя до конца обучения',246*n,165,p)


def curves(runs,metric='cal',axis='step'):
    colors=[GREEN,ORANGE,'#3655ab','#934185','#596770','#826616','#654b30','#764ccc','#a13651','#3783a8']
    lines=[]
    for k in sorted({r['id'] for r in runs}):
        rows=[r['curve'] for r in runs if r['id']==k]
        steps=[tuple(d['step'] for d in row) for row in rows]
        if len(set(steps))!=1:
            raise ValueError('incompatible training schedules')
        lines.append((k,len(rows),[(mean(d[axis] for d in col),mean(d[metric] for d in col))
                                  for col in zip(*rows)]))
    left=min(x for _,_,points in lines for x,y in points)
    minx=left if axis=='step' and left>=8000 else 0
    maxx=max(x for _,_,points in lines for x,y in points)
    def xcoord(x):
        return 78+700*(x-minx)/max(1e-12,maxx-minx)
    ys=[y for _,_,points in lines for x,y in points]
    low=min(ys)
    span=max(max(ys)-low,1e-6)
    p=[]
    for i in range(6):
        y=280-i*50
        p.extend((box(78,y,700,1,'#dbe3e5'),caption(67,y+5,f'{low+span*i/5:.3f}','end'),
                  caption(78+i*140,304,f'{minx+(maxx-minx)*i/5:.0f}' if maxx>20 else f'{minx+(maxx-minx)*i/5:.2f}','middle')))
    p.append(caption(428,332,'Обновления' if axis=='step' else 'Время обучения, с','middle'))
    for i,(k,num,points) in enumerate(lines):
        color=colors[i%len(colors)]
        pts=' '.join(f'{xcoord(x):.2f},{280-250*(y-low)/span:.2f}' for x,y in points)
        p.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.6" fill="none"/>')
        for x,y in points:
            p.append(f'<circle cx="{xcoord(x)}" cy="{280-250*(y-low)/span}" r="3" fill="{color}">'
                     f'<title>{escape(k)} · {x:g} · {y:.6f}</title></circle>')
        p.extend((box(810,30+i*26,15,4,color),caption(835,37+i*26,f'{k} × {num}',size=14)))
    title='Обучающая NLL' if metric=='train' else 'Калибровочная NLL'
    title+=' по времени обучения' if axis=='seconds' else ' по шагам'
    if minx:
        title+=f' с шага {minx}'
    return svg(title,1000,345,p)
