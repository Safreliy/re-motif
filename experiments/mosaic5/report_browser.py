"""Run offline Chromium interaction checks. The report itself needs no dependencies."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def check_trace(page):
    tests = []
    def check(name):
        result=page.evaluate("""()=>{
          const {m,run,route,back,cls,focus,selectedType}=reader.state;
          const id=route.edge[focus].id;
          const pathOK=route.edge.every(({id,j,k,a},l)=>{
            const src=route.path[l], dst=route.path[l+1];
            return m.stencil(l,dst.o,src.o)===id && src.o===j &&
              m.move(l,dst.p,k)===(m.pyramid&&l===2?MosaicEngine.coarse(src.p):src.p) &&
              a===m.mix[(l*m.w+dst.o)*m.w+src.o]*m.coeff(id,l)[k];
          });
          const total=run.acts[6].reduce((sum,x,j)=>sum+x*back.grad[6][j],m.bias[cls]);
          const slope=Number(document.querySelector('#weightMath').dataset.slope);
          return {pathOK:pathOK&&Number.isFinite(slope), gap:Math.abs(total-run.logits[cls]), type:m.defs[id].type,
            focus,selectedType,px:route.px,cls,pred:run.pred,
            textOK: !document.querySelector('#trace').innerText.match(/NaN|undefined|Infinity/),
            overflow:document.documentElement.scrollWidth-window.innerWidth}
        }""")
        assert result["pathOK"] and result["gap"]<1e-8 and result["textOK"] and result["overflow"]<=1, result
        tests.append(dict(name=name, **result))
        return result
    a=check("loaded")
    page.locator("#picture").click(position={"x":9,"y":10})
    b=check("pixel")
    assert b["px"] != a["px"]
    page.locator("#picture").press("ArrowRight")
    assert check("keyboard")["px"] == b["px"]+1
    page.locator("#color").select_option("2")
    assert check("blue")["px"]//1024==2
    page.locator("#knockout").click()
    assert "Без патча" in page.locator("#knockoutNote").inner_text()
    check("knockout")
    page.locator("#sens").check()
    page.locator("#film button").nth(2).click()
    assert check("level")["focus"]==1
    page.locator("#film canvas").nth(3).click()
    assert check("position")["focus"]==2
    page.locator("#stencil button:enabled").last.click()
    check("tap")
    page.locator("#routeMap canvas").nth(4).click()
    assert check("route")["focus"]==4
    page.locator("#port").select_option("0")
    assert check("reuse")["selectedType"]==0
    page.locator("#otherTasks button").last.click()
    assert check("same_bank")["selectedType"]==0
    page.locator("#scores button").last.click()
    c=check("explain_alternative")
    assert c["cls"]!=c["pred"]
    page.locator("#samples button").last.click()
    check("error")
    for variant in ("rb","gray","across","within","base"):
        page.locator("#variant").select_option(variant)
        check(variant)
    for mode in page.locator("#method option").evaluate_all("(opts)=>opts.map(o=>o.value)"):
        page.locator("#method").select_option(mode)
        check(mode)
    for task in page.locator("#case option").evaluate_all("(opts)=>opts.map(o=>o.value)"):
        page.locator("#case").select_option(task)
        check(task)
    page.locator("#traceReset").click()
    assert check("reset")["px"]==a["px"]
    return tests


def run(args):
    errors=[]
    network=[]
    results={}
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=None if args.chromium=='bundled' else args.chromium,headless=True)
        results["chromium"]=browser.version
        for width in (1440,390):
            page=browser.new_page(viewport={"width":width,"height":950},
                                  offline=True,reduced_motion="reduce")
            page.on("pageerror",lambda e: errors.append(str(e)))
            page.on("request",lambda r: network.append(r.url) if r.url.startswith(("http:","https:")) else None)
            page.goto(args.html.resolve().as_uri())
            assert not errors,errors
            if page.locator("#replication").count():
                layout=page.evaluate("""() => {
                  const ids=[...document.querySelectorAll('[id]')].map(e=>e.id)
                  const links=[...document.querySelectorAll('a[href^="#"]')]
                  const broken=links.filter(a=>!document.getElementById(a.hash.slice(1))).map(a=>a.hash)
                  const rowSize=row=>[...row.cells].reduce((s,c)=>s+c.colSpan,0)
                  const badRows=[...document.querySelectorAll("table")].filter(t=>[...t.rows].some(r=>rowSize(r)!==rowSize(t.rows[0])))
                  const missing=[...document.querySelectorAll("img")].filter(t=>!t.complete || t.naturalWidth===0)
                  const old=[...document.querySelectorAll("details[open]")]
                  const panels=[...document.querySelectorAll("details")]
                  panels.forEach(p=>p.open=true)
                  const overflow=document.documentElement.scrollWidth-innerWidth
                  const allText=document.querySelector("main").innerText
                  panels.forEach(p=>p.open=old.includes(p))
                  return {duplicates:ids.length-new Set(ids).size,broken,badRows:badRows.length,
                      missing:missing.length,overflow,panels:panels.length,
                      clean:!/(?:NaN|undefined|Infinity)/.test(allText),
                      references:links.length,methods:document.querySelectorAll("#results .vbar").length}
                }""")
                assert not any(layout[k] for k in ("duplicates","broken","badRows","missing","overflow")),layout
                assert layout["clean"] and layout["panels"]>10 and layout["methods"]==26,layout
                results.setdefault("layout",{})[str(width)]=layout
            if page.locator("#mechanism").count():
                if width<780:
                    page.locator("#menu").click()
                page.locator('#links a[href="#mechanism"]').click()
                assert page.locator('#diagMaps i').count()==128
                page.locator("#diagPlan").select_option("a02")
                page.locator("#diagTask").select_option("c11")
                page.locator("#diagArea").select_option("quadrants")
                page.locator("#diagLevel").select_option("level0")
                assert page.locator("#diagMaps .quadrants").count()==2
                assert "339" in page.locator("#diagChanges tbody tr").nth(1).inner_text()
                page.locator("#expandHistory").click()
                assert not page.locator(".timeline details:not([open])").count()
                page.locator("#expandHistory").click()
                assert not page.locator(".timeline details[open]").count()
                if width<780:
                    page.locator("#menu").click()
                page.locator('#links a[href="#trace"]').click()
            if page.locator(".exampleJump").count():
                page.locator(".failure summary").last.click()
                jump=page.locator(".exampleJump").last
                key=jump.get_attribute("data-task")
                i=jump.get_attribute("data-example")
                jump.click()
                assert page.locator("#case").input_value()==key
                assert page.locator("#samples button").nth(int(i)).get_attribute("class")=="active"
                page.locator("#traceReset").click()
            if page.locator("#showMix").is_visible():
                page.locator("#showMix").click()
                value=page.locator("#weightMath").inner_text()
                assert "0,047941" in value and "−0,020210" in value,value
                assert "к7 (4, 10) → к6 (5, 11)" in page.locator("#routeMath").inner_text()
                results.setdefault("mixExample",{})[str(width)]=value
                page.locator("#traceReset").click()
            if page.locator("#gpuSeries").count():
                for v in ("2","3","4","1"):
                    page.locator("#measure").select_option(v)
                    page.locator("#gpuTime").fill("5")
                    assert "UTC" in page.locator("#gpuValues").inner_text()
                for v in page.locator("#costDomain option").evaluate_all("(opts)=>opts.map(o=>o.value)"):
                    page.locator("#costDomain").select_option(v)
                    page.locator("#costSlider").fill("1")
                    full=page.locator("#bitPlots .costRow b").first.inner_text()
                    page.locator("#costSlider").fill("100")
                    assert page.locator("#bitPlots .costRow b").first.inner_text()!=full
                    assert "100" in page.locator("#costN").inner_text()
                assert not page.locator("main").inner_text().count("NaN")
            results[str(width)]=check_trace(page)
            page.close()
        browser.close()
    assert not errors and not network,(errors,network)
    results.update(errors=errors,network=network)
    args.output.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
    print({k:len(v) for k,v in results.items() if isinstance(v,list)})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("html",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--chromium",default="/usr/bin/chromium",help="path to Chromium, or bundled for Playwright installation")
    run(p.parse_args())
