// Local offline smoke test. Requires Node 20+ and Chromium.
import {createHash} from 'node:crypto';
import {spawn} from 'node:child_process';
import {mkdtemp,rm,readFile,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {once} from 'node:events';

const dir=await mkdtemp(join(tmpdir(),'mosaic-'));
const chrome=spawn(process.env.CHROMIUM||'chromium',[
    '--headless','--disable-gpu','--disable-background-networking','--no-first-run',
    '--user-data-dir='+dir,'--remote-debugging-pipe',
    ...(process.env.CHROMIUM_NO_SANDBOX==='1'?['--no-sandbox']:[])
],{stdio:['ignore','ignore','pipe','pipe','pipe']});
let err='',buffer='',n=0,sessionId;
const pending=new Map(), errors=[];
const closed=once(chrome,'exit');
for(const s of chrome.stdio.slice(3))s.on("error",e=>{if(e.code!=="ECONNRESET")throw e});
chrome.stderr.on('data',d=>err=(err+d).slice(-1200));
chrome.once('exit',()=>{for(const p of pending.values()) p.reject(Error(err))});
chrome.stdio[4].setEncoding('utf8').on('data',chunk=>{
    const parts=(buffer+chunk).split('\0');
    buffer=parts.pop();
    for(const part of parts){
        const msg=JSON.parse(part);
        if(msg.method==='Runtime.exceptionThrown')errors.push(msg.params.exceptionDetails.exception?.description);
        if(msg.method==='Network.requestWillBeSent' && /^https?:/.test(msg.params.request.url))errors.push(msg.params.request.url);
        if(!msg.id)continue;
        const p=pending.get(msg.id);
        pending.delete(msg.id);
        if(msg.error)p.reject(Error(msg.error.message)); else p.resolve(msg.result);
    }
});
function call(method,params={}){
    return new Promise((resolve,reject)=>{
        pending.set(++n,{resolve,reject});
        chrome.stdio[3].write(JSON.stringify({method,params,id:n,sessionId})+'\0');
    });
}
async function run(expression){
    const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
    if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description);
    return r.result.value;
}
const timer=setTimeout(()=>chrome.kill('SIGKILL'),600000);
try{
    const {targetId}=await call('Target.createTarget',{url:'about:blank'});
    ({sessionId}=await call('Target.attachToTarget',{targetId,flatten:true}));
    await call('Runtime.enable');
    await call('Network.enable');
    await call('Network.emulateNetworkConditions',{offline:true,latency:0,downloadThroughput:0,uploadThroughput:0});
    const url=pathToFileURL(process.argv[2]||'REPORT-MOSAIC-3.html').href;
    await call('Page.navigate',{url});
    while(!await run("location.href!=='about:blank'&&document.readyState==='complete'"))await new Promise(r=>setTimeout(r,50));
    console.log(await run('document.title'));
    const broken=await run(`[...document.links].map(a=>a.getAttribute('href')).filter(h=>!h.startsWith('#')||!document.getElementById(h.slice(1)))`);
    if(broken.length)throw Error('Broken links '+broken);
    for(const width of [1440,390]){
        await call('Emulation.setDeviceMetricsOverride',{width,height:900,deviceScaleFactor:1,mobile:false});
        if(await run('document.documentElement.scrollWidth>innerWidth'))throw Error('Horizontal overflow '+width);
        const detailOverflow=await run(`(()=>{
            const closed=[...document.querySelectorAll('main details:not([open])')];
            for(const item of closed)item.open=true;
            const overflow=document.documentElement.scrollWidth>innerWidth;
            for(const item of closed)item.open=false;
            return overflow;
        })()`);
        if(detailOverflow)throw Error('Horizontal overflow in expanded report '+width);
    }
    const summary=await run(`(async()=>{
        const id=s=>document.getElementById(s);
        function check(value,label){if(!value)throw Error(label)}
        function choose(s,v){const e=id(s);e.value=v;e.dispatchEvent(new Event('change'));}
        id('openIndex').click();
        check(id('indexDialog').open,'index modal');
        check(id('indexRows').querySelectorAll('.h2').length===document.querySelectorAll('main h2').length,'index sections');
        const query=id('indexQuery');
        query.value='СОХРАНИТЬ модель';
        query.dispatchEvent(new Event('input'));
        const result=id('indexRows').querySelector('button');
        check(result&&result.textContent.includes('компактную модель'),'index filter');
        result.click();
        check(!id('indexDialog').open&&id('saveNetwork').closest('details').open,'index navigation');
        id('saveNetwork').closest('details').open=false;
        let samples=0,maxError=0,linearSamples=0,maxLinearError=0;
        const stats=()=>({samples:0,maxResidual:0,maxBiasError:0,maxFullError:0});
        const margins={correct:stats(),incorrect:stats(),all:stats(),models:0,examples:[]};
        const tasks=[...new Set(maps.map(m=>m.title))];
        for(const m of maps){
            const hash=await crypto.subtle.digest('SHA-256',payloadBytes(m));
            const hex=Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('');
            check(m.model_sha===hex,'binary integrity');
            choose('task',tasks.indexOf(m.title));
            choose('method',m.method);
            check(id('origin').textContent.includes(m.id),'wrong model');
            check(id('linearPanel').hidden===!m.comparison,'head visibility');
            if(m.comparison)check(id('linearBody').querySelectorAll('rect').length===128,'linear maps');
            if(m.hier&&m.M===8)margins.models++;
            for(const e of m.examples){
                const scores=evaluate(m,e).logits;
                const error=Math.max(...scores.map((x,i)=>Math.abs(x-e.logits[i])));
                maxError=Math.max(maxError,error);
                check(error<.001,'logits '+m.id+' '+error);
                check(scores.indexOf(Math.max(...scores))===e.logits.indexOf(Math.max(...e.logits)),'prediction');
                if(m.comparison){
                    const runner=scores.map((_,i)=>i).filter(i=>i!==e.y).sort((a,b)=>scores[b]-scores[a])[0];
                    for(const bits of [32,4]){
                        const w=linearMap(m.comparison[bits],m.class_ids,bits);
                        const v=linearGap(w,e.x,e.y,runner);
                        const error=Math.max(...v.logits.map((z,c)=>Math.abs(z-e.linear[bits][c])));
                        check(error<1e-9,'linear logits');
                        check(Math.abs(v.pieces.reduce((a,b)=>a+b,v.bias)-v.gap)<1e-9,'linear sum');
                        maxLinearError=Math.max(maxLinearError,error);
                        linearSamples++;
                    }
                }
                if(m.hier&&m.M===8){
                    const {parts,runner,start,end}=marginParts(m,e,scores);
                    const alt=scores.map((_,i)=>i).filter(i=>i!==e.y).sort((a,b)=>scores[b]-scores[a])[0];
                    check(runner===alt,'fixed competitor');
                    const prediction=scores.indexOf(Math.max(...scores));
                    const full=scores[e.y]-scores[alt];
                    const sum=parts.reduce((total,p)=>total+p.value,0);
                    const residual=Math.abs(start+sum-full);
                    const biasError=Math.abs(start-(m.bias[e.y]-m.bias[alt]));
                    const fullError=Math.abs(end-full);
                    check(Math.max(residual,biasError,fullError)<1e-9,'margin residual '+m.id+' '+e.id);
                    for(const rec of [margins.all,prediction===e.y?margins.correct:margins.incorrect]){
                        rec.samples++;
                        rec.maxResidual=Math.max(rec.maxResidual,residual);
                        rec.maxBiasError=Math.max(rec.maxBiasError,biasError);
                        rec.maxFullError=Math.max(rec.maxFullError,fullError);
                    }
                    margins.examples.push({model:m.id,id:e.id,trueClass:m.class_ids[e.y],competitor:m.class_ids[runner],
                       predicted:m.class_ids[prediction],start,contributions:parts.map(p=>p.value),sum,full,residual});
                }
                samples++;
            }
            choose('sample',m.examples.length-1);
            const e=m.examples.at(-1), original=evaluate(m,e);
            check(id('marginPanel').hidden===(!m.hier||m.M!==8),'margin visibility');
            if(m.hier&&m.M===8){
                const {parts,runner,start,end}=marginParts(m,e,original.logits);
                check(Math.abs(end-original.logits[e.y]+original.logits[runner])<1e-9,'full margin');
                check(Math.abs(start-m.bias[e.y]+m.bias[runner])<1e-9,'bias only');
                check(Math.abs(parts.reduce((a,x)=>a+x.value,start)-end)<1e-9,'Shapley sum');
                const compact=maskMargins(m,e,runner);
                for(let mask=0;mask<256;mask++){
                    const v=evaluate(m,e,mask).logits;
                    check(Math.abs(compact[mask]-(v[e.y]-v[runner]))<1e-9,'mask '+mask);
                }
                const d=evaluate(m,e,'type',0,0).logits;
                check(Math.abs(parts[m.indices[0][0]].alone-end+d[e.y]-d[runner])<1e-9,'drop type');
                id('marginPanel').open=true;
                id('marginPanel').ontoggle();
                const macro=id('marginGrid').querySelector('button:enabled');
                macro.click();
                check(id('type').textContent.startsWith('L2 #'+macro.dataset.macro+' ·'),'margin selection');
                id('marginPanel').open=false;
            }
            const saliency=inputSensitivity(m,original);
            check(saliency.n>=0&&saliency.n<=m.W+1e-7,'effective inputs');
            const col=saliency.energy.indexOf(Math.max(...saliency.energy));
            const probe=sign=>{
                const x=e.x.slice();x[col]+=sign*1e-6;
                const z=evaluate(m,{x}).logits;
                return z[0]-z.reduce((a,b)=>a+b,0)/z.length;
            };
            const fd=(probe(1)-probe(-1))/2e-6;
            const ad=saliency.derivatives[0][col];
            check(Math.abs(fd-ad)<1e-4*(1+Math.abs(ad)),'input derivative');
            for(const layer of [0,m.L-1]){
                const all=impactLayer(m,original,layer,e.y);
                for(const j of [0,1,m.W-1]){
                    const alt=evaluate(m,e,'site',layer,j);
                    check(Math.abs(all[j].delta-original.logits[e.y]+alt.logits[e.y])<1e-9,'ablation');
                }
            }
            const family=maps.filter(z=>z.title===m.title);
            if(m.paired_readout){
                const paired=maps.find(z=>z.id===m.paired_readout);
                check(paired.paired_readout===m.id&&m.train_head!==paired.train_head,'paired readout');
                check(paired.library===m.library&&paired.method===m.method,'shared dictionary');
                check((m.size-paired.size)===(m.train_head?1300:-1300),'fixed head byte saving');
                family.push(paired);
            }
            const trs=id('sameImage').querySelectorAll('tbody tr');
            if(family.length>1)family.forEach((z,t)=>{
                const scores=evaluate(z,e).logits;
                check(trs[t].cells[1].textContent===z.labels[scores.indexOf(Math.max(...scores))],'same image');
            });
            choose('layer',m.L-1);
            choose('site',m.W-1);
            check(id('tiles').querySelectorAll('button').length===m.W*m.L,'positions');
            check(id('wiring').querySelectorAll('path').length===4*m.W,'wiring');
            check(id('expanded').querySelectorAll('path').length===8,'primitive edges');
            for(const h of ['bridge','change','repeat']){
                choose('highlight',h);
                const n=id('tiles').querySelectorAll('button.'+({bridge:'far',change:'hot',repeat:'same'})[h]).length;
                let expected=0;
                m.routes.forEach((row,l)=>row.forEach((r,i)=>{
                  expected+=+(h==='bridge'?r>=2:h==='change'?m.initial_routes[l][i]!==r:
                      identity(m,l,i)===identity(m,m.L-1,m.W-1));
                }));
                check(n===expected,'highlight '+h);
            }
            choose('highlight','path');
            const last=structuralPaths(m,m.L-1,m.W-1);
            check(last.outputs.size===2&&last.classes===(m.train_head?m.C:2),'ports to head');
            check(id('pathBox').querySelectorAll('.lit').length===last.inputs.size,'input grid');
            check(!id('tiles').querySelector('.after'),'no successors at last layer');
            id('tiles').querySelector('button').click();
            check(id('pathBox').querySelectorAll('.lit').length===2,'two first-layer inputs');
            check(!id('tiles').querySelector('.before'),'no predecessors at input');
            check(id('tiles').querySelector('.after'),'has live successor');
            choose('highlight','repeat');
            check(+id('layer').value===0&&+id('site').value===0,'select tile');
            for(const b of id('weights').querySelectorAll('button')){
                b.click();check(id('drop').value===b.dataset.edge,'weight action');
            }
            for(const d of ['type','fixed','site'])choose('drop',d);
            check(id('logits').rows.length===m.C,'classes');
            const name=id('type').textContent.split(' · ')[0];
            id('repeats').querySelectorAll('[data-hit]:enabled')[0].click();
            check(name===id('type').textContent.split(' · ')[0],'type lookup');
        }
        id('impactPanel').open=true;
        choose('site',1);
        check(id('sensitivity').querySelectorAll('tbody tr').length===5,'ranked impacts');
        id('sensitivity').querySelector('[data-site]').click();
        check(id('site').value==='0','ranked selection');
        if(id('priceData')){
            for(const n of [1,16,100]){
                choose('amortize',n);
                for(const k of [...id('priceMethod').options].map(o=>+o.value)){
                    choose('priceMethod',k);
                    const t=id('priceTable').querySelectorAll('tbody tr');
                    check(t.length>0&&t.length===id('pricePlot').querySelectorAll('circle').length,'cost points');
                }
            }
        }
        check(!/undefined|NaN/.test(document.body.innerText),'invalid text');
        check(document.documentElement.scrollWidth<=innerWidth,'mobile overflow');
        return {models:maps.length,samples,maxError,margins,linearSamples,maxLinearError};
    })()`);
    if(errors.length)throw Error(errors.join('\n'));
    summary.report_sha256=createHash('sha256').update(await readFile(process.argv[2]||'REPORT-MOSAIC-3.html')).digest('hex');
    if(process.argv[3])await writeFile(process.argv[3],JSON.stringify(summary,null,2)+'\n');
    delete summary.margins.examples;
    console.log(summary);
}finally{
    clearTimeout(timer);
    chrome.kill();
    await closed;
    await rm(dir,{recursive:true,force:true});
}
