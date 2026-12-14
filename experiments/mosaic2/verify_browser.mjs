// Local offline smoke test. Requires Node 20+ and Chromium.
import {spawn} from 'node:child_process';
import {mkdtemp,rm} from 'node:fs/promises';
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
const timer=setTimeout(()=>chrome.kill('SIGKILL'),60000);
try{
    const {targetId}=await call('Target.createTarget',{url:'about:blank'});
    ({sessionId}=await call('Target.attachToTarget',{targetId,flatten:true}));
    await call('Runtime.enable');
    await call('Network.enable');
    await call('Network.emulateNetworkConditions',{offline:true,latency:0,downloadThroughput:0,uploadThroughput:0});
    const url=pathToFileURL(process.argv[2]||'REPORT-MOSAIC-2.html').href;
    await call('Page.navigate',{url});
    while(!await run("location.href!=='about:blank'&&document.readyState==='complete'"))await new Promise(r=>setTimeout(r,50));
    console.log(await run('document.title'));
    const broken=await run(`[...document.links].map(a=>a.getAttribute('href')).filter(h=>!h.startsWith('#')||!document.getElementById(h.slice(1)))`);
    if(broken.length)throw Error('Broken links '+broken);
    for(const width of [1440,390]){
        await call('Emulation.setDeviceMetricsOverride',{width,height:900,deviceScaleFactor:1,mobile:false});
        if(await run('document.documentElement.scrollWidth>innerWidth'))throw Error('Horizontal overflow '+width);
    }
    const summary=await run(`(()=>{
        const id=s=>document.getElementById(s);
        function check(value,label){if(!value)throw Error(label)}
        function choose(s,v){const e=id(s);e.value=v;e.dispatchEvent(new Event('change'));}
        let samples=0;
        for(let i=0;i<models.length;i++){
            const m=models[i];
            for(let j=0;j<m.x.length;j++){trace(m,j);samples++}
            choose('model',i);
            check(id('network').querySelectorAll('path').length===m.layers.reduce((n,l)=>n+l.edges.length,0),'edges');
            check(id('reach').children.length===m.x[0].length**2,'reach');
            check(id('usage').children.length===m.bank.length,'usage');
        }
        choose('model',0);
        choose('sample',1);
        const type=models[0].indices[0];
        id('usage').children[type].click();
        const hits=models[0].layers.flatMap(l=>l.edges).filter(e=>models[0].indices[e[2]]===type).length;
        check(id('network').querySelectorAll('path[stroke="#156e62"]').length===hits,'type');
        id('network').querySelector('[data-level="1"][data-col="1"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
        check(id('mode').value==='incoming' && id('parts').rows.length===models[0].layers[0].edges.filter(e=>e[1]===1).length,'vertex');
        id('reach').lastChild.click();
        check(+id('level').value===models[0].layers.length-1,'reach selection');
        choose('mode','long');
        check(!document.body.innerText.includes('undefined'),'undefined');
        check(!document.body.innerText.includes('NaN'),'NaN');
        check(document.documentElement.scrollWidth<=innerWidth,'mobile');
        return {models:models.length,samples};
    })()`);
    console.log(summary);
    if(errors.length)throw Error(errors.join('\n'));
}finally{
    clearTimeout(timer);
    chrome.kill();
    await closed;
    await rm(dir,{recursive:true,force:true});
}
