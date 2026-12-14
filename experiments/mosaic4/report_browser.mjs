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
    const url=pathToFileURL(process.argv[2]||'REPORT-MOSAIC-4.html').href;
    await call('Page.navigate',{url});
    while(!await run("location.href!=='about:blank'&&document.readyState==='complete'"))await new Promise(r=>setTimeout(r,50));
    console.log(await run('document.title'));
    if(errors.length)throw Error(errors.join("\n"));
    const broken=await run(`[...document.links].map(a=>a.getAttribute('href')).filter(h=>!h.startsWith('#')||!document.getElementById(h.slice(1)))`);
    if(broken.length)throw Error('Broken links '+broken);
    const summary=await run(`(()=>{
      const check=(v,msg)=>{if(!v)throw Error(msg)};
      let samples=0, maxError=0, off=0, compared=0, dagCalls=0;
      const select=(id,value)=>{
        const e=document.getElementById(id);
        e.value=value;
        e.dispatchEvent(new Event('change'));
      };
      let cells=0,types=0,links=0,tasks=0,proposals=0;
      let pairedCells=0;
      const pairKeys=new Set();
      const options=id=>Array.from(document.getElementById(id).options,o=>o.value);
      const number=(n,p=2)=>n.toLocaleString('ru-RU',{minimumFractionDigits:p,maximumFractionDigits:p});
      for (const ds of options('domain')){
        select('domain',ds);
        for (const k of options('support')){
          select('support',k);
          const methods=options('highlight');
          const rows=Array.from(document.querySelectorAll('#accuracy tbody tr'));
          const storage=Array.from(document.querySelectorAll('#bits tbody tr'));
          check(rows.length===methods.length&&storage.length===methods.length,'Wrong method count');
          methods.forEach((m,i)=>{
            const row=dataset.stats.methods.find(x=>x.dataset===ds&&x.k===Number(k)&&x.method===m);
            check(rows[i].cells[2].textContent===number(row.mean)+'%','Accuracy table '+ds+k+m);
            if(row.bits.n16!=null)check(storage[i].cells[5].textContent===number(row.bits.n16,0),'Bit table '+ds+k+m);
            cells++;
          });
          const pairs=dataset.stats.pairs.filter(x=>x.dataset===ds&&x.k===Number(k));
          for(const m of methods){
            select('highlight',m);
            const subset=pairs.filter(r=>r.a===m||r.b===m);
            const refs=subset.length?subset:pairs;
            const entries=document.querySelectorAll('#contrast tbody tr');
            check(entries.length===refs.length,'Pair count');
            refs.forEach((r,j)=>{
              const td=entries[j].cells;
              check(td[2].textContent===(r.mean>0?'+':'')+number(r.mean),'Pair delta '+r.a+' '+r.b);
              check(td[3].textContent==='['+number(r.lo)+' … '+number(r.hi)+']','Pair interval');
              pairKeys.add([ds,k,r.a,r.b].join('/'));
            });
          }
          const order=[methods.at(-1),...methods.slice(0,-1)];
          for(const tr of document.querySelectorAll('#tasks tbody tr')){
            const task=tr.cells[0].textContent.split(' ')[0];
            order.forEach((m,i)=>{
              const ref=dataset.stats.tasks.find(t=>t.task===task&&t.k===Number(k)&&t.method===m);
              check(tr.cells[i+1].textContent===(ref?number(ref.mean)+'%':'—'),'Task table '+task+k+m);
              if(ref)tasks++;
            });
          }
          check(document.querySelector('#tasks tbody tr'),'Missing task breakdown');
        }
      }
      check(tasks===dataset.stats.tasks.length,'Incomplete task table');
      check(pairKeys.size===dataset.stats.pairs.length,'Incomplete pairs');
      for(const i of options('pair-group')){
        select('pair-group',i);
        const series=dataset.pairGrid[+i];
        for(const seed of options('pair-seed').slice(1)){
          select('pair-seed',seed);
          for(const rep of options('pair-support').slice(1)){
            select('pair-support',rep);
            const cells=series.cells.filter(r=>r.seed===+seed&&r.support===+rep);
            const matrix=document.querySelectorAll('#pair-results tbody tr');
            check(matrix.length===cells.length+Number(cells.length>1),'Paired cell count');
            cells.forEach((r,j)=>{
              const row=matrix[j].cells;
              check(row[0].textContent.startsWith(r.task+' · '),'Wrong task');
              check(row[1].textContent===number(100*r.x/r.n)+'%','Wrong paired accuracy');
              check(row[2].textContent===number(100*r.y/r.n)+'%','Wrong paired reference');
              check(row[5].textContent===number(r.gain,0)&&row[6].textContent===number(r.loss,0),'Paired counts');
              pairedCells++;
            });
          }
        }
      }
      check(pairedCells===540,'Incomplete selection coverage');
      select('pair-group','0');select('pair-seed','*');select('pair-support','*');
      select('domain','c100');
      select('cost-format','raw');select('cost-format','packed');
      for(const family of options('family')){
        select('family',family);
        for(const seed of options('l-seed')){
          select('l-seed',seed);
          for(const round of options('l-round')){
            select('l-round',round);
            check(document.querySelectorAll('#l-candidates tbody tr').length===16,'Wrong candidate count');
            check(document.querySelectorAll('#l-candidates button').length===4,'Wrong admission quota');
            proposals+=16;
          }
          for(const split of options('l-split')){
            select('l-split',split);
            const list=options('l-type');
            for(const type of list){
              select('l-type',type);
              check(document.getElementById('l-detail').textContent.includes('T'+type),'Missing definition');
              for(const b of document.querySelectorAll('#l-sites button')){
                b.click();
                check(document.getElementById('a-use').value===b.dataset.id+'/'+b.dataset.path,'Broken call link');
                check(document.getElementById('a-type').value===type,'Wrong target type');
                links++;
              }
              types++;
            }
          }
        }
      }
      select('gpu-queue','0');
      for(const axis of options('gpu-axis'))select('gpu-axis',axis);
      select('gpu-queue','-1');
      check(document.querySelector('#gpu-readout').textContent.includes('UTC'),'No sample');
      check(document.querySelectorAll('#gpu-jobs tbody tr').length===dataset.device.queues.length,'Queue count');
      for (const [id,m] of Object.entries(atlas.maps)){
        const p=compileAtlas(atlas.libraries[m.library],m.graph);
        dagCalls+=p.calls.size-1;
        check(p.calls.size===m.info.calls+1 && p.rows.length===m.info.scalars,'Wrong expanded count');
        for (const e of m.examples) {
          samples++;
          for(const mode of ['scores','bgr','gray']){
            const x=evaluateAtlas(p,e,mode,m.head);
            compared++;
            maxError=Math.max(maxError,x.delta);
            check(x.top===e[mode].indexOf(Math.max(...e[mode])),'Wrong local pred');
            if(mode==='scores' && x.top!==e.gpu)off++;
          }
        }
        select('a-task',id);
        check(document.querySelectorAll('#a-gallery button').length===m.examples.length,'Gallery size');
        document.querySelector('#a-gallery button:last-child').click();
        select('a-color','bgr');
        select('a-color','gray');
        select('a-color','scores');
        let count=0;
        while(document.querySelector('#a-svg .macro,#a-svg .basic')){
          const node=document.querySelector('#a-svg .macro')||document.querySelector('#a-svg .basic');
          node.dispatchEvent(new MouseEvent('click'));
          check(++count<32,'Cyclic graph');
        }
        check(document.querySelector('#a-rows .equation'),'No scalar traces');
        document.querySelector('#a-path button').click();
        const last=[...p.calls.values()].at(-1);
        select('a-type',String(last.id));
        const occ=document.querySelector('#a-use');
        check(occ.options.length>0,'Missing calls');
        select('a-use',occ.options[occ.options.length-1].value);
        const tile=document.getElementById('a-tile');
        tile.value=63;
        tile.dispatchEvent(new Event('input'));
        check(document.querySelector('#a-xy').textContent==='(7, 7)','Tile input');
      }
      check(!/undefined|NaN/.test(document.body.innerText),'invalid text');
      return {maps:Object.keys(atlas.maps).length,samples,compared,dagCalls,maxError,off,cells,tasks,pairedCells,pairs:pairKeys.size,types,links,proposals};
    })()`);
    for(const width of [1440,390]){
        await call('Emulation.setDeviceMetricsOverride',{width,height:900,deviceScaleFactor:1,mobile:false});
        const w=await run('document.documentElement.scrollWidth');
        if(w>width)throw Error('Horizontal overflow '+w+' at '+width);
        if(process.env.SCREENSHOT){
            const img=await call('Page.captureScreenshot',{format:'png'});
            await writeFile(process.env.SCREENSHOT+width+'.png',Buffer.from(img.data,'base64'));
        }
    }
    if(errors.length)throw Error(errors.join('\n'));
    summary.report_sha256=createHash('sha256').update(await readFile(process.argv[2]||'REPORT-MOSAIC-4.html')).digest('hex');
    if(process.argv[3])await writeFile(process.argv[3],JSON.stringify(summary,null,2)+'\n');
    console.log(summary);
}finally{
    clearTimeout(timer);
    chrome.kill();
    await closed;
    await rm(dir,{recursive:true,force:true});
}
