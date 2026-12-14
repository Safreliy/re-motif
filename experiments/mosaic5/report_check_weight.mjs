// Numerical check on pre-freeze validation examples only. No accuracy comparison.
import {readFileSync} from 'node:fs';
import {runInThisContext} from 'node:vm';
const src=readFileSync(new URL('./report_model.js',import.meta.url),'utf8');
const E=runInThisContext('(()=>{'+src+'\nreturn MosaicEngine})()');
const data=JSON.parse(readFileSync(process.argv[2],'utf8'));
let n=0, error=0;
for(const [id,t] of Object.entries(data.tasks)){
  if(!['c10','c11'].includes(id)) throw Error('expect validation');
  for(const record of Object.values(t.maps)){
    const m=E.decode(data.banks[record.bank],record.task);
    const x=E.bytes(t.examples[0].rgb), f=E.forward(m,x), c=f.pred, b=E.backward(m,f,c);
    for(let l=0;l<6;l++){
      const o=(l+1)*3, j=m.filters[l][o][0].j, h=1e-5;
      const analytic=E.channelDerivative(m,f,b,l,o,j);
      const w=m.mix[(l*m.w+o)*m.w+j];
      const shifted=dx=>{
        for(const a of m.filters[l][o]) if(a.j===j) a.a=m.coeff(a.id,l)[a.k]*(w+dx);
        return E.forward(m,x).logits[c];
      };
      const numeric=(shifted(h)-shifted(-h))/(2*h);
      for(const a of m.filters[l][o]) if(a.j===j) a.a=m.coeff(a.id,l)[a.k]*w;
      error=Math.max(error,Math.abs(analytic-numeric));
      n++;
    }
  }
}
if(!n || !(error<1e-7)) throw Error('mix derivative '+error);
console.log(JSON.stringify({n,error}));
