import {readFileSync} from 'node:fs';
import {runInThisContext} from 'node:vm';
const source=readFileSync(new URL('./report_model.js',import.meta.url),'utf8');
const data=JSON.parse(readFileSync(process.argv[2],'utf8'));
const report=runInThisContext('(()=>{'+source+'\nreturn MosaicEngine.verify})()')(data);
console.log(JSON.stringify(report,null,2));
if(!report.n || report.mismatch || report.gpuMismatch || !(report.logitError<1e-3) || !(report.gradError<1e-3))
  process.exitCode=1;
