// Independent NMH decoder. Keep class order explicit when selecting a task.
function linearMap(encoded,classes,bits){
  const bytes=Uint8Array.from(atob(encoded),s=>s.charCodeAt(0));
  const view=new DataView(bytes.buffer);
  const word=i=>view.getUint16(i,true),real=i=>view.getFloat32(i,true);
  const check=ok=>{if(!ok)throw Error('Недопустимая линейная голова NMH')};
  const n=word(8),stride=bits===4?176:1305;
  check(bytes.length===32+n*stride&&view.getUint32(0,true)===0x01484d4e);
  check(word(4)===64&&word(6)===5&&word(10)===8&&word(12)===8&&word(14)===bits);
  check(view.getUint32(16,true)===0&&real(20)===127.5&&real(24)===-1&&real(28)===0);
  check(classes.length===5&&new Set(classes).size===5&&(bits===4||bits===32));
  let coeff;
  for(let t=0;t<n;t++){
    const pos=32+t*stride;
    if(!classes.every((k,c)=>bytes[pos+c]===k))continue;
    check(!coeff);
    const at=pos+5;
    if(bits===4)check(bytes[pos+175]<16&&real(at)>0&&real(at+4)>0);
    coeff=Array.from({length:325},(_,i)=>{
      if(bits===32)return real(at+4*i);
      const code=(bytes[at+8+(i>>1)]>>(4*(i%2)))&15;
      check(code<15);
      return Math.fround((code-7)*real(at+(i<320?0:4)));
    });
    check(coeff.every(Number.isFinite));
  }
  check(!!coeff);
  return coeff;
}

function linearGap(w,x,y,rival){
  const logits=w.slice(320);
  const pieces=x.map((value,i)=>{
    for(let c=0;c<5;c++)logits[c]+=value*w[5*i+c];
    return value*(w[5*i+y]-w[5*i+rival]);
  });
  const bias=w[320+y]-w[320+rival];
  return {logits,pieces,bias,gap:logits[y]-logits[rival]};
}

function displayHead(m,e,scores,fixed){
  const panel=document.getElementById('linearPanel');
  panel.hidden=!m.comparison;
  if(panel.hidden)return;
  const rival=scores.reduce((a,v,c)=>c!==e.y&&(a<0||v>scores[a])?c:a,-1);
  const results=[32,4].map(bits=>linearGap(linearMap(m.comparison[bits],m.class_ids,bits),e.x,e.y,rival));
  const peak=Math.max(...results.flatMap(d=>d.pieces.map(Math.abs)))||1;
  const maps=results.map((d,t)=>{
    const cells=d.pieces.map((v,i)=>{
      const color=v>=0?'#00796b':'#b54124';
      return '<rect x="'+(i%8*20)+'" y="'+(Math.floor(i/8)*20)+'" width="19" height="19" rx="2" fill="'+color+'" fill-opacity="'+Math.abs(v)/peak+'"><title>Вход '+i+' · '+fixed(v,5)+'</title></rect>';
    }).join('');
    const pred=m.labels[d.logits.indexOf(Math.max(...d.logits))];
    return '<div class="paper"><h4>'+(t?'Q4':'FP32')+' · '+pred+'</h4><svg viewBox="0 0 160 160" role="img" aria-label="Вклады входов">'+cells+'</svg><p>Смещение '+fixed(d.bias,4)+', сумма входов '+fixed(d.pieces.reduce((a,b)=>a+b,0),4)+', итог '+fixed(d.gap,4)+'.</p></div>';
  }).join('');
  document.getElementById('linearBody').innerHTML='<p>Для всех трёх сетей берём логит «'+m.labels[e.y]+'» минус логит «'+m.labels[rival]+'». Соперник выбран по исходной карте №4. У неё отрыв '+fixed(scores[e.y]-scores[rival],4)+'.</p><div class="duo">'+maps+'</div>';
}
