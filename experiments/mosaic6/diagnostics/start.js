function startReport(){
  if(DATA.preview)document.querySelector(".overline").textContent="Проверка интерфейса · искусственная сводка";
  coverArt(DATA.traces[0]);
  conclusions();
  const budgets=Object.keys(DATA.summary.c100);
  buttons("budget",budgets.map(k=>[k,"K"+k+(k==="20"?" · основная":"")]),view.budget,k=>{
    view.budget=k;updateResults();design();costsPanel();errorsPanel();
  });
  updateResults();
  design();
  mechanism();
  costsPanel();
  errorsPanel();
  historyPanel();
  put("auditData",auditPanel()+telemetryPanel());
  reader.load(0);
  workedExample();
  const anchors=[...document.querySelectorAll("nav a")];
  function updateNav(){
    const past=anchors.filter(a=>$(a.hash.slice(1)).getBoundingClientRect().top<170);
    const active=past[past.length-1];
    for (const a of anchors) {
      a.classList.toggle("active",a===active);
      if(a===active)a.setAttribute("aria-current","location");
      else a.removeAttribute("aria-current");
    }
  }
  window.addEventListener("scroll",updateNav,{passive:true});
  updateNav();
  document.documentElement.dataset.ready="yes";
}
startReport();
