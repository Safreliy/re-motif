(() => {
  "use strict";
  const get = k => document.getElementById(k);
  const all = JSON.parse(get("rows").textContent);
  const format = n => (Math.abs(n) < 0.000005 ? 0 : n).toFixed(5).replace(".", ",").replace("-", "−");
  const signed = n => (n >= 0.000005 ? "+" : "") + format(n);
  const render = () => {
    const filter = get("filter").value.toLowerCase().trim();
    const metric = get("metric").selectedIndex + 5;
    const visible = all.filter(row => row[0] === get("series").value && row[1] === get("segment").value
      && (row[2] + " " + row[3]).toLowerCase().includes(filter));
    const body = get("comparison");
    body.replaceChildren();
    for (const row of visible) {
      const [estimate, base, delta, [lo, hi], values, wins, losses] = row[metric];
      const tr = document.createElement("tr");
      const fields = [row[2], format(estimate), row[3], format(base), signed(delta),
                      signed(lo) + " … " + signed(hi), wins + " / " + losses, values.map(format).join(" · ")];
      fields.forEach((text, i) => {
        const td = document.createElement("td");
        td.textContent = text;
        if (i === 4) td.className = lo > 0 ? "good" : hi < 0 ? "bad" : "";
        tr.append(td);
      });
      body.append(tr);
    }
    get("used").textContent = visible.length ?
      "Сравнений " + visible.length + " · вопросов " + visible[0][4] : "Совпадений нет";
  };
  get("reader").addEventListener("input", render);
  render();
})();
