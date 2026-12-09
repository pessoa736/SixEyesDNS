// Interface da demo estática. A inferência está em sixeyes.js.
(function () {
  "use strict";
  const S = window.SixEyes;
  const models = []; // {name, label, description, model}
  const EXAMPLES = [
    "google.com", "sigaa.ufrn.br", "pt.wikipedia.org", "fonts.gstatic.com",
    "canary.mail.cobalto.test", "6222f8b896.cdn.nuvem.test",
    "aen6dyl46u.eu-west.cdn.cobalto.test", "mzxw6ytboi2dqnrrgq3tmnzzhe.t.example.com",
  ];
  const HEAT_MAX = 6; // nats: erro a partir do qual a cor satura

  const $ = (id) => document.getElementById(id);
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (key === "class") node.className = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value);
    }
    for (const child of children) node.append(child);
    return node;
  };
  const fmt = (x) => x.toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  // ------------------------------------------------------------- abas
  document.querySelectorAll("[role=tab]").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll("[role=tab]").forEach((t) => t.setAttribute("aria-selected", t === tab));
      document.querySelectorAll("[role=tabpanel]").forEach((p) => (p.hidden = p.id !== tab.dataset.tab));
    });
  });

  // ------------------------------------------------------------- modelos
  async function loadModels() {
    const manifest = await (await fetch("models/index.json")).json();
    for (const entry of manifest) {
      const response = await fetch("models/" + entry.file);
      if (!response.ok) continue; // modelo ainda não exportado
      models.push({ ...entry, model: S.prepare(await response.json()) });
    }
    if (!models.length) throw new Error("nenhum modelo em models/");
    $("status-modelos").textContent = models
      .map((m) => `${m.label}: limiar P99 ${fmt(m.model.threshold)}`)
      .join(" · ");
    const select = $("modelo-log");
    models.forEach((m, i) => select.append(el("option", { value: i }, m.label)));
    select.value = String(models.length - 1);
  }

  // ------------------------------------------------------------- domínio
  function heatmap(result) {
    const box = el("div", { class: "heat", "aria-label": "erro por caractere" });
    result.characters.forEach((ch, i) => {
      const e = result.errors[i];
      const alpha = Math.min(e / HEAT_MAX, 1);
      box.append(el("span", {
        style: `background: rgba(214, 69, 65, ${alpha.toFixed(3)})`,
        title: `${ch}: ${fmt(e)} nats`,
      }, ch));
    });
    return box;
  }

  function card(entry, result) {
    const verdict = result.suspicious ? "suspeita" : "normal";
    return el("article", { class: `card ${verdict}` },
      el("header", {}, el("strong", {}, entry.label), el("span", { class: "tag" }, verdict)),
      el("p", { class: "muted" }, entry.description),
      el("p", { class: "score" }, `score ${fmt(result.score)} `,
        el("span", { class: "muted" }, `(limiar ${fmt(result.threshold)})`)),
      heatmap(result));
  }

  function analyzeDomain(raw) {
    const out = $("resultado");
    out.replaceChildren();
    const name = S.normalizeDomain(raw);
    if (!S.isValidDomain(name)) {
      out.append(el("p", { class: "error" }, "Use só letras, dígitos, ponto, hífen ou sublinhado."));
      return;
    }
    for (const entry of models) out.append(card(entry, S.score(entry.model, name)));
  }

  $("form-dominio").addEventListener("submit", (event) => {
    event.preventDefault();
    analyzeDomain($("entrada").value);
  });
  for (const example of EXAMPLES) {
    $("exemplos").append(el("button", {
      type: "button", class: "chip",
      onclick: () => { $("entrada").value = example; analyzeDomain(example); },
    }, example));
  }

  // ------------------------------------------------------------- log
  function renderLog(text) {
    const entry = models[Number($("modelo-log").value)];
    const t0 = performance.now();
    const report = S.analyzeLog(entry.model, text);
    const seconds = (performance.now() - t0) / 1000;
    const flagged = report.domains.filter((d) => d.suspicious).length;
    $("resumo-log").replaceChildren(el("p", {},
      `${report.lines} linhas, ${report.queries} consultas reconhecidas, ` +
      `${report.domains.length} domínios únicos, ${flagged} suspeitos ` +
      `(${entry.label}, ${fmt(seconds)} s).`));
    const body = $("tabela-dominios").querySelector("tbody");
    body.replaceChildren();
    for (const d of report.domains.slice(0, 300)) {
      const row = el("tr", { class: d.suspicious ? "suspeita" : "", tabindex: "0" },
        el("td", { class: "mono" }, d.domain), el("td", {}, String(d.queries)),
        el("td", {}, fmt(d.score)), el("td", {}, d.suspicious ? "suspeita" : "normal"));
      const show = () => $("detalhe-log").replaceChildren(card(entry, d));
      row.addEventListener("click", show);
      row.addEventListener("keydown", (e) => { if (e.key === "Enter") show(); });
      body.append(row);
    }
    const zones = $("tabela-zonas").querySelector("tbody");
    zones.replaceChildren();
    for (const z of report.zones.slice(0, 100)) {
      zones.append(el("tr", { class: z.suspicious ? "suspeita" : "" },
        el("td", { class: "mono" }, z.zone), el("td", {}, String(z.unique)),
        el("td", {}, String(z.suspicious)), el("td", {}, fmt(z.maxScore))));
    }
  }

  let lastLog = "";
  $("arquivo").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    lastLog = await file.text();
    renderLog(lastLog);
  });
  $("modelo-log").addEventListener("change", () => lastLog && renderLog(lastLog));
  $("exemplo-log").addEventListener("click", async () => {
    for (const path of ["examples/log-demo.txt", "../web/examples/log-demo.txt"]) {
      const response = await fetch(path);
      if (response.ok) { lastLog = await response.text(); renderLog(lastLog); return; }
    }
  });

  loadModels().catch((error) => {
    $("status-modelos").textContent = "Não consegui carregar os modelos: " + error.message;
  });
})();
