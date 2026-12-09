// Interface da demo estática. A inferência está em sixeyes.js; o resolvedor
// simulado e a regra de alerta, em monitor.js.
(function () {
  "use strict";
  const S = window.SixEyes;
  const M = window.SixEyesMonitor;
  const models = []; // {name, label, description, model}
  const EXAMPLES = [
    "google.com", "sigaa.ufrn.br", "pt.wikipedia.org", "fonts.gstatic.com",
    "canary.mail.cobalto.test", "6222f8b896.cdn.nuvem.test",
    "aen6dyl46u.eu-west.cdn.cobalto.test", "mzxw6ytboi2dqnrrgq3tmnzzhe.t.example.com",
  ];
  const HEAT_MAX = 6; // nats: erro a partir do qual a cor satura
  const FEED_LINES = 250; // linhas mantidas na tela

  const $ = (id) => document.getElementById(id);
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (key === "class") node.className = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value);
    }
    for (const child of children) if (child !== null && child !== undefined) node.append(child);
    return node;
  };
  const fmt = (x) => x.toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const count = (x) => x.toLocaleString("pt-BR");
  const clock = (ms) => new Date(ms).toLocaleTimeString("pt-BR", { hour12: false });

  // ------------------------------------------------------------- abas
  const tabs = [...document.querySelectorAll("[role=tab]")];
  function selectTab(tab) {
    tabs.forEach((t) => {
      const on = t === tab;
      t.setAttribute("aria-selected", on);
      t.tabIndex = on ? 0 : -1;
    });
    document.querySelectorAll("[role=tabpanel]").forEach((p) => (p.hidden = p.id !== tab.dataset.tab));
    history.replaceState(null, "", "#" + tab.dataset.tab);
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
      const next = tabs[(i + (event.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      selectTab(next);
      next.focus();
    });
  });
  const linked = tabs.find((t) => "#" + t.dataset.tab === location.hash);
  if (linked) selectTab(linked);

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
      .join("; ") + ".";
    for (const select of [$("modelo-log"), $("modelo-monitor")]) {
      models.forEach((m, i) => select.append(el("option", { value: i }, m.label)));
      select.value = String(models.length - 1);
    }
    $("iniciar").disabled = false;
  }

  // ------------------------------------------------------------- domínio
  function heatmap(result) {
    const box = el("div", { class: "heat", "aria-label": "erro por caractere" });
    result.characters.forEach((ch, i) => {
      const e = result.errors[i];
      const alpha = Math.min(e / HEAT_MAX, 1);
      box.append(el("span", {
        style: `background: rgba(194, 31, 50, ${alpha.toFixed(3)}); color: ${alpha > 0.55 ? "#fff" : "inherit"}`,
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
        el("span", { class: "muted" }, `limiar ${fmt(result.threshold)}`)),
      heatmap(result));
  }

  function verdictLine(results) {
    if (results.length < 2) return "";
    const flagged = results.filter((r) => r.result.suspicious).map((r) => r.entry.name);
    const accepted = results.filter((r) => !r.result.suspicious).map((r) => r.entry.name);
    if (!flagged.length) return "Os dois modelos aceitam este nome.";
    if (!accepted.length) return "Os dois modelos sinalizam este nome.";
    return `O ${flagged.join(" e o ")} sinaliza; o ${accepted.join(" e o ")} aceita.`;
  }

  function analyzeDomain(raw) {
    const out = $("resultado");
    out.replaceChildren();
    $("veredito").textContent = "";
    const name = S.normalizeDomain(raw);
    if (!S.isValidDomain(name)) {
      out.append(el("p", { class: "error" }, "Use só letras, dígitos, ponto, hífen ou sublinhado."));
      return;
    }
    const results = models.map((entry) => ({ entry, result: S.score(entry.model, name) }));
    $("veredito").textContent = verdictLine(results);
    for (const { entry, result } of results) out.append(card(entry, result));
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

  // ------------------------------------------------------------- arquivo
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

  // ------------------------------------------------------------- monitor
  const mon = {
    mode: "sim", // "sim" ou "arquivo"
    running: false, speed: 5, clock: 0, lastFrame: 0, startMs: Date.now(),
    scenario: null, pending: null, engine: null, cache: new Map(),
    lineNo: 0, queries: 0, suspicious: 0, ignored: 0,
    file: null, fileOffset: 0, fileBuffer: "", fileStart: 0, timer: null,
  };
  const prefs = { sound: false, system: false };

  for (const [key, spec] of Object.entries(M.SCENARIOS)) $("cenario").append(el("option", { value: key }, spec.label));

  function currentModel() { return models[Number($("modelo-monitor").value)] || models[models.length - 1]; }

  function scoreCached(entry, domain) {
    const key = entry.name + "|" + domain;
    let result = mon.cache.get(key);
    if (!result) {
      if (mon.cache.size > 5000) mon.cache.clear();
      result = S.score(entry.model, domain);
      mon.cache.set(key, result);
    }
    return result;
  }

  function engineFromInputs() {
    return new M.AlertEngine({ minUnique: Number($("regra-min").value) || 5,
                               windowSeconds: Number($("regra-janela").value) || 60 });
  }

  function reset(mode = "sim") {
    stopFile();
    clearInterval(mon.ticker);
    mon.running = false;
    mon.mode = mode;
    mon.clock = 0;
    mon.startMs = Date.now();
    mon.pending = null;
    mon.scenario = M.createScenario($("cenario").value, { seed: 42, start: mon.startMs });
    mon.engine = engineFromInputs();
    mon.lineNo = mon.queries = mon.suspicious = mon.ignored = 0;
    $("feed").replaceChildren();
    $("tickets").replaceChildren();
    $("feed-vazio").hidden = false;
    $("tickets-vazio").hidden = false;
    $("cenario-descricao").textContent = M.SCENARIOS[$("cenario").value].description;
    $("fonte-rotulo").textContent = "dnsmasq em 10.0.0.53, resolvedor simulado";
    $("st-relogio-rotulo").textContent = "Relógio simulado";
    $("seguir-arquivo").textContent = "Acompanhar arquivo de log";
    $("iniciar").textContent = "Iniciar";
    renderStats();
  }

  function renderStats() {
    $("st-consultas").textContent = count(mon.queries);
    $("st-suspeitas").textContent = count(mon.suspicious);
    const open = mon.engine ? mon.engine.alerts.filter((a) => a.status === "novo" || a.status === "em análise").length : 0;
    $("st-alertas").textContent = count(open);
    $("st-alertas").classList.toggle("alarm", open > 0);
    $("st-relogio").textContent = mon.mode === "sim" ? clock(mon.startMs + mon.clock * 1000) : clock(Date.now());
  }

  function ingest(line, time, timeMs) {
    const parsed = M.parseEntry(line);
    if (!parsed) { mon.ignored++; return; }
    const entry = currentModel();
    const result = scoreCached(entry, parsed.domain);
    mon.queries++;
    if (result.suspicious) mon.suspicious++;
    const event = { ...parsed, time, score: result.score, suspicious: result.suspicious, threshold: result.threshold };
    const outcome = mon.engine.observe(event);
    const alert = outcome.opened || outcome.updated || null;
    appendFeed(event, timeMs, alert);
    if (outcome.opened) raise(outcome.opened);
    else if (outcome.updated) renderTicket(outcome.updated);
  }

  function appendFeed(event, timeMs, alert) {
    const feed = $("feed");
    const nearBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 40;
    const classes = [Math.floor(mon.lineNo / 3) % 2 ? "band" : "", event.suspicious ? "sus" : "",
                     alert ? "in-alert" : ""].join(" ").trim();
    mon.lineNo++;
    feed.append(el("li", { class: classes, title: `${event.domain}: score ${fmt(event.score)}` },
      el("span", { class: "t" }, clock(timeMs)), el("span", { class: "c" }, event.client),
      el("span", { class: "q" }, event.type), el("span", { class: "d" }, event.domain),
      el("span", { class: "s" }, fmt(event.score))));
    while (feed.childElementCount > FEED_LINES) feed.firstElementChild.remove();
    $("feed-vazio").hidden = true;
    if (nearBottom) feed.scrollTop = feed.scrollHeight;
  }

  // Um tique a cada 50 ms (setInterval, e não requestAnimationFrame, para a
  // simulação seguir mesmo com a aba em segundo plano durante a apresentação).
  function tick() {
    if (!mon.running || mon.mode !== "sim") return;
    const now = performance.now();
    const dt = Math.min((now - mon.lastFrame) / 1000, 1);
    mon.lastFrame = now;
    const target = mon.clock + dt * mon.speed;
    const t0 = performance.now();
    for (;;) {
      if (!mon.pending) mon.pending = mon.scenario.next();
      if (mon.pending.time > target) { mon.clock = target; break; }
      ingest(mon.pending.line, mon.pending.time, mon.startMs + mon.pending.time * 1000);
      mon.clock = mon.pending.time;
      mon.pending = null;
      if (performance.now() - t0 > 35) break; // o relógio espera o modelo
    }
    renderStats();
  }

  // ----- alertas
  const STATUS_CLASS = { "novo": "", "em análise": "em-analise", "resolvido": "fechado", "falso positivo": "fechado" };

  function origin(alert) {
    return [...alert.clients.entries()].sort((a, b) => b[1] - a[1])
      .map(([client, n]) => `${client} (${n})`).join(", ");
  }

  function alertTime(alert, seconds) {
    return mon.mode === "sim" ? clock(mon.startMs + seconds * 1000) : clock(mon.fileStart + seconds * 1000);
  }

  function describe(alert) {
    const [client] = [...alert.clients.entries()].sort((a, b) => b[1] - a[1])[0];
    return `${client} consultou ${alert.domains.size} subdomínios suspeitos de ${alert.zone} ` +
      `em ${mon.engine.windowSeconds} s ou menos.`;
  }

  function renderTicket(alert) {
    let node = $("ticket-" + alert.id);
    const fresh = !node;
    if (fresh) node = el("article", { id: "ticket-" + alert.id, tabindex: "-1" });
    node.className = `ticket ${STATUS_CLASS[alert.status]}`.trim();
    const samples = [...alert.domains.entries()].sort((a, b) => b[1] - a[1]).slice(0, 3);
    const closed = STATUS_CLASS[alert.status] === "fechado";
    const actions = el("div", { class: "row" });
    if (!closed && alert.status !== "em análise") {
      actions.append(el("button", { type: "button", onclick: () => setStatus(alert, "em análise") }, "Assumir"));
    }
    if (!closed) {
      actions.append(
        el("button", { type: "button", class: "quiet", onclick: () => setStatus(alert, "resolvido") }, "Resolver"),
        el("button", { type: "button", class: "quiet", onclick: () => setStatus(alert, "falso positivo") }, "Falso positivo"));
    }
    actions.append(el("button", { type: "button", class: "quiet", onclick: () => download(alert) }, "Baixar relatório"));
    node.replaceChildren(
      el("header", {}, el("h3", {}, `Possível túnel em ${alert.zone}`), el("span", { class: "status" }, alert.status)),
      el("dl", {},
        el("dt", {}, "Origem"), el("dd", {}, origin(alert)),
        el("dt", {}, "Suspeitos"), el("dd", {}, `${alert.domains.size} subdomínios, ${alert.suspicious} consultas`),
        el("dt", {}, "Maior score"), el("dd", {}, `${fmt(alert.maxScore)} (limiar ${fmt(alert.threshold)})`),
        el("dt", {}, "Aberto"), el("dd", {}, alertTime(alert, alert.openedAt)),
        el("dt", {}, "Última"), el("dd", {}, alertTime(alert, alert.lastAt))),
      el("ul", { class: "samples", "aria-label": "Subdomínios com maior score" },
        ...samples.map(([domain, score]) => el("li", { title: domain }, `${fmt(score)}  ${domain}`))),
      actions);
    if (fresh) {
      $("tickets").prepend(node);
      $("tickets-vazio").hidden = true;
      node.classList.add("flash");
    }
  }

  function setStatus(alert, status) {
    mon.engine.setStatus(alert.id, status);
    renderTicket(alert);
    renderStats();
  }

  function raise(alert) {
    renderTicket(alert);
    toast(alert);
    if (prefs.sound) beep();
    if (prefs.system && "Notification" in window && Notification.permission === "granted") {
      new Notification(`SixEyesDNS: possível túnel em ${alert.zone}`, { body: describe(alert), tag: "sixeyes-" + alert.id });
    }
  }

  function toast(alert) {
    const node = el("div", { class: "toast", role: "alert" });
    const dismiss = () => node.remove();
    node.append(
      el("p", { class: "toast-title" }, `Alerta para o suporte: possível túnel em ${alert.zone}`),
      el("p", {}, describe(alert)),
      el("div", { class: "row" },
        el("button", { type: "button", onclick: () => {
          selectTab($("tab-monitor"));
          const ticket = $("ticket-" + alert.id);
          if (ticket) { ticket.scrollIntoView({ block: "nearest" }); ticket.focus(); }
          dismiss();
        } }, "Ver alerta"),
        el("button", { type: "button", class: "quiet", onclick: dismiss }, "Fechar")));
    $("toasts").append(node);
    setTimeout(dismiss, 15000);
  }

  function beep() {
    try {
      const ctx = beep.ctx || (beep.ctx = new AudioContext());
      [880, 660].forEach((frequency, i) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.frequency.value = frequency;
        osc.connect(gain);
        gain.connect(ctx.destination);
        const t = ctx.currentTime + i * 0.18;
        gain.gain.setValueAtTime(0.0001, t);
        gain.gain.exponentialRampToValueAtTime(0.2, t + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.16);
        osc.start(t);
        osc.stop(t + 0.17);
      });
    } catch (error) { /* sem áudio: o aviso visual basta */ }
  }

  function download(alert) {
    const entry = currentModel();
    const lines = [
      `SixEyesDNS: alerta ${alert.id}`,
      `Zona: ${alert.zone}`,
      `Estado: ${alert.status}`,
      `Aberto às ${alertTime(alert, alert.openedAt)}; última suspeita às ${alertTime(alert, alert.lastAt)}`,
      `Fonte: ${mon.mode === "sim" ? "resolvedor simulado, cenário " + M.SCENARIOS[$("cenario").value].label : "arquivo de log acompanhado"}`,
      `Modelo: ${entry.label}, limiar P99 ${fmt(alert.threshold)}`,
      `Regra: ${mon.engine.minUnique} subdomínios suspeitos da mesma zona em ${mon.engine.windowSeconds} s ` +
        "(regra da demonstração, não avaliada no relatório)",
      "",
      "Origem (consultas suspeitas por cliente):",
      ...[...alert.clients.entries()].map(([client, n]) => `  ${client}: ${n}`),
      "",
      "Subdomínios suspeitos (score):",
      ...[...alert.domains.entries()].sort((a, b) => b[1] - a[1]).map(([d, s]) => `  ${fmt(s)}  ${d}`),
      "",
      "O score prioriza a análise humana; não prova exfiltração.",
    ];
    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain;charset=utf-8" });
    const link = el("a", { href: URL.createObjectURL(blob), download: `sixeyes-alerta-${alert.id}.txt` });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  // ----- arquivo de um resolvedor real (File System Access API)
  async function followFile() {
    if (mon.mode === "arquivo") { reset("sim"); return; }
    if (!window.showOpenFilePicker) {
      $("cenario-descricao").textContent = "Este navegador não deixa a página reler um arquivo. Use o Chrome ou o Edge.";
      return;
    }
    let handle;
    try {
      [handle] = await window.showOpenFilePicker({ multiple: false });
    } catch (error) { return; } // escolha cancelada
    reset("arquivo");
    const file = await handle.getFile();
    mon.file = handle;
    mon.fileOffset = $("desde-inicio").checked ? 0 : file.size;
    mon.fileStart = Date.now();
    mon.running = true;
    $("fonte-rotulo").textContent = `acompanhando ${file.name}: ${$("desde-inicio").checked ? "do começo" : "só linhas novas"}`;
    $("cenario-descricao").textContent = "Cada linha nova do arquivo passa pelo modelo e pela regra de alerta. " +
      "Linhas que não são consultas do dnsmasq, BIND9 ou Unbound são ignoradas.";
    $("st-relogio-rotulo").textContent = "Relógio";
    $("seguir-arquivo").textContent = "Parar de acompanhar";
    $("iniciar").textContent = "Iniciar";
    await pollFile();
    mon.timer = setInterval(pollFile, 1000);
  }

  async function pollFile() {
    if (!mon.file) return;
    try {
      const file = await mon.file.getFile();
      if (file.size < mon.fileOffset) { mon.fileOffset = 0; mon.fileBuffer = ""; } // arquivo rotacionado
      if (file.size > mon.fileOffset) {
        const text = await file.slice(mon.fileOffset).text();
        mon.fileOffset = file.size;
        const lines = (mon.fileBuffer + text).split("\n");
        mon.fileBuffer = lines.pop();
        const seconds = (Date.now() - mon.fileStart) / 1000;
        for (const line of lines) ingest(line, seconds, Date.now());
      }
    } catch (error) {
      $("cenario-descricao").textContent = "Não consegui reler o arquivo: " + error.message;
      stopFile();
    }
    renderStats();
  }

  function stopFile() {
    if (mon.timer) clearInterval(mon.timer);
    mon.timer = null;
    mon.file = null;
    mon.fileBuffer = "";
  }

  // ----- controles
  $("iniciar").addEventListener("click", () => {
    if (mon.mode !== "sim") reset("sim");
    mon.running = !mon.running;
    $("iniciar").textContent = mon.running ? "Pausar" : "Continuar";
    clearInterval(mon.ticker);
    if (mon.running) {
      mon.lastFrame = performance.now();
      mon.ticker = setInterval(tick, 50);
    }
  });
  $("recomecar").addEventListener("click", () => reset(mon.mode === "arquivo" ? "sim" : mon.mode));
  $("cenario").addEventListener("change", () => reset("sim"));
  $("modelo-monitor").addEventListener("change", () => reset("sim"));
  document.querySelectorAll("#velocidade button").forEach((button) => {
    button.addEventListener("click", () => {
      mon.speed = Number(button.dataset.speed);
      document.querySelectorAll("#velocidade button").forEach((b) => b.setAttribute("aria-pressed", b === button));
    });
  });
  for (const id of ["regra-min", "regra-janela"]) {
    $(id).addEventListener("change", () => mon.engine.configure({
      minUnique: Number($("regra-min").value) || 5, windowSeconds: Number($("regra-janela").value) || 60 }));
  }
  $("som").addEventListener("change", (event) => { prefs.sound = event.target.checked; if (prefs.sound) beep(); });
  $("notificar").addEventListener("click", async () => {
    if (!("Notification" in window)) {
      $("notificar-estado").textContent = "Este navegador não tem notificações do sistema.";
      return;
    }
    const permission = await Notification.requestPermission();
    prefs.system = permission === "granted";
    $("notificar-estado").textContent = prefs.system
      ? "Notificações do sistema ativadas para os próximos alertas."
      : "O navegador recusou as notificações; o aviso continua aparecendo na página.";
  });
  $("seguir-arquivo").addEventListener("click", followFile);

  reset("sim");
  loadModels().catch((error) => {
    $("status-modelos").textContent = "Não consegui carregar os modelos: " + error.message;
  });
})();
