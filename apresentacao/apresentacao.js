// Apresentação interativa do SixEyesDNS. Os números vêm de
// results/evaluation-v3/robustness.csv e seeds.csv (teste do dataset-v3 por
// domínio único, limiar P99, seed 42; média ± desvio de 3 seeds na dica) e,
// para o λ do HybridAE, de results/evaluation/ablation.md (dataset-v2). O
// slide ao vivo usa ../sixeyes.js e os mesmos pesos da demonstração.
(function () {
  "use strict";

  // ------------------------------------------------------------------ dados
  const SYSTEMS = ["Entropia", "Isolation Forest", "DenseAE", "CharAE", "HybridAE"];
  const COLOR = { "Entropia": "var(--base)", "Isolation Forest": "var(--base2)", "DenseAE": "var(--dense)",
                  "CharAE": "var(--char)", "HybridAE": "var(--hyb)" };
  // Rampa sequencial violeta do PDF (gráfico de famílias).
  const RAMP = [[0xf4, 0xf1, 0xfd], [0xb9, 0xac, 0xf3], [0x6a, 0x4c, 0xe2], [0x2e, 0x1a, 0x8c]];
  function ramp(t) {
    const x = Math.max(0, Math.min(1, t)) * (RAMP.length - 1), i = Math.min(Math.floor(x), RAMP.length - 2), f = x - i;
    return "rgb(" + RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * f)).join(",") + ")";
  }
  // [valor seed 42 ou baseline, IC 95% inferior, superior, [média, desvio] de 3 seeds ou null]
  const V3 = {"Entropia":{"rec_lab":[0.4201,0.3955,0.4452,null],"rec_enx":[0.5056,0.4797,0.5315,null],"fpr_real":[0.0007,0.0003,0.0017,null],"fpr_lab":[0.0637,0.0512,0.0789,null],"roc":[0.8817,0.8722,0.8905,null],"rec_all":[0.4617,0.4437,0.4798,null],"fpr_all":[0.011,0.0088,0.0136,null]},"Isolation Forest":{"rec_lab":[0.2154,0.1954,0.2368,null],"rec_enx":[0.187,0.1676,0.208,null],"fpr_real":[0.0047,0.0033,0.0068,null],"fpr_lab":[0.0578,0.0459,0.0725,null],"roc":[0.8664,0.8588,0.8735,null],"rec_all":[0.2016,0.1875,0.2165,null],"fpr_all":[0.0134,0.011,0.0163,null]},"DenseAE":{"rec_lab":[0.1146,0.0995,0.1317,null],"rec_enx":[0.1057,0.0908,0.1228,null],"fpr_real":[0.012,0.0095,0.015,null],"fpr_lab":[0.0,0.0,0.0032,null],"roc":[0.8472,0.8394,0.855,null],"rec_all":[0.1103,0.0995,0.1222,null],"fpr_all":[0.01,0.008,0.0126,null]},"CharAE":{"rec_lab":[0.9675,0.9573,0.9754,[0.9746,0.0064]],"rec_enx":[0.9916,0.9854,0.9952,[0.9904,0.002]],"fpr_real":[0.0133,0.0107,0.0165,[0.0127,0.0008]],"fpr_lab":[0.0,0.0,0.0032,[0.0,0.0]],"roc":[0.9986,0.9982,0.999,[0.9987,0.0]],"rec_all":[0.9792,0.9734,0.9838,[0.9823,0.0027]],"fpr_all":[0.0111,0.0089,0.0138,[0.0106,0.0007]]},"HybridAE":{"rec_lab":[0.7641,0.742,0.7848,[0.7694,0.0367]],"rec_enx":[0.8627,0.8439,0.8796,[0.8303,0.0491]],"fpr_real":[0.0116,0.0092,0.0146,[0.012,0.0016]],"fpr_lab":[0.0,0.0,0.0032,[0.0003,0.0005]],"roc":[0.9939,0.9929,0.9949,[0.9932,0.0006]],"rec_all":[0.8121,0.7975,0.8258,[0.799,0.0399]],"fpr_all":[0.0097,0.0077,0.0122,[0.0101,0.0013]]}};
  const FAMILIES = ["base32", "base64", "hex", "mixed", "low_entropy", "dictionary", "short"];
  const FAMILY = {"Entropia":{"base32":0.8436,"base64":0.7476,"hex":0.6806,"mixed":0.5094,"low_entropy":0.0,"dictionary":0.0773,"short":0.1209},"Isolation Forest":{"base32":0.3412,"base64":0.1095,"hex":0.912,"mixed":0.0472,"low_entropy":0.1038,"dictionary":0.0,"short":0.0047},"DenseAE":{"base32":0.0,"base64":0.0095,"hex":0.0648,"mixed":0.0,"low_entropy":0.7406,"dictionary":0.0,"short":0.0},"CharAE":{"base32":0.9763,"base64":1.0,"hex":0.9954,"mixed":0.9434,"low_entropy":0.9811,"dictionary":1.0,"short":0.8744},"HybridAE":{"base32":0.891,"base64":0.7952,"hex":0.9676,"mixed":0.6557,"low_entropy":0.967,"dictionary":0.8455,"short":0.2233}};
  const LAMBDA = [[0, 0.9914, 0.0070], [0.25, 0.9954, 0.0105], [0.5, 0.9927, 0.0094], [1, 0.9808, 0.0055], [2, 0.9477, 0.0035], [4, 0.8715, 0.0031]];
  const PREVALENCE = [0.001, 0.01, 0.05, 0.10, 0.25, 0.50];
  const METRIC_LABEL = { rec_lab: "Recall laboratório", rec_enx: "Recall sob domínio real",
                         fpr_real: "FPR nomes reais", fpr_lab: "FPR laboratório", roc: "ROC-AUC" };

  const $ = (id) => document.getElementById(id);
  const num = (x, d = 1) => x.toFixed(d).replace(".", ",");
  const pct = (x, d = 1) => num(100 * x, d) + "%";
  const intBR = (n) => Math.round(n).toLocaleString("pt-BR");

  // ------------------------------------------------------------------ tooltip
  const tip = $("tip");
  function showTip(event, html) {
    tip.innerHTML = html; tip.hidden = false;
    const x = Math.min(event.clientX + 14, innerWidth - tip.offsetWidth - 8);
    const y = Math.max(event.clientY - tip.offsetHeight - 12, 8);
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function hideTip() { tip.hidden = true; }
  function withTip(el, html) {
    el.addEventListener("mousemove", (e) => showTip(e, typeof html === "function" ? html() : html));
    el.addEventListener("mouseleave", hideTip);
  }

  // ------------------------------------------------------------------ svg
  const NS = "http://www.w3.org/2000/svg";
  function svg(w, h) { const s = document.createElementNS(NS, "svg"); s.setAttribute("viewBox", `0 0 ${w} ${h}`); return s; }
  function el(parent, tag, attrs = {}, text) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    parent.appendChild(e); return e;
  }

  // Barras horizontais: rows = [{label, value, color, text, tip}]
  function hbars(container, rows, { width = 1120, rowH = 58, labelW = 190, room = 110, max = 1, ticks = [], tickFmt = (v) => v } = {}) {
    container.textContent = "";
    const h = rows.length * rowH + 30;
    const s = svg(width, h);
    const plotW = width - labelW - room;
    const g = el(s, "g", { class: "eixo" });
    for (const t of ticks) {
      const x = labelW + (t / max) * plotW;
      el(g, "line", { x1: x, x2: x, y1: 0, y2: rows.length * rowH });
      el(g, "text", { x, y: rows.length * rowH + 20, "text-anchor": "middle" }, tickFmt(t));
    }
    rows.forEach((r, i) => {
      const y = i * rowH;
      el(s, "text", { x: labelW - 14, y: y + rowH / 2 + 6, "text-anchor": "end", class: "rot" }, r.label);
      const w = Math.max(2, (Math.min(r.value, max) / max) * plotW);
      const bar = el(s, "rect", { class: "barra", x: labelW, y: y + 10, width: w, height: rowH - 20, rx: 4, style: `fill:${r.color}` });
      el(s, "text", { x: labelW + w + 10, y: y + rowH / 2 + 6, class: "val" }, r.text);
      if (r.tip) withTip(bar, r.tip);
    });
    container.appendChild(s);
  }

  // Barras verticais
  function vbars(container, rows, { width = 560, height = 380, max = 1, ticks = [], tickFmt = (v) => v } = {}) {
    container.textContent = "";
    const s = svg(width, height + 56);
    const left = 56, plotW = width - left, bw = plotW / rows.length;
    const g = el(s, "g", { class: "eixo" });
    for (const t of ticks) {
      const y = height - (t / max) * (height - 30);
      el(g, "line", { x1: left, x2: width, y1: y, y2: y });
      el(g, "text", { x: left - 8, y: y + 4, "text-anchor": "end" }, tickFmt(t));
    }
    rows.forEach((r, i) => {
      const x = left + i * bw + bw * 0.16, w = bw * 0.68;
      const bh = Math.max(2, (r.value / max) * (height - 30));
      const bar = el(s, "rect", { class: "barra", x, y: height - bh, width: w, height: bh, rx: 4, style: `fill:${r.color}` });
      el(s, "text", { x: x + w / 2, y: height - bh - 10, "text-anchor": "middle", class: "val" }, r.text);
      r.label.split("\n").forEach((line, k) =>
        el(s, "text", { x: x + w / 2, y: height + 22 + k * 18, "text-anchor": "middle", style: "font-size:15px" }, line));
      if (r.tip) withTip(bar, r.tip);
    });
    container.appendChild(s);
  }

  // ------------------------------------------------------------------ slides
  // A apresentação segue só os slides principais; o apêndice fica fora da
  // sequência e se abre pelo menu "Apêndice" da barra (Esc volta).
  const all = [...document.querySelectorAll(".s")];
  const main = all.filter((s) => !s.classList.contains("apx"));
  const apx = all.filter((s) => s.classList.contains("apx"));
  let mode = "main", index = 0, lastMain = 0;
  const onEnter = {};
  const select = $("apendice");
  if (select) apx.forEach((s, k) => {
    const o = document.createElement("option"); o.value = String(k); o.textContent = s.dataset.title; select.appendChild(o);
  });

  function list() { return mode === "main" ? main : apx; }
  function show(newMode, i) {
    mode = newMode;
    const L = list();
    index = Math.max(0, Math.min(L.length - 1, i));
    if (mode === "main") lastMain = index;
    all.forEach((s) => s.classList.toggle("ativo", s === L[index]));
    const s = L[index];
    $("pos").textContent = mode === "main" ? `${index + 1} / ${main.length}` : `A${index + 1} / A${apx.length}`;
    $("titulo-slide").textContent = mode === "main" ? (s.dataset.title || "") : "Apêndice · Esc volta à apresentação";
    $("progresso").firstElementChild.style.width = mode === "main" ? (100 * index / (main.length - 1)) + "%" : "0";
    document.body.classList.toggle("modo-apx", mode === "apx");
    if (select) select.value = mode === "apx" ? String(index) : "";
    history.replaceState(null, "", "#" + (mode === "main" ? index + 1 : "a" + (index + 1)));
    hideTip();
    const fn = onEnter[s.dataset.title];
    if (fn) fn();
  }
  const go = (i) => show(mode, i);
  if (select) select.addEventListener("change", () => {
    if (select.value === "") show("main", lastMain); else show("apx", +select.value);
    select.blur();
  });

  function fit() {
    const vp = $("viewport");
    const k = Math.min(vp.clientWidth / 1280, vp.clientHeight / 720) * 0.97;
    $("stage").style.transform = `scale(${k})`;
  }
  addEventListener("resize", fit);

  function toggleFullscreen() {
    const d = document, e = d.documentElement;
    if (d.fullscreenElement || d.webkitFullscreenElement) (d.exitFullscreen || d.webkitExitFullscreen).call(d);
    else (e.requestFullscreen || e.webkitRequestFullscreen)?.call(e);
  }
  function syncFullscreen() {
    const on = !!(document.fullscreenElement || document.webkitFullscreenElement);
    $("tela-cheia").textContent = on ? "Sair da tela cheia" : "⛶ Tela cheia";
    setTimeout(fit, 50);
  }
  document.addEventListener("fullscreenchange", syncFullscreen);
  document.addEventListener("webkitfullscreenchange", syncFullscreen);
  $("tela-cheia").addEventListener("click", toggleFullscreen);

  addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea, select")) return;
    if (["ArrowRight", "PageDown", " "].includes(e.key)) { e.preventDefault(); go(index + 1); }
    else if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); go(index - 1); }
    else if (e.key === "Home") go(0);
    else if (e.key === "End") go(list().length - 1);
    else if (e.key === "Escape" && mode === "apx") show("main", lastMain);
    else if (e.key === "t" || e.key === "T") toggleClock();
    else if (e.key === "f" || e.key === "F") toggleFullscreen();
  });
  $("ant").addEventListener("click", () => go(index - 1));
  $("prox").addEventListener("click", () => go(index + 1));
  let touchX = null;
  addEventListener("touchstart", (e) => { touchX = e.touches[0].clientX; }, { passive: true });
  addEventListener("touchend", (e) => {
    if (touchX === null || e.target.closest("input, button, a, select")) return;
    const dx = e.changedTouches[0].clientX - touchX;
    if (Math.abs(dx) > 50) go(index + (dx < 0 ? 1 : -1));
    touchX = null;
  });

  // Cronômetro do tempo de fala, ligado com T.
  let clockStart = null, clockTimer = null;
  function toggleClock() {
    const c = $("relogio");
    if (c.hidden) {
      c.hidden = false; clockStart = Date.now();
      clockTimer = setInterval(() => {
        const s = Math.floor((Date.now() - clockStart) / 1000);
        c.textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
      }, 250);
    } else { c.hidden = true; clearInterval(clockTimer); }
  }

  // ------------------------------------------------------------------ 4: tokens
  onEnter["Tipo de treinamento e leitura"] = () => {
    const box = $("tokens"); box.textContent = "";
    const name = "canary.mail.cobalto";
    [...name, ...Array(9).fill("PAD")].forEach((c, i) => {
      const span = document.createElement("span");
      span.textContent = c; if (c === "PAD") span.className = "pad";
      span.style.animationDelay = (i * 0.03) + "s";
      box.appendChild(span);
    });
  };

  // ------------------------------------------------------------------ 5: λ
  function updateLambda() {
    const [l, r, f] = LAMBDA[+$("lambda").value];
    $("lambda-v").textContent = num(l, l % 1 ? 2 : 0);
    $("lambda-r").textContent = pct(r, 1);
    $("lambda-f").textContent = pct(f, 2);
  }
  $("lambda").addEventListener("input", updateLambda);
  updateLambda();

  // ------------------------------------------------------------------ 6: ao vivo
  const PRESETS = ["canary.mail.cobalto.test", "aen6dyl46u.eu-west.cdn.cobalto.test", "google.com",
                   "mzxw6ytboi2dqnrrgq3tmnzzhe.t.example.com", "6222f8b896.cdn.nuvem.test", "github.com"];
  let models = null, loading = null;
  function loadModels() {
    if (!loading) loading = (async () => {
      const manifest = await (await fetch("../models/index.json")).json();
      const out = [];
      for (const entry of manifest) {
        const json = await (await fetch("../models/" + entry.file)).json();
        out.push({ ...entry, model: window.SixEyes.prepare(json) });
      }
      models = out; return out;
    })();
    return loading;
  }
  function heatColor(err) {
    const t = Math.max(0, Math.min(1, err / 8));
    return `color-mix(in srgb, var(--alarm) ${Math.round(t * 85)}%, var(--paper))`;
  }
  function renderLive() {
    const out = $("vivo-saida");
    const raw = $("vivo-input").value.trim();
    if (!models) { out.innerHTML = '<p class="nota">Carregando os modelos…</p>'; return; }
    out.textContent = "";
    for (const m of models) {
      let r;
      try { r = window.SixEyes.score(m.model, raw); }
      catch (err) { out.innerHTML = `<p class="nota">${err.message}</p>`; return; }
      const card = document.createElement("div"); card.className = "modelo";
      const ok = !r.suspicious;
      card.innerHTML = `<header><b>CharAE ${m.label}</b><span class="veredito ${ok ? "ok" : "ruim"}">${ok ? "normal" : "suspeito"}</span></header>`;
      const heat = document.createElement("div"); heat.className = "heat";
      r.characters.forEach((c, i) => {
        const span = document.createElement("span");
        span.textContent = c; span.style.background = heatColor(r.errors[i]);
        withTip(span, `“${c}” na posição ${i}: erro ${num(r.errors[i], 2)}`);
        heat.appendChild(span);
      });
      card.appendChild(heat);
      const rec = document.createElement("div"); rec.className = "heat rec";
      r.reconstruction.forEach((c, i) => {
        const span = document.createElement("span");
        const same = c === r.characters[i];
        span.textContent = c; if (!same) span.className = "dif";
        withTip(span, same ? `posição ${i}: reconstruiu “${c}” certo` : `posição ${i}: esperava “${r.characters[i]}”, reconstruiu “${c}”`);
        rec.appendChild(span);
      });
      const acertos = r.reconstruction.filter((c, i) => c === r.characters[i]).length;
      const lbl = (t) => { const p = document.createElement("p"); p.className = "linha-rot"; p.textContent = t; return p; };
      card.insertBefore(lbl("Entrada (cor = erro)"), heat);
      card.appendChild(lbl(`O que ele tentou recriar · ${acertos}/${r.characters.length} letras certas`));
      card.appendChild(rec);
      const lo = -3, hi = Math.max(20, r.threshold * 2.5);
      const pos = (v) => (100 * (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) + "%";
      const regua = document.createElement("div"); regua.className = "regua";
      regua.style.setProperty("--lim", pos(r.threshold));
      regua.innerHTML = `<div class="trilho"></div><div class="lim"></div><div class="ponto" style="left:${pos(lo)};background:${ok ? "var(--ok)" : "var(--alarm)"}"></div>`;
      card.appendChild(regua);
      const sc = document.createElement("div"); sc.className = "score";
      sc.innerHTML = `<span>score <b>${num(r.score, 2)}</b></span><span>limiar P99 <b>${num(r.threshold, 2)}</b></span>`;
      card.appendChild(sc);
      out.appendChild(card);
      requestAnimationFrame(() => requestAnimationFrame(() => { regua.querySelector(".ponto").style.left = pos(r.score); }));
    }
  }
  const presets = $("presets");
  for (const p of PRESETS) {
    const b = document.createElement("button"); b.type = "button"; b.textContent = p;
    b.addEventListener("click", () => { $("vivo-input").value = p; renderLive(); });
    presets.appendChild(b);
  }
  $("vivo-form").addEventListener("submit", (e) => { e.preventDefault(); renderLive(); });
  onEnter["Normal ou suspeito? (ao vivo)"] = () => {
    loadModels().then(renderLive).catch(() => {
      $("vivo-saida").innerHTML = '<p class="nota">Não foi possível carregar os modelos. Abra esta página pelo site (GitHub Pages ou um servidor local), não como arquivo.</p>';
    });
  };

  // ------------------------------------------------------------------ 7: benchmark
  const bench = { metric: "rec_lab" };
  function renderBench() {
    const key = bench.metric, isFpr = key.startsWith("fpr"), isRoc = key === "roc";
    const max = isFpr ? 0.08 : 1;
    const ticks = isFpr ? [0, 0.02, 0.04, 0.06, 0.08] : [0, 0.25, 0.5, 0.75, 1];
    const fmt = (v) => isRoc ? num(v, 4) : pct(v, 1);
    hbars($("bench"), SYSTEMS.map((s) => {
      const [v, lo, hi, spread] = V3[s][key];
      const extra = (lo !== null ? `<br>IC 95%: ${fmt(lo)} a ${fmt(hi)}` : "")
        + (spread ? `<br>3 seeds: ${fmt(spread[0])} ± ${isRoc ? num(spread[1], 4) : pct(spread[1], 1)}` : "");
      return { label: s, value: v, color: COLOR[s], text: fmt(v),
        tip: `<b>${s}</b> · ${METRIC_LABEL[key]}<br>${fmt(v)}${extra}` };
    }), { max, ticks, tickFmt: (v) => isRoc ? num(v, 2) : pct(v, 0) });
    $("bench-nota").textContent = {
      rec_lab: "Túneis do laboratório detectados.",
      rec_enx: "Os mesmos túneis sob domínios reais, para o TLD não entregar a classe.",
      fpr_real: "Nomes reais de marcas nunca vistas no treino marcados por engano.",
      fpr_lab: "Normais do laboratório marcados por engano.",
      roc: "Área sob a curva ROC no teste inteiro.",
    }[key] + " Teste do dataset-v3 por domínio único, limiar P99, seed 42. Passe o mouse nas barras.";
  }
  const group = $("metrica");
  group.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    group.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
    bench.metric = b.dataset.v; renderBench();
  }));
  renderBench();

  // ------------------------------------------------------------------ 8: nomes reais
  (function reais() {
    const data = [["DenseAE", 0.5611, V3.DenseAE.fpr_real[0], "var(--dense)"],
                  ["CharAE", 0.9990, V3.CharAE.fpr_real[0], "var(--char)"],
                  ["HybridAE", 0.9980, V3.HybridAE.fpr_real[0], "var(--hyb)"]];
    const box = $("reais"); box.textContent = "";
    const W = 560, H = 360, left = 56, gw = (W - left) / data.length;
    const s = svg(W, H + 60);
    const g = el(s, "g", { class: "eixo" });
    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      const y = H - t * (H - 30);
      el(g, "line", { x1: left, x2: W, y1: y, y2: y });
      el(g, "text", { x: left - 8, y: y + 4, "text-anchor": "end" }, pct(t, 0));
    }
    data.forEach(([name, v2, v3, color], i) => {
      [[v2, "v2", 0.35], [v3, "v3", 1]].forEach(([v, tag, alpha], k) => {
        const bw = gw * 0.34, x = left + i * gw + gw * 0.13 + k * (bw + 6);
        const bh = Math.max(2, v * (H - 30));
        const bar = el(s, "rect", { class: "barra", x, y: H - bh, width: bw, height: bh, rx: 4, style: `fill:${color};opacity:${alpha}` });
        el(s, "text", { x: x + bw / 2, y: H - bh - 8, "text-anchor": "middle", class: "val", style: "font-size:15px" }, pct(v, 1));
        el(s, "text", { x: x + bw / 2, y: H + 20, "text-anchor": "middle", style: "font-size:13px;fill:var(--muted)" }, tag);
        withTip(bar, `<b>${name} ${tag}</b><br>${pct(v, 1)} dos nomes reais marcados como suspeitos`
          + (tag === "v2" ? "<br>treinado só no laboratório" : "<br>treinado também com nomes reais, seed 42"));
      });
      el(s, "text", { x: left + i * gw + gw / 2, y: H + 44, "text-anchor": "middle", style: "font-size:16px;font-weight:600" }, name);
    });
    box.appendChild(s);
  })();

  // ------------------------------------------------------------------ A4: escala
  vbars($("escala-dados"), [
    { label: "v1", value: 9911, color: "#c8bff5", text: "9.911", tip: "dataset-v1: túneis com sufixo .tunnel (atalho)" },
    { label: "v2", value: 20000, color: "#9a88ee", text: "20.000", tip: "dataset-v2: gerador sem sufixo fixo, 15% suspeitas" },
    { label: "v3", value: 52401, color: "#6a4ce2", text: "52.401", tip: "dataset-v3: laboratório + 30.000 nomes reais do Tranco e enxertos" },
  ], { width: 520, height: 330, max: 60000, ticks: [0, 20000, 40000, 60000], tickFmt: (v) => (v / 1000) + " mil" });
  vbars($("escala-params"), [
    { label: "DenseAE", value: 4378, color: "var(--dense)", text: "4.378" },
    { label: "CharAE", value: 147273, color: "var(--char)", text: "147.273" },
    { label: "HybridAE", value: 152179, color: "var(--hyb)", text: "152.179" },
  ], { width: 520, height: 330, max: 160000, ticks: [0, 50000, 100000, 150000], tickFmt: (v) => (v / 1000) + " mil" });

  // ------------------------------------------------------------------ A5: famílias
  (function heatmap() {
    const box = $("familias");
    const cw = 130, ch = 62, left = 190, top = 34;
    const s = svg(left + cw * FAMILIES.length, top + ch * SYSTEMS.length + 6);
    FAMILIES.forEach((f, j) => el(s, "text", { x: left + j * cw + cw / 2, y: 20, "text-anchor": "middle", style: "font-size:16px;fill:var(--muted)" }, f));
    SYSTEMS.forEach((sys, i) => {
      el(s, "text", { x: left - 14, y: top + i * ch + ch / 2 + 6, "text-anchor": "end", class: "rot" }, sys);
      FAMILIES.forEach((f, j) => {
        const v = FAMILY[sys][f];
        const cell = el(s, "rect", { x: left + j * cw + 2, y: top + i * ch + 2, width: cw - 4, height: ch - 4, rx: 4,
          style: `fill:${ramp(v)}` });
        el(s, "text", { x: left + j * cw + cw / 2, y: top + i * ch + ch / 2 + 6, "text-anchor": "middle",
          style: `font-size:17px;font-weight:600;pointer-events:none;fill:${v > 0.55 ? "#fff" : "var(--ink)"}` }, Math.round(100 * v) + "%");
        withTip(cell, `<b>${sys}</b> · ${f}<br>${pct(v)} dos túneis detectados`);
      });
    });
    box.appendChild(s);
  })();

  // ------------------------------------------------------------------ A6: prevalência
  function renderPrev() {
    const p = PREVALENCE[+$("prev").value];
    $("prev-v").textContent = pct(p, p < 0.01 ? 1 : 0);
    hbars($("prev-graf"), SYSTEMS.map((s) => {
      const r = V3[s].rec_all[0], f = V3[s].fpr_all[0];
      const prec = (r * p) / (r * p + f * (1 - p));
      const tp = 10000 * p * r, fp = 10000 * (1 - p) * f;
      return { label: s, value: prec, color: COLOR[s],
        text: `${pct(prec, 0)} · ${intBR(tp + fp)} alertas, ${intBR(fp)} falsos`,
        tip: `<b>${s}</b> com ${pct(p, p < 0.01 ? 1 : 0)} de túneis<br>A cada 10 mil consultas: ${intBR(tp)} túneis pegos, ${intBR(fp)} alarmes falsos` };
    }), { rowH: 56, room: 340, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], tickFmt: (v) => pct(v, 0), width: 1120 });
  }
  $("prev").addEventListener("input", renderPrev);
  renderPrev();

  // ------------------------------------------------------------------ início
  fit();
  const h = location.hash.slice(1);
  if (/^a\d+$/.test(h)) show("apx", parseInt(h.slice(1), 10) - 1);
  else show("main", (parseInt(h, 10) || 1) - 1);
})();
