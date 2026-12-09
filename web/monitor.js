// SixEyesDNS: monitor ao vivo simulado, sem servidor.
//
// Um resolvedor fictício escreve linhas no formato do dnsmasq; cada linha passa
// pelo mesmo leitor de log da aba "Analisar arquivo", o modelo julga o nome e
// uma regra simples agrupa as suspeitas por zona para abrir um alerta ao
// suporte. A regra de alerta é desta demonstração: o relatório avalia o modelo
// por nome, não a regra. Roda no navegador (window.SixEyesMonitor) e no Node
// (module.exports); tests/test_web_monitor.py confere cenários e regra.
(function (root) {
  "use strict";
  const S = typeof module !== "undefined" && module.exports ? require("./sixeyes.js") : root.SixEyes;

  // Amostra fixa (seed 42) de 70 normais únicos do teste do dataset-v2 e os 20
  // domínios famosos de source/robustness.py. Nenhum deles é sinalizado pelo v3.
  const LAB_NORMALS = [
    "auth-307.us-west.pulsar", "3243d256-a9af.cdn.orbita", "dyf72zyok5f7or.cdn.orbita",
    "divdhiect4nspz.cdn.pulsar", "dbdfktatcdowba.cdn.brisa", "bafceae7f5.cdn.cobalto",
    "auth-027.sa-east.orbita", "thisisfine.dev.orbita", "account.us-west.auth.brisa",
    "node-385.api.lumen", "3fdba9a6df.cdn.lumen", "3d5907a9-4a15.cdn.pulsar",
    "assets-01.api.atlas", "dashboard-807.sa-east.nuvem", "dfanqcgcpphvb7.cdn.brisa",
    "sso.atlas", "36c05199-177a.catalog.atlas", "v7.metrics.lumen", "dank-51.thisisfine",
    "node-325.mail.cobalto", "dashboard-927.sa-east.cobalto", "panda-64.ap-south.jjk",
    "dzj5e3pfo4quee.cdn.lumen", "0db8c8cf-94da.catalog.pulsar", "c416c52f-ed0c.cdn.cobalto",
    "node-385.api.pulsar", "images-168.prod.brisa", "black-flash.hanami.jjk",
    "dashboard-647.eu-west.pulsar", "hollow-purple.kenjaku.jjk", "artifactory-19.dev.brisa",
    "mai-34.eu-west.jjk", "assets-19.api.pulsar", "kashimo-00.jjk",
    "images.eu-west.dashboard.brisa", "drakeposting.dev.pulsar", "6222f8b896.cdn.nuvem",
    "registry-26.staging.orbita", "telemetry.br-south.dashboard.brisa",
    "auth-787.us-east.orbita", "mahito-54.br-south.jjk", "ac3e9a81-4cdd.cdn.orbita",
    "us-east.catalog.pulsar", "events.sa-east.dashboard.orbita", "kenjaku-24.sa-east.jjk",
    "zabbix-16.prod.atlas", "d7upmvsfvvjg2o.cdn.lumen", "9546966178.cdn.pulsar",
    "65ffa74ecb.catalog.lumen", "ddxmdjdgxd3gyw.cdn.brisa", "events-48.prod.pulsar",
    "account-108.canary.brisa", "assets-39.api.orbita", "ratio-technique.hanami.jjk",
    "limitless.jogo.jjk", "caee8532-5b75.catalog.orbita", "login-88.staging.nuvem",
    "itadori-44.sa-east.jjk", "dashboard-407.ap-south.nuvem", "druyase4swxpbe.cdn.cobalto",
    "99c77672-27cf.catalog.lumen", "clip-11.thisisfine", "telemetry-68.canary.atlas",
    "canary.mail.cobalto", "rickroll-10.meme", "mai-20.jjk", "dtatwwslqwm25k.cdn.orbita",
    "v4.web.pulsar", "dashboard-887.sa-east.lumen", "health-128.canary.atlas",
  ];
  const REAL_NORMALS = [
    "google.com", "www.google.com", "youtube.com", "facebook.com", "github.com",
    "wikipedia.org", "pt.wikipedia.org", "netflix.com", "ufrn.br", "sigaa.ufrn.br", "gov.br",
    "mail.google.com", "fonts.gstatic.com", "s3.amazonaws.com", "web.whatsapp.com",
    "api.openai.com", "chat.openai.com", "discord.com", "steamcommunity.com",
    "outlook.office365.com",
  ];
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const BASE32 = "abcdefghijklmnopqrstuvwxyz234567";
  const SHORT = "abcdefghijklmnopqrstuvwxyz0123456789";

  // Cenários: normalMean = intervalo médio entre consultas normais (s).
  const SCENARIOS = {
    exfiltracao: {
      label: "Exfiltração em base32",
      description: "Aos 25 s, a máquina 10.0.0.37 começa a mandar um arquivo em pedaços base32 " +
        "sob a zona t.syncfeed: 40 consultas TXT em cerca de 20 s, repetidas a cada 2 minutos.",
      normalMean: 0.3,
      attack: { kind: "base32", zone: "t.syncfeed.test", client: "10.0.0.37", type: "TXT",
                start: 25, every: 0.5, burst: 40, pause: 120 },
    },
    lento: {
      label: "Túnel lento com nomes curtos",
      description: "A máquina 10.0.0.23 manda 6 a 8 caracteres por consulta, uma a cada 20 s, " +
        "no meio dos nomes de CDN. Mostra um limite: pouca informação por nome e por minuto.",
      normalMean: 0.3,
      attack: { kind: "short", zone: "us-west.cdn.orbita.test", client: "10.0.0.23", type: "A",
                start: 15, every: 20 },
    },
    normal: {
      label: "Só tráfego normal",
      description: "Nenhum ataque: serve para ver quantos alarmes falsos a regra abre.",
      normalMean: 0.3,
      attack: null,
    },
  };

  // Gerador pseudoaleatório com semente (mulberry32): o mesmo cenário sempre
  // produz as mesmas consultas.
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function dnsmasqLine(date, type, name, client) {
    const two = (n) => String(n).padStart(2, "0");
    const day = String(date.getDate()).padStart(2, " ");
    const clock = `${two(date.getHours())}:${two(date.getMinutes())}:${two(date.getSeconds())}`;
    return `${MONTHS[date.getMonth()]} ${day} ${clock} dnsmasq[812]: query[${type}] ${name} from ${client}`;
  }

  // Devolve um gerador de eventos {time, line, attack} em ordem de tempo
  // simulado (segundos desde o início).
  function createScenario(name, options = {}) {
    const spec = SCENARIOS[name];
    if (!spec) throw new Error("cenário desconhecido: " + name);
    const rnd = mulberry32(options.seed === undefined ? 42 : options.seed);
    const start = options.start === undefined ? Date.now() : Number(options.start);
    const pick = (list) => list[Math.floor(rnd() * list.length)];
    const wait = (mean) => -Math.log(1 - rnd()) * mean;
    const word = (alphabet, min, max) => {
      const size = min + Math.floor(rnd() * (max - min + 1));
      let out = "";
      for (let i = 0; i < size; i++) out += alphabet[Math.floor(rnd() * alphabet.length)];
      return out;
    };
    const attack = spec.attack;
    const clients = [];
    for (let i = 10; i <= 40; i++) if (!attack || `10.0.0.${i}` !== attack.client) clients.push(`10.0.0.${i}`);
    const labNames = LAB_NORMALS.map((d) => d + ".test");
    let nextNormal = wait(spec.normalMean);
    let nextAttack = attack ? attack.start : Infinity;
    let sent = 0;

    function attackEvent() {
      const label = attack.kind === "base32" ? word(BASE32, 16, 26) : word(SHORT, 6, 8);
      const event = { time: nextAttack, name: `${label}.${attack.zone}`, client: attack.client,
                      type: attack.type, attack: true };
      sent++;
      if (attack.burst && sent % attack.burst === 0) nextAttack += attack.pause;
      else nextAttack += attack.every * (0.7 + 0.6 * rnd());
      return event;
    }

    function normalEvent() {
      const name = rnd() < 0.55 ? pick(labNames) : pick(REAL_NORMALS);
      const event = { time: nextNormal, name, client: pick(clients),
                      type: pick(["A", "A", "A", "AAAA", "HTTPS"]), attack: false };
      nextNormal += wait(spec.normalMean);
      return event;
    }

    return {
      spec,
      next() {
        const e = nextAttack < nextNormal ? attackEvent() : normalEvent();
        return { time: e.time, attack: e.attack,
                 line: dnsmasqLine(new Date(start + e.time * 1000), e.type, e.name, e.client) };
      },
    };
  }

  // Lê nome, cliente e tipo de uma linha de dnsmasq, BIND9 ou Unbound.
  function parseEntry(line) {
    const raw = S.parseLogLine(line);
    if (raw === null) return null;
    const domain = S.normalizeDomain(raw);
    if (!S.isValidDomain(domain)) return null;
    let client = "?";
    let type = "";
    let m;
    if ((m = /query\[([^\]]+)\]\s+\S+\s+from\s+(\S+)/.exec(line))) [type, client] = [m[1], m[2]];
    else if ((m = /client\s+(?:@\S+\s+)?([0-9A-Fa-f:.]+)#\d+.*?query:\s+\S+\s+IN\s+([A-Z0-9]+)/.exec(line))) [client, type] = [m[1], m[2]];
    else if ((m = /info:\s+([0-9A-Fa-f:.]+)\s+\S+\s+([A-Z0-9]+)\s+IN/.exec(line))) [client, type] = [m[1], m[2]];
    return { domain, client, type, zone: S.zoneOf(domain) };
  }

  // Regra de alerta: abre um alerta quando `minUnique` subdomínios suspeitos
  // diferentes da mesma zona aparecem dentro de `windowSeconds`. Enquanto o
  // alerta está aberto ou em análise, novas suspeitas da zona entram nele em vez
  // de abrir outro. Depois de resolvido, a contagem recomeça do zero.
  class AlertEngine {
    constructor(options = {}) {
      this.minUnique = options.minUnique || 5;
      this.windowSeconds = options.windowSeconds || 60;
      this.recent = new Map(); // zona -> suspeitas recentes
      this.active = new Map(); // zona -> alerta aberto
      this.alerts = [];
      this.nextId = 1;
    }

    configure(options) {
      if (options.minUnique) this.minUnique = options.minUnique;
      if (options.windowSeconds) this.windowSeconds = options.windowSeconds;
    }

    observe(e) { // e: {time, domain, zone, client, score, suspicious, threshold}
      if (!e.suspicious) return {};
      const open = this.active.get(e.zone);
      if (open) {
        add(open, e);
        return { updated: open };
      }
      const list = (this.recent.get(e.zone) || []).filter((x) => e.time - x.time <= this.windowSeconds);
      list.push(e);
      this.recent.set(e.zone, list);
      if (new Set(list.map((x) => x.domain)).size < this.minUnique) return {};
      const alert = { id: this.nextId++, zone: e.zone, status: "novo", openedAt: e.time,
                      lastAt: e.time, threshold: e.threshold, maxScore: -Infinity,
                      domains: new Map(), clients: new Map(), suspicious: 0 };
      for (const x of list) add(alert, x);
      this.active.set(e.zone, alert);
      this.alerts.push(alert);
      this.recent.delete(e.zone);
      return { opened: alert };
    }

    setStatus(id, status) {
      const alert = this.alerts.find((a) => a.id === id);
      if (!alert) return null;
      alert.status = status;
      if ((status === "resolvido" || status === "falso positivo") && this.active.get(alert.zone) === alert) {
        this.active.delete(alert.zone);
      }
      return alert;
    }
  }

  function add(alert, x) {
    alert.suspicious++;
    alert.domains.set(x.domain, Math.max(alert.domains.has(x.domain) ? alert.domains.get(x.domain) : -Infinity, x.score));
    alert.clients.set(x.client, (alert.clients.get(x.client) || 0) + 1);
    alert.maxScore = Math.max(alert.maxScore, x.score);
    alert.lastAt = Math.max(alert.lastAt, x.time);
  }

  const api = { SCENARIOS, LAB_NORMALS, REAL_NORMALS, createScenario, parseEntry, AlertEngine, mulberry32 };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SixEyesMonitor = api;
})(typeof window !== "undefined" ? window : globalThis);
