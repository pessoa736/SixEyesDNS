// SixEyesDNS: inferência do CharAE em JavaScript puro, sem dependências.
//
// Os pesos vêm de `python -m source.export_web`: uma lista de operações na
// ordem do `forward` do PyTorch (embedding, conv1d, linear, ativações, achatar
// e desachatar). Este arquivo roda no navegador (window.SixEyes) e no Node
// (module.exports); o teste tests/test_web_parity.py confere os scores contra o
// PyTorch. Nada sai do navegador: nem o domínio digitado, nem o log enviado.
(function (root) {
  "use strict";

  const LAB_SUFFIXES = [".test", ".example", ".invalid"];
  const VALID = /^[a-z0-9._-]+$/;
  const PAD = 0;
  const UNK = 1;

  // ---------------------------------------------------------------- texto
  // Mesma regra de source/features.py: normalize_domain.
  function normalizeDomain(raw) {
    let name = String(raw).trim().replace(/\.+$/, "").toLowerCase();
    for (const suffix of LAB_SUFFIXES) {
      if (name.endsWith(suffix)) {
        name = name.slice(0, -suffix.length);
        break;
      }
    }
    return name;
  }

  function isValidDomain(name) {
    return name.length > 0 && VALID.test(name);
  }

  function encode(name, model) {
    const tokens = new Int32Array(model.max_length); // PAD = 0
    const index = model.tokenIndex;
    const n = Math.min(name.length, model.max_length);
    for (let t = 0; t < n; t++) {
      const value = index.get(name[t]);
      tokens[t] = value === undefined ? UNK : value;
    }
    return tokens;
  }

  // ---------------------------------------------------------------- pesos
  function decodeFloat32(base64) {
    let bytes;
    if (typeof atob === "function") {
      const text = atob(base64);
      bytes = new Uint8Array(text.length);
      for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
    } else {
      bytes = new Uint8Array(Buffer.from(base64, "base64"));
    }
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }

  function prepare(json) {
    const ops = json.ops.map((op) => {
      const out = { ...op };
      for (const key of ["weight", "bias"]) {
        if (op[key]) out[key] = { shape: op[key].shape, data: decodeFloat32(op[key].data) };
      }
      return out;
    });
    const tokenIndex = new Map();
    json.vocabulary.forEach((token, i) => tokenIndex.set(token, i));
    return { ...json, ops, tokenIndex };
  }

  // ---------------------------------------------------------------- camadas
  // Tensores são {data: Float32Array, shape: [C, L]} ou {data, shape: [N]}, em
  // ordem de linha, como o PyTorch (índice c * L + t).
  function embedding(op, tokens) {
    const [, dim] = op.weight.shape;
    const L = tokens.length;
    const out = new Float32Array(L * dim);
    for (let t = 0; t < L; t++) out.set(op.weight.data.subarray(tokens[t] * dim, (tokens[t] + 1) * dim), t * dim);
    return { data: out, shape: [L, dim] };
  }

  function transpose(x) {
    const [rows, cols] = x.shape;
    const out = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out[c * rows + r] = x.data[r * cols + c];
    return { data: out, shape: [cols, rows] };
  }

  function conv1d(op, x) {
    const [cout, cin, k] = op.weight.shape;
    const [, lin] = x.shape;
    const { stride, padding } = op;
    const lout = Math.floor((lin + 2 * padding - k) / stride) + 1;
    const w = op.weight.data;
    const out = new Float32Array(cout * lout);
    for (let o = 0; o < cout; o++) {
      const bias = op.bias.data[o];
      for (let t = 0; t < lout; t++) {
        let sum = bias;
        const start = t * stride - padding;
        for (let i = 0; i < cin; i++) {
          const wBase = (o * cin + i) * k;
          const xBase = i * lin;
          for (let j = 0; j < k; j++) {
            const pos = start + j;
            if (pos >= 0 && pos < lin) sum += w[wBase + j] * x.data[xBase + pos];
          }
        }
        out[o * lout + t] = sum;
      }
    }
    return { data: out, shape: [cout, lout] };
  }

  function linear(op, x) {
    const [m, n] = op.weight.shape;
    const w = op.weight.data;
    const out = new Float32Array(m);
    for (let r = 0; r < m; r++) {
      let sum = op.bias.data[r];
      const base = r * n;
      for (let c = 0; c < n; c++) sum += w[base + c] * x.data[c];
      out[r] = sum;
    }
    return { data: out, shape: [m] };
  }

  function map(x, f) {
    const out = new Float32Array(x.data.length);
    for (let i = 0; i < out.length; i++) out[i] = f(x.data[i]);
    return { data: out, shape: x.shape };
  }

  function forward(model, tokens) {
    let x = null;
    for (const op of model.ops) {
      switch (op.op) {
        case "embedding": x = embedding(op, tokens); break;
        case "transpose": x = transpose(x); break;
        case "conv1d": x = conv1d(op, x); break;
        case "linear": x = linear(op, x); break;
        case "relu": x = map(x, (v) => (v > 0 ? v : 0)); break;
        case "tanh": x = map(x, Math.tanh); break;
        case "flatten": x = { data: x.data, shape: [x.data.length] }; break;
        case "unflatten": x = { data: x.data, shape: op.shape }; break;
        default: throw new Error("operação desconhecida: " + op.op);
      }
    }
    return x; // logits [V, L]
  }

  // ---------------------------------------------------------------- score
  // Entropia cruzada por posição (nats); PAD fica fora, como em
  // source/scoring.py:text_error_matrix.
  function characterErrors(logits, tokens) {
    const [vocab, L] = logits.shape;
    const errors = new Float32Array(L);
    for (let t = 0; t < L; t++) {
      if (tokens[t] === PAD) continue;
      let max = -Infinity;
      for (let v = 0; v < vocab; v++) max = Math.max(max, logits.data[v * L + t]);
      let total = 0;
      for (let v = 0; v < vocab; v++) total += Math.exp(logits.data[v * L + t] - max);
      errors[t] = max + Math.log(total) - logits.data[tokens[t] * L + t];
    }
    return errors;
  }

  // O que o decoder reconstruiu: o símbolo mais provável em cada posição real
  // (PAD vira "·" e UNK vira "?").
  function reconstruction(logits, model, n) {
    const [vocab, L] = logits.shape;
    const out = [];
    for (let t = 0; t < n; t++) {
      let best = 0;
      for (let v = 1; v < vocab; v++) if (logits.data[v * L + t] > logits.data[best * L + t]) best = v;
      out.push(best === PAD ? "·" : best === UNK ? "?" : model.vocabulary[best]);
    }
    return out;
  }

  function score(model, raw) {
    const name = normalizeDomain(raw);
    if (!isValidDomain(name)) throw new Error("Domínio vazio ou inválido: " + raw);
    const tokens = encode(name, model);
    const logits = forward(model, tokens);
    const errors = characterErrors(logits, tokens);
    let total = 0;
    let real = 0;
    for (let t = 0; t < tokens.length; t++) if (tokens[t] !== PAD) { total += errors[t]; real++; }
    const ce = total / Math.max(real, 1);
    const value = (ce - model.text_mean) / model.text_std;
    return {
      domain: name,
      score: value,
      threshold: model.threshold,
      suspicious: value > model.threshold,
      meanCrossEntropy: ce,
      characters: Array.from(name.slice(0, model.max_length)),
      errors: Array.from(errors.subarray(0, Math.min(name.length, model.max_length))),
      reconstruction: reconstruction(logits, model, Math.min(name.length, model.max_length)),
    };
  }

  // ---------------------------------------------------------------- logs
  // Mesmas linhas de consulta de source/process_raw.py (dnsmasq, BIND9, Unbound).
  const PATTERNS = [
    /^\[\d+\]\s+unbound\[[^\]]+\]\s+info:\s+[0-9A-Fa-f:.]+\s+(?<name>\S+)\s+[A-Z0-9]+\s+IN\s*$/,
    /^\d\d-\w{3}-\d{4}\s+\d\d:\d\d:\d\d(?:\.\d+)?\s+queries:.*?client\s+(?:@\S+\s+)?[0-9A-Fa-f:.]+#\d+\s+\(.*?\):\s+query:\s+(?<name>\S+)\s+IN\s+[A-Z0-9]+\b/,
    /^\w{3}\s+\d+\s+\d\d:\d\d:\d\d\s+dnsmasq\[\d+\]:\s+query\[[^\]]+\]\s+(?<name>\S+)\s+from\s+\S+/,
  ];

  function parseLogLine(line) {
    const text = line.replace(/[\r\n]+$/, "");
    for (const pattern of PATTERNS) {
      const match = pattern.exec(text);
      if (match) return match.groups.name;
    }
    return null;
  }

  // Zona aproximada: as duas últimas etiquetas, ou três sob um segundo nível
  // comum de TLD de país (ufrn.br fica ufrn.br; loja.com.br fica loja.com.br).
  // Serve para contar quantos subdomínios únicos suspeitos caem sob o mesmo pai,
  // o padrão de um túnel. É uma aproximação, não a Public Suffix List.
  const SECOND_LEVEL = new Set(["com", "net", "org", "gov", "edu", "co", "ac", "mil", "nom", "blog"]);
  function zoneOf(name) {
    const labels = name.split(".");
    if (labels.length <= 2) return name;
    const tld = labels[labels.length - 1];
    const take = tld.length === 2 && SECOND_LEVEL.has(labels[labels.length - 2]) ? 3 : 2;
    return labels.length <= take ? name : labels.slice(-take).join(".");
  }

  function readLog(text) {
    const counts = new Map();
    let lines = 0;
    let queries = 0;
    for (const line of text.split("\n")) {
      if (!line.trim() || line.startsWith("#")) continue;
      lines++;
      const raw = parseLogLine(line);
      if (raw === null) continue;
      const name = normalizeDomain(raw);
      if (!isValidDomain(name)) continue;
      queries++;
      counts.set(name, (counts.get(name) || 0) + 1);
    }
    return { lines, queries, counts };
  }

  function analyzeLog(model, text) {
    const { lines, queries, counts } = readLog(text);
    const domains = [];
    for (const [name, n] of counts) domains.push({ ...score(model, name), queries: n });
    domains.sort((a, b) => b.score - a.score);
    const zones = new Map();
    for (const d of domains) {
      const zone = zoneOf(d.domain);
      const entry = zones.get(zone) || { zone, unique: 0, suspicious: 0, maxScore: -Infinity };
      entry.unique++;
      if (d.suspicious) entry.suspicious++;
      entry.maxScore = Math.max(entry.maxScore, d.score);
      zones.set(zone, entry);
    }
    const zoneList = [...zones.values()].sort((a, b) => b.suspicious - a.suspicious || b.maxScore - a.maxScore);
    return { lines, queries, domains, zones: zoneList };
  }

  const api = { normalizeDomain, isValidDomain, prepare, score, parseLogLine, readLog, analyzeLog, zoneOf };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SixEyes = api;
})(typeof window !== "undefined" ? window : globalThis);
