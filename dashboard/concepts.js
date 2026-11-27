/* How it works (concepts.html): original explanatory diagrams, drawn as SVG so they follow the
 * light/dark theme, plus "measured in this project" facts computed from the dashboard data
 * (site-summary.js, recommendations-data.js). Nothing here is a hand-typed result. */
(function () {
  const S = typeof SITE_SUMMARY !== 'undefined' ? SITE_SUMMARY : null;
  const R = typeof RECO_DATA !== 'undefined' ? RECO_DATA : null;
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = (v, d = 0) => Number(v).toLocaleString('en-GB', { maximumFractionDigits: d, minimumFractionDigits: d });
  const svg = (w, h, body, label) => `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)}">
    <defs><marker id="arrowhead" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="var(--text-secondary)"/></marker></defs>${body}</svg>`;
  const T = (x, y, t, cls = '', anchor = 'start') => `<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor}">${esc(t)}</text>`;
  const box = (x, y, w, h, cls = 'box', r = 6) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" class="${cls}"/>`;
  const fact = (key, html) => { document.querySelectorAll(`[data-fact="${key}"]`).forEach(n => { n.innerHTML = html; }); };

  /* 1 ─ NVLink vs PCIe ------------------------------------------------------------------- */
  function interconnect() {
    let b = '';
    // H100 SXM: GPUs meet at NVSwitch
    b += T(150, 18, 'H100 SXM · NVLink through NVSwitch', 't-strong', 'middle');
    b += box(110, 112, 80, 40, 'box-strong') + T(150, 137, 'NVSwitch', 't-strong t-small', 'middle');
    const hg = [[30, 46], [200, 46], [30, 196], [200, 196]];
    hg.forEach(([x, y], i) => {
      b += `<path class="link-fast" d="M${x + 35},${y + (y < 100 ? 30 : 0)} L${150 + (x < 100 ? -20 : 20)},${y < 100 ? 112 : 152}"/>`;
    });
    hg.forEach(([x, y], i) => { b += box(x, y, 70, 30, 'gpu-h', 5) + T(x + 35, y + 20, `GPU ${i}`, 't-strong t-small', 'middle'); });
    b += T(150, 250, 'Every GPU has a fast, direct path to every other', 't-muted', 'middle');
    b += T(150, 266, 'NVLink 4: ~900 GB/s per GPU (vendor spec)', 't-muted', 'middle');
    // L40S: PCIe switches under two CPU sockets
    const ox = 330;
    b += T(ox + 150, 18, 'L40S · PCIe Gen 4 ×16 · no NVLink', 't-strong', 'middle');
    const sockets = [[ox + 10, 206], [ox + 160, 206]];
    sockets.forEach(([x, y], s) => { b += box(x, y, 130, 30, 'box-strong') + T(x + 65, y + 20, `CPU socket ${s}`, 't-strong t-small', 'middle'); });
    b += `<path class="link-cpu" d="M${ox + 140},${221} L${ox + 160},${221}"/>`;
    for (let sw = 0; sw < 4; sw++) {
      const sx = ox + 8 + sw * 74, sy = 140;
      b += box(sx, sy, 62, 24) + T(sx + 31, sy + 16, 'PCIe switch', 't-muted t-small', 'middle');
      b += `<path class="link-slow" d="M${sx + 31},${sy + 24} L${sw < 2 ? ox + 75 : ox + 225},206"/>`;
      for (let g = 0; g < 2; g++) {
        const gx = sx + g * 32, gy = 60, id = sw * 2 + g;
        b += `<path class="link-slow" d="M${gx + 15},${gy + 30} L${sx + 31},${sy}"/>`;
        b += box(gx, gy, 30, 30, 'gpu-l', 5) + T(gx + 15, gy + 19, String(id), 't-strong t-small', 'middle');
      }
    }
    b += T(ox + 150, 50, 'GPUs 0–7 (pairs share a PCIe switch)', 't-muted', 'middle');
    b += T(ox + 150, 250, 'GPU-to-GPU data crosses switches, and sometimes sockets', 't-muted', 'middle');
    b += T(ox + 150, 266, 'PCIe Gen 4 ×16: ~32 GB/s each way (vendor spec)', 't-muted', 'middle');
    $('fig-interconnect').innerHTML = svg(640, 280, b, 'An H100 node joins GPUs through NVSwitch; the L40S node joins them through PCIe switches and two CPU sockets.');

    if (!S) return;
    // measured all-reduce bus bandwidth
    const rows = S.nccl, max = Math.max(...rows.map(r => r.median));
    const W = 640, L = 120, bh = 18, gap = 8;
    let c = '';
    rows.forEach((r, i) => {
      const y = 10 + i * (bh + gap), w = (W - L - 70) * r.median / max;
      c += T(L - 10, y + 13, `${r.platform === 'h100' ? 'H100' : 'L40S'} · ${r.gpus} GPUs`, '', 'end');
      c += `<rect x="${L}" y="${y}" width="${w.toFixed(1)}" height="${bh}" rx="3" class="${r.platform === 'h100' ? 'gpu-h' : 'gpu-l'}"/>`;
      c += T(L + w + 6, y + 13, `${fmt(r.median, 0)} GB/s`, 't-strong');
    });
    $('fig-nccl').innerHTML = svg(W, 10 + rows.length * (bh + gap), c, 'Measured all-reduce bus bandwidth by platform and GPU count.');
    const h2 = rows.find(r => r.platform === 'h100' && r.gpus === 2), h4 = rows.find(r => r.platform === 'h100' && r.gpus === 4);
    const l8 = rows.find(r => r.platform === 'l40s' && r.gpus === 8), l2 = rows.find(r => r.platform === 'l40s' && r.gpus === 2);
    if (h2 && h4 && l8 && l2) fact('nccl', `On H100 the measured all-reduce bandwidth <b>grew from ${fmt(h2.median, 0)} to ${fmt(h4.median, 0)} GB/s</b> going from 2 to 4 GPUs; on L40S it <b>stayed near ${fmt(l2.median, 0)} GB/s</b> all the way to 8 GPUs (${fmt(l8.median, 0)} GB/s). That gap is why communication fixes matter so much more on L40S.`);
  }

  /* 2 ─ data parallelism ----------------------------------------------------------------- */
  function ddp() {
    let b = '';
    for (let g = 0; g < 4; g++) {
      const x = 20 + g * 155;
      b += T(x + 60, 16, `GPU ${g}`, 't-strong', 'middle');
      b += box(x, 26, 120, 34, 'box-strong') + T(x + 60, 48, 'full model copy', 't-small', 'middle');
      b += box(x, 72, 120, 26, 'box') + T(x + 60, 89, `batch slice ${g + 1} of 4`, 't-muted', 'middle');
      b += box(x, 110, 120, 26, 'c-aqua', 5) + T(x + 60, 127, 'forward + backward', 't-strong t-small', 'middle');
      b += box(x, 200, 120, 26, 'c-violet', 5) + T(x + 60, 217, 'same update', 't-strong t-small', 'middle');
    }
    b += box(20, 152, 585, 30, 'c-sync', 6) + T(312, 172, 'all-reduce: average the gradients across every GPU (the "sync")', 't-strong t-small', 'middle');
    $('fig-ddp').innerHTML = svg(620, 236, b, 'Data parallelism: every GPU holds the whole model, works on its own slice of the batch, then all GPUs average gradients.');
  }

  /* 3 ─ sharding: memory per GPU (mixed-precision Adam, 16 bytes per parameter; N = 4) ---- */
  function sharding() {
    const N = 4, rows = [
      ['DDP (full copy)', 2, 2, 12],
      ['ZeRO-1 · shard optimizer', 2, 2, 12 / N],
      ['ZeRO-2 · FSDP grad-op shard', 2, 2 / N, 12 / N],
      ['ZeRO-3 · FSDP full shard', 2 / N, 2 / N, 12 / N],
    ];
    const W = 640, L = 200, scale = (W - L - 80) / 16, bh = 26;
    let b = '';
    rows.forEach(([label, p, g, o], i) => {
      const y = 8 + i * 40; let x = L;
      b += T(L - 10, y + 17, label, 't-strong t-small', 'end');
      [[p, 'c-blue'], [g, 'c-aqua'], [o, 'c-orange']].forEach(([v, cls]) => { b += `<rect x="${x}" y="${y}" width="${(v * scale).toFixed(1)}" height="${bh}" class="${cls}"/>`; x += v * scale + 1.5; });
      b += T(x + 6, y + 17, `${fmt(p + g + o, 1)} bytes / parameter`, '');
    });
    const ly = 8 + rows.length * 40 + 6;
    [['parameters (BF16)', 'c-blue'], ['gradients (BF16)', 'c-aqua'], ['optimizer state (FP32 master + Adam)', 'c-orange']].forEach(([t, cls], i) => {
      b += `<rect x="${L + i * 150}" y="${ly}" width="10" height="10" class="${cls}"/>` + T(L + 14 + i * 150, ly + 9, t, 't-muted');
    });
    $('fig-sharding').innerHTML = svg(W, ly + 18, b, 'Memory per GPU for each sharding level with four GPUs.');
  }

  /* 4 ─ gradient accumulation timeline --------------------------------------------------- */
  function accumulation() {
    const W = 640, L = 120, unit = 30, sync = 46;
    let b = '';
    const row = (y, label, pattern) => {
      b += T(L - 10, y + 17, label, 't-strong t-small', 'end'); let x = L;
      pattern.forEach(p => {
        if (p === 'c') { b += box(x, y, unit - 3, 24, 'c-aqua', 3); x += unit; }
        else { b += box(x, y, sync - 3, 24, 'c-sync', 3) + T(x + (sync - 3) / 2, y + 16, 'sync', 't-strong t-small', 'middle'); x += sync; }
      });
      return x;
    };
    const e1 = row(10, 'accumulation 1', ['c', 's', 'c', 's', 'c', 's', 'c', 's']);
    const e4 = row(50, 'accumulation 4', ['c', 'c', 'c', 'c', 's']);
    b += `<path class="arrow" d="M${e4 + 6},62 L${e1 - 4},62"/>` + T((e4 + e1) / 2, 84, 'time saved: three fewer syncs', 't-muted', 'middle');
    b += `<rect x="${L}" y="96" width="10" height="10" class="c-aqua"/>` + T(L + 14, 105, 'one micro-batch (forward + backward)', 't-muted');
    b += `<rect x="${L + 250}" y="96" width="10" height="10" class="c-sync"/>` + T(L + 264, 105, 'gradient exchange between GPUs', 't-muted');
    $('fig-accum').innerHTML = svg(W, 112, b, 'Four micro-batches with a sync after each, versus one sync after all four.');
  }

  /* 5 ─ strong vs weak scaling ----------------------------------------------------------- */
  function scaling() {
    let b = '';
    const panel = (ox, title, sub, shares) => {
      b += T(ox + 140, 16, title, 't-strong', 'middle') + T(ox + 140, 32, sub, 't-muted', 'middle');
      shares.forEach((w, i) => {
        const y = 46 + i * 34;
        b += T(ox + 36, y + 17, `GPU ${i}`, 't-small', 'end');
        b += box(ox + 44, y, w, 24, 'c-aqua', 3) + box(ox + 44 + w + 2, y, 34, 24, 'c-sync', 3);
      });
    };
    panel(0, 'Strong scaling', 'one fixed job, split four ways', [50, 50, 50, 50]);
    panel(330, 'Weak scaling', 'each GPU keeps a full share', [200, 200, 200, 200]);
    b += T(140, 196, 'the sync is the same size, but now a bigger share of each step', 't-muted', 'middle');
    b += T(470, 196, 'the sync is small next to each GPU’s work', 't-muted', 'middle');
    $('fig-scaling').innerHTML = svg(640, 206, b, 'Strong scaling shrinks each GPU’s work so the fixed sync costs more; weak scaling keeps work per GPU constant.');
  }

  /* 6 ─ number formats: bit layouts ------------------------------------------------------ */
  function formats() {
    const F = [
      ['FP32', 1, 8, 23, '≈7 digits · range ±3×10³⁸'],
      ['TF32', 1, 8, 10, 'tensor-core maths on FP32 data'],
      ['BF16', 1, 8, 7, 'FP32’s range, ≈2–3 digits'],
      ['FP16', 1, 5, 10, '≈3 digits · max 65,504'],
      ['FP8 E4M3', 1, 4, 3, 'max 448 · needs scaling'],
      ['FP8 E5M2', 1, 5, 2, 'max 57,344 · coarser'],
    ];
    const L = 84, cw = 12.4;
    let b = '';
    F.forEach(([name, s, e, m, note], i) => {
      const y = 6 + i * 30; let x = L;
      b += T(L - 8, y + 15, name, 't-strong t-small', 'end');
      for (let k = 0; k < s + e + m; k++) {
        const cls = k < s ? 'c-violet' : k < s + e ? 'c-blue' : 'c-aqua';
        b += `<rect x="${x.toFixed(1)}" y="${y}" width="${cw - 1.6}" height="20" rx="2" class="${cls}"/>`; x += cw;
      }
      b += T(x + 8, y + 15, `${s + e + m} bits · ${note}`, 't-muted');
    });
    const y = 6 + F.length * 30; let x = L;
    b += T(L - 8, y + 15, 'INT4', 't-strong t-small', 'end');
    for (let k = 0; k < 4; k++) { b += `<rect x="${x}" y="${y}" width="${cw - 1.6}" height="20" rx="2" class="c-orange"/>`; x += cw; }
    b += T(x + 8, y + 15, '4 bits · 16 levels, weights only, with a per-group scale (AWQ, GPTQ)', 't-muted');
    const ly = y + 34;
    [['sign', 'c-violet'], ['exponent = range', 'c-blue'], ['mantissa = precision', 'c-aqua'], ['integer', 'c-orange']].forEach(([t, cls], i) => {
      b += `<rect x="${L + i * 130}" y="${ly}" width="10" height="10" class="${cls}"/>` + T(L + 14 + i * 130, ly + 9, t, 't-muted');
    });
    $('fig-formats').innerHTML = svg(760, ly + 16, b, 'Bit layouts of the number formats used in this project.');
  }

  /* 7 ─ attention heads, KV cache and GQA ------------------------------------------------ */
  // Public model configs (Hugging Face config.json): layers, query heads, key/value heads, head size.
  const MODELS = [
    { name: 'GPT-2 Small', layers: 12, q: 12, kv: 12, dim: 64 },
    { name: 'TinyLlama-1.1B', layers: 22, q: 32, kv: 4, dim: 64 },
    { name: 'Qwen2.5-7B', layers: 28, q: 28, kv: 4, dim: 128 },
  ];
  const kvBytes = (m, kvHeads = m.kv) => 2 * m.layers * kvHeads * m.dim * 2; // K and V, BF16 = 2 bytes
  function gqa() {
    let b = '';
    const panel = (ox, title, groups) => {
      b += T(ox + 95, 16, title, 't-strong', 'middle');
      const qx = i => ox + 12 + i * 23, per = 8 / groups;
      for (let i = 0; i < 8; i++) b += `<circle cx="${qx(i) + 8}" cy="44" r="8" class="c-blue"/>`;
      for (let k = 0; k < groups; k++) {
        const cx = ox + 12 + (k + 0.5) * (8 / groups) * 23 - 4;
        for (let i = k * per; i < (k + 1) * per; i++) b += `<path class="wire" d="M${qx(i) + 8},52 L${cx + 4},104"/>`;
        b += box(cx - 7, 104, 22, 22, 'c-orange', 4);
      }
      b += T(ox + 95, 144, `${8} query heads → ${groups} key/value head${groups > 1 ? 's' : ''}`, 't-muted', 'middle');
    };
    panel(0, 'Multi-head (MHA)', 8); panel(215, 'Grouped-query (GQA)', 2); panel(430, 'Multi-query (MQA)', 1);
    b += `<circle cx="18" cy="168" r="6" class="c-blue"/>` + T(30, 172, 'query head', 't-muted');
    b += `<rect x="120" y="162" width="12" height="12" rx="3" class="c-orange"/>` + T(138, 172, 'key/value head (cached for every past token)', 't-muted');
    $('fig-gqa').innerHTML = svg(640, 184, b, 'Multi-head, grouped-query and multi-query attention: how many query heads share each cached key/value head.');

    // KV cache per token, per model, with the multi-head equivalent as a ghost bar
    const W = 640, L = 130, max = Math.max(...MODELS.map(m => kvBytes(m, m.q))), sc = (W - L - 200) / max;
    let c = '';
    MODELS.forEach((m, i) => {
      const y = 6 + i * 36, real = kvBytes(m), mha = kvBytes(m, m.q);
      c += T(L - 10, y + 15, m.name, 't-strong t-small', 'end');
      if (m.kv < m.q) c += `<rect x="${L}" y="${y}" width="${(mha * sc).toFixed(1)}" height="20" rx="3" class="c-pad"/>`;
      c += `<rect x="${L}" y="${y}" width="${(real * sc).toFixed(1)}" height="20" rx="3" class="c-orange"/>`;
      const label = m.kv < m.q ? `${fmt(real / 1024)} KiB · ${fmt(mha / 1024)} KiB without GQA` : `${fmt(real / 1024)} KiB · multi-head`;
      c += T(L + Math.max(real, m.kv < m.q ? mha : 0) * sc + 8, y + 15, label, '');
    });
    $('fig-kv').innerHTML = svg(W, 6 + MODELS.length * 36, c, 'Key/value cache per token for each model in BF16.');
    const q = MODELS[2], tokens = 1280 + 128, users = 8;
    fact('kv', `For Qwen2.5-7B serving a 1,280-token prompt plus 128 generated tokens to 8 users at once, the cache holds
      <b>${fmt(kvBytes(q) * tokens * users / 2 ** 20)} MiB</b> with GQA; with one key/value head per query head it would need
      <b>${fmt(kvBytes(q, q.q) * tokens * users / 2 ** 30, 1)} GiB</b>. Per token: 2 (K and V) × ${q.layers} layers × ${q.kv} KV heads × ${q.dim} values × 2 bytes.`);
  }

  /* 8 ─ prefill vs decode ---------------------------------------------------------------- */
  function prefill() {
    let b = '';
    b += T(10, 16, 'One request, over time', 't-strong');
    b += box(10, 28, 210, 30, 'c-blue', 4) + T(115, 48, 'prefill: all 1,280 prompt tokens at once', 't-strong t-small', 'middle');
    for (let i = 0; i < 10; i++) b += box(226 + i * 30, 28, 26, 30, 'c-aqua', 4);
    b += T(530, 48, 'decode: one token per step …', 't-muted');
    b += `<path class="arrow" d="M10,72 L218,72"/>` + T(114, 88, 'time to first token (TTFT)', 't-muted', 'middle');
    b += `<path class="arrow" d="M226,72 L252,72"/>` + T(256, 88, 'time per output token (TPOT)', 't-muted');
    b += T(10, 122, 'Why batching helps decode', 't-strong');
    b += box(10, 134, 120, 70, 'box-strong') + T(70, 165, 'model weights', 't-strong t-small', 'middle') + T(70, 181, '(read once per step)', 't-muted', 'middle');
    const rowY = [138, 172];
    [['batch of 1: one token per weight read', 1], ['batch of 8: eight tokens per weight read', 8]].forEach(([t, n], k) => {
      b += `<path class="arrow" d="M134,${rowY[k] + 12} L200,${rowY[k] + 12}"/>`;
      for (let i = 0; i < n; i++) b += box(206 + i * 22, rowY[k] + 2, 18, 20, 'c-aqua', 3);
      b += T(206 + n * 22 + 8, rowY[k] + 16, t, 't-muted');
    });
    $('fig-prefill').innerHTML = svg(640, 214, b, 'Prefill processes the prompt in one compute-heavy pass; decode adds one token per step and is limited by reading the weights, which batching shares.');
  }

  /* 9 ─ serving layouts ------------------------------------------------------------------ */
  function layouts() {
    let b = '';
    [[1, 8], [2, 4], [4, 2], [8, 1]].forEach(([tp, reps], r) => {
      const y = 8 + r * 36;
      b += T(150, y + 18, tp === 8 ? 'TP8 · one engine' : `TP${tp} × ${reps} copies`, 't-strong t-small', 'end');
      let x = 164;
      for (let k = 0; k < reps; k++) {
        b += box(x - 4, y - 2, tp * 24 + 4, 28, 'box', 6);
        for (let g = 0; g < tp; g++) b += box(x + g * 24, y + 2, 20, 20, 'gpu-l', 3);
        x += tp * 24 + 14;
      }
    });
    b += T(164, 160, 'each outlined group serves requests as one copy of the model; TP = GPUs per copy', 't-muted');
    $('fig-layouts').innerHTML = svg(640, 168, b, 'Four ways to split eight GPUs between model shards and copies.');
  }

  /* 10 ─ padding vs packing -------------------------------------------------------------- */
  function padding() {
    const lens = [3, 7, 2, 5], W8 = 8, cell = 16;
    let b = '';
    const block = (ox, title, rows) => {
      b += T(ox, 14, title, 't-strong');
      rows.forEach((r, i) => r.forEach((c, j) => { b += `<rect x="${ox + j * (cell + 2)}" y="${24 + i * (cell + 4)}" width="${cell}" height="${cell}" rx="3" class="${c}"/>`; }));
    };
    block(10, 'Pad every paragraph to the window', lens.map(n => [...Array(n).fill('c-blue'), ...Array(W8 - n).fill('c-pad')]));
    const flat = lens.flatMap((n, d) => Array(n).fill(d % 2 ? 'c-violet' : 'c-blue')), packed = [];
    for (let i = 0; i < flat.length; i += W8) packed.push(flat.slice(i, i + W8));
    block(340, 'Pack paragraphs end to end', packed);
    b += `<rect x="10" y="118" width="12" height="12" rx="3" class="c-blue"/>` + T(28, 128, 'real token', 't-muted');
    b += `<rect x="110" y="118" width="12" height="12" rx="3" class="c-pad"/>` + T(128, 128, 'padding: computed, then thrown away', 't-muted');
    b += `<rect x="340" y="118" width="12" height="12" rx="3" class="c-violet"/>` + T(358, 128, 'next paragraph (colours alternate)', 't-muted');
    $('fig-padding').innerHTML = svg(640, 136, b, 'Padding fills short paragraphs with wasted tokens; packing joins them into full windows.');
  }

  /* measured facts from the controlled contrasts ---------------------------------------- */
  function facts() {
    if (!R) return;
    const C = R.contrasts, pct = v => `${v > 0 ? '+' : '−'}${fmt(Math.abs(v), 0)}%`;
    const pick = (f) => C.filter(f).sort((a, b) => b.change - a.change)[0];
    const comp = plat => pick(c => c.study === 's4-ddp' && c.treatment === 'BF16 compression' && c.platform === plat && c.workload.startsWith('TinyLlama') && c.gpus === (plat === 'h100' ? 4 : 8));
    const cl = comp('l40s'), ch = comp('h100');
    if (cl && ch) fact('compression', `Compressing gradients to BF16 before the exchange changed TinyLlama throughput by <b>${pct(cl.change)}</b> on 8 L40S GPUs but <b>${pct(ch.change)}</b> on 4 H100 GPUs: it pays only when the link is the bottleneck.`);
    const fl = pick(c => c.study === 's5-stacks' && c.platform === 'l40s' && c.workload.startsWith('TinyLlama') && c.gpus === 8);
    const fh = pick(c => c.study === 's5-stacks' && c.platform === 'h100' && c.workload.startsWith('TinyLlama') && c.gpus === 4);
    if (fl && fh) fact('fsdp', `Sharding TinyLlama instead of copying it: <b>${pct(fl.change)}</b> throughput on 8 L40S GPUs (${esc(fl.treatment)}) and <b>${pct(fh.change)}</b> on 4 H100 GPUs (${esc(fh.treatment)}). Less to exchange matters most on the slower link.`);
    const al = pick(c => c.study === 's1-accumulation' && c.platform === 'l40s' && c.workload.startsWith('TinyLlama') && c.gpus === 8);
    const ah = pick(c => c.study === 's1-accumulation' && c.platform === 'h100' && c.workload.startsWith('TinyLlama') && c.gpus === 4);
    if (al && ah) fact('accum', `TinyLlama on 8 L40S GPUs: <b>${pct(al.change)}</b> throughput with ${esc(al.treatment)} instead of ${esc(al.control)}; on 4 H100 GPUs: <b>${pct(ah.change)}</b> (${esc(ah.treatment)}). The global batch grows too, so learning-rate settings may need retuning.`);
    const fp32 = C.filter(c => c.study === 's8-precision' && c.treatment === 'FP32' && c.gpus === 1).map(c => 1 / (1 + c.change / 100));
    const fp8 = pick(c => c.study === 's8-precision' && c.treatment === 'TE FP8');
    if (fp32.length && fp8) fact('formats', `On one H100, BF16 was <b>${fmt(Math.min(...fp32), 1)}–${fmt(Math.max(...fp32), 1)}×</b> faster than FP32 across the three training models; FP8 on top of BF16 added up to <b>${pct(fp8.change)}</b> (${esc(fp8.workload)}).`);
    const rt = R.realText || [], at = (w, m) => rt.find(r => r.workload.startsWith(w) && r.gpus === 8 && r.mode === m);
    const pk = at('GPT-2', 'packing'), pm = at('GPT-2', 'pad to max');
    if (pk && pm) fact('padding', `GPT-2 on 8 L40S GPUs: padding to 1,024 tokens made <b>${fmt(100 * pm.pad, 0)}%</b> of the work padding; packing delivered <b>${fmt(pk.tps / pm.tps, 1)}×</b> the useful tokens per second.`);
    const loads = {};
    for (const l of R.layouts) (loads[`${l.model}|${l.platform}|${l.prompt}|${l.concurrency}`] ||= []).push(l);
    // Count the winning layout by GPUs per copy (TP1 on H100 is TP1 × 4, on L40S TP1 × 8).
    const wins = model => {
      const ls = Object.entries(loads).filter(([k]) => k.startsWith(model)).map(([, v]) => [...v].sort((a, b) => b.tps - a.tps)[0]);
      const n = {}; ls.forEach(w => { n[w.tp] = (n[w.tp] || 0) + 1; });
      const [tp, k] = Object.entries(n).sort((a, b) => b[1] - a[1])[0];
      return { tp: Number(tp), k, of: ls.length };
    };
    const tl = wins('TinyLlama'), qw = wins('Qwen');
    const name = tp => tp === 1 ? 'single-GPU copies (TP1)' : `copies split over ${tp} GPUs (TP${tp})`;
    fact('layouts', `Fastest layout: TinyLlama, <b>${name(tl.tp)}</b> at ${tl.k} of ${tl.of} measured loads on H100 and L40S; Qwen2.5-7B, <b>${name(qw.tp)}</b> at ${qw.k} of ${qw.of} loads on L40S. A small model fits on one GPU, so copies avoid communication; a 7B model benefits from a little sharding.`);
  }

  interconnect(); ddp(); sharding(); accumulation(); scaling(); formats(); gqa(); prefill(); layouts(); padding(); facts();
})();
