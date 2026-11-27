/* Home page: stat strip, ranked levers, the two machines and coverage, all computed from
 * site-summary.js (scripts/build_dashboard_home.py) and recommendations-data.js. */
(function () {
  const S = typeof SITE_SUMMARY !== 'undefined' ? SITE_SUMMARY : null;
  const R = typeof RECO_DATA !== 'undefined' ? RECO_DATA : null;
  if (!S || !R) return;
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = (v, d = 0) => Number(v).toLocaleString('en-GB', { maximumFractionDigits: d, minimumFractionDigits: d });
  const plat = p => p === 'h100' ? 'H100' : 'L40S';
  const short = w => w.replace('-1.1B', '').replace('2.5-7B', '2.5-7B');

  /* ---------- stat strip ---------- */
  const c = S.conditions;
  const params = S.models.map(m => m.paramsM);
  const size = m => m >= 1000 ? fmt(m / 1000, 1) + 'B' : m + 'M';
  document.getElementById('stats').innerHTML = [
    ['Conditions run', `${fmt(c.completed)} <small>of ${fmt(c.total)}</small>`, `${Math.round(100 * c.completed / c.total)}% of the planned matrix`],
    ['Trials', fmt(S.currentTrials), 'current, analysis-eligible runs'],
    ['Models', S.models.length, `${size(Math.min(...params))} to ${size(Math.max(...params))} parameters`],
    ['GPU platforms', Object.keys(S.platforms).length, Object.values(S.platforms).map(p => p.label).join(' · ')],
    ['Studies', S.studies, `${fmt(S.studyTrials)} trials behind them`],
    ['Evidence through', S.evidenceDate, 'latest collected run'],
  ].map(([k, v, s]) => `<div class="stat"><div class="k">${k}</div><div class="v${k === 'Evidence through' ? ' date' : ''}">${v}</div><div class="s">${esc(s)}</div></div>`).join('');

  /* ---------- ranked levers ---------- */
  const FAMILY = {
    's7-real-text': { name: 'Batch real text without padding', section: 'real-text' },
    's1-accumulation': { name: 'Accumulate gradients between syncs', section: 'scaling-deep-dive' },
    's5-stacks': { name: 'Shard the model (FSDP) instead of copying it (DDP)', section: 'strategy' },
    's8-precision': { name: 'Use a lower-precision number format', section: 'precision' },
    's4-ddp': { name: 'Tune how gradients are exchanged (DDP)', section: 'communication' },
    's6-topology': { name: 'Choose which GPUs and NCCL algorithm', section: 'communication' },
  };
  const size2band = p => p < 1000 ? 'small' : p < 2000 ? '1b' : p < 4000 ? '3b' : p < 8000 ? '7b' : 'large';
  const recoLink = ctx => `recommendations.html#${new URLSearchParams({ mode: ctx.mode, size: size2band(ctx.params), hardware: ctx.platform, gpus: String(ctx.gpus), priority: 'throughput' })}`;
  const rows = [];
  for (const [study, fam] of Object.entries(FAMILY)) {
    const cs = R.contrasts.filter(x => x.study === study);
    if (!cs.length) continue;
    // Each contrast can favour either side: a "hurts" verdict means the control was the better setting.
    const dir = cs.map(x => {
      const ratio = 1 + x.change / 100;
      const forward = ratio >= 1;
      return { x, gain: forward ? ratio : 1 / ratio, better: forward ? x.treatment : x.control, worse: forward ? x.control : x.treatment,
               decisive: forward ? x.verdict === 'helps' : x.verdict === 'hurts' };
    }).filter(d => isFinite(d.gain));
    const best = dir.filter(d => d.decisive).sort((a, b) => b.gain - a.gain)[0] || dir.sort((a, b) => b.gain - a.gain)[0];
    const same = dir.filter(d => d.better === best.better && d.worse === best.worse);
    const helps = same.filter(d => d.decisive).length;
    // Contexts where the same two settings were compared and the result went the other way.
    const against = dir.filter(d => d.better === best.worse && d.worse === best.better && d.decisive).length;
    rows.push({ fam, study, best, helps, n: same.length, against, ctx: { mode: 'training', params: best.x.params, platform: best.x.platform, gpus: best.x.gpus },
      where: `${plat(best.x.platform)} · ${short(best.x.workload)} · ${best.x.gpus} GPU${best.x.gpus > 1 ? 's' : ''}` });
  }
  // Serving: fastest vs slowest layout at one load, and the best 4-bit format vs BF16.
  const layoutBest = (() => {
    const loads = {};
    for (const l of R.layouts) (loads[`${l.model}|${l.platform}|${l.prompt}|${l.concurrency}`] ||= []).push(l);
    let top = null;
    for (const ls of Object.values(loads)) {
      const s = [...ls].sort((a, b) => b.tps - a.tps), g = s[0].tps / s[s.length - 1].tps;
      if (!top || g > top.gain) top = { gain: g, fast: s[0], slow: s[s.length - 1], count: Object.keys(loads).length };
    }
    return top;
  })();
  if (layoutBest) rows.push({ fam: { name: 'Pick the serving layout (shards vs copies)', section: 'inference-parallelization' }, study: layoutBest.fast.study,
    best: { gain: layoutBest.gain, better: layoutBest.fast.layout, worse: layoutBest.slow.layout }, consistency: `${layoutBest.count} measured loads`,
    ctx: { mode: 'inference', params: layoutBest.fast.params, platform: layoutBest.fast.platform, gpus: layoutBest.fast.gpus },
    where: `${plat(layoutBest.fast.platform)} · ${short(layoutBest.fast.model)} · prompt ${fmt(layoutBest.fast.prompt)}, ${layoutBest.fast.concurrency} concurrent` });
  const lb = R.lowbit.filter(x => x.method !== 'BF16').sort((a, b) => b.thr - a.thr)[0];
  if (lb) rows.push({ fam: { name: 'Serve 4-bit weights', section: 'lowbit' }, study: 'core-lowbit',
    best: { gain: 1 + lb.thr / 100, better: lb.method, worse: 'BF16' }, consistency: `memory −${fmt(lb.memSaved, 0)}%, perplexity +${fmt(lb.pplc, 1)}%`,
    ctx: { mode: 'inference', params: lb.params, platform: lb.platform, gpus: lb.gpus }, where: `H100 · Qwen2.5-7B · 1 GPU` });

  rows.sort((a, b) => b.best.gain - a.best.gain);
  const maxLog = Math.log(Math.max(...rows.map(r => r.best.gain)));
  document.querySelector('#levers tbody').innerHTML = rows.map((r, i) => {
    const w = Math.max(3, 100 * Math.log(r.best.gain) / maxLog);
    const consistency = r.consistency || `helped in ${r.helps} of ${r.n} contexts${r.against ? ` · <b style="color:var(--critical)">hurt in ${r.against}</b>` : ''}`;
    return `<tr><td class="n">${String(i + 1).padStart(2, '0')}</td>
      <td class="lever"><b>${esc(r.fam.name)}</b><span>${esc(r.best.better)} vs ${esc(r.best.worse)}</span></td>
      <td><span class="bar" role="img" aria-label="${fmt(r.best.gain, 2)} times"><i style="width:${w.toFixed(1)}%"></i></span></td>
      <td class="num">${fmt(r.best.gain, r.best.gain >= 10 ? 0 : 2)}&times;</td>
      <td class="where">${esc(r.where)}</td>
      <td class="consist">${consistency}</td>
      <td class="links"><a href="analysis.html#${r.fam.section}">Finding</a><a href="studies.html#${esc(r.study)}">Study</a><a href="${recoLink(r.ctx)}">Try it</a></td></tr>`;
  }).join('');

  /* ---------- the two machines ---------- */
  const caps = { h100: '80 GB HBM3 (79.2 GiB usable)', l40s: '48 GB GDDR6 (44.5 GiB usable)' };
  const wiring = { h100: 'NVLink through NVSwitch: every GPU reaches every other directly', l40s: 'PCIe Gen 4 ×16 through PCIe switches and two CPU sockets' };
  const used = { h100: 'up to 4', l40s: 'up to 8' };
  document.getElementById('machines').innerHTML = Object.entries(S.platforms).map(([p, m]) => {
    const bw = S.nccl.filter(r => r.platform === p).map(r => `${r.gpus} GPUs: <b>${fmt(r.median, 0)}</b>`).join(' · ');
    return `<div class="machine" style="--c:var(--${p})"><h3>${esc(m.label)}</h3><p class="sub">${p === 'h100' ? 'Premium data-centre GPU' : 'Lower-cost data-centre GPU'}</p>
      <dl><dt>GPU memory</dt><dd>${caps[p]}</dd><dt>GPU-to-GPU link</dt><dd>${wiring[p]}</dd>
      <dt>Board power</dt><dd>${fmt(m.nominalW)} W nominal</dd><dt>GPUs used</dt><dd>${used[p]} per job</dd>
      <dt>Measured all-reduce</dt><dd>${bw} <span style="color:var(--text-muted);font-weight:500">GB/s bus bandwidth (median)</span></dd></dl></div>`;
  }).join('');

  /* ---------- coverage ---------- */
  document.getElementById('cov-intro').textContent =
    `${fmt(c.completed)} of ${fmt(c.total)} planned conditions have completed runs; ${c.configured} are configured but not yet run and ${c.deferred} were deliberately deferred.`;
  document.getElementById('meters').innerHTML = S.themes.map(t =>
    `<div class="meter"><span>${esc(t.label)}</span><span class="track" role="img" aria-label="${t.done} of ${t.total}"><i style="width:${(100 * t.done / t.total).toFixed(1)}%"></i></span><span class="c">${t.done} / ${t.total}</span></div>`).join('');
  document.getElementById('receipts').innerHTML =
    `Evidence through ${esc(S.evidenceDate)} &middot; ${fmt(S.currentTrials)} trials across ${fmt(c.completed)} conditions &middot; H100 and L40S results are never pooled.`;

  /* ---------- facts quoted in the cards ---------- */
  const rt = R.realText || [], at = (w, m) => rt.find(r => r.workload.startsWith(w) && r.gpus === 8 && r.mode === m);
  const pk = at('GPT-2', 'packing'), pm = at('GPT-2', 'pad to max');
  if (pk && pm) document.querySelector('[data-fact="packing-gpt2"]').textContent = `${fmt(pk.tps / pm.tps, 1)}×`;
})();
