// node dashboard/recommendations.test.cjs
const assert = require('node:assert/strict');
const path = require('node:path');
const D = require('./recommendations-data.js');
const E = require('./recommendations-engine.js');
const studies = require(path.join(__dirname, '..', D.source));

const fs = require('node:fs');
// S7 contrasts come from the pipeline export that feeds every other study's contrast table.
const effects = (() => {
  const [head, ...lines] = fs.readFileSync(path.join(__dirname, '..', 'results/plot_data/training_parameter_effects/all_controlled_effects.csv'), 'utf8').trim().split('\n');
  const cols = head.split(',');
  return lines.map(l => Object.fromEntries(l.split(',').map((v, i) => [cols[i], v])));
})();
const r2 = v => Math.round(Number(v) * 100) / 100;

// Provenance: every indexed contrast is a row of its source study table (or, for S7, of the effects export).
for (const c of D.contrasts) {
  const st = studies.studies.find(s => s.id === c.study);
  assert.ok(st, `missing study ${c.study}`);
  const ok = c.study === 's7-real-text'
    ? effects.some(e => e.lever === 'text_batching' && `${e.control_experiment_id} → ${e.treatment_experiment_id}` === c.ids &&
        r2(e.throughput_change_pct) === c.change && r2(e.change_ci95_low) === c.lo && r2(e.change_ci95_high) === c.hi && e.verdict === c.verdict)
    : st.tables.some(t => t.rows.some(r => r.ids === c.ids && r.change === c.change && r.lo === c.lo && r.hi === c.hi && r.verdict === c.verdict));
  assert.ok(ok, `contrast ${c.lever} ${c.ids} not found in ${c.study}`);
  assert.deepEqual(D.studies[c.study].caveats, st.caveats);
}
// S7 condition rows agree with the published S7 table (same experiments, means, padding and imbalance).
{
  const s7 = studies.studies.find(s => s.id === 's7-real-text').tables[0].rows;
  assert.equal(D.realText.length, s7.length);
  for (const r of D.realText) {
    const t = s7.find(x => x.id === r.id);
    assert.ok(t && Math.abs(r.tps - t.tps) <= 0.5 && r.pad === t.pad && r.imb === t.imb && r.gpus === t.gpus, `S7 row ${r.id}`);
  }
}
assert.equal(D.evidenceDate, studies.meta.evidence_latest_completed_at);

const base = { mode: 'training', size: '1b', hardware: 'l40s', gpus: '8', priority: 'throughput', prompt: '128', concurrency: '8' };

// Direct evidence exists for TinyLlama on 8 L40S.
const direct = E.rankLevers(base, D);
assert.ok(direct.some(l => l.tier === 'direct' && l.status === 'try'));
assert.ok(direct.every(l => l.nearest.every(r => r.prox.rank === l.tierRank)), 'status uses only the closest tier');

// Unknown hardware never yields direct or nearby evidence.
for (const l of E.rankLevers({ ...base, hardware: 'other' }, D)) assert.ok(['transfer', 'distant'].includes(l.tier));

// Far outside the tested range the engine abstains.
assert.ok(E.rankLevers({ ...base, size: 'large', gpus: '16' }, D).every(l => l.tier === 'distant'));

// 3B is "nearby" to TinyLlama but never "direct".
assert.ok(E.rankLevers({ ...base, size: '3b' }, D).every(l => l.tier !== 'direct'));

// Memory: giving up most throughput for memory is a trade-off, not a recommendation.
for (const l of E.rankLevers({ ...base, hardware: 'h100', gpus: '2', priority: 'memory' }, D))
  if (l.status === 'avoid') assert.notEqual(l.memStatus, 'try');

// Inference: Qwen 7B on 8 L40S is a direct match; layouts are ranked within one load shape.
const inf = E.rankLayouts({ ...base, mode: 'inference', size: '7b', prompt: '1280', concurrency: '8' }, D);
assert.equal(inf.context.model, 'Qwen2.5-7B');
assert.equal(inf.context.prox.tier, 'direct');
assert.ok(inf.shape.exact);
assert.ok(inf.rows.every(r => r.prompt === 1280 && r.concurrency === 8));
assert.equal(inf.objectives.throughput.winner.layout, 'TP2 × 4 replicas');

// Part 2 "Serving across several chips" finding text must stay true to the layout rows.
{
  const loads = {};
  for (const l of D.layouts) (loads[`${l.model}|${l.platform}|${l.prompt}|${l.concurrency}`] ||= []).push(l);
  const best = (rows, k, hi) => [...rows].sort((a, b) => hi ? b[k] - a[k] : a[k] - b[k]);
  for (const [k, rows] of Object.entries(loads)) {
    const tps = best(rows, 'tps', true);
    if (k.startsWith('TinyLlama')) assert.equal(tps[0].tp, 1, `TinyLlama single-GPU replicas fastest at ${k}`);
    if (k.startsWith('Qwen')) assert.ok(tps[0].tp === 2 || tps[1].tps / tps[0].tps > 0.97 && tps[1].tp === 2, `Qwen TP2 highest or tied at ${k}`);
    assert.ok(tps[0].replicas > 1, `a single engine is never fastest (${k})`);
    const [model, , , conc] = k.split('|');
    if (model.startsWith('Qwen') && Number(conc) >= 4) {
      const j = best(rows, 'j', false), tp2 = rows.find(r => r.tp === 2);
      assert.equal(j[0].tp, 4);
      const saving = 100 * (1 - j[0].j / tp2.j);
      assert.ok(saving >= 22 && saving < 29, `TP4 energy saving ${saving.toFixed(1)}% outside 22–28% at ${k}`);
    }
  }
  const l40s = Object.entries(loads).filter(([k]) => k.startsWith('TinyLlama|l40s'));
  assert.ok(l40s.filter(([k]) => k.endsWith('|1')).every(([, r]) => best(r, 'ttft', false)[0].tp === 2), 'L40S TinyLlama: TP2 first token at concurrency 1');
  assert.ok(l40s.filter(([k]) => k.endsWith('|8')).every(([, r]) => best(r, 'j', false)[0].tp === 2), 'L40S TinyLlama: TP2 energy at concurrency 8');
}

// Part 2 "Real text" finding numbers.
{
  const R = D.realText, at = (w, g, m) => R.find(r => r.workload.startsWith(w) && r.gpus === g && r.mode === m);
  const pads = R.filter(r => r.mode === 'pad to max').map(r => Math.round(100 * r.pad));
  assert.equal(Math.min(...pads), 84); assert.equal(Math.max(...pads), 86);
  const x = (w, m) => at(w, 8, m).tps / at(w, 8, 'pad to max').tps;
  assert.equal(x('GPT-2', 'packing').toFixed(1), '7.9'); assert.equal(x('TinyLlama', 'packing').toFixed(1), '6.4');
  assert.equal(x('GPT-2', 'dynamic padding').toFixed(1), '2.1'); assert.equal(x('TinyLlama', 'dynamic padding').toFixed(1), '1.2');
  assert.equal((at('GPT-2', 8, 'packing').tps / at('GPT-2', 8, 'packing').syn).toFixed(2), '1.09');
  assert.equal((at('TinyLlama', 8, 'packing').tps / at('TinyLlama', 8, 'packing').syn).toFixed(2), '1.03');
  for (const w of ['GPT-2', 'TinyLlama']) {
    assert.ok(at(w, 8, 'length-bucketed padding').tps / at(w, 8, 'dynamic padding').tps - 1 <= 0.03, `${w} bucketing gain ≤ 3% at 8 GPUs`);
    assert.ok(at(w, 8, 'length-bucketed padding').imb >= 2.15 && at(w, 8, 'length-bucketed padding').imb < 2.35);
  }
}

// Review 13 Nov: inconclusive-only evidence is not "no measurable gain"; missing CIs are not zero.
{
  const levers = E.rankLevers({ ...base, size: '1b', hardware: 'l40s', gpus: '8' }, D);
  for (const l of levers) {
    if (l.status === 'skip') assert.ok(l.counts.no_material_effect > l.counts.total / 2, `${l.treatment}: skip needs mostly no-material-effect evidence`);
    if (l.counts.total && l.counts.inconclusive === l.counts.total) assert.equal(l.status, 'unclear', `${l.treatment} is inconclusive-only`);
  }
  const noCi = D.contrasts.filter(c => c.lo == null || c.hi == null);
  assert.ok(noCi.every(c => c.verdict === 'inconclusive'), 'a contrast without an interval cannot carry a decisive verdict');
  const html = fs.readFileSync(path.join(__dirname, 'recommendations.html'), 'utf8');
  assert.ok(!/95% CI \$\{pct\((r|lv\.nearest\[0\])\.lo\)/.test(html), 'CI text must go through ciText()');
  assert.match(html, /\['throughput', 'latency', 'ttft', 'energy'\]\.map\(k => r\.objectives\[k\]\.winner\.layout\)/, 'agreement KPI covers every displayed objective');
}

console.log(`Recommendations: provenance (${D.contrasts.length} contrasts), proximity tiers, abstention and layout ranking passed.`);
