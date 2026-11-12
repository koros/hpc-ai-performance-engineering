const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const data = require('./guidance-rules.js');
const { selectGuidance } = require('./guidance.js');
const studies = JSON.parse(fs.readFileSync(path.join(__dirname, 'studies-data.json')));
const input = {mode:'training', hardware:'h100', gpus:'2', size:'3b', priority:'throughput'};
assert.equal(selectGuidance(input, data).matches.length, 0, 'Untested 3B training must not match smaller models');
assert.ok(selectGuidance(input, data).related.length);
assert.equal(selectGuidance({...input, hardware:'other'}, data).matches.length, 0);
assert.equal(selectGuidance({...input, gpus:'16'}, data).matches.length, 0);
assert.equal(selectGuidance({...input, size:'large'}, data).matches.length, 0);
assert.equal(selectGuidance({...input, priority:'latency'}, data).matches.length, 0);
const inference = {mode:'inference', hardware:'l40s', gpus:'8', size:'7b', priority:'latency'};
assert.deepEqual(selectGuidance(inference, data).matches.map(r => r.id), ['qwen-layout']);
assert.ok(!selectGuidance({...inference, priority:'memory'}, data).matches.length);
const ids = new Set();
for (const rule of data.rules) {
  assert.ok(!ids.has(rule.id)); ids.add(rule.id);
  const study = studies.studies.find(s => s.id === rule.study);
  assert.ok(study, `Missing source study ${rule.study}`);
  for (const finding of rule.evidence) assert.ok(study.findings.includes(finding), `Stale evidence in ${rule.id}`);
  assert.deepEqual(rule.caveats, study.caveats, `Stale limitations in ${rule.id}`);
  for (const gpus of rule.gpus) for (const size of rule.sizes) for (const priority of rule.priorities) {
    const selected = selectGuidance({mode:rule.mode, hardware:rule.hardware, gpus, size, priority}, data);
    assert.ok(selected.matches.includes(rule));
    assert.ok(!selected.related.some(r => selected.matches.includes(r)));
  }
}
assert.equal(data.evidenceDate, studies.meta.evidence_latest_completed_at);
console.log('Guidance rules: matching, abstention, objective selection and evidence provenance passed.');
