// node dashboard/diagnostics.test.cjs — regression checks for the 12 Nov 2026 review findings.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const D = require('./diagnostics-data.js');
const I = require('./diagnostics-index.js');

const ids = I.checks.map(k => k.id);
const need = { cv: ['cv'], jitter: ['stepP50', 'stepP95'], idle: ['util'], mem: ['mem', 'cap'], power: ['pwrPeak'], hot: ['temp'], clock: ['util', 'clock'] };
for (const c of D.conditions) {
  assert.equal(c.checks.length, ids.length);
  ids.forEach((id, i) => {
    const st = c.checks[i];
    // A check can only pass or fail when its measurements exist (finding 3).
    if ((st === 'P' || st === 'F') && need[id]) for (const k of need[id]) assert.ok(c[k] != null, `${c.id}@${c.platform} ${id} assessed without ${k}`);
    if (id === 'cv' && (st === 'P' || st === 'F')) assert.ok(c.n >= 2, `${c.id}@${c.platform} trial agreement from one trial`);
    assert.equal(st === 'F', c.flags.includes(id));
    assert.equal(st === 'U', (c.unknown || []).includes(id));
  });
  assert.deepEqual(I.flags[`${c.id}@${c.platform}`], c.flags);
}
const e626 = D.conditions.find(c => c.id === 'E626' && c.platform === 'l40s');
assert.equal(e626.checks[ids.indexOf('cv')], 'U');
assert.ok(D.conditions.filter(c => c.pwrPeak == null).every(c => c.checks[ids.indexOf('power')] === 'U'));

// Power check wording must not claim a per-board limit (finding 4).
assert.match(I.checks.find(k => k.id === 'power').d, /single boards are not recorded/);

// Studies headline counts unique trials, not per-study appearances (finding 2).
const html = fs.readFileSync(path.join(__dirname, 'studies.html'), 'utf8');
const studies = JSON.parse(fs.readFileSync(path.join(__dirname, 'studies-data.json'), 'utf8'));
const published = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'dashboard', 'studies-data.json'), 'utf8'));
assert.equal(studies.meta.study_completed_trials, published.meta.study_completed_trials);
assert.ok(html.includes('m.study_completed_trials') && !/trials \+= s\.coverage/.test(html));
// Parts 3 and 4 read the same corrected study evidence (finding 1).
assert.deepEqual(studies.studies, published.studies);

console.log(`Diagnostics: check states for ${D.conditions.length} conditions, power wording, unique-trial headline and shared study evidence passed.`);
