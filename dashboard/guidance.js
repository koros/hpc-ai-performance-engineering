/* Pure selection logic is shared by the page and its tests. */
function selectGuidance(input, data) {
  const candidates = data.rules.filter(r => r.mode === input.mode && r.priorities.includes(input.priority));
  const matches = candidates.filter(r => r.hardware === input.hardware && r.gpus.includes(Number(input.gpus)) && r.sizes.includes(input.size));
  const related = candidates.filter(r => !matches.includes(r) && (input.hardware === 'other' || r.hardware === input.hardware));
  return { matches, related: related.slice(0, 3) };
}
if (typeof module !== 'undefined') module.exports = { selectGuidance };
if (typeof document !== 'undefined') {
  const form = document.getElementById('guidance-form');
  const results = document.getElementById('results');
  const sizes = { small: 'under 1B parameters', '1b': '1–2B parameters', '3b': 'over 2–4B parameters', '7b': 'over 4–8B parameters', large: 'over 8B parameters' };
  const hardware = { h100: 'H100', l40s: 'L40S', other: 'other / unknown hardware' };
  function element(tag, text, parent, className) {
    const el = document.createElement(tag); el.textContent = text;
    if (className) el.className = className;
    if (parent) parent.append(el); return el;
  }
  function card(rule, parent, related) {
    const article = element('article', '', parent, 'card');
    element('p', related ? 'Related evidence · different requested parameters' : 'Matching parameter range · workload validation required', article, 'tag');
    element('h3', rule.title, article);
    element('p', rule.action, article);
    element('p', `Tested context: ${hardware[rule.hardware]}, ${rule.gpus.join(' / ')} GPU(s), ${rule.sizes.map(s => sizes[s]).join(' or ')}. Exact models and conditions are listed below.`, article, 'muted');
    const details = element('details', '', article); element('summary', 'Measured evidence and limitations', details);
    const list = element('ul', '', details); rule.evidence.forEach(t => element('li', t, list));
    rule.caveats.forEach(t => element('p', t, details, 'muted'));
    const link = element('a', 'Open study, condition tables and source experiments →', details);
    link.href = 'studies.html#' + rule.study;
    element('h4', 'Verify next', article); element('p', rule.next, article);
  }
  function render(event) {
    if (event) event.preventDefault();
    const input = Object.fromEntries(new FormData(form));
    const selected = selectGuidance(input, GUIDANCE_DATA);
    results.replaceChildren();
    element('h2', 'Your configuration guidance', results);
    element('p', `${input.mode === 'training' ? 'Training' : 'Inference'} · ${sizes[input.size]} · ${input.gpus} GPU(s) · ${hardware[input.hardware]} · priority: ${input.priority}`, results, 'muted');
    element('p', selected.matches.length ? 'Relevant measured parameter ranges found. Model size bands do not establish an exact model match; check the tested workload and settings before applying this guidance.' : 'Limited matching evidence: this study does not establish a best configuration for your selected parameters. No performance or memory-fit prediction is available.', results, 'notice');
    selected.matches.forEach(r => card(r, results, false));
    if (selected.related.length) {
      element('h3', 'Related studies to inform a benchmark', results);
      element('p', 'These studies differ from your request. Their measured improvements apply to the stated experiments, not to your configuration.', results, 'muted');
      selected.related.forEach(r => card(r, results, true));
    }
    const next = element('section', '', results, 'card');
    element('h3', 'Before choosing a configuration', next);
    const ul = element('ul', '', next);
    const checks = input.mode === 'training' ? [
      'Record the exact architecture, model revision, optimizer, sequence length and effective global batch.',
      'Run a short baseline that fits; measure peak memory per GPU, useful tokens/s and validation loss.',
      'Compare one change at a time and repeat measurements. Throughput does not establish time to target quality.'
    ] : [
      'Record the exact model, runtime, prompt/output length distribution and concurrency.',
      'Measure output tokens/s, p95 latency and peak memory under representative load.',
      'Check task quality when changing precision or quantization; repeat measurements before selecting a layout.'
    ];
    checks.forEach(t => element('li', t, ul));
    element('p', 'GPU count and parameter count alone cannot establish memory fit. Memory also depends on precision, optimizer state or KV cache, batch/sequence shape and runtime overhead.', next, 'muted');
    document.getElementById('status').textContent = `${selected.matches.length} matching guidance item(s); ${selected.related.length} related study item(s). Results updated.`;
    if (event) results.focus();
  }
  document.getElementById('evidence-date').textContent = GUIDANCE_DATA.evidenceDate.slice(0, 10);
  form.addEventListener('submit', render);
  render();
}
