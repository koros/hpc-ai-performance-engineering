# Research Dashboard

The published dashboard: seven self-contained pages (no server, no external services; open any page
directly in a browser). Every page shares one navigation bar in reading order, and experiment IDs link
to the catalog, the study they belong to and their hardware diagnostics.

| Page | For | What it holds |
|---|---|---|
| `index.html` — **Home** | everyone, first | Headline numbers, where to start, a ranked table of tuning levers, the two machines, and evidence coverage (shown only here and in Findings' methods). Forwards old `index.html?q=E###` links to the catalog. |
| `concepts.html` — **How it works** | newcomers | Original diagrams of the ideas the findings rely on: NVLink vs PCIe, strong vs weak scaling, data parallelism, gradient accumulation, ZeRO/FSDP sharding, number formats, padding vs packing, prefill and decode, KV cache and GQA, serving layouts; plus the one glossary ("Reading the numbers") other pages link to. |
| `analysis.html` — **Findings** | readers | The plain-language story: training, serving, hardware and energy, a real 7B model, practical takeaways. Each finding's exact figures, charts and source runs sit in a collapsible "Evidence" panel directly under it. |
| `studies.html` — **Studies** | checkers | 17 generated study summaries with confidence intervals, charts and downloadable tables (409 conditions, 1,474 unique trials). |
| `recommendations.html` — **Recommendations** | planners | Ranks measured levers by how close their evidence is to the reader's workload and abstains when it is out of range. |
| `diagnostics.html` — **Diagnostics** | checkers | Per-run hardware telemetry and health checks. |
| `catalog.html` — **Catalog** | reference | Every planned condition (E001–E817), its parameters and platform status. |

Each piece of information has one home: headline numbers on Home, explanations in How it works,
narrative in Findings (with its evidence collapsed under it), exact study statistics in Studies.
Other pages link rather than repeat. `node dashboard/site.nav.test.cjs` checks the shared navigation,
the old-link redirect, the home summary and that every cross-page anchor exists.

Generated data: `site-summary.js` (Home and How it works, `scripts/build_dashboard_home.py`),
`recommendations-data.js`, `diagnostics-data.js` / `diagnostics-index.js`, `studies-data.json`,
`experiments-data.json` / `experiment-details.json`. All are refreshed by `make refresh` and checked by
`make check-dashboard-data`.

### Catalog details

1. **`catalog.html` — Experiment Catalog.** The current full-matrix catalog,
   grouped by research theme and study, with filters and an automatic "held constant vs. varied"
   breakdown per comparison, plus a click-through details view. The catalog overlays platform-specific
   CUDA OOM deferrals from `platforms/execution_matrix.json`: a condition may be complete on H100
   but **OOM-limited** at the tested settings on L40S. The catalog shows one compact platform-status
   column: green/blue/grey/red dots denote completed/configured/deferred/OOM-limited, with a legend,
   hover descriptions, and full details in the drawer. Platform is omitted from the varied chips and
   duplicate table columns. OOM-limited remains a distinct status filter and KPI;
   configured (not yet run) and other deferred conditions are not counted as measured OOMs.
   E250's first-attempt OOM is labelled recovered because its later canary completed. The overlay
   updates the displayed status counts without changing the embedded completed-trial means.
   The four hardware-energy anchors are synchronized from verified raw and processed evidence,
   including their measured-region energy, power, and reference experiment IDs. The TinyLlama
   strategy conditions are also synchronized from matching raw and processed trials. H100 and L40S
   use different per-GPU batch sizes (8 versus 2), so the study groups and findings do not pool them.
   This is the evidence base.
2. **`analysis.html` — Findings.** A plain-language story in reading order:
   training (more chips → what limits scaling → chips talking → splitting the model → number formats
   → real text), serving (many users at once → several chips per model), hardware and energy, a
   real 7B model, then practical takeaways; supporting evidence sits in collapsible panels under each finding. The real-text and
   serving-layout sections render from the same evidence as Studies and Recommendations (`real-text.js`,
   `serving-layouts.js`); the serving section also holds the refreshed per-condition panel
   (trial ranges and source runs) written by `scripts/update_dashboard_results.py`.
3. **`studies.html` — Studies.** 17 generated study summaries with questions,
   findings, coverage, confidence intervals, charts, searchable evidence and 18 downloadable CSV
   tables. It aggregates 409 conditions and 1,474 unique completed trials; overlapping studies never
   multiply the headline trial count. Platform results remain separate.
4. **`recommendations.html` — Recommendations.** Ranks every measured lever by how close its
   evidence is to the reader's workload (model size, GPU type and count; serving load for inference),
   abstains when the closest evidence is out of range, and produces a copyable benchmark plan.
5. **`diagnostics.html` — Diagnostics.** Per-condition hardware telemetry (utilization, power,
   memory, temperature, clocks, step-time spread, NCCL probe) with health checks reported as passed,
   failed, not assessed or not applicable.

## Presentation approach

This site replaces the previous technical, CSV-driven dashboard. Its two pages are static and
self-contained, with the underlying experiment data embedded for offline reading.

`analysis.html` (Part 2) is a fixed narrative snapshot aimed at a non-technical reader: six KPI
numbers up top, then one short section per research question, each with a plain-English
explanation, a simple chart, and a one-paragraph finding. The underlying numbers are copied in
(rounded, with the analysis CSVs used to derive them noted below) rather than fetched live, so it
stays simple to open and share. `index.html` (Part 1) takes the opposite approach on purpose: it
shows the full, unrounded experiment matrix rather than a curated narrative subset.

Each finding card also links to a **"Supporting Evidence & Analysis"** section at the bottom of
the page, which is the deliberate exception to the plain-language rule: exact experiment IDs,
trial counts, comparability classes (`exact` / `platform_specific` / `capacity_adjusted`),
unrounded figures, and the source pipeline's own methodology/limitation notes, quoted rather than
paraphrased. It exists so a technical reader (a researcher or reviewer) can verify
every rounded claim above against its exact source condition without leaving the page.

That section opens with three at-a-glance charts before the detail tables:
- a **coverage meter list** showing completed vs. planned test runs for every category that isn't
  yet 100% done (plus one summary row for the 12 categories that are),
- a **line chart** of scaling efficiency vs. chip count, one line per workload/scaling-type, and
- two small-multiple **scatter charts** (GPT-2 and DistilBERT) plotting throughput vs. memory per
  distributed-training strategy, with a ringed dot marking each workload's Pareto-frontier method.

All three are built with plain inline SVG (no chart library) and read their numbers from the same
figures quoted in the tables directly below them.

Every row in every "Supporting Evidence" table is also clickable (name, id cell, or anywhere in
the row) and opens a details drawer that slides in from the right, showing that experiment's full
condition (workload, strategy, precision, batch sizes, comparability class, status) and its
per-platform measured metrics (throughput, memory, latency, GPU utilization, power/energy,
AllReduce/NCCL, data-loading, as available), with `n` = repetition count. Clicking a row whose
source cell lists several experiment IDs (e.g. `E035, E036, E037`) opens one card per experiment.
An id suffixed `@h100`/`@l40s` filters the card to that platform only. An id with no completed
trial (shown as "(deferred)" in a table) still opens the drawer, with a note that it hasn't run
yet. Closes via the &times; button, clicking outside the drawer, or Escape; fully keyboard-operable
(tab to a row, Enter/Space to open).

The drawer's data lives in `experiment-details.json`, a static lookup keyed by experiment ID,
generated once from `results/processed/experiments.csv` (per-platform metric means) and
`results/processed/experiment_tracker.csv` (status/phase/completion date) &mdash; embedded directly
into `analysis.html` as the `EXPERIMENT_DETAILS` constant so the page still needs no server or
build step. It's kept alongside both pages for reference/regeneration but isn't fetched at
runtime. (Part 1's own, complete per-experiment dataset is embedded the same way in `index.html`,
and also kept alongside as `experiments-data.json`.)

## Refreshing current results

Run `make refresh-dashboard PYTHON=python` after pulling or collecting results.
This updates both JSON files, the embedded catalog/details, the serving-condition panel,
coverage counts, the studies (`scripts/build_dashboard_studies.py`), Part 4's
`recommendations-data.js` (`scripts/build_dashboard_recommendations.py`) and Part 5's
`diagnostics-data.js`/`diagnostics-index.js` (`scripts/build_dashboard_diagnostics.py`). `make refresh` also runs this step, so the
publication workflow refreshes the dashboard before its checks and build.
Use `make check-dashboard-data PYTHON=python` to detect stale generated content.

The updater retains the original E001–E293 narrative snapshot and adds subsequent
configured conditions plus latest collected cohorts per platform. It never pools
different config hashes or serving-runtime fingerprints. Platform statuses distinguish
complete from partial collection. New performance tables use trial means, display
throughput ranges, and report measured-region energy per generated output token.
Click source IDs in the analysis tables to inspect exact condition/platform details.

## Historical narrative sources

The figures embedded in `analysis.html` (Part 2) were computed from these files as of the date in
the page's snapshot line:

- `results/analysis/research_question_summary.csv` and `research_finding_summary.csv` (RQ1/RQ2 scaling & strategy)
- `results/analysis/precision_summary.csv` and `results/analysis/trial_summary.csv` (RQ3 precision, matched by experiment ID)
- `results/analysis/communication_summary.csv` and `data_movement_summary.csv` (RQ4)
- `results/analysis/hardware_summary.csv` (RQ6)
- `results/analysis/inference_summary.csv` (batching)
- `results/processed/experiment_tracker.csv` (overall coverage numbers, and the `status`/phase
  columns behind the coverage meter list &mdash; 217 of 238 planned tests complete as of the last
  check, 91%)
- `results/processed/experiments.csv`, specifically the `metric_nvidia_smi_power_draw_watts_measured_region`
  and `metric_nvidia_smi_energy_joules_measured_region` columns (RQ5, the "Power & energy" section) —
  averaged per condition (n=3) and normalized to energy-per-1,000-tokens/responses by hand, since no
  pre-built summary CSV exposes that normalized figure directly

To refresh after a new experiment wave, re-run `python -m hpc_ai_perf.cli refresh`, re-derive the
handful of headline numbers from the files above, and update the constants inside the
`<script>` block in `analysis.html` (search for the `ready()` function — each chart call has its
values inline). There's no templating step; it's a static snapshot by design.

To refresh the details-drawer data, re-derive `experiment-details.json` from
`results/processed/experiments.csv` + `experiment_tracker.csv` (per experiment ID: workload/mode/
strategy/precision/batch metadata from the first matching row, plus per-platform means of
throughput, memory, latency, GPU utilization, `metric_nvidia_smi_power_draw_watts_measured_region`,
`metric_nvidia_smi_energy_joules_measured_region`, AllReduce time, NCCL bandwidth, and data-loading/
transfer time where present and non-zero), then paste the new JSON in as the `EXPERIMENT_DETAILS`
constant near the top of the `<script>` block in `analysis.html`.

To refresh Part 1's catalog after a new experiment wave, re-run the same two source files
(`experiment_tracker.csv` + `experiments.csv`) through the generation step described in the
2026-09-28 changelog entry below, and re-embed the result as the `DATA` constant near the top of
 the `<script>` block in `index.html` (also updating `experiments-data.json` alongside it). Keep the
 `CAPACITY_HISTORY` overlay aligned with the matrix's measured `cuda_oom` deferrals and its
 `recovered_failures` entry; `dashboard/site.test.cjs` checks that alignment.

For the TinyLlama weak-scaling wave (E287–E293), run
`python3 scripts/update_dashboard_tinyllama_weak_scaling.py` after refreshing processed results.
Like the strategy-sweep script, it checks for three matching raw and processed completed trials per
condition, then synchronizes both catalog JSON files and their embedded copies; `--check` detects
stale data without changing files. The prose, tables and chart values in `analysis.html` are
still updated by hand.

For the four L40S hardware-energy anchors, run `python3 scripts/update_dashboard_energy_anchors.py`
after refreshing processed results. The script checks the raw evidence gate and trial provenance,
then synchronizes `experiments-data.json` and the embedded `DATA` in `index.html`. Use `--check`
to detect a stale catalog without changing files.

## Changelog

**2026-09-27** — Added a new "7B model (new)" section (`#lowbit`) plus matching
"Supporting Evidence" block (`#nerd-lowbit`), covering a 2026-09-26/27 evidence wave on
Qwen2.5-7B-Instruct (H100 only): serving speed/memory/quality across four number formats
(BF16/AWQ/GPTQ/NF4, E239-E246, E270-E273), long-context time-to-first-token (E247-E249), and
FSDP-vs-DeepSpeed-ZeRO-3 training throughput/memory at 2 and 4 GPUs (E250-E255). Also added two
KPI tiles to `#glance` and one sentence to the RQ1 (`#nerd-scaling`) limitation note about a new
capacity-adjusted probe (E256) that partially addresses the long-standing missing-E032 baseline
gap. 18 new entries were merged into `experiment-details.json` / `EXPERIMENT_DETAILS` (E239-E256),
bringing the total to 79.

Caveat carried into the page itself (see the "Still coming" card in `#lowbit`): this wave's
figures were read directly from raw trial JSON under `results/raw/h100/`, not from
`experiment_tracker.csv` / `experiments.csv`, because those processed files had not been
regenerated as of this update (`python -m hpc_ai_perf.cli refresh` needs a Python 3.11+
environment). The page-wide coverage KPI ("217 / 238") and the "Evidence coverage" meter list in
`#nerds` are therefore still pre-wave and do not yet count this batch of roughly three dozen new
completed tests. A third training-strategy arm (DDP, E261/E264/E266/E267) and the L40S side of
this same 7B model have no results yet either.

**2026-09-28** — Refreshed against the now-regenerated pipeline (`experiment_tracker.csv` /
`experiments.csv` were rebuilt 2026-09-27, resolving the Python-3.11 blocker noted above). Updated
the page-wide coverage KPI and "Evidence coverage" meter list from 217/238 to 250/276 (91%), broken
out by the current set of incomplete phases. Reworded the `#lowbit` "Still coming" card and the
`#nerd-lowbit` method note to drop the now-resolved pipeline-refresh caveat, while keeping the
still-real DDP-arm and L40S gaps. Added a new "Inference energy re-validation anchors" table to
`#nerd-power` covering three H100 DistilBERT FP16/BF16 conditions (E274-E276, completed
2026-09-26/27); merged their entries into `experiment-details.json` / `EXPERIMENT_DETAILS`
(now 82 entries) so their table rows open correctly in the details drawer instead of the "not in
the evidence set" fallback.

Investigated, but did **not** add: an apparent "H100 8-GPU scaling wave" surfaced by the pipeline
refresh (gpt2_small/distilbert/tinyllama at 8 GPUs in the refreshed `scaling_summary.csv`) turned
out on inspection to be **L40S** data (E216-E220), not H100 — the analysis pipeline groups by
platform, but a quick read of the summary rows alone doesn't show that. The H100-only
`#nerd-scaling` table was left as it was (still 1/2/4 GPUs only); the true H100 8-GPU wave and a
proper, clearly-labelled L40S comparison remain open items, not something to fold into an
H100-labelled table without a platform column.

**2026-09-28 (2)** — Added a finding-card to `#lowbit`, right after the existing FSDP-vs-ZeRO-3
speed finding, framing the same E252-E255 sharding data as a memory-capacity result: at 2 GPUs,
ZeRO-3's 77.44GB is within ~3GB of the H100's 80GB ceiling while FSDP's 62.11GB has real headroom.
This directly answers whether the 7B experiments contributed to the "does the model fit in memory"
line of inquiry — the pipeline's formal "Memory optimisation" phase never included this model (it's
GPT-2 Small/DistilBERT only, 25/31 completed), so this strategy comparison is the closest large-model
equivalent evidence, not a duplicate of it. Added a matching clarifying sentence to the
`#nerd-lowbit` methodology footnote for the same table.

**2026-09-29** — Added a new page, `experiments.html`, alongside the main report: a browsable catalog
of all 276 planned experiment conditions (not just the ~82 referenced in the main report's nerd-tables).
Built from `experiment_tracker.csv` (the full roster, including Configured/Deferred conditions with no
completed trial yet) enriched with per-trial results from `experiments.csv` (averaged across
repetitions, kept separate per platform).

Hierarchy: 10 research themes (Environment & Baselines, Scaling Efficiency, Distributed Strategy,
Precision & Quantization, Communication & Data Movement, Power & Energy, Hardware Comparison, Inference
Serving, Memory & Capacity, Large Model/Qwen2.5-7B) &rarr; 26 studies (the pipeline's own `phase` field,
unchanged) &rarr; one row-group per workload/model tested in that study. Each row-group shows two things
side by side: which parameters were held constant across every condition in it ("Held constant" chips)
and which were deliberately varied ("Varied" chips, plus matching table columns) &mdash; computed
automatically per group, not hand-curated, so it can't drift out of sync with the data.

Filters: theme, workload, platform, precision, strategy, status, mode, GPU count, plus free-text search;
filtering collapses/hides non-matching branches and auto-expands ones with matches. Clicking any row (or
a group's "Compare all" link) opens the same detail-drawer pattern as the main report, extended to show
every known parameter for that condition plus per-platform measured results (throughput, memory, energy,
latency, perplexity) where a trial has completed; Configured/Deferred conditions show their planned
parameters with an explicit "no completed trial yet" note instead of blank/misleading fields.

Linked from the main report's top nav ("Experiment Catalog") and from the Supporting Evidence section
intro. `experiments-data.json` is kept alongside as a plain data export of the same hierarchy (same
source the page embeds inline), for independent verification and reuse.

Verification: full-coverage stress test (every one of the 276 experiment cards and all 52 workload
row-groups rendered through the actual page JS in Node with zero exceptions), tag-balance and CSS
brace-balance counts, `node --check` on the extracted script, and manual reconciliation of theme/phase
totals against `experiment_tracker.csv` (276/276, matches exactly). Live-browser click-through was not
possible this session (the same local-server/browser-tool instability noted in earlier entries), so this
is static + full-data-coverage verification, not a visual walkthrough.

**2026-09-29 (2)** — Reordered the two pages so the evidence comes before the narrative, and did a
publication pass over both. Renamed files: the plain-English report (formerly `index.html`) is now
`analysis.html`; the Experiment Catalog (formerly `experiments.html`) is now `index.html`, so it's
what opens by default. Both pages now carry a matching "Part 1 / Part 2" pill pair at the top (the
current page highlighted) and a next/previous-part card at the bottom, so the reading order is
explicit and either page can be opened first without getting lost. Updated every in-page
cross-link and this README's own file references to match.

Also tidied up language that read like a work-in-progress lab notebook rather than a finished
document: the 7B-model section's kicker changed from the date-stamped "New evidence · 2026-09-26"
to "Question 8" (continuing the plain-English page's existing Question 1–7 numbering — this is a
reading-order label only, not a claim about the project's formal RQ1–RQ7 taxonomy, which the 7B
work sits across several of rather than owning a number of its own), its nav link dropped the
"(new)" suffix, and its Supporting Evidence heading dropped the "New evidence (2026-09-26/27)"
prefix (the dates still appear in that block's methodology paragraph, where they're provenance
rather than a headline). No figures, findings, or caveats were changed — this was navigation and
framing only.

**2026-09-30 (2)** — Added the TinyLlama weak-scaling wave (E287-E293) to both pages. `index.html`
gained two new clusters under Scaling Efficiency &rarr; Weak scaling: `tinyllama_l40s` (E290-E293,
completed, 1/2/4/8 chips) and `tinyllama_h100` (E287-E289, configured, the matched wave on the
primary chip, not yet run). Catalog totals moved from 286/264/12/10 (total/completed/configured/
deferred) to 293/268/15/10; `experiments-data.json` was regenerated alongside the embedded `DATA`
constant so the two stay identical, per this file's own regeneration note above. `analysis.html`
gained a new "New evidence" finding card under Question 1 (same-size-per-chip scaling reached only
33-40% efficiency on L40S at 4/8 chips, short of the 91-97% GPT-2/DistilBERT reached on H100) and a
matching `#nerd-tinyllama-weak-scaling` supporting-evidence block with its own chart, table, and
`EXPERIMENT_DETAILS` entries (E290-E293; now 96 entries) for the details drawer. Refreshed the
page-wide coverage KPI, the Supporting Evidence coverage caption, and the coverage meter list
(`chartCoverageMeters`) from the stale 250/276 they had been left at — the "Hardware energy
revalidation" category is now folded into "16 other" (completed by the earlier L40S-anchors update)
while "Weak scaling" (12/15) takes its place as a still-incomplete category.

Data quality note carried into the page itself: two of E291's three trials (2-GPU L40S) show
wall-clock inflation consistent with transient multi-tenant contention on the shared node, dragging
its reported efficiency down to 7% against 33-40% at 4 and 8 chips. The figures above use this
pipeline's standard unfiltered 3-trial mean (matching every other condition in these pages); the
caveat and an alternative single-trial reading (~60%) are in the nerd-block's limitation note, not
silently smoothed over. The matched H100 weak-scaling wave (E287-E289) is still required to tell
whether TinyLlama's original near-zero strong-scaling result was a batch-starvation artefact, per
the open question noted in the RQ1 nerd-block above it.

Investigated, but left out: the newer Qwen2.5-3B distributed-strategy/inference matrix (E294-E300,
blocked on an unresolved `model_revision` pin) and the Qwen2.5-7B BF16 TP-serving matrix
(E301-E304, configured, not yet run) have zero completed trials between them, so neither is
represented in the catalog yet, consistent with how every prior wave here was only added once real
trial data existed.

**2026-10-01** — Added the H100 TinyLlama weak-scaling results (E287-E289, three trials each,
research-node-a, completed 1 October) to both pages, using the newly regenerated pipeline
(`python -m hpc_ai_perf.cli refresh`). The new
`scripts/update_dashboard_tinyllama_weak_scaling.py` rebuilt the catalog entries, cluster totals and
`EXPERIMENT_DETAILS` (now 99 entries) from processed trials, and reproduced the existing L40S
E290-E293 entries byte-for-byte. Catalog totals moved from 268/15 to 271/12 (completed/configured),
and coverage figures from 268/293 (91%) to 271/293 (92%). "Weak scaling" (now 15/15) moved into the
"All 17 other categories" meter row.

Result: TinyLlama held 92.4% weak-scaling efficiency at 2 GPUs and 92.2% at 4 GPUs on H100, in
line with GPT-2 Small (97%) and DistilBERT (91-92%). `analysis.html` therefore rewrites the
Question 1 TinyLlama finding card. Before, the L40S data "muddies" the question; now, TinyLlama
scales on H100 and the L40S shortfall (33-40% at 4/8 GPUs) is platform-specific. The card also
adds TinyLlama to the Question 1 "scale the job up" chart and the RQ1 H100 table and line chart
(the existing TinyLlama strong-scaling line is now dashed to tell the two apart). The
`#nerd-tinyllama-weak-scaling` block becomes a two-platform table and line chart. The per-GPU
batch differs by platform (8 on H100, 2 on L40S), so the page states that the two lines are not a
controlled chip comparison. It also does not attribute the L40S shortfall to any specific cause,
and notes that H100 still has no 8-GPU point.

Not fixed here: `update_dashboard_energy_anchors.py --check` and
`update_dashboard_tinyllama_strategy.py --check` both already reported stale data before this
update, since each hard-codes its own `generated_at` date and catalog totals. They need
reconciling before they can serve as standing checks.

**2026-10-01 (2)** — Catalog tables now show what each condition changed *and* what was measured.
Before, a table listed only the experiment ID, the group's `varied` columns, and platform status.
Groups whose knobs were not in the catalog's column set therefore showed just two columns. Data
movement (E097-E112) was the clearest case: its pinned-memory, loader-worker and prefetch settings
never appeared. The DistilBERT inference-framework group (E153-E155) was another, because its
deferred rows had a blank framework.

- New `scripts/update_dashboard_catalog_context.py` syncs knobs from `configs/` into
  `experiments-data.json` and the embedded `DATA`. It adds `prefetch_factor`, fills the blank
  `framework` on 10 deferred conditions, and adds each config's `objective`, which the drawer
  shows. It also adds pinned memory, loader workers, prefetch factor, gradient accumulation and
  activation checkpointing to a group's `varied` set when they really differ. No measured value
  changes. `--check` verifies the data is in sync.
- Each table gains shaded result columns: the headline metric(s) for the study, per platform. The
  default is tok/s plus memory. Serving studies use tok/s plus p50 latency, energy studies use
  energy plus power, and long context uses p95 latency. Each value shows its change against the
  group's first completed condition in the same mode. Changes of 3% or more are coloured by
  direction: green is better, red is worse.
- A **Takeaway** line above each table summarises the headline metric per mode and platform.
  It says either "flat across N conditions (within x%)" or names the best condition, what it set
  and its margin over the weakest. Where conditions are matched, it adds the H100-vs-L40S ratio.
  Environment-validation smoke checks get no takeaway.

The automatic takeaway describes the numbers; it does not judge noise or causes. With n=3 trials,
differences under ~3% should be read as noise.

**2026-10-01 (3)** — Removed the separate "Platform status" column from tables that have result
columns, since it repeated what those columns imply. When a platform has no result, its first
result column now shows the original coloured status badge instead: Configured, Deferred, or OOM
(red, meaning CUDA OOM at the tested settings). Groups with no completed result at all keep a
status column, drawn with the same badges. The status key above the tree uses the badges too.

**2026-10-01 (4)** — Made the result columns easier to read. Each metric now has one header
(e.g. "Throughput (tok/s)") spanning per-platform sub-columns, instead of headers like
"Tok/s · H100". The % change against the reference condition appears only on the headline
metric; secondary metrics such as memory show plain values. A new "Results for: Both / H100 /
L40S" switch in the toolbar shows only one platform's columns and takeaway, halving the width.

**2026-10-08** — Added a dedicated scaling deep-dive section to `analysis.html` for the completed
L40S S1 synchronization-frequency wave (E386-E433, 144 successful trials). The plain-language
section separates parameter regimes where scaling works from those where it fails: at 8 GPUs,
accumulation 1 reaches 87.7% efficiency for GPT-2 Small, 78.6% for DistilBERT and 54.2% for
TinyLlama, while accumulation 8 reaches 96.9%, 95.2% and 87.4%. A matching Supporting Evidence
block adds the complete efficiency curves, communication fractions, memory peaks, exact source
conditions, and the fixed-global-batch-64 GPT-2 counterexample, where efficiency falls from 96.5%
at 2 GPUs to 82.2% at 8 GPUs as accumulation falls from 4 to 1.

E433 arrived after the checked-in derived deep-dive tables were generated, so its three raw trials
are incorporated explicitly and labelled in the page: mean throughput 92,872.79 tok/s and 87.392%
8-GPU efficiency against E430. The page also preserves the current scope limits: L40S only,
default DDP, unknown multi-GPU placement, and no S2-S8 or H100 deep-dive results yet.

The plain-language section also includes a study-lever table showing what each deep-dive study
changes, what it compares against, why the parameter could affect scaling, and whether evidence has
been collected. It explicitly separates the completed S1 synchronization/work-allocation results
from the still-pending S2-S8 levers.

## Current study aggregation

`make refresh-dashboard PYTHON=python3` now also runs
`scripts/build_dashboard_studies.py`. `make check-dashboard-data PYTHON=python3`
checks both the existing catalog/inference refresh and the generated studies.
The publication artifact includes `studies.html` and `studies-data.json`.

The generator adapts dashboard3's study structure and aggregation logic. It reads
`results/plot_data/` for cohort-aware evidence and `results/report_data/` for the
curated report aggregates. `make refresh-dashboard` now regenerates plot exports from verified raw evidence
before rebuilding the dashboard. The report CSVs remain inputs: the dashboard refresh does
not run the external dissertation R pipeline. Every study lists its input files,
comparison design, experiment IDs and limitations. Missing telemetry stays missing.

Run the focused checks with:

```bash
python3 -m pytest tests/test_dashboard_studies.py tests/test_dashboard_results.py tests/test_build_dashboard_site.py
node dashboard/site.test.cjs
```

## Part 3 validation — 2 November 2026

The detailed studies use 1,474 unique completed trials across 409 experiment IDs;
a trial supporting multiple studies counts once in the headline. All 270 unique
controlled effects have been independently reconciled with current trial data.
Student-t quantiles now use SciPy and retain fractional Welch degrees of freedom.
E404 → E589 on L40S is inconclusive (+5.10%, 95% CI −1.74% to +11.94%).
Report-based chart intervals and request-SLO goodput are refreshed from the
verified trial exports. Install dependencies with `python -m pip install -e ".[dev]"`
before running the generators. See `docs/dashboard3-data-audit.md` for scope and
reproduction details. Parts 4–5, the reorganised analysis and the cross-page links were developed
in the dashboard3 sandbox and promoted here; this directory is the publication artifact.

## Part 4 · Recommendations

`recommendations.html` asks for task, parameter-count band, GPU type and count, priority and (for
inference) prompt length and concurrency, and keeps the selection in the URL. It runs entirely in the
browser. `scripts/build_dashboard_recommendations.py` indexes every controlled contrast in
`studies-data.json` (and S7's real-text contrasts from `all_controlled_effects.csv`) with its platform,
model parameter count and GPU count; `recommendations-engine.js` grades evidence as direct, nearby,
other-platform or out of range, and never ranks out-of-range evidence. Statuses are worth testing,
mixed, trade-off, inconclusive / insufficient evidence, no measurable gain and avoid. Missing
confidence intervals are shown as unavailable, never as zero. A size band is not an architecture
match, and serving-load mismatches are always disclosed. `node dashboard/recommendations.test.cjs`
checks provenance, tiers, abstention, status rules and the Part 2 claims that render from this data.

## Part 5 · Diagnostics

`scripts/build_dashboard_diagnostics.py` joins each current performance trial to its raw record
(SHA-256 checked) and writes per-condition telemetry plus a small cross-link index. Health-check
thresholds are defined once in that script. Power is node power divided by GPU count (an average
per board); memory and temperature are per-board maxima. Real-text (S7) runs fail step-jitter and
trial-agreement checks by design and are labelled as expected. `node dashboard/diagnostics.test.cjs`
checks that no check passes without its measurements.

## Cross-page links

`links.js` and `diagnostics-index.js` are loaded by every page. Experiment IDs open
`diagnostics.html#open=E###@platform`; diagnostics state (filters, study, flagged-only, selected
check, open row) lives in the URL hash.
