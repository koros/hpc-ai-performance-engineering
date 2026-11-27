// node dashboard/site.nav.test.cjs — site structure: shared navigation, home page, old-link compatibility.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const root = __dirname;
const read = (name) => fs.readFileSync(path.join(root, name), "utf8");
const NAV = [
  ["index.html", "Home"], ["concepts.html", "How it works"], ["analysis.html", "Findings"], ["studies.html", "Studies"],
  ["recommendations.html", "Recommendations"], ["diagnostics.html", "Diagnostics"], ["catalog.html", "Catalog"],
];
const pages = NAV.map(([file]) => file).filter((file) => fs.existsSync(path.join(root, file)));
assert.ok(pages.includes("index.html") && pages.includes("catalog.html"), "home and catalog pages exist");

for (const page of pages) {
  const html = read(page);
  const nav = html.match(/<nav class="part-nav" aria-label="Site sections">([\s\S]*?)<\/nav>/);
  assert.ok(nav, `${page}: shared site nav`);
  const links = [...nav[1].matchAll(/<a class="part-pill( active)?" href="([^"]+)"[^>]*>([^<]+)<\/a>/g)];
  assert.deepEqual(links.map((m) => [m[2], m[3]]), NAV, `${page}: same nav items in the same order`);
  const active = links.filter((m) => m[1]);
  assert.equal(active.length, 1, `${page}: exactly one active nav item`);
  assert.equal(active[0][2], page, `${page}: active nav item is the page itself`);
  assert.ok(!/\bParts? [1-5]\b/.test(html.replace(/var (DATA|EXPERIMENT_DETAILS|STUDIES) = .*\n/g, "")), `${page}: no "Part N" labels left`);
}

// The catalog moved from index.html: old deep links (dissertation PDF, shared URLs) must still land on it.
const home = read("index.html");
assert.match(home, /if \(\/\[\?&\]q=\/\.test\(location\.search\)\) location\.replace\("catalog\.html" \+ location\.search \+ location\.hash\);/);
assert.match(read("links.js"), /catalog: eid => `catalog\.html\?q=/);

// Home numbers come from the generated summary, which must agree with the catalog it was built from.
const summary = require("./site-summary.js");
const catalog = JSON.parse(read("experiments-data.json"));
for (const key of ["total", "completed", "configured", "deferred"]) assert.equal(summary.conditions[key], catalog.meta[key], key);
assert.equal(summary.themes.length, catalog.themes.length);
assert.ok(summary.models.length >= 4 && summary.nccl.length >= 4);

// Every in-site anchor a page or script links to must exist (studies anchors are study ids, built at runtime).
const studyIds = new Set(JSON.parse(read("studies-data.json")).studies.map((x) => x.id));
const idsIn = (file) => new Set([...read(file).matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
const targets = { "concepts.html": idsIn("concepts.html"), "analysis.html": idsIn("analysis.html") };
let checked = 0;
for (const file of ["index.html", "concepts.html", "analysis.html", "studies.html", "recommendations.html", "diagnostics.html", "home.js", "concepts.js", "serving-layouts.js", "real-text.js"]) {
  for (const [, page, anchor] of read(file).matchAll(/href="(concepts\.html|analysis\.html|studies\.html)#([\w-]+)"/g)) {
    const ok = page === "studies.html" ? studyIds.has(anchor) : targets[page].has(anchor);
    assert.ok(ok, `${file} links to missing ${page}#${anchor}`);
    checked++;
  }
}
assert.ok(checked > 40, `expected many cross-page anchors, found ${checked}`);

console.log(`Site structure (${checked} cross-page anchors): shared nav on ${pages.length} pages, home summary and old catalog links passed.`);
