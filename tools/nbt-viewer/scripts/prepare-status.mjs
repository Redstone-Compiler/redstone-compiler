// Data of the /status page (docs/formal_site_design.md §8).
//
// Inputs:
//   formal/site/claims.json        the catalog (schema formal-claims/2): sets, relations, intervals, assumptions
//   docs/spec_relations.json       optional, written by the Spec track; merged OVER the catalog
//   docs/fast_optimal_status.json  run values (tools/fast_opt_status/run.py) and its KNOWN optima
//
// Output: public/status/claims.json (merged catalog + computed weakest-link strength of every
// relation and endpoint) and a copy of fast_optimal_status.json.
//
// Checks (exit 1 listing every problem; Lean names are checked by `lake exe site-export`):
//   * ids unique; statuses known; relation endpoints are sets; catalog hyps resolve to a relation
//     (`<from>~<to>`) or an assumption; no dependency cycle;
//   * a hand label (`label`) is never stronger than the computed weakest link;
//   * every "rust" entry is a `*.rs` file that exists or a `fn <name>` in src/ or tests/;
//   * every "docs" entry names a file that exists, and its `§n.m` anchor is a numbered heading there;
//   * Φ intervals agree with fast_optimal_status.json: box, run values (static/geo), the best lower
//     and upper against run.py KNOWN (opt / lower_sat / upper) or the SAT-free run value.
import { copyFile, mkdir, readdir, readFile, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const repoRoot = join(process.cwd(), '..', '..');
const claimsPath = join(repoRoot, 'formal', 'site', 'claims.json');
// STATUS_SPEC overrides the path (for testing the merge without touching the Spec track's file)
const specPath = process.env.STATUS_SPEC ?? join(repoRoot, 'docs', 'spec_relations.json');
const statusPath = join(repoRoot, 'docs', 'fast_optimal_status.json');
const targetRoot = join(process.cwd(), 'public', 'status');

async function exists(p) {
  try { await stat(p); return true; } catch { return false; }
}

const catalog = JSON.parse(await readFile(claimsPath, 'utf8'));
const spec = (await exists(specPath)) ? JSON.parse(await readFile(specPath, 'utf8')) : null;
const status = (await exists(statusPath)) ? JSON.parse(await readFile(statusPath, 'utf8')) : null;
const problems = [];

// ------------------------------------------------------------------ statuses
const ORDER = ['proved', 'measured', 'argued', 'assumed', 'unknown', 'false'];
const rank = s => (ORDER.includes(s) ? ORDER.length - 1 - ORDER.indexOf(s) : -1);
const known = new Set(catalog.statuses.map(s => s.id));
for (const s of ORDER) if (!known.has(s)) problems.push(`catalog statuses: missing ${s}`);

// ------------------------------------------------------------------ merge docs/spec_relations.json
const relId = r => r.id ?? `${r.from}~${r.to}`;
const ivId = i => `${i.instance}.${i.mode}`;
const sets = catalog.sets.map(s => ({ ...s, source: 'catalog' }));
let relations = catalog.relations.map(r => ({ ...r, source: 'catalog' }));
let intervals = catalog.intervals.map(i => ({ ...i, source: 'catalog' }));
let specNote = 'no docs/spec_relations.json';
if (spec) {
  let nSet = 0, nRel = 0, nIv = 0;
  for (const s of spec.sets ?? []) {
    const old = sets.find(x => x.id === s.id);
    if (old) Object.assign(old, s, { role: old.role, source: 'spec' });
    else sets.push({ role: 'other', ...s, source: 'spec' });
    nSet++;
  }
  for (const r of spec.relations ?? []) {
    const id = relId(r);
    const merged = {
      id, from: r.from, to: r.to, kind: r.kind, status: r.status, title: r.title ?? `${r.from} ${r.kind} ${r.to}`,
      evidence: r.evidence ?? [], hyps: r.hyps ?? [], hypotheses: r.hypotheses ?? [], note: r.note ?? '',
      docs: r.docs ?? ['docs/spec_relations.md'], source: 'spec',
    };
    relations = relations.filter(x => x.id !== id).concat([merged]);
    nRel++;
  }
  for (const i of spec.intervals ?? []) {
    const id = ivId(i);
    const old = intervals.find(x => ivId(x) === id);
    const endpoint = (e, sfx) => e && ({
      id: `${id}.${sfx}`, title: e.title ?? 'Spec 트랙', docs: e.docs ?? ['docs/spec_relations.md'],
      ...e, evidence: e.evidence ?? [], hyps: e.hyps ?? [], source: 'spec',
    });
    const merged = {
      instance: i.instance, mode: i.mode, box: i.box ?? old?.box ?? '—', note: i.note ?? old?.note,
      lower: endpoint(i.lower, 'lo') ?? old?.lower, upper: endpoint(i.upper, 'up') ?? old?.upper,
      alts: old?.alts ?? [], source: 'spec',
    };
    intervals = intervals.filter(x => ivId(x) !== id).concat([merged]);
    nIv++;
  }
  specNote = `docs/spec_relations.json merged (${nSet} sets, ${nRel} relations, ${nIv} intervals)`;
}

// ------------------------------------------------------------------ ids and references
const setIds = new Set(sets.map(s => s.id));
const nodes = new Map(); // id -> {kind, obj}
const unique = (id, kind, obj) => {
  if (nodes.has(id)) problems.push(`duplicate id ${id} (${kind})`);
  nodes.set(id, { kind, obj });
};
for (const a of catalog.assumptions) {
  unique(a.id, 'assumption', a);
  if (!known.has(a.status)) problems.push(`assumption ${a.id}: unknown status ${a.status}`);
}
for (const r of relations) {
  r.id = relId(r);
  unique(r.id, 'relation', r);
  if (!setIds.has(r.from) || !setIds.has(r.to)) problems.push(`relation ${r.id}: unknown set`);
  if (!known.has(r.status)) problems.push(`relation ${r.id}: unknown status ${r.status}`);
}
const endpoints = [];
for (const iv of intervals) {
  for (const [key, sfx] of [['lower', 'lo'], ['upper', 'up']]) {
    const e = iv[key];
    if (!e) { problems.push(`interval ${ivId(iv)}: no ${key}`); continue; }
    e.id ??= `${ivId(iv)}.${sfx}`;
  }
  for (const e of [iv.lower, iv.upper, ...(iv.alts ?? [])].filter(Boolean)) {
    e.side = e.id.includes('.lo') ? 'lower' : 'upper';
    unique(e.id, 'endpoint', e);
    endpoints.push(e);
    if (!known.has(e.status)) problems.push(`endpoint ${e.id}: unknown status ${e.status}`);
  }
}
// hyps: catalog entries must resolve; spec entries may carry free text (kept, not a dependency)
for (const x of [...relations, ...endpoints]) {
  x.deps = [];
  x.hypText = [];
  for (const h of [...(x.hyps ?? []), ...(x.hypotheses ?? [])]) {
    if (nodes.has(h) && nodes.get(h).kind !== 'endpoint') x.deps.push(h);
    else if (x.source === 'spec') x.hypText.push(h);
    else problems.push(`${x.id}: hyp ${h} is not a relation or assumption id`);
  }
}

// ------------------------------------------------------------------ weakest link
const memo = new Map();
function strength(id, stack = []) {
  if (memo.has(id)) return memo.get(id);
  if (stack.includes(id)) { problems.push(`dependency cycle: ${[...stack, id].join(' → ')}`); return { status: 'unknown', chain: [id] }; }
  const { obj } = nodes.get(id);
  let best = { status: obj.value === null ? 'unknown' : obj.status, chain: [id] };
  for (const d of obj.deps ?? []) {
    const s = strength(d, [...stack, id]);
    if (rank(s.status) < rank(best.status)) best = { status: s.status, chain: [id, ...s.chain] };
  }
  memo.set(id, best);
  return best;
}
for (const [id, { obj }] of nodes) {
  const s = strength(id);
  obj.strength = s.status;
  obj.weakest = s.chain.slice(1); // path from this claim to the link that sets its strength
  if (obj.label !== undefined) {
    if (!known.has(obj.label)) problems.push(`${id}: unknown label ${obj.label}`);
    else if (rank(obj.label) > rank(s.status)) {
      problems.push(`${id}: hand label "${obj.label}" is stronger than the computed weakest link "${s.status}" (${s.chain.join(' → ')})`);
    }
  }
}

// The headline endpoint of each side: the best value (largest lower, smallest upper), ties broken
// by the stronger computed status. The other endpoints stay as `alts` (ticks on the number line).
for (const iv of intervals) {
  const all = [iv.lower, iv.upper, ...(iv.alts ?? [])].filter(Boolean);
  const pick = (side, better) => {
    const c = all.filter(e => e.side === side && e.value !== null && e.value !== undefined);
    if (!c.length) return iv[side];
    return c.reduce((a, b) => (better(b.value, a.value) || (b.value === a.value && rank(b.strength) > rank(a.strength)) ? b : a));
  };
  iv.lower = pick('lower', (x, y) => x > y);
  iv.upper = pick('upper', (x, y) => x < y);
  iv.alts = all.filter(e => e !== iv.lower && e !== iv.upper && e.value !== null && e.value !== undefined);
}

// ------------------------------------------------------------------ rust names and docs anchors
async function rsFiles(dir, out = []) {
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) await rsFiles(p, out);
    else if (e.name.endsWith('.rs')) out.push(p);
  }
  return out;
}
const rust = [];
const docs = [];
(function walk(v, owner) {
  if (Array.isArray(v)) { for (const x of v) walk(x, owner); return; }
  if (!v || typeof v !== 'object') return;
  const id = typeof v.id === 'string' ? v.id : owner;
  for (const [k, x] of Object.entries(v)) {
    if (k === 'rust' && Array.isArray(x)) for (const n of x) rust.push([n, id]);
    else if (k === 'docs' && Array.isArray(x)) for (const n of x) docs.push([n, id]);
    else walk(x, id);
  }
})({ sets, relations, intervals, assumptions: catalog.assumptions, observations: catalog.observations }, '(top)');

const sources = (await Promise.all([rsFiles(join(repoRoot, 'src')), rsFiles(join(repoRoot, 'tests'))])).flat();
const text = (await Promise.all(sources.map(p => readFile(p, 'utf8')))).join('\n');
for (const [n, id] of rust) {
  if (n.endsWith('.rs')) {
    if (!await exists(join(repoRoot, n))) problems.push(`rust file ${n} (${id}) does not exist`);
  } else if (!new RegExp(`fn ${n.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`).test(text)) {
    problems.push(`rust test ${n} (${id}): no \`fn ${n}\` in src/ or tests/`);
  }
}
const headingCache = new Map();
async function sections(path) {
  if (!headingCache.has(path)) {
    const nums = new Set();
    for (const line of (await readFile(join(repoRoot, path), 'utf8')).split('\n')) {
      const m = /^#{1,6}\s+(\d+(?:\.\d+)*)\.?(\s|$)/.exec(line);
      if (m) nums.add(m[1]);
    }
    headingCache.set(path, nums);
  }
  return headingCache.get(path);
}
let anchors = 0;
for (const [d, id] of docs) {
  const [path, sec] = d.split(' §');
  if (!await exists(join(repoRoot, path))) {
    // docs/spec_relations.md is written by the Spec track; until then a spec entry may cite it
    if (!(path === 'docs/spec_relations.md')) problems.push(`doc ${path} (${id}) does not exist`);
    continue;
  }
  if (sec !== undefined) {
    anchors++;
    if (!(await sections(path)).has(sec.trim())) problems.push(`doc ${d} (${id}): no heading numbered ${sec.trim()} in ${path}`);
  }
}

// ------------------------------------------------------------------ cross-check with fast_optimal_status.json
let crossNote = 'no fast_optimal_status.json';
if (status) {
  const modeOf = { default: 'phi-default', merged: 'phi-merged' };
  let checked = 0;
  for (const row of status.rows) {
    const id = `${row.case}.${modeOf[row.mode]}`;
    const iv = intervals.find(i => ivId(i) === id);
    if (!iv) { problems.push(`fast_optimal_status ${row.case}/${row.mode}: no catalog interval ${id}`); continue; }
    checked++;
    const all = [iv.lower, iv.upper, ...(iv.alts ?? [])].filter(e => e && e.value !== null && e.value !== undefined);
    const lows = all.filter(e => e.side === 'lower');
    const ups = all.filter(e => e.side === 'upper');
    const where = `${id} vs fast_optimal_status.json`;
    if ((iv.box ?? '—') !== row.box) problems.push(`${where}: box ${iv.box} ≠ ${row.box}`);
    for (const e of all.filter(e => e.run === 'static')) {
      if (e.value !== row.static) problems.push(`${where}: static endpoint ${e.id} = ${e.value}, run = ${row.static}`);
    }
    for (const e of all.filter(e => e.run === 'geo')) {
      const g = row.geo;
      if (!g) { problems.push(`${where}: geo endpoint ${e.id} but no geo run`); continue; }
      const v = g.exact ?? g.lower;
      if (e.value !== v || !!e.ge !== (g.exact === null)) {
        problems.push(`${where}: geo endpoint ${e.id} = ${e.ge ? '≥ ' : ''}${e.value}, run = ${g.exact === null ? '≥ ' : ''}${v}`);
      }
    }
    const bestLo = lows.length ? Math.max(...lows.map(e => e.value)) : null;
    const bestUp = ups.length ? Math.min(...ups.map(e => e.value)) : null;
    const knownLo = row.known_opt ?? row.known_lower_sat ?? null;
    const knownUp = row.known_opt ?? row.known_upper ?? null;
    if (knownLo !== null ? bestLo !== knownLo : bestLo !== row.lower) {
      problems.push(`${where}: best lower ${bestLo}, run.py KNOWN/run ${knownLo ?? row.lower}`);
    }
    if (bestUp !== knownUp) problems.push(`${where}: best upper ${bestUp}, run.py KNOWN ${knownUp}`);
  }
  crossNote = `${checked} Φ rows cross-checked with fast_optimal_status.json`;
}

if (problems.length) {
  console.error(`prepare-status: ${problems.length} problem(s)\n  ${problems.join('\n  ')}`);
  process.exit(1);
}

// ------------------------------------------------------------------ write
const strip = x => { const { deps, ...rest } = x; return { ...rest, deps }; };
const out = {
  schema: 'formal-status-view/1',
  generated: { catalog: 'formal/site/claims.json', spec: spec ? 'docs/spec_relations.json' : null },
  statuses: catalog.statuses,
  sets,
  relations: relations.map(strip),
  assumptions: catalog.assumptions,
  observations: catalog.observations ?? [],
  intervals: intervals.map(iv => ({
    ...iv, lower: strip(iv.lower), upper: strip(iv.upper), alts: (iv.alts ?? []).map(strip),
  })),
};
await mkdir(targetRoot, { recursive: true });
await writeFile(join(targetRoot, 'claims.json'), JSON.stringify(out));
if (status) await copyFile(statusPath, join(targetRoot, 'fast_optimal_status.json'));
const count = s => [...relations, ...endpoints].filter(x => x.strength === s).length;
console.log(`Prepared status data in ${targetRoot}: ${relations.length} relations, ${catalog.assumptions.length} assumptions, `
  + `${intervals.length} intervals (${endpoints.length} endpoints); strengths ${ORDER.map(s => `${s} ${count(s)}`).join(', ')}; `
  + `${rust.length} rust refs, ${docs.length} doc refs (${anchors} § anchors) checked; ${specNote}; ${crossNote}`);
