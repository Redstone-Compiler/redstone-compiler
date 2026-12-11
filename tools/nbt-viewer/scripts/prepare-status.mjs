// Data of the /status page (docs/formal_site_design.md §8): copies the claims catalog and
// the fast-optimality status table into public/status/, and checks the parts of the
// catalog that `lake exe site-export` does not (Lean names are checked there):
//   * every "rust" entry is a file that exists (`*.rs`) or a `fn <name>` in src/ or tests/;
//   * every "docs" entry names a file that exists;
//   * edge endpoints, conditions and evidence dependencies refer to catalog ids.
// Exits 1 on the first kind of problem, listing all of them.
import { copyFile, mkdir, readdir, readFile, stat } from 'node:fs/promises';
import { join } from 'node:path';

const repoRoot = join(process.cwd(), '..', '..');
const claimsPath = join(repoRoot, 'formal', 'site', 'claims.json');
const statusPath = join(repoRoot, 'docs', 'fast_optimal_status.json');
const targetRoot = join(process.cwd(), 'public', 'status');

const claims = JSON.parse(await readFile(claimsPath, 'utf8'));
const problems = [];

async function exists(p) {
  try { await stat(p); return true; } catch { return false; }
}

async function rsFiles(dir, out = []) {
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) await rsFiles(p, out);
    else if (e.name.endsWith('.rs')) out.push(p);
  }
  return out;
}

// Collect "rust" and "docs" strings with the id of the object that cites them.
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
})(claims, '(top)');

const sources = (await Promise.all([rsFiles(join(repoRoot, 'src')), rsFiles(join(repoRoot, 'tests'))].map(p => p)))
  .flat();
const text = (await Promise.all(sources.map(p => readFile(p, 'utf8')))).join('\n');
for (const [n, id] of rust) {
  if (n.endsWith('.rs')) {
    if (!await exists(join(repoRoot, n))) problems.push(`rust file ${n} (${id}) does not exist`);
  } else if (!new RegExp(`fn ${n.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`).test(text)) {
    problems.push(`rust test ${n} (${id}): no \`fn ${n}\` in src/ or tests/`);
  }
}
for (const [d, id] of docs) {
  const path = d.split(' §')[0];
  if (!await exists(join(repoRoot, path))) problems.push(`doc ${path} (${id}) does not exist`);
}

const nodes = new Set(claims.nodes.map(n => n.id));
const layers = new Set(claims.layers.map(l => l.id));
const labels = new Set(claims.labels.map(l => l.id));
const assumptions = new Set(claims.assumptions.map(a => a.id));
const ids = new Set();
const unique = (id, what) => { if (ids.has(id)) problems.push(`duplicate id ${id} (${what})`); ids.add(id); };
for (const n of claims.nodes) { unique(`node-${n.id}`, 'node'); if (!layers.has(n.layer)) problems.push(`node ${n.id}: unknown layer ${n.layer}`); }
for (const a of claims.assumptions) { unique(a.id, 'assumption'); if (!labels.has(a.label)) problems.push(`assumption ${a.id}: unknown label ${a.label}`); }
for (const e of claims.edges) {
  unique(e.id, 'edge');
  if (!nodes.has(e.from) || !nodes.has(e.to)) problems.push(`edge ${e.id}: unknown endpoint`);
  if (!labels.has(e.label)) problems.push(`edge ${e.id}: unknown label ${e.label}`);
  for (const c of e.conditions) if (!assumptions.has(c)) problems.push(`edge ${e.id}: unknown assumption ${c}`);
}
for (const i of claims.instances) {
  unique(i.id, 'instance');
  for (const ev of i.evidence) {
    unique(ev.id, 'evidence');
    if (!labels.has(ev.label)) problems.push(`evidence ${ev.id}: unknown label ${ev.label}`);
    for (const c of ev.depends) if (!assumptions.has(c)) problems.push(`evidence ${ev.id}: unknown assumption ${c}`);
  }
}

if (problems.length) {
  console.error(`prepare-status: ${claimsPath}: ${problems.length} problem(s)\n  ${problems.join('\n  ')}`);
  process.exit(1);
}

await mkdir(targetRoot, { recursive: true });
await copyFile(claimsPath, join(targetRoot, 'claims.json'));
let statusNote = 'no fast_optimal_status.json';
if (await exists(statusPath)) {
  await copyFile(statusPath, join(targetRoot, 'fast_optimal_status.json'));
  statusNote = 'fast_optimal_status.json';
}
console.log(`Prepared status data in ${targetRoot}: claims.json (${claims.edges.length} edges, ${claims.assumptions.length} assumptions, ${claims.instances.length} instances; ${rust.length} rust refs, ${docs.length} doc refs checked), ${statusNote}`);
