// `/status`: what the fast-optimality / Lean track has proved, what is only measured, argued
// or assumed, and how far each instance has got (docs/formal_site_design.md §8).
// Data, both copied into `public/status/` by `scripts/prepare-status.mjs`:
//   claims.json               hand-written catalog `formal/site/claims.json`
//                             (Lean names checked by `lake exe site-export`)
//   fast_optimal_status.json  the table of `tools/fast_opt_status/run.py`

import '../formal/style.css';
import './style.css';
import { graphHref, navTabs } from '../formal/nav';

// ---------------------------------------------------------------- types

type Label = 'proved' | 'checked' | 'measured' | 'argued' | 'assumed' | 'unclear';

interface Evidence { lean?: string[]; leanExt?: string[]; rust?: string[]; docs?: string[] }
interface ChainNode { id: string; layer: string; title: string; summary: string; docs?: string[] }
interface ChainEdge {
  id: string; from: string; to: string; label: Label; title: string; summary: string;
  evidence: Evidence; conditions: string[]; bridge?: boolean;
}
interface Assumption { id: string; label: Label; title: string; summary: string; checkedBy?: string; docs?: string[] }
interface InstEvidence {
  id: string; side: 'lower' | 'upper' | 'both'; value: number; ge?: boolean; kind: string; label: Label;
  title: string; lean?: string[]; rust?: string[]; docs?: string[]; depends: string[];
  statusRow?: 'static' | 'geo'; check?: string; size?: string; note?: string;
}
interface Instance {
  id: string; case: string; mode: string; box: string; status: 'closed' | 'gap' | 'no-upper';
  lower: number; lowerGe?: boolean; upper: number | null; satLower?: number; note?: string;
  evidence: InstEvidence[];
}
interface Claims {
  schema: string;
  labels: { id: Label; title: string; summary: string }[];
  layers: { id: string; title: string }[];
  nodes: ChainNode[];
  edges: ChainEdge[];
  observations: { id: string; title: string; summary: string; docs?: string[] }[];
  assumptions: Assumption[];
  instances: Instance[];
}
interface StatusRow {
  case: string; mode: string; box: string; known: string; lower: number; lower_ge: boolean;
  method: string; secs: number | null; gap: number | null; closed: boolean; static: number;
  geo: { exact: number | null; lower: number | null; secs: number | null; visits: number | null } | null;
}
interface StatusJson { schema?: string; meta: { when: string; host: string; commit: string; max_visits: string }; rows: StatusRow[] }

const REPO = 'https://github.com/Redstone-Compiler/redstone-compiler';
const RANK: Record<Label, number> = { proved: 5, checked: 4, measured: 3, argued: 2, assumed: 1, unclear: 0 };
const KIND_TEXT: Record<string, string> = {
  'lean-theorem': 'Lean theorem',
  'checked-certificate': 'theorem + checker run',
  'theorem+argued': 'theorem + argued enumeration',
  sat: 'SAT answer (trusted)',
  measured: 'measured layout',
};

// ---------------------------------------------------------------- helpers

function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {},
  ...children: (Node | string | null | undefined | false)[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') el.className = v;
    else el.setAttribute(k, v);
  }
  for (const c of children) if (c != null && c !== false) el.append(c);
  return el;
}

const SVG = 'http://www.w3.org/2000/svg';
function s<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {}): SVGElementTagNameMap[K] {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}

function esc(t: string): string {
  return t.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]!));
}

/** Catalog text: `code` spans only. */
function md(t: string): HTMLElement {
  const span = document.createElement('span');
  span.innerHTML = esc(t).replace(/`([^`]+)`/g, '<code>$1</code>');
  return span;
}

function labelBadge(l: Label, text?: string, href?: string, title?: string): HTMLElement {
  const attrs: Record<string, string> = { class: `badge lbl-${l}` };
  if (title) attrs.title = title;
  if (href) { attrs.href = href; return h('a', attrs, text ?? l); }
  return h('span', attrs, text ?? l);
}

function leanLink(name: string, ext = false): HTMLElement {
  const short = name.split('.').slice(-2).join('.');
  if (ext) return h('span', { class: 'lean-link ext', title: `${name} (outside RedstoneFormal)` }, short);
  return h('a', { class: 'lean-link', href: graphHref(name), title: `${name}: open in the dependency graph` }, short);
}

function docLink(ref: string): HTMLElement {
  const [path, sec] = ref.split(' §');
  const file = path.split('/').pop()!;
  return h('a', { class: 'doc-link', href: `${REPO}/blob/master/${path}`, target: '_blank', rel: 'noopener', title: ref },
    sec ? `${file} §${sec}` : file);
}

function rustRef(name: string): HTMLElement {
  if (name.endsWith('.rs')) {
    return h('a', { class: 'rust-ref', href: `${REPO}/blob/master/${name}`, target: '_blank', rel: 'noopener', title: name }, name.split('/').pop()!);
  }
  return h('span', { class: 'rust-ref', title: `Rust test ${name}` }, name);
}

function evidenceBlock(ev: Evidence): HTMLElement {
  const box = h('div', {});
  const group = (k: string, items: HTMLElement[]) => {
    if (items.length) box.append(h('div', { class: 'ev-group' }, h('div', { class: 'k' }, k), h('div', { class: 'ev-list' }, ...items)));
  };
  group('Lean', [...(ev.lean ?? []).map(n => leanLink(n)), ...(ev.leanExt ?? []).map(n => leanLink(n, true))]);
  group('Rust tests', (ev.rust ?? []).map(rustRef));
  group('Docs', (ev.docs ?? []).map(docLink));
  return box;
}

function fmtSecs(x: number | null | undefined): string {
  if (x == null) return '—';
  if (x < 0.001) return '<1 ms';
  if (x < 1) return `${Math.round(x * 1000)} ms`;
  return `${x.toFixed(1)} s`;
}

// ---------------------------------------------------------------- state

let C: Claims;
let S: StatusJson | null = null;
const assumptionById = new Map<string, Assumption>();
const nodeById = new Map<string, ChainNode>();
/** Every addressable claim id → element to scroll to (and, for edges, the SVG edge). */
const anchors = new Map<string, HTMLElement>();
let selectChain: (id: string | null) => void = () => {};

function restsOn(deps: string[]): HTMLElement | null {
  if (!deps.length) return null;
  const box = h('span', { class: 'rests' }, 'rests on ');
  for (const d of deps) {
    const a = assumptionById.get(d);
    box.append(labelBadge(a?.label ?? 'unclear', d, `#${d}`, a ? `${a.title} (${a.label})` : d), ' ');
  }
  return box;
}

// ---------------------------------------------------------------- header

function header(): HTMLElement {
  const themeBtn = h('button', { class: 'icon-btn', type: 'button', title: 'Toggle light/dark theme', 'aria-label': 'Toggle theme' }, '◐');
  themeBtn.onclick = () => {
    const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('formal-theme', next); } catch { /* private mode */ }
  };
  const chips = h('div', { class: 'chips' });
  const chip = (label: string, value: string, title: string) =>
    h('span', { class: 'chip', title }, h('span', { class: 'chip-label' }, label), h('span', { class: 'chip-value' }, value));
  if (C) {
    const closed = C.instances.filter(i => i.status === 'closed').length;
    chips.append(
      chip('EDGES', String(C.edges.length), 'Trust-chain edges'),
      chip('ASSUMPTIONS', String(C.assumptions.length), 'Entries of the trust base'),
      chip('CLOSED', `${closed}/${C.instances.length}`, 'Instance × mode rows whose lower and upper bounds meet'),
    );
    if (S) chips.append(chip('RUN', `${S.meta.commit} · ${S.meta.when.slice(0, 10)}`, `fast_optimal_status.json: ${S.meta.host}`));
  }
  return h('header', { class: 'topbar' },
    h('div', { class: 'top-left' }, h('span', { class: 'brand' }, 'λ'), navTabs('status'),
      h('nav', { class: 'crumbs' }, h('span', { class: 'crumb muted' }, 'redstone-compiler'), h('span', { class: 'sep' }, '/'),
        h('span', { class: 'crumb current' }, 'status'))),
    h('div', { class: 'top-right' }, chips, themeBtn));
}

// ---------------------------------------------------------------- trust-chain map

function chainSection(): HTMLElement {
  const layers = C.layers;
  const perLayer = layers.map(l => C.nodes.filter(n => n.layer === l.id));
  const colW = 158;
  const nodeW = 140;
  const nodeH = 38;
  const rowH = 112;
  const left = 118;
  const W = left + Math.max(...perLayer.map(r => r.length)) * colW + 10;
  const H = layers.length * rowH + 10;
  const pos = new Map<string, { x: number; y: number }>();
  const svg = s('svg', { class: 'chain-svg', viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Trust-chain map' });
  const defs = s('defs');
  for (const l of C.labels) {
    const m = s('marker', { id: `arrow-${l.id}`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' });
    const p = s('path', { d: 'M0,0 L10,5 L0,10 z', class: `lbl-${l.id}` });
    p.setAttribute('style', 'fill: var(--c)');
    m.append(p);
    defs.append(m);
  }
  svg.append(defs);
  layers.forEach((l, li) => {
    const y0 = 6 + li * rowH;
    svg.append(s('rect', { class: 'layer-band', x: 0, y: y0, width: W, height: rowH - 12, rx: 10 }));
    const lab = s('text', { class: 'layer-label', x: 10, y: y0 + rowH / 2 - 2 });
    lab.textContent = l.title;
    svg.append(lab);
    const row = perLayer[li];
    const span = (W - left) / Math.max(1, row.length);
    row.forEach((n, i) => pos.set(n.id, { x: left + span * (i + 0.5), y: y0 + (rowH - 12) / 2 }));
  });
  const edgeEls = new Map<string, SVGGElement>();
  const nodeEls = new Map<string, SVGGElement>();
  const edgeLayer = s('g');
  for (const e of C.edges) {
    const a = pos.get(e.from)!;
    const b = pos.get(e.to)!;
    let d: string;
    let mx: number;
    let my: number;
    if (Math.abs(a.y - b.y) < 1) {
      // same layer (pairwise bridge): arc above the row
      const lift = 40 + Math.abs(a.x - b.x) * 0.12;
      const y = a.y - nodeH / 2;
      d = `M${a.x},${y} C${a.x},${y - lift} ${b.x},${y - lift} ${b.x},${y}`;
      mx = (a.x + b.x) / 2; my = y - lift * 0.75;
    } else {
      const down = b.y > a.y;
      const y1 = a.y + (down ? nodeH / 2 : -nodeH / 2);
      const y2 = b.y + (down ? -nodeH / 2 : nodeH / 2);
      const c = (y2 - y1) * 0.45;
      d = `M${a.x},${y1} C${a.x},${y1 + c} ${b.x},${y2 - c} ${b.x},${y2}`;
      mx = (a.x + b.x) / 2; my = (y1 + y2) / 2;
    }
    const g = s('g', { class: `edge lbl-${e.label}${e.bridge ? ' bridge' : ''}`, 'data-id': e.id, tabindex: 0 });
    const vis = s('path', { class: 'vis', d, 'marker-end': `url(#arrow-${e.label})` });
    vis.setAttribute('style', 'stroke: var(--c)');
    const hit = s('path', { class: 'hit', d });
    const dot = s('circle', { cx: mx, cy: my, r: 4.5 });
    dot.setAttribute('style', 'fill: var(--c)');
    const title = s('title');
    title.textContent = `${e.title} — ${e.label}`;
    g.append(vis, hit, dot, title);
    g.addEventListener('click', ev => { ev.stopPropagation(); location.hash = e.id; });
    g.addEventListener('keydown', ev => { if ((ev as KeyboardEvent).key === 'Enter') location.hash = e.id; });
    edgeLayer.append(g);
    edgeEls.set(e.id, g);
  }
  svg.append(edgeLayer);
  for (const n of C.nodes) {
    const p = pos.get(n.id)!;
    const g = s('g', { class: 'node', 'data-id': n.id, tabindex: 0 });
    g.append(s('rect', { x: p.x - nodeW / 2, y: p.y - nodeH / 2, width: nodeW, height: nodeH }));
    // wrap the title onto two lines
    const words = n.title.split(' ');
    const lines: string[] = [''];
    for (const w of words) {
      const cur = lines[lines.length - 1];
      if ((cur + ' ' + w).trim().length > 21 && cur) lines.push(w);
      else lines[lines.length - 1] = (cur + ' ' + w).trim();
    }
    lines.slice(0, 2).forEach((ln, i, arr) => {
      const t = s('text', { x: p.x, y: p.y + 4 + (i - (arr.length - 1) / 2) * 13, 'text-anchor': 'middle' });
      t.textContent = ln;
      g.append(t);
    });
    const title = s('title');
    title.textContent = n.summary.replace(/`/g, '');
    g.append(title);
    g.addEventListener('click', ev => { ev.stopPropagation(); location.hash = `node-${n.id}`; });
    svg.append(g);
    nodeEls.set(n.id, g);
  }
  svg.addEventListener('click', () => { history.replaceState(null, '', location.pathname + location.search); selectChain(null); });

  const side = h('aside', { class: 'panel-box side-card' });
  const showDefault = () => {
    side.replaceChildren(
      h('h3', {}, 'Trust chain'),
      h('div', { class: 'sum muted' }, 'Each edge says how one layer is justified against another. Colour = the label its doc gives it; dashed = pairwise bridge between representations. Click an edge or a node.'),
      legend());
  };
  selectChain = (id: string | null) => {
    svg.classList.remove('dim');
    for (const g of [...edgeEls.values(), ...nodeEls.values()]) g.classList.remove('sel', 'on');
    if (!id) { showDefault(); return; }
    const e = C.edges.find(x => x.id === id);
    const nid = id.startsWith('node-') ? id.slice(5) : null;
    if (e) {
      svg.classList.add('dim');
      edgeEls.get(e.id)!.classList.add('sel', 'on');
      nodeEls.get(e.from)!.classList.add('on');
      nodeEls.get(e.to)!.classList.add('on');
      side.replaceChildren(edgeCard(e, true));
    } else if (nid && nodeById.has(nid)) {
      const n = nodeById.get(nid)!;
      svg.classList.add('dim');
      nodeEls.get(n.id)!.classList.add('sel', 'on');
      const touching = C.edges.filter(x => x.from === n.id || x.to === n.id);
      for (const x of touching) {
        edgeEls.get(x.id)!.classList.add('on');
        nodeEls.get(x.from)!.classList.add('on');
        nodeEls.get(x.to)!.classList.add('on');
      }
      const list = h('ul', { class: 'dep-list' });
      for (const x of touching) {
        list.append(h('li', {}, labelBadge(x.label), h('a', { class: 'ref', href: `#${x.id}` },
          `${x.from === n.id ? '→ ' + nodeById.get(x.to)!.title : '← ' + nodeById.get(x.from)!.title}: ${x.title}`)));
      }
      side.replaceChildren(h('h3', {}, n.title), h('div', { class: 'sum' }, md(n.summary)),
        h('div', { class: 'ev-group' }, h('div', { class: 'k' }, `Edges (${touching.length})`), list),
        evidenceBlock({ docs: n.docs }));
    } else showDefault();
  };
  showDefault();

  const obs = C.observations.map(o => h('div', { class: 'obs', id: o.id }, h('b', {}, o.title), ' — ', md(o.summary), ' ',
    ...(o.docs ?? []).map(docLink)));
  for (const o of obs) anchors.set(o.id, o);
  // Representation layer: which pairs are bridged, which reach S0/Φ directly.
  const reprs = C.nodes.filter(n => n.layer === 'repr');
  const bridges = C.edges.filter(e => e.bridge);
  const stat = h('div', { class: 'run-line' },
    `${reprs.length} representations · ${bridges.length} pairwise bridges · `,
    `${reprs.filter(r => C.edges.some(e => !e.bridge && e.from === r.id && (e.to === 's0' || e.to === 'phi-lean' || e.to === 'classnet'))).length} with their own soundness edge down to S0/Φ/ClassNet · shared IR: none`);

  const sec = h('section', { id: 'chain' },
    h('h2', {}, 'Trust-chain map ', h('span', { class: 'muted' }, 'physics → S0 → Φ → representations → checkers')),
    h('p', { class: 'lede' }, 'Every edge carries the label of the doc it comes from. A green edge is a Lean theorem, but it may still have conditions (shown as “rests on”) that are only measured, argued or assumed.'),
    h('div', { class: 'chain-wrap' }, h('div', { class: 'panel-box' }, svg, stat, ...obs), side));
  for (const e of C.edges) {
    anchors.set(e.id, sec);
  }
  for (const n of C.nodes) anchors.set(`node-${n.id}`, sec);
  return sec;
}

function legend(): HTMLElement {
  const box = h('div', { class: 'ev-group' }, h('div', { class: 'k' }, 'Labels'));
  for (const l of C.labels) box.append(h('div', { style: 'margin: 3px 0' }, labelBadge(l.id), ' ', h('span', { class: 'muted' }, l.summary)));
  return box;
}

function edgeCard(e: ChainEdge, withHead: boolean): HTMLElement {
  const from = nodeById.get(e.from)!;
  const to = nodeById.get(e.to)!;
  return h('div', {},
    withHead ? h('div', { class: 'run-line' }, `${from.title} → ${to.title}${e.bridge ? ' (bridge)' : ''}`) : null,
    h('h3', {}, labelBadge(e.label), ' ', e.title),
    h('div', { class: 'sum' }, md(e.summary)),
    restsOn(e.conditions),
    evidenceBlock(e.evidence),
    h('div', { class: 'run-line' }, `#${e.id}`));
}

function edgeList(): HTMLElement {
  const grid = h('div', { class: 'assume-grid' });
  for (const e of C.edges) {
    const card = h('div', { class: 'card', id: e.id }, edgeCard(e, true));
    grid.append(card);
    anchors.set(e.id, card);
  }
  const det = h('details', {}, h('summary', { class: 'muted', style: 'cursor: pointer; margin: 10px 0 6px' }, `All ${C.edges.length} edges with their evidence`), grid);
  return det;
}

// ---------------------------------------------------------------- instance table

function statusRow(inst: Instance): StatusRow | undefined {
  return S?.rows.find(r => r.case === inst.case && r.mode === inst.mode);
}

function bar(inst: Instance): HTMLElement {
  const vals = [inst.lower, inst.upper ?? inst.lower, inst.satLower ?? inst.lower];
  const lo = Math.max(0, Math.min(...vals) - 3);
  const hi = Math.max(...vals) + (inst.upper == null ? 6 : 3);
  const x = (v: number) => `${((v - lo) / (hi - lo)) * 100}%`;
  const el = h('div', { class: 'bar', title: barTitle(inst) }, h('div', { class: 'axis' }));
  if (inst.upper == null) {
    const sp = h('div', { class: 'span open' });
    sp.style.left = x(inst.lower); sp.style.right = '0';
    el.append(sp);
  } else {
    const sp = h('div', { class: `span ${inst.status === 'closed' ? 'closed' : 'gap'}` });
    sp.style.left = x(inst.lower);
    sp.style.width = `max(4px, ${((inst.upper - inst.lower) / (hi - lo)) * 100}%)`;
    if (inst.status === 'closed') sp.style.transform = 'translateX(-2px)';
    el.append(sp);
  }
  const tick = (v: number, cls: string, text: string, top = false) => {
    const t = h('div', { class: `tick ${cls}` }); t.style.left = x(v);
    const l = h('div', { class: `lab ${top ? 'top' : ''} ${cls}` }, text); l.style.left = x(v);
    el.append(t, l);
  };
  tick(inst.lower, 'lo', `${inst.lowerGe ? '≥' : ''}${inst.lower}`);
  if (inst.upper != null && inst.upper !== inst.lower) tick(inst.upper, 'up', String(inst.upper));
  if (inst.satLower != null && inst.satLower !== inst.lower) tick(inst.satLower, 'sat', `SAT ${inst.satLower}`, true);
  return el;
}

function barTitle(inst: Instance): string {
  const u = inst.upper == null ? 'no upper bound' : `upper ${inst.upper}`;
  const sat = inst.satLower != null ? `; with trusted SAT the lower bound is ${inst.satLower}` : '';
  return `SAT-free lower ${inst.lowerGe ? '≥ ' : ''}${inst.lower}, ${u}${sat}`;
}

function evItem(ev: InstEvidence, row?: StatusRow): HTMLElement {
  const meta: string[] = [];
  if (ev.statusRow && row) {
    if (ev.statusRow === 'geo' && row.geo) meta.push(`run: geo ${row.geo.exact ?? '≥ ' + row.geo.lower} in ${fmtSecs(row.geo.secs)}`);
    if (ev.statusRow === 'static') meta.push(`run: static ${row.static}`);
  }
  if (ev.check) meta.push(`check ${ev.check}`);
  if (ev.size) meta.push(ev.size);
  const item = h('div', { class: 'ev-item', id: ev.id },
    h('span', { class: 'v' }, `${ev.ge ? '≥' : ''}${ev.value}`),
    labelBadge(ev.label, ev.label, undefined, `Label of the cited doc; kind: ${KIND_TEXT[ev.kind] ?? ev.kind}`),
    h('span', { class: 'badge', title: 'Evidence kind' }, KIND_TEXT[ev.kind] ?? ev.kind),
    h('span', { class: 't' }, md(ev.title)),
    meta.length ? h('span', { class: 'meta' }, `· ${meta.join(' · ')}`) : null,
    restsOn(ev.depends),
    ev.note ? h('span', { class: 'rests' }, md(ev.note)) : null);
  const nl = ev.lean?.length ?? 0;
  const nd = ev.docs?.length ?? 0;
  const nr = ev.rust?.length ?? 0;
  if (nl + nd + nr) {
    const parts = [nl && `${nl} Lean`, nr && `${nr} Rust`, nd && `${nd} doc${nd > 1 ? 's' : ''}`].filter(Boolean).join(' · ');
    item.append(h('details', { class: 'ev-src' }, h('summary', {}, parts),
      h('div', { class: 'ev-list' }, ...(ev.lean ?? []).map(n => leanLink(n)), ...(ev.rust ?? []).map(rustRef), ...(ev.docs ?? []).map(docLink))));
  }
  anchors.set(ev.id, item);
  return item;
}

function instanceSection(): HTMLElement {
  const tbody = h('tbody', {});
  let prevCase = '';
  for (const inst of C.instances) {
    const row = statusRow(inst);
    const lowers = inst.evidence.filter(e => e.side === 'lower' || e.side === 'both');
    const uppers = inst.evidence.filter(e => e.side === 'upper' || e.side === 'both');
    const pill = inst.status === 'closed' ? 'closed' : inst.status === 'gap' ? `gap ${(inst.upper ?? 0) - inst.lower}` : 'no upper bound';
    const tr = h('tr', { id: inst.id, class: inst.case !== prevCase ? 'group-start' : '' },
      h('td', { class: 'inst' }, inst.case !== prevCase ? inst.case : ''),
      h('td', { class: 'num' }, inst.mode),
      h('td', { class: 'num' }, inst.box),
      h('td', {}, bar(inst), row ? h('div', { class: 'run-line', title: `fast_optimal_status.json: ${row.method}` },
        `SAT-free run: ${row.lower_ge ? '≥ ' : ''}${row.lower} · ${fmtSecs(row.secs)}`) : null),
      h('td', {}, ...lowers.map(e => evItem(e, row))),
      h('td', {}, ...uppers.map(e => evItem(e, row)), uppers.length ? null : h('span', { class: 'muted' }, '—')),
      h('td', {}, h('span', { class: `status-pill ${inst.status}` }, pill), inst.note ? h('div', { class: 'rests', style: 'margin-top: 5px; max-width: 220px' }, md(inst.note)) : null));
    anchors.set(inst.id, tr);
    tbody.append(tr);
    prevCase = inst.case;
  }
  const runNote = S
    ? `Run columns come from docs/fast_optimal_status.json (${S.meta.when}, commit ${S.meta.commit}, ${S.meta.host}, geo visit cap ${S.meta.max_visits}).`
    : 'docs/fast_optimal_status.json was not found: run columns are empty.';
  return h('section', { id: 'instances' },
    h('h2', {}, 'Instances ', h('span', { class: 'muted' }, 'instance × Φ mode')),
    h('p', { class: 'lede' }, 'The bar spans the SAT-free lower bound and the best known upper bound; a dotted red tick is a lower bound that needs a trusted SAT answer. Each evidence line shows the label its doc gives, its kind, its Lean theorems (click to open the graph) and what it rests on. ', runNote),
    h('div', { class: 'panel-box tbl-wrap' }, h('table', { class: 'st' },
      h('thead', {}, h('tr', {}, ...['Instance', 'Φ', 'Box', '[lower, upper]', 'Lower bound evidence', 'Upper bound evidence', 'Status'].map(t => h('th', {}, t)))),
      tbody)));
}

// ---------------------------------------------------------------- trust base

interface Dependent { id: string; title: string; label: Label; deps: string[]; where: string; edge: boolean }

function dependents(): Dependent[] {
  const out: Dependent[] = [];
  for (const e of C.edges) out.push({ id: e.id, title: e.title, label: e.label, deps: e.conditions, where: 'edge', edge: true });
  for (const i of C.instances) {
    for (const ev of i.evidence) {
      out.push({ id: ev.id, title: `${i.case} / ${i.mode}: ${ev.side} ${ev.ge ? '≥ ' : ''}${ev.value} — ${ev.title}`, label: ev.label, deps: ev.depends, where: 'instance', edge: false });
    }
  }
  return out;
}

function trustSection(): HTMLElement {
  const deps = dependents();
  const grid = h('div', { class: 'assume-grid' });
  const sorted = [...C.assumptions].sort((a, b) => RANK[a.label] - RANK[b.label]);
  for (const a of sorted) {
    const users = deps.filter(d => d.deps.includes(a.id));
    const list = h('ul', { class: 'dep-list' });
    let unlocked = 0;
    for (const u of users) {
      const rest = u.deps.filter(x => x !== a.id);
      // Discharging `a` makes `u` proved when nothing else is left and `u` itself is a theorem
      // (or an edge whose only gap was `a`).
      const unlock = rest.length === 0 && (u.label === 'proved' || (u.edge && u.label === a.label));
      if (unlock) unlocked++;
      list.append(h('li', {}, labelBadge(u.label), h('a', { class: 'ref', href: `#${u.id}` }, md(u.title)),
        unlock ? h('span', { class: 'unlock' }, '→ proved if discharged') : rest.length ? h('span', { class: 'rests' }, `also rests on ${rest.join(', ')}`) : null));
    }
    const card = h('div', { class: 'card', id: a.id },
      h('h3', {}, labelBadge(a.label), h('span', {}, a.title), h('span', { class: 'aid' }, a.id)),
      h('div', { class: 'sum' }, md(a.summary)),
      a.checkedBy ? h('div', { class: 'checked' }, 'Checked by: ', md(a.checkedBy)) : null,
      h('div', { class: 'ev-list' }, ...(a.docs ?? []).map(docLink)),
      h('div', { class: 'ev-group' }, h('div', { class: 'k' }, `Depends on it: ${users.length} results · ${unlocked} would become proved`), list));
    anchors.set(a.id, card);
    grid.append(card);
  }
  return h('section', { id: 'trust-base' },
    h('h2', {}, 'Trust base ', h('span', { class: 'muted' }, `${C.assumptions.length} remaining assumptions, weakest first`)),
    h('p', { class: 'lede' }, 'Every assumption, argument or measurement that a result still rests on, with the reverse index: the edges and instance results that depend on it, and which of them would become proved if it were discharged.'),
    grid);
}

// ---------------------------------------------------------------- deep links

function readHash(smooth = true) {
  const id = decodeURIComponent(location.hash.slice(1));
  if (C.edges.some(e => e.id === id) || id.startsWith('node-')) selectChain(id);
  else selectChain(null);
  if (!id) return;
  const el = id.startsWith('node-') || C.edges.some(e => e.id === id) ? document.getElementById('chain') : anchors.get(id) ?? document.getElementById(id);
  if (!el) return;
  el.scrollIntoView({ block: 'start', behavior: smooth ? 'smooth' : 'auto' });
  const target = anchors.get(id) && !C.edges.some(e => e.id === id) ? anchors.get(id)! : null;
  if (target) {
    target.querySelector('details.ev-src')?.setAttribute('open', '');
    target.classList.remove('flash');
    void target.offsetWidth;
    target.classList.add('flash');
  }
}

// ---------------------------------------------------------------- boot

async function boot() {
  const app = document.getElementById('app')!;
  const base = import.meta.env.BASE_URL;
  try {
    const res = await fetch(`${base}status/claims.json`);
    if (!res.ok) throw new Error(String(res.status));
    C = await res.json() as Claims;
  } catch (err) {
    app.append(header(), h('div', { class: 'empty-note' },
      `No data (status/claims.json: ${String(err)}). Run: cd tools/nbt-viewer && node scripts/prepare-status.mjs`));
    return;
  }
  try {
    const res = await fetch(`${base}status/fast_optimal_status.json`);
    if (res.ok) S = await res.json() as StatusJson;
  } catch { /* optional */ }
  for (const a of C.assumptions) assumptionById.set(a.id, a);
  for (const n of C.nodes) nodeById.set(n.id, n);
  const page = h('main', { class: 'page' },
    h('p', { class: 'lede', style: 'margin-top: 6px' },
      'What the fast-optimality track has proved in Lean, what is only measured, argued or assumed, and how far each instance has got. Generated from ',
      h('code', {}, 'formal/site/claims.json'), ' (every Lean name checked by ', h('code', {}, 'lake exe site-export'), ') and ',
      h('code', {}, 'docs/fast_optimal_status.json'), '.'),
    h('div', { class: 'legend-row' }, ...C.labels.map(l => h('span', {}, labelBadge(l.id), l.summary))),
    chainSection(),
    edgeList(),
    instanceSection(),
    trustSection());
  app.append(header(), page);
  if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
  // Once after the first layout, once more after late reflow (fonts), without animation.
  requestAnimationFrame(() => readHash(false));
  setTimeout(() => readHash(false), 300);
  window.addEventListener('hashchange', () => readHash());
}

void boot();
