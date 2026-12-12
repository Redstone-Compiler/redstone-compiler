// `/formal`: the dependency graph of every theorem and definition in the Lean
// formalization (formal/), with details, search, filters and an ego view.
// Data: `formal.json` from `lake exe site-export` (docs/formal_site_design.md).

import './style.css';
import {
  buildGraph, CATEGORIES, KIND_TAG, kindGroup, moduleShort, reach, shortName,
  type CatalogItem, type Decl, type Edge, type FormalData, type Graph, type KindGroup,
} from './data';
import { highlightLean } from './lean';
import { navTabs, statusHref } from './nav';
import { egoLayout, globalLayout, loadViz, type EgoLayout, type GlobalLayout } from './layout';

// ---------------------------------------------------------------- helpers

function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {},
  ...children: (Node | string | null | undefined)[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') el.className = v;
    else el.setAttribute(k, v);
  }
  for (const c of children) if (c != null) el.append(c);
  return el;
}

function esc(s: string): string {
  return s.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]!));
}

/** Inline Markdown (code spans) for one-line catalog text. */
function inlineMd(src: string): HTMLElement {
  const span = document.createElement('span');
  span.innerHTML = esc(src).replace(/`([^`]+)`/g, '<code>$1</code>');
  return span;
}

/** Small Markdown subset for docstrings: headings, lists, code spans/blocks, bold, italics. */
function markdown(src: string): string {
  const lines = src.split('\n');
  let html = '';
  let para: string[] = [];
  let list: string[] | null = null;
  let code: string[] | null = null;
  const inline = (s: string) => esc(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, '$1<em>$2</em>');
  const flush = () => {
    if (para.length) { html += `<p>${inline(para.join(' '))}</p>`; para = []; }
    if (list) { html += `<ul>${list.map(i => `<li>${inline(i)}</li>`).join('')}</ul>`; list = null; }
  };
  for (const line of lines) {
    if (code) {
      if (line.trim().startsWith('```')) { html += `<pre>${esc(code.join('\n'))}</pre>`; code = null; }
      else code.push(line);
      continue;
    }
    if (line.trim().startsWith('```')) { flush(); code = []; continue; }
    const hm = /^(#{1,4})\s+(.*)$/.exec(line);
    if (hm) { flush(); html += `<h4>${inline(hm[2])}</h4>`; continue; }
    const lm = /^\s*[*-]\s+(.*)$/.exec(line);
    if (lm) { if (para.length) { const l: string[] | null = list; list = null; flush(); list = l; } (list ??= []).push(lm[1]); continue; }
    if (!line.trim()) { flush(); continue; }
    if (list && /^\s+/.test(line)) { list[list.length - 1] += ' ' + line.trim(); continue; }
    if (list) { const l: string[] = list; list = null; html += `<ul>${l.map(i => `<li>${inline(i)}</li>`).join('')}</ul>`; }
    para.push(line.trim());
  }
  if (code) html += `<pre>${esc((code as string[]).join('\n'))}</pre>`;
  flush();
  return html;
}

function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// ---------------------------------------------------------------- state

type Mode = 'global' | 'ego';

interface State {
  mode: Mode;
  selected: number | null;
  hover: number | null;
  egoUp: number;
  egoDown: number;
  egoHubs: boolean;
  kinds: Set<KindGroup>;
  categories: Set<string>;
  hiddenModules: Set<number>;
  edgeStatement: boolean;
  edgeProof: boolean;
  colorBy: 'module' | 'category';
  drawer: boolean;
  showSource: boolean;
}

const state: State = {
  mode: 'global', selected: null, hover: null, egoUp: 2, egoDown: 1, egoHubs: false,
  kinds: new Set(['theorem', 'def', 'type', 'instance']),
  categories: new Set(CATEGORIES.map(c => c.id)),
  hiddenModules: new Set(), edgeStatement: true, edgeProof: true,
  colorBy: 'module', drawer: false, showSource: true,
};

let G: Graph;
let L: GlobalLayout;
let ego: EgoLayout | null = null;
let egoNodes = new Set<number>();
let egoDist = new Map<number, number>();
let egoEdges: Edge[] = [];
/** The node whose neighbourhood the ego view shows. Selection is separate: a single click
 *  in the ego view only selects, a double click re-centres the view on the node. */
let egoCenter: number | null = null;
/** Bumped by every ego request and by leaving the ego view, so a stale layout is dropped. */
let egoRequest = 0;

// Current (animated) positions and per-node visibility.
let px: Float64Array;
let py: Float64Array;
let visible: Uint8Array;

// ---------------------------------------------------------------- DOM skeleton

const app = document.getElementById('app')!;
const els = {
  crumbs: h('nav', { class: 'crumbs' }),
  searchBtn: h('button', { class: 'search-trigger', type: 'button' }),
  chips: h('div', { class: 'chips' }),
  rail: h('aside', { class: 'rail panel' }),
  stage: h('section', { class: 'stage panel' }),
  canvas: h('canvas', { class: 'graph' }),
  segments: h('div', { class: 'segments' }),
  stageTools: h('div', { class: 'stage-tools' }),
  legend: h('div', { class: 'legend' }),
  tooltip: h('div', { class: 'tooltip', hidden: '' }),
  detail: h('aside', { class: 'detail panel' }),
  drawer: h('section', { class: 'drawer', hidden: '' }),
  status: h('footer', { class: 'statusbar' }),
  palette: h('div', { class: 'palette-backdrop', hidden: '' }),
};

function skeleton() {
  const themeBtn = h('button', { class: 'icon-btn', type: 'button', title: 'Toggle light/dark theme', 'aria-label': 'Toggle theme' });
  themeBtn.textContent = '◐';
  themeBtn.onclick = () => {
    const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('formal-theme', next); } catch { /* private mode */ }
    refreshColors();
    draw();
  };
  const railBtn = h('button', { class: 'icon-btn rail-toggle', type: 'button', 'aria-label': 'Toggle modules panel' }, '☰');
  railBtn.onclick = () => document.body.classList.toggle('rail-open');
  els.searchBtn.append(h('span', { class: 'search-icon' }, '⌕'), h('span', {}, 'Search theorems and definitions'),
    h('kbd', {}, navigator.platform.includes('Mac') ? '⌘K' : 'Ctrl K'));
  els.searchBtn.onclick = () => openPalette();
  const top = h('header', { class: 'topbar' },
    h('div', { class: 'top-left' }, railBtn, h('span', { class: 'brand' }, 'λ'), navTabs('graph'), els.crumbs),
    els.searchBtn,
    h('div', { class: 'top-right' }, els.chips, themeBtn));
  els.stage.append(els.canvas, h('div', { class: 'stage-top' }, els.segments, els.stageTools), els.legend, els.tooltip);
  const railHandle = h('div', { class: 'col-handle', role: 'separator', 'aria-orientation': 'vertical', 'aria-label': 'Resize modules panel', title: 'Drag to resize · double-click to reset' });
  const detailHandle = h('div', { class: 'col-handle', role: 'separator', 'aria-orientation': 'vertical', 'aria-label': 'Resize details panel', title: 'Drag to resize · double-click to reset' });
  const main = h('main', { class: 'shell' }, els.rail, railHandle, els.stage, detailHandle, els.detail);
  bindColumnResize(main, railHandle, '--rail-w', 'formal-rail-w', 280, 1);
  bindColumnResize(main, detailHandle, '--detail-w', 'formal-detail-w', 380, -1);
  app.append(top, main, els.drawer, els.status, els.palette);
}

/** Drag `handle` to resize the column held in CSS variable `cssVar` of `shell`.
 * `sign` is +1 for a column left of the handle, -1 for one right of it. */
function bindColumnResize(shell: HTMLElement, handle: HTMLElement, cssVar: string, key: string, initial: number, sign: 1 | -1) {
  const MIN = 200;
  const MIN_STAGE = 320;
  const clamp = (w: number) => {
    const other = sign === 1 ? els.detail.offsetWidth : els.rail.offsetWidth;
    const max = Math.max(MIN, shell.clientWidth - 16 - 16 - other - MIN_STAGE);
    return Math.round(Math.min(max, Math.max(MIN, w)));
  };
  const apply = (w: number) => shell.style.setProperty(cssVar, `${w}px`);
  try {
    const saved = Number(localStorage.getItem(key));
    if (saved > 0) apply(saved);
  } catch { /* storage unavailable */ }
  handle.addEventListener('pointerdown', e => {
    e.preventDefault();
    handle.setPointerCapture(e.pointerId);
    const startX = e.clientX;
    const startW = (sign === 1 ? els.rail : els.detail).getBoundingClientRect().width;
    handle.classList.add('dragging');
    document.body.classList.add('col-resizing');
    const move = (ev: PointerEvent) => apply(clamp(startW + sign * (ev.clientX - startX)));
    const up = () => {
      handle.removeEventListener('pointermove', move);
      handle.removeEventListener('pointerup', up);
      handle.removeEventListener('pointercancel', up);
      handle.classList.remove('dragging');
      document.body.classList.remove('col-resizing');
      const w = (sign === 1 ? els.rail : els.detail).getBoundingClientRect().width;
      try { localStorage.setItem(key, String(Math.round(w))); } catch { /* storage unavailable */ }
    };
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', up);
    handle.addEventListener('pointercancel', up);
  });
  handle.addEventListener('dblclick', () => {
    apply(initial);
    try { localStorage.removeItem(key); } catch { /* storage unavailable */ }
  });
}

// ---------------------------------------------------------------- colours

let palette = {
  fg: '#e7e7e4', muted: '#a2a6ad', stage: '#16181d', accent: '#d97757', sky: '#38bdf8',
  ok: '#6cc39a', fail: '#f0797e', module: [] as string[], category: new Map<string, string>(),
};

function refreshColors() {
  const light = document.documentElement.dataset.theme === 'light';
  // Hues follow stack, then layer, so a stack reads as one colour family.
  const hueRank = G.data.modules.map(() => 0);
  let ranked = 0;
  for (const st of G.stacks) {
    const order = st.modules.slice().sort((a, b) => G.moduleLayer[a] - G.moduleLayer[b] || a - b);
    for (const i of order) hueRank[i] = ranked++;
  }
  palette = {
    fg: cssVar('--fg'), muted: cssVar('--muted-fg'), stage: cssVar('--stage'), accent: cssVar('--accent'),
    sky: cssVar('--sky'), ok: cssVar('--ok'), fail: cssVar('--fail'),
    module: G.data.modules.map((_, i) => {
      const hue = (hueRank[i] * 360 / Math.max(1, ranked) + 18) % 360;
      return light ? `hsl(${hue.toFixed(0)} 58% 40%)` : `hsl(${hue.toFixed(0)} 62% 66%)`;
    }),
    category: new Map(CATEGORIES.map(c => [c.id, cssVar(c.color)])),
  };
  document.querySelectorAll<HTMLElement>('[data-module-dot]').forEach(el => {
    el.style.background = palette.module[Number(el.dataset.moduleDot)];
  });
}

function nodeColor(i: number): string {
  const d = G.data.decls[i];
  return state.colorBy === 'module' ? palette.module[d.module] : (palette.category.get(d.category) ?? palette.muted);
}

// ---------------------------------------------------------------- filters

function passes(i: number): boolean {
  const d = G.data.decls[i];
  return state.kinds.has(kindGroup(d.kind)) && state.categories.has(d.category) && !state.hiddenModules.has(d.module);
}

function edgeOk(e: Edge): boolean {
  return e.kind === 0 ? state.edgeStatement : state.edgeProof;
}

function recomputeVisible() {
  const n = G.data.decls.length;
  for (let i = 0; i < n; i++) {
    visible[i] = state.mode === 'ego' ? (egoNodes.has(i) ? 1 : 0) : (passes(i) ? 1 : 0);
  }
}

// ---------------------------------------------------------------- camera

const cam = { k: 1, x: 0, y: 0 };
let W = 0;
let H = 0;
let dpr = 1;

function resize() {
  const r = els.stage.getBoundingClientRect();
  dpr = window.devicePixelRatio || 1;
  // Keep the picture centred when the stage changes size (column drag, window resize).
  if (W > 0 && H > 0) { cam.x += (r.width - W) / 2; cam.y += (r.height - H) / 2; }
  W = r.width;
  H = r.height;
  els.canvas.width = Math.round(W * dpr);
  els.canvas.height = Math.round(H * dpr);
  els.canvas.style.width = `${W}px`;
  els.canvas.style.height = `${H}px`;
  draw();
}

function fit(ids: Iterable<number>, animate = true, maxK = 2.2) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const i of ids) {
    const x = targetX(i), y = targetY(i);
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
  }
  if (!Number.isFinite(x0)) return;
  const pad = 70;
  const k = Math.min(maxK, (W - pad * 2) / Math.max(1, x1 - x0), (H - pad * 2 - 40) / Math.max(1, y1 - y0));
  const to = { k, x: W / 2 - ((x0 + x1) / 2) * k, y: H / 2 + 20 - ((y0 + y1) / 2) * k };
  if (animate) animateCamera(to); else { Object.assign(cam, to); draw(); }
}

function centerOn(i: number, k = Math.max(cam.k, 1.6)) {
  animateCamera({ k, x: W / 2 - targetX(i) * k, y: H / 2 - targetY(i) * k });
}

let camAnim = 0;
function animateCamera(to: { k: number; x: number; y: number }, ms = 380) {
  const from = { ...cam };
  const t0 = performance.now();
  const id = ++camAnim;
  const step = (t: number) => {
    if (id !== camAnim) return;
    const u = Math.min(1, (t - t0) / ms);
    const e = 1 - Math.pow(1 - u, 3);
    // Interpolate zoom geometrically for a steadier feel.
    cam.k = from.k * Math.pow(to.k / from.k, e);
    cam.x = from.x + (to.x - from.x) * e;
    cam.y = from.y + (to.y - from.y) * e;
    draw();
    if (u < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ---------------------------------------------------------------- position animation (global ↔ ego)

function targetX(i: number): number { return state.mode === 'ego' && ego?.x.has(i) ? ego.x.get(i)! : L.x[i]; }
function targetY(i: number): number { return state.mode === 'ego' && ego?.y.has(i) ? ego.y.get(i)! : L.y[i]; }

let posAnim = 0;
let animating = false;
function animatePositions(ms = 420): Promise<void> {
  const n = G.data.decls.length;
  const fx = Float64Array.from(px), fy = Float64Array.from(py);
  const tx = new Float64Array(n), ty = new Float64Array(n);
  for (let i = 0; i < n; i++) { tx[i] = targetX(i); ty[i] = targetY(i); }
  const t0 = performance.now();
  const id = ++posAnim;
  animating = true;
  return new Promise(resolve => {
    const step = (t: number) => {
      if (id !== posAnim) { resolve(); return; }
      const u = Math.min(1, (t - t0) / ms);
      const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
      for (let i = 0; i < n; i++) { px[i] = fx[i] + (tx[i] - fx[i]) * e; py[i] = fy[i] + (ty[i] - fy[i]) * e; }
      if (u >= 1) animating = false;
      draw();
      if (u < 1) requestAnimationFrame(step); else resolve();
    };
    requestAnimationFrame(step);
  });
}

// ---------------------------------------------------------------- drawing

const ctx = els.canvas.getContext('2d')!;
let lastDrawMs = 0;
let drawQueued = false;

function draw() {
  if (drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(() => { drawQueued = false; render(); });
}

function focusSet(): { node: number; deps: Set<number>; users: Set<number> } | null {
  // In the ego view the whole picture is the centre's neighbourhood, so the centre itself
  // does not focus; any other selected node does, like in the global view.
  const sel = state.mode === 'ego' && state.selected === egoCenter ? null : state.selected;
  const f = state.hover ?? sel;
  if (f === null || !visible[f]) return null;
  const deps = new Set<number>(), users = new Set<number>();
  for (const ei of G.out[f]) { const e = G.edges[ei]; if (edgeOk(e) && visible[e.dst]) deps.add(e.dst); }
  for (const ei of G.inc[f]) { const e = G.edges[ei]; if (edgeOk(e) && visible[e.src]) users.add(e.src); }
  return { node: f, deps, users };
}

const alphaCache = new Map<string, string>();
/** `color` (#rgb, #rrggbb or hsl(h s% l%)) with opacity `a`, as a canvas colour string. */
function withAlpha(color: string, a: number): string {
  const key = `${color}|${a.toFixed(3)}`;
  let out = alphaCache.get(key);
  if (out) return out;
  const c = color.trim();
  if (c.startsWith('#')) {
    const hex = c.length === 4 ? c.slice(1).split('').map(x => x + x).join('') : c.slice(1, 7);
    const v = parseInt(hex, 16);
    out = `rgba(${(v >> 16) & 255}, ${(v >> 8) & 255}, ${v & 255}, ${a.toFixed(3)})`;
  } else if (c.startsWith('hsl(')) {
    out = `${c.slice(0, -1)} / ${a.toFixed(3)})`;
  } else {
    out = c;
  }
  alphaCache.set(key, out);
  return out;
}

function edgePath(e: Edge, usePath: boolean) {
  const spl = usePath && state.mode === 'ego' && !animating ? ego?.splines.get(`${e.src}>${e.dst}`) : undefined;
  if (spl && spl.length >= 8) {
    const sx = (v: number) => v * cam.k + cam.x, sy = (v: number) => v * cam.k + cam.y;
    ctx.moveTo(sx(spl[0]), sy(spl[1]));
    for (let j = 2; j + 5 < spl.length + 0; j += 6) {
      ctx.bezierCurveTo(sx(spl[j]), sy(spl[j + 1]), sx(spl[j + 2]), sy(spl[j + 3]), sx(spl[j + 4]), sy(spl[j + 5]));
    }
    return;
  }
  ctx.moveTo(px[e.src] * cam.k + cam.x, py[e.src] * cam.k + cam.y);
  ctx.lineTo(px[e.dst] * cam.k + cam.x, py[e.dst] * cam.k + cam.y);
}

function strokeEdges(list: Edge[], color: string, width: number, dashed: boolean) {
  if (!list.length) return;
  ctx.beginPath();
  for (const e of list) edgePath(e, true);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dashed ? [4, 3] : []);
  ctx.stroke();
  ctx.setLineDash([]);
}

function render() {
  const t0 = performance.now();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = palette.stage;
  ctx.fillRect(0, 0, W, H);
  const n = G.data.decls.length;
  const focus = focusSet();
  const k = cam.k;
  const sx = (i: number) => px[i] * k + cam.x;
  const sy = (i: number) => py[i] * k + cam.y;

  // Module clusters (global view): soft disc and an uppercase label.
  if (state.mode === 'global') {
    const sums = G.data.modules.map(() => ({ x: 0, y: 0, c: 0, r: 0, ds: [] as number[] }));
    for (let i = 0; i < n; i++) {
      if (!visible[i]) continue;
      const s = sums[G.data.decls[i].module];
      s.x += px[i]; s.y += py[i]; s.c++;
    }
    for (let i = 0; i < n; i++) {
      if (!visible[i]) continue;
      const s = sums[G.data.decls[i].module];
      s.ds.push(Math.hypot(px[i] - s.x / s.c, py[i] - s.y / s.c));
    }
    // Disc radius: 90th percentile distance, so one stray node does not inflate the cluster.
    for (const s of sums) { s.ds.sort((a, b) => a - b); s.r = s.ds[Math.floor((s.ds.length - 1) * 0.9)] ?? 0; }
    ctx.font = `600 ${Math.max(10, Math.min(15, 11 * Math.sqrt(k)))}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.textAlign = 'center';
    sums.forEach((s, m) => {
      if (!s.c) return;
      const cx = (s.x / s.c) * k + cam.x, cy = (s.y / s.c) * k + cam.y, r = (s.r + 14) * k;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fillStyle = withAlpha(palette.module[m], focus ? 0.025 : 0.05);
      ctx.fill();
      ctx.strokeStyle = withAlpha(palette.module[m], 0.16);
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = withAlpha(palette.module[m], focus ? 0.45 : 0.9);
      ctx.fillText(moduleShort(G.data.modules[m].name).toUpperCase(), cx, cy - r - 6);
    });
  }

  // Edges.
  const stmt: Edge[] = [], proof: Edge[] = [];
  const fDeps: Edge[] = [], fDepsP: Edge[] = [], fUsers: Edge[] = [], fUsersP: Edge[] = [];
  const list = state.mode === 'ego' ? egoEdges : G.edges;
  for (const e of list) {
    if (!edgeOk(e) || !visible[e.src] || !visible[e.dst]) continue;
    if (focus && e.src === focus.node) (e.kind === 0 ? fDeps : fDepsP).push(e);
    else if (focus && e.dst === focus.node) (e.kind === 0 ? fUsers : fUsersP).push(e);
    else (e.kind === 0 ? stmt : proof).push(e);
  }
  const base = state.mode === 'ego' ? 0.42 : 0.11;
  const dim = focus ? 0.35 : 1;
  strokeEdges(stmt, withAlpha(palette.fg, base * dim), 1, false);
  strokeEdges(proof, withAlpha(palette.fg, base * 0.7 * dim), 1, true);
  strokeEdges(fDeps, withAlpha(palette.sky, 0.85), 1.6, false);
  strokeEdges(fDepsP, withAlpha(palette.sky, 0.7), 1.4, true);
  strokeEdges(fUsers, withAlpha(palette.accent, 0.85), 1.6, false);
  strokeEdges(fUsersP, withAlpha(palette.accent, 0.7), 1.4, true);

  // Nodes.
  const egoBoxes = state.mode === 'ego' && !animating;
  for (let i = 0; i < n; i++) {
    if (!visible[i]) continue;
    const d = G.data.decls[i];
    const inFocus = !focus || i === focus.node || focus.deps.has(i) || focus.users.has(i);
    const color = nodeColor(i);
    const x = sx(i), y = sy(i);
    ctx.globalAlpha = inFocus ? 1 : 0.18;
    if (egoBoxes) {
      const label = shortName(d.name);
      const w = label.length * 7.2 * k + 22 * k, hh = 23 * k;
      ctx.beginPath();
      ctx.roundRect(x - w / 2, y - hh / 2, w, hh, 6 * k);
      const sel = i === state.selected, center = i === egoCenter;
      ctx.fillStyle = withAlpha(color, sel || center ? 0.32 : 0.14);
      ctx.fill();
      ctx.strokeStyle = sel ? palette.accent : withAlpha(color, center ? 1 : 0.8);
      ctx.lineWidth = sel || center ? 2 : 1;
      ctx.stroke();
    } else {
      const r = Math.max(1.6, L.radius[i] * Math.min(1.6, Math.sqrt(k)));
      ctx.beginPath();
      if (d.kind === 'theorem') ctx.arc(x, y, r, 0, Math.PI * 2);
      else ctx.roundRect(x - r, y - r, 2 * r, 2 * r, r * 0.35);
      ctx.fillStyle = color;
      ctx.fill();
      if (d.audited) {
        ctx.strokeStyle = withAlpha(palette.fg, 0.75);
        ctx.lineWidth = 1.1;
        ctx.stroke();
      }
      if (i === state.selected) {
        ctx.beginPath();
        ctx.arc(x, y, r + 4, 0, Math.PI * 2);
        ctx.strokeStyle = palette.accent;
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
  }
  ctx.globalAlpha = 1;

  // Labels.
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const labelled = new Set<number>();
  if (egoBoxes) {
    ctx.font = `${12 * k}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    for (let i = 0; i < n; i++) if (visible[i] && k > 0.35) labelled.add(i);
  } else {
    ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
    if (focus) {
      labelled.add(focus.node);
      if (focus.deps.size + focus.users.size <= 40) { focus.deps.forEach(i => labelled.add(i)); focus.users.forEach(i => labelled.add(i)); }
    }
    if (state.selected !== null && visible[state.selected]) labelled.add(state.selected);
    if (k >= 1.5) {
      for (let i = 0; i < n; i++) {
        if (!visible[i]) continue;
        const x = sx(i), y = sy(i);
        if (x > -50 && x < W + 50 && y > -20 && y < H + 20) labelled.add(i);
      }
    } else if (!focus) {
      for (const i of G.hubs.slice(0, 8)) if (visible[i]) labelled.add(i);
    }
  }
  // Greedy placement: focus first, then by in-degree; skip labels that would overlap.
  const order = [...labelled].sort((a, b) => {
    const pa = focus && a === focus.node ? -1e9 : a === state.selected ? -1e8 : -G.inc[a].length;
    const pb = focus && b === focus.node ? -1e9 : b === state.selected ? -1e8 : -G.inc[b].length;
    return pa - pb;
  });
  const placed: number[] = [];
  for (const i of order) {
    const label = shortName(G.data.decls[i].name);
    const x = sx(i);
    if (!egoBoxes) {
      const y = sy(i) - L.radius[i] * Math.min(1.6, Math.sqrt(k)) - 8;
      const w = ctx.measureText(label).width + 8;
      let clash = false;
      for (let j = 0; j < placed.length && !clash; j += 4) {
        clash = Math.abs(placed[j] - x) * 2 < placed[j + 2] + w && Math.abs(placed[j + 1] - y) < 14;
      }
      if (clash) continue;
      placed.push(x, y, w, 0);
    }
    if (egoBoxes) {
      ctx.fillStyle = withAlpha(palette.fg, !focus || i === focus.node || focus.deps.has(i) || focus.users.has(i) ? 0.95 : 0.3);
      ctx.fillText(label, x, sy(i));
      continue;
    }
    const y = sy(i) - L.radius[i] * Math.min(1.6, Math.sqrt(k)) - 8;
    const w = ctx.measureText(label).width + 8;
    ctx.fillStyle = withAlpha(palette.stage, 0.82);
    ctx.fillRect(x - w / 2, y - 7, w, 14);
    ctx.fillStyle = focus && i === focus.node ? palette.accent : withAlpha(palette.fg, 0.92);
    ctx.fillText(label, x, y);
  }
  ctx.textBaseline = 'alphabetic';
  lastDrawMs = performance.now() - t0;
  updateStatusPerf();
}

// ---------------------------------------------------------------- interaction

function pick(mx: number, my: number): number | null {
  let best: number | null = null;
  let bestD = Infinity;
  const k = cam.k;
  const egoBoxes = state.mode === 'ego' && !animating;
  for (let i = 0; i < px.length; i++) {
    if (!visible[i]) continue;
    const x = px[i] * k + cam.x, y = py[i] * k + cam.y;
    if (egoBoxes) {
      const w = (shortName(G.data.decls[i].name).length * 7.2 + 22) * k / 2, hh = 12 * k;
      if (Math.abs(mx - x) <= w && Math.abs(my - y) <= hh) return i;
      continue;
    }
    const r = L.radius[i] * Math.min(1.6, Math.sqrt(k)) + 4;
    const d = Math.hypot(mx - x, my - y);
    if (d < r && d < bestD) { best = i; bestD = d; }
  }
  return best;
}

function bindCanvas() {
  const c = els.canvas;
  let drag: { x: number; y: number; cx: number; cy: number; moved: boolean } | null = null;
  c.addEventListener('pointerdown', e => {
    c.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, cx: cam.x, cy: cam.y, moved: false };
  });
  c.addEventListener('pointermove', e => {
    const r = c.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
      if (drag.moved) { camAnim++; cam.x = drag.cx + dx; cam.y = drag.cy + dy; draw(); return; }
    }
    const hit = pick(mx, my);
    if (hit !== state.hover) {
      state.hover = hit;
      c.style.cursor = hit === null ? 'grab' : 'pointer';
      draw();
    }
    showTooltip(hit, mx, my);
  });
  c.addEventListener('pointerup', e => {
    const wasDrag = drag?.moved;
    drag = null;
    if (wasDrag) return;
    const r = c.getBoundingClientRect();
    const hit = pick(e.clientX - r.left, e.clientY - r.top);
    if (hit === null) { if (state.mode === 'global') select(null); }
    else select(hit, { center: false });
  });
  c.addEventListener('pointerleave', () => { state.hover = null; els.tooltip.hidden = true; draw(); });
  c.addEventListener('dblclick', e => {
    const r = c.getBoundingClientRect();
    const hit = pick(e.clientX - r.left, e.clientY - r.top);
    if (hit !== null) { select(hit, { center: false, refocus: false }); void enterEgo(hit); }
  });
  c.addEventListener('wheel', e => {
    e.preventDefault();
    camAnim++;
    const r = c.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const f = Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015));
    const k = Math.min(12, Math.max(0.05, cam.k * f));
    cam.x = mx - ((mx - cam.x) * k) / cam.k;
    cam.y = my - ((my - cam.y) * k) / cam.k;
    cam.k = k;
    draw();
  }, { passive: false });
}

function showTooltip(i: number | null, mx: number, my: number) {
  if (i === null) { els.tooltip.hidden = true; return; }
  const d = G.data.decls[i];
  els.tooltip.replaceChildren(
    h('span', { class: `tag kind-${kindGroup(d.kind)}` }, KIND_TAG[d.kind] ?? '··'),
    h('span', { class: 'mono' }, shortName(d.name)),
    h('span', { class: 'muted mono' }, ` ${moduleShort(G.data.modules[d.module].name)} · ↑${G.out[i].length} ↓${G.inc[i].length}`));
  els.tooltip.hidden = false;
  const x = Math.min(mx + 14, W - els.tooltip.offsetWidth - 8);
  els.tooltip.style.transform = `translate(${x}px, ${my + 16}px)`;
}

// ---------------------------------------------------------------- selection, ego, URL

/**
 * Select a declaration. In the ego view this does not re-centre the picture on it, unless the
 * node is outside the picture (picked from the rail, search or a detail link) and `refocus`
 * is not false: then the view moves to its neighbourhood, since there is nothing to show.
 */
function select(i: number | null, opts: { center?: boolean; push?: boolean; refocus?: boolean } = {}) {
  state.selected = i;
  if (i === null) egoRequest++;
  if (i !== null && opts.center !== false) {
    if (state.mode === 'global' && !visible[i]) {
      // Reveal a filtered-out node rather than focusing on nothing.
      const d = G.data.decls[i];
      state.kinds.add(kindGroup(d.kind)); state.categories.add(d.category); state.hiddenModules.delete(d.module);
      recomputeVisible(); renderRail(); renderTools();
    }
    centerOn(i);
  }
  if (state.mode === 'ego' && i !== null && !egoNodes.has(i) && opts.refocus !== false) void enterEgo(i);
  renderDetail();
  renderSegments();
  renderCrumbs();
  renderRailSelection();
  if (opts.push !== false) writeHash();
  draw();
}

/** Show the ego view centred on `center` (by default the selection). */
async function enterEgo(center: number | null = state.selected) {
  if (center === null) return;
  const c = center;
  const req = ++egoRequest;
  const hubSet = new Set(state.egoHubs ? [] : G.hubs.slice(0, 8));
  const nodeOk = (i: number) => i === c || !hubSet.has(i);
  const up = reach(G, c, state.egoUp, 'up', edgeOk, nodeOk);
  const down = reach(G, c, state.egoDown, 'down', edgeOk, nodeOk);
  const dist = new Map([...up].map(([k, v]) => [k, -v]));
  for (const [k2, v] of down) if (!dist.has(k2)) dist.set(k2, v);
  const nodes = new Set(dist.keys());
  const edges = G.edges.filter(e => nodes.has(e.src) && nodes.has(e.dst) && edgeOk(e));
  const layout = await egoLayout(G, [...nodes], edges, c);
  if (req !== egoRequest) return;
  egoDist = dist; egoNodes = nodes; egoEdges = edges;
  egoCenter = c;
  // A selection the new picture no longer contains (smaller UP/DOWN, a click that raced the
  // layout) falls back to the centre, so the detail panel always describes a visible node.
  if (state.selected === null || !nodes.has(state.selected)) { state.selected = c; renderRailSelection(); }
  ego = layout;
  // Place the ego picture where the selected node currently is, to keep the eye anchored.
  const ox = px[c] - (ego.x.get(c) ?? 0), oy = py[c] - (ego.y.get(c) ?? 0);
  for (const [i, v] of ego.x) ego.x.set(i, v + ox);
  for (const [i, v] of ego.y) ego.y.set(i, v + oy);
  for (const [key, pts] of ego.splines) ego.splines.set(key, pts.map((v, j) => v + (j % 2 === 0 ? ox : oy)));
  state.mode = 'ego';
  recomputeVisible();
  renderSegments(); renderTools(); renderCrumbs(); renderDetail(); writeHash();
  fit(egoNodes, true, 1.6);
  egoInfo = `${egoNodes.size} nodes · ${egoEdges.length} edges · dot ${layout.ms.toFixed(0)} ms`;
  await animatePositions();
  updateStatus();
}

let egoInfo = '';

async function leaveEgo() {
  egoRequest++;
  if (state.mode !== 'ego') return;
  state.mode = 'global';
  egoEdges = [];
  egoCenter = null;
  recomputeVisible();
  renderSegments(); renderTools(); renderCrumbs(); renderDetail(); writeHash();
  const ids = [...Array(px.length).keys()].filter(i => visible[i]);
  fit(ids);
  await animatePositions();
  ego = null;
  if (state.selected !== null) centerOn(state.selected, Math.max(1.2, cam.k));
  updateStatus();
}

function writeHash() {
  const p = new URLSearchParams();
  if (state.selected !== null) p.set('decl', G.data.decls[state.selected].name);
  if (state.mode === 'ego') {
    p.set('ego', `${state.egoUp},${state.egoDown}`);
    if (egoCenter !== null && egoCenter !== state.selected) p.set('center', G.data.decls[egoCenter].name);
  }
  const s = p.toString();
  const url = s ? `#${s}` : location.pathname + location.search;
  if (location.hash.slice(1) !== s) history.replaceState(null, '', url);
}

/** A declaration whose full name ends with `.<s>`, if exactly one does (the same rule as the
 *  claims check of `site-export`, so `/status/` links may use short names). */
function bySuffix(s: string): number | undefined {
  const hits = G.data.decls.filter(d => d.name.endsWith(`.${s}`));
  return hits.length === 1 ? hits[0].id : undefined;
}

/** Chips for the /status claims that cite this declaration (catalog `formal/site/claims.json`). */
function claimSection(d: Decl): HTMLElement | null {
  const refs = G.data.claims?.byDecl?.[d.name];
  if (!refs?.length) return null;
  const box = h('div', { class: 'claim-chips' });
  for (const r of refs) {
    // endpoint ids are `<instance>.<mode>.<lo|up>[.<tag>]`, relation ids `<from>~<to>`
    const ep = /^([^.~]+)\.(spec|phi-default|phi-merged)\.(lo|up)/.exec(r.id);
    const text = ep ? `${ep[1]} · ${ep[2]} · ${ep[3] === 'lo' ? 'lower' : 'upper'}: ${r.title}` : r.title;
    box.append(h('a', { class: 'claim-chip', href: statusHref(r.id), title: `${r.id}: ${r.title}` }, text));
  }
  return h('section', {}, h('div', { class: 'section-label' }, `STATUS CLAIMS (${refs.length})`), box);
}

function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  const byName = (name: string | null) => name ? (G.byName.get(name) ?? G.byName.get(`RedstoneFormal.${name}`) ?? bySuffix(name)) : undefined;
  const i = byName(p.get('decl'));
  const egoP = p.get('ego');
  if (egoP) {
    const [u, d] = egoP.split(',').map(Number);
    if (Number.isFinite(u)) state.egoUp = Math.max(0, Math.min(6, u));
    if (Number.isFinite(d)) state.egoDown = Math.max(0, Math.min(6, d));
  }
  if (i !== undefined) {
    select(i, { push: false, center: !egoP, refocus: false });
    if (egoP) void enterEgo(byName(p.get('center')) ?? i);
  }
}

// ---------------------------------------------------------------- top bar

function chip(label: string, value: string, cls = '', title = ''): HTMLElement {
  return h('span', { class: `chip ${cls}`, title }, h('span', { class: 'chip-label' }, label), h('span', { class: 'chip-value' }, value));
}

function renderChips() {
  const s = G.data.stats;
  const m = G.data.meta;
  const sha = h('a', { class: 'chip', href: `${m.repo}/tree/${m.sha}/formal`, target: '_blank', rel: 'noopener', title: 'Commit the data was exported from' },
    h('span', { class: 'chip-label' }, 'COMMIT'), h('span', { class: 'chip-value' }, m.sha.slice(0, 7)));
  els.chips.replaceChildren(
    sha,
    chip('LEAN', m.lean),
    chip('THM', String(s.theorems), '', 'Theorems'),
    chip('DEF', String(s.definitions), '', 'Definitions, inductives, structures, instances'),
    chip('SORRY', String(s.sorry), s.sorry ? 'bad' : 'good', 'Declarations whose axioms include sorryAx'),
    chip('NATIVE', String(s.native), s.native ? 'bad' : 'good', 'Declarations whose axioms include Lean.ofReduceBool (native_decide)'),
    chip('AUDIT', `${s.audited}`, '', `Theorems guarded by #print axioms in Audit.lean (${s.auditGuards} guards)`),
  );
}

function renderCrumbs() {
  const parts: HTMLElement[] = [];
  const root = h('a', { href: '#', class: 'crumb' }, 'formal');
  root.onclick = ev => { ev.preventDefault(); void leaveEgo(); select(null); };
  parts.push(h('span', { class: 'crumb muted' }, 'redstone-compiler'), h('span', { class: 'sep' }, '/'), root);
  if (state.selected !== null) {
    const d = G.data.decls[state.selected];
    const mod = h('a', { href: '#', class: 'crumb' }, moduleShort(G.data.modules[d.module].name));
    mod.onclick = ev => { ev.preventDefault(); focusModule(d.module); };
    parts.push(h('span', { class: 'sep' }, '/'), mod, h('span', { class: 'sep' }, '/'),
      h('span', { class: 'crumb current' }, shortName(d.name).split('.').pop()!));
  }
  els.crumbs.replaceChildren(...parts);
}

// ---------------------------------------------------------------- left rail

const railOpen = new Set<number>();

function renderRail() {
  const mods = G.data.modules.map((m, i) => ({ m, i })).filter(({ i }) => G.moduleCounts[i].theorems + G.moduleCounts[i].others > 0);
  const tree = h('div', { class: 'tree' });
  // Grouped by import stack, and inside a stack by import layer: higher layers on top,
  // the foundation (L0, imports nothing) at the bottom. Both are computed from imports.
  for (const stack of G.stacks) {
    const nDecls = stack.modules.reduce((a, i) => a + G.moduleCounts[i].theorems + G.moduleCounts[i].others, 0);
    tree.append(h('div', { class: 'stack-head', title: 'Modules connected by imports; named after its foundation modules' },
      h('span', { class: 'stack-name' }, stack.roots.map(i => moduleShort(G.data.modules[i].name)).join(' · ')),
      h('span', { class: 'count mono muted' }, `${stack.modules.length} mod · ${nDecls}`)));
    const layers = [...new Set(stack.modules.map(i => G.moduleLayer[i]))].sort((a, b) => b - a);
    for (const l of layers) {
      const inLayer = stack.modules.filter(i => G.moduleLayer[i] === l)
        .sort((a, b) => moduleShort(G.data.modules[a].name).localeCompare(moduleShort(G.data.modules[b].name)));
      const group = h('div', { class: `layer ${l === 0 ? 'base' : ''}` },
        h('span', { class: 'layer-badge mono', title: l === 0 ? 'L0: imports no other module of this project' : `L${l}: longest import chain down to L0 has ${l} step${l > 1 ? 's' : ''}` }, `L${l}`));
      const body = h('div', { class: 'layer-body' });
      for (const i of inLayer) renderRailModule(body, G.data.modules[i], i);
      group.append(body);
      tree.append(group);
    }
  }
  const filters = renderFilters();
  els.rail.replaceChildren(
    h('div', { class: 'section-label' }, 'MODULES', h('span', { class: 'muted' }, String(mods.length))),
    tree, filters);
  renderRailSelection();
}

function renderRailModule(tree: HTMLElement, m: { name: string }, i: number) {
  const c = G.moduleCounts[i];
  const open = railOpen.has(i);
  const eye = h('button', { class: `eye ${state.hiddenModules.has(i) ? 'off' : ''}`, type: 'button', title: 'Show/hide in graph', 'aria-label': `Toggle ${m.name}` }, state.hiddenModules.has(i) ? '○' : '●');
  eye.style.color = palette.module[i];
  eye.onclick = ev => {
    ev.stopPropagation();
    if (state.hiddenModules.has(i)) state.hiddenModules.delete(i); else state.hiddenModules.add(i);
    recomputeVisible(); renderRail(); draw(); updateStatus();
  };
  const row = h('div', { class: `tree-row module ${open ? 'open' : ''}` },
    h('span', { class: 'chev' }, open ? '▾' : '▸'), eye,
    h('span', { class: 'tree-name' }, moduleShort(m.name)),
    h('span', { class: 'count mono', title: 'theorems / other declarations' }, `${c.theorems}`, h('span', { class: 'muted' }, ` / ${c.others}`)));
  row.onclick = () => {
    if (open) railOpen.delete(i); else railOpen.add(i);
    renderRail();
    focusModule(i);
  };
  tree.append(row);
  if (open) {
    const list = h('div', { class: 'tree-children' });
    const decls = G.data.decls.filter(d => d.module === i)
      .sort((a, b) => (a.kind === 'theorem' ? 0 : 1) - (b.kind === 'theorem' ? 0 : 1) || a.range[0] - b.range[0]);
    for (const d of decls) {
      const r = h('div', { class: 'tree-row decl', 'data-decl': String(d.id) },
        h('span', { class: `tag kind-${kindGroup(d.kind)}` }, KIND_TAG[d.kind] ?? '··'),
        h('span', { class: 'tree-name mono' }, shortName(d.name).replace(/^Physics\./, '')),
        d.audited ? h('span', { class: 'mini ok', title: 'In Audit.lean' }, 'A') : null);
      r.onclick = ev => { ev.stopPropagation(); select(d.id); };
      list.append(r);
    }
    tree.append(list);
  }
}

function renderRailSelection() {
  els.rail.querySelectorAll('.tree-row.decl.selected').forEach(e => e.classList.remove('selected'));
  if (state.selected === null) return;
  const el = els.rail.querySelector(`.tree-row.decl[data-decl="${state.selected}"]`);
  if (el) { el.classList.add('selected'); (el as HTMLElement).scrollIntoView({ block: 'nearest' }); }
}

function toggleBtn(label: string, on: boolean, onClick: () => void, color?: string, count?: number): HTMLElement {
  const b = h('button', { class: `toggle ${on ? 'on' : ''}`, type: 'button', 'aria-pressed': String(on) });
  if (color) { const dot = h('span', { class: 'dot' }); dot.style.background = color; b.append(dot); }
  b.append(h('span', {}, label));
  if (count !== undefined) b.append(h('span', { class: 'count mono' }, String(count)));
  b.onclick = onClick;
  return b;
}

function renderFilters(): HTMLElement {
  const box = h('div', { class: 'filters' });
  const kindCounts = new Map<string, number>();
  const catCounts = new Map<string, number>();
  for (const d of G.data.decls) {
    kindCounts.set(kindGroup(d.kind), (kindCounts.get(kindGroup(d.kind)) ?? 0) + 1);
    catCounts.set(d.category, (catCounts.get(d.category) ?? 0) + 1);
  }
  const refresh = () => { recomputeVisible(); renderRail(); draw(); updateStatus(); };
  const kinds: [KindGroup, string][] = [['theorem', 'Theorems'], ['def', 'Definitions'], ['type', 'Types'], ['instance', 'Instances']];
  box.append(h('div', { class: 'section-label' }, 'KIND'));
  const kg = h('div', { class: 'toggle-group' });
  for (const [k, label] of kinds) {
    if (!kindCounts.get(k)) continue;
    kg.append(toggleBtn(label, state.kinds.has(k), () => {
      if (state.kinds.has(k)) state.kinds.delete(k); else state.kinds.add(k); refresh();
    }, undefined, kindCounts.get(k)));
  }
  box.append(kg, h('div', { class: 'section-label' }, 'CATEGORY'));
  const cg = h('div', { class: 'toggle-group' });
  for (const c of CATEGORIES) {
    if (!catCounts.get(c.id)) continue;
    cg.append(toggleBtn(c.label, state.categories.has(c.id), () => {
      if (state.categories.has(c.id)) state.categories.delete(c.id); else state.categories.add(c.id); refresh();
    }, palette.category.get(c.id), catCounts.get(c.id)));
  }
  box.append(cg);
  return box;
}

function focusModule(m: number) {
  if (state.mode === 'ego') void leaveEgo();
  if (state.hiddenModules.has(m)) { state.hiddenModules.delete(m); recomputeVisible(); renderRail(); }
  const ids = G.data.decls.filter(d => d.module === m && visible[d.id]).map(d => d.id);
  fit(ids, true, 3);
}

// ---------------------------------------------------------------- stage toolbar

function renderSegments() {
  const segs: HTMLElement[] = [];
  const all = h('button', { class: `seg ${state.mode === 'global' ? 'active' : ''}`, type: 'button' },
    'All declarations', h('span', { class: 'seg-count' }, String(G.data.decls.length)));
  all.onclick = () => void leaveEgo();
  segs.push(all);
  // In the ego view the segment names the centre, which a single click no longer moves.
  const egoOf = state.mode === 'ego' ? egoCenter : state.selected;
  if (egoOf !== null) {
    const d = G.data.decls[egoOf];
    const egoBtn = h('button', { class: `seg ${state.mode === 'ego' ? 'active' : ''}`, type: 'button', title: 'Dependencies and users of the selection (E, or double-click a node)' },
      'Ego ', h('span', { class: 'mono' }, shortName(d.name).split('.').pop()!),
      h('span', { class: 'seg-count' }, state.mode === 'ego' ? String(egoNodes.size) : '·'));
    egoBtn.onclick = () => void enterEgo(egoOf);
    segs.push(h('span', { class: 'chevron' }, '›'), egoBtn);
  }
  els.segments.replaceChildren(...segs);
}

function stepper(label: string, value: number, set: (v: number) => void): HTMLElement {
  const minus = h('button', { class: 'step', type: 'button', 'aria-label': `${label} minus` }, '−');
  const plus = h('button', { class: 'step', type: 'button', 'aria-label': `${label} plus` }, '+');
  minus.onclick = () => set(Math.max(0, value - 1));
  plus.onclick = () => set(Math.min(6, value + 1));
  return h('span', { class: 'stepper' }, h('span', { class: 'chip-label' }, label), minus, h('span', { class: 'mono' }, String(value)), plus);
}

function renderTools() {
  const tools: HTMLElement[] = [];
  const reEgo = () => { renderTools(); if (state.mode === 'ego') void enterEgo(egoCenter); else { draw(); updateStatus(); } };
  tools.push(toggleBtn('Statement', state.edgeStatement, () => { state.edgeStatement = !state.edgeStatement; reEgo(); }),
    toggleBtn('Proof', state.edgeProof, () => { state.edgeProof = !state.edgeProof; reEgo(); }));
  if (state.mode === 'ego') {
    tools.push(stepper('UP', state.egoUp, v => { state.egoUp = v; reEgo(); }),
      stepper('DOWN', state.egoDown, v => { state.egoDown = v; reEgo(); }),
      toggleBtn('Hubs', state.egoHubs, () => { state.egoHubs = !state.egoHubs; reEgo(); }));
  }
  const colorSel = h('div', { class: 'seg-switch' });
  for (const [v, label] of [['module', 'Module'], ['category', 'Category']] as const) {
    const b = h('button', { class: `seg ${state.colorBy === v ? 'active' : ''}`, type: 'button' }, label);
    b.onclick = () => { state.colorBy = v; renderTools(); renderLegend(); draw(); };
    colorSel.append(b);
  }
  const fitBtn = h('button', { class: 'icon-btn', type: 'button', title: 'Fit to view (F)', 'aria-label': 'Fit to view' }, '⤢');
  fitBtn.onclick = () => fitVisible();
  tools.push(h('span', { class: 'chip-label' }, 'COLOR'), colorSel, fitBtn);
  els.stageTools.replaceChildren(...tools);
}

function fitVisible() {
  fit([...Array(px.length).keys()].filter(i => visible[i]), true, state.mode === 'ego' ? 1.6 : 2.2);
}

function renderLegend() {
  const items: HTMLElement[] = [];
  items.push(h('span', { class: 'lg' }, h('span', { class: 'lg-circle' }), 'theorem'),
    h('span', { class: 'lg' }, h('span', { class: 'lg-square' }), 'definition'),
    h('span', { class: 'lg' }, h('span', { class: 'lg-ring' }), 'in Audit'),
    h('span', { class: 'lg' }, h('span', { class: 'lg-line' }), 'statement'),
    h('span', { class: 'lg' }, h('span', { class: 'lg-line dashed' }), 'proof only'),
    h('span', { class: 'lg' }, h('span', { class: 'lg-line sky' }), 'uses'),
    h('span', { class: 'lg' }, h('span', { class: 'lg-line accent' }), 'used by'));
  els.legend.replaceChildren(...items);
}

// ---------------------------------------------------------------- detail panel

function declLink(i: number, right?: string): HTMLElement {
  const d = G.data.decls[i];
  const row = h('button', { class: 'list-row', type: 'button' },
    h('span', { class: `tag kind-${kindGroup(d.kind)}` }, KIND_TAG[d.kind] ?? '··'),
    h('span', { class: 'mono name' }, shortName(d.name)),
    h('span', { class: 'right mono muted' }, right ?? moduleShort(G.data.modules[d.module].name)));
  row.onmouseenter = () => { state.hover = visible[i] ? i : null; draw(); };
  row.onmouseleave = () => { state.hover = null; draw(); };
  row.onclick = () => select(i);
  return row;
}

function depSection(title: string, ids: number[], cls: string): HTMLElement {
  const sec = h('section', { class: `dep-section ${cls}` },
    h('div', { class: 'section-label' }, title, h('span', { class: 'muted' }, String(ids.length))));
  const sorted = ids.slice().sort((a, b) => shortName(G.data.decls[a].name).localeCompare(shortName(G.data.decls[b].name)));
  const limit = 60;
  sorted.slice(0, limit).forEach(i => sec.append(declLink(i)));
  if (sorted.length > limit) {
    const more = h('button', { class: 'list-row more', type: 'button' }, `+ ${sorted.length - limit} more`);
    more.onclick = () => { more.remove(); sorted.slice(limit).forEach(i => sec.append(declLink(i))); };
    sec.append(more);
  }
  if (!ids.length) sec.append(h('div', { class: 'empty' }, '—'));
  return sec;
}

// ---------------------------------------------------------------- code view

let sourcesPromise: Promise<Record<string, string>> | null = null;
function loadSources(): Promise<Record<string, string>> {
  sourcesPromise ??= fetch(`${import.meta.env.BASE_URL}formal/${G.data.meta.sources ?? 'formal-sources.json'}`)
    .then(r => { if (!r.ok) throw new Error(String(r.status)); return r.json() as Promise<Record<string, string>>; })
    .catch(e => { sourcesPromise = null; throw e; });
  return sourcesPromise;
}

let resolveMap: Map<string, number> | null = null;
/** Identifier → declaration: exact short name, or a unique last component for a bare name. */
function resolveIdent(ident: string): number | undefined {
  if (!resolveMap) {
    resolveMap = new Map();
    const lastCount = new Map<string, number>();
    for (const d of G.data.decls) {
      const last = shortName(d.name).split('.').pop()!;
      lastCount.set(last, (lastCount.get(last) ?? 0) + 1);
    }
    for (const d of G.data.decls) {
      const short = shortName(d.name);
      resolveMap.set(short, d.id);
      if (short.startsWith('Physics.')) resolveMap.set(short.slice(8), d.id);
      const last = short.split('.').pop()!;
      if (lastCount.get(last) === 1 && !resolveMap.has(last)) resolveMap.set(last, d.id);
    }
  }
  const hit = resolveMap.get(ident);
  if (hit !== undefined) return hit;
  return undefined;
}

function linkRefs(el: HTMLElement) {
  el.addEventListener('click', ev => {
    const t = (ev.target as HTMLElement).closest<HTMLElement>('.tk-ref');
    if (t?.dataset.decl) select(Number(t.dataset.decl));
  });
  el.addEventListener('mouseover', ev => {
    const t = (ev.target as HTMLElement).closest<HTMLElement>('.tk-ref');
    const i = t?.dataset.decl ? Number(t.dataset.decl) : null;
    if (i !== state.hover && (i === null || visible[i])) { state.hover = i; draw(); }
  });
  el.addEventListener('mouseleave', () => { state.hover = null; draw(); });
}

function sourceSection(d: Decl): HTMLElement {
  const body = h('div', { class: 'code-view' });
  const toggle = h('button', { class: 'code-toggle mono', type: 'button', 'aria-expanded': String(state.showSource) },
    h('span', { class: 'chev' }, state.showSource ? '▾' : '▸'), `L${d.range[0]}–${d.range[1]}`,
    h('span', { class: 'muted' }, ` · ${d.range[1] - d.range[0] + 1} lines`));
  const fill = async () => {
    body.replaceChildren(h('div', { class: 'empty mono' }, 'loading source…'));
    try {
      const all = await loadSources();
      const text = all[G.data.modules[d.module].name];
      if (text === undefined) throw new Error('module not in formal-sources.json');
      const lines = text.split('\n').slice(d.range[0] - 1, d.range[1]);
      // The docstring is shown above; start the code after it.
      let start = 0;
      if (lines[0]?.trimStart().startsWith('/--')) {
        const end = lines.findIndex(l => l.includes('-/'));
        if (end >= 0 && end < lines.length - 1) start = end + 1;
      }
      const shown = lines.slice(start);
      const gutter = shown.map((_, k) => String(d.range[0] + start + k)).join('\n');
      const pre = h('pre', { class: 'code' });
      pre.innerHTML = highlightLean(shown.join('\n'), resolveIdent);
      linkRefs(pre);
      body.replaceChildren(h('div', { class: 'code-grid' }, h('pre', { class: 'gutter mono', 'aria-hidden': 'true' }, gutter), pre));
    } catch (e) {
      body.replaceChildren(h('div', { class: 'empty mono' }, `Source not available (${String(e)}). `,
        h('a', { href: sourceUrl(d), target: '_blank', rel: 'noopener' }, 'Open on GitHub ↗')));
    }
  };
  toggle.onclick = () => {
    state.showSource = !state.showSource;
    toggle.setAttribute('aria-expanded', String(state.showSource));
    toggle.querySelector('.chev')!.textContent = state.showSource ? '▾' : '▸';
    body.hidden = !state.showSource;
    if (state.showSource && !body.childElementCount) void fill();
  };
  body.hidden = !state.showSource;
  if (state.showSource) void fill();
  return h('section', { class: 'source' },
    h('div', { class: 'section-label' }, 'SOURCE',
      h('a', { class: 'gh-link', href: sourceUrl(d), target: '_blank', rel: 'noopener' }, 'GitHub ↗')),
    toggle, body);
}

function sourceUrl(d: Decl): string {
  const m = G.data.meta;
  return `${m.repo}/blob/${m.sha}/${G.data.modules[d.module].file}#L${d.range[0]}-L${d.range[1]}`;
}

function docUrl(path: string): string {
  const m = G.data.meta;
  return `${m.repo}/blob/${m.sha}/${path}`;
}

function renderDetail() {
  if (state.selected === null) { renderOverview(); return; }
  const d = G.data.decls[state.selected];
  const cat = CATEGORIES.find(c => c.id === d.category);
  const head = h('div', { class: 'detail-head' },
    h('div', { class: 'kind-line' },
      h('span', { class: `tag kind-${kindGroup(d.kind)}` }, KIND_TAG[d.kind] ?? '··'),
      h('span', { class: 'mono muted' }, d.kind),
      h('span', { class: 'sep' }, '·'),
      h('span', { class: 'mono muted' }, moduleShort(G.data.modules[d.module].name)),
      h('a', { class: 'src-link mono', href: sourceUrl(d), target: '_blank', rel: 'noopener', title: 'Source at the exported commit' },
        `L${d.range[0]}–${d.range[1]} ↗`)),
    h('h2', { class: 'decl-name mono' }, shortName(d.name)));
  const badges = h('div', { class: 'badges' });
  if (cat) { const b = h('span', { class: 'badge' }, cat.label); b.style.setProperty('--c', `var(${cat.color})`); badges.append(b); }
  if (d.audited) badges.append(h('span', { class: 'badge ok', title: '#print axioms guard in Audit.lean' }, 'Audit ✓'));
  if (d.sorry) badges.append(h('span', { class: 'badge bad' }, 'sorry'));
  if (d.native) badges.append(h('span', { class: 'badge bad' }, 'native'));
  const axioms = h('div', { class: 'axioms' }, h('span', { class: 'section-label inline' }, 'AXIOMS'));
  if (!d.axioms.length) axioms.append(h('span', { class: 'ax none' }, 'none'));
  for (const a of d.axioms) {
    const bad = a === 'sorryAx' || a.startsWith('Lean.ofReduce') || a === 'Lean.trustCompiler';
    axioms.append(h('span', { class: `ax ${bad ? 'bad' : ''}` }, a));
  }
  const stmt = h('pre', { class: 'statement' });
  stmt.innerHTML = highlightLean(d.statement, resolveIdent);
  linkRefs(stmt);
  const doc = h('div', { class: 'doc' });
  if (d.doc) doc.innerHTML = markdown(d.doc);
  else doc.append(h('span', { class: 'muted' }, 'No docstring.'));
  const isCenter = state.mode === 'ego' && state.selected === egoCenter;
  const egoBtn = h('button', { class: 'btn primary', type: 'button', title: 'Or double-click the node in the graph' },
    state.mode === 'ego' ? (isCenter ? 'Ego centre' : 'Refocus ego') : 'Ego graph (E)');
  if (isCenter) (egoBtn as HTMLButtonElement).disabled = true;
  egoBtn.onclick = () => void enterEgo();
  const users = G.inc[d.id].map(ei => G.edges[ei].src);
  const stmtDeps = d.typeDeps;
  const proofDeps = d.proofDeps;
  els.detail.replaceChildren(
    head, badges, axioms, claimSection(d) ?? '',
    h('div', { class: 'section-label' }, d.kind === 'theorem' ? 'STATEMENT' : 'SIGNATURE'), stmt,
    h('div', { class: 'section-label' }, 'DOCSTRING'), doc,
    sourceSection(d),
    h('div', { class: 'actions' }, egoBtn),
    depSection('STATEMENT USES', stmtDeps, 'sky'),
    depSection(d.kind === 'theorem' ? 'PROOF USES' : 'BODY USES', proofDeps, 'sky'),
    depSection('USED BY', users, 'accent'));
  els.detail.scrollTop = 0;
  document.body.classList.add('detail-open');
}

function statusPill(status?: string): HTMLElement {
  const map: Record<string, [string, string]> = {
    done: ['done', 'ok'], partial: ['partial', 'warn'], 'not-started': ['not started', 'muted'],
  };
  const [label, cls] = map[status ?? ''] ?? [status ?? '', 'muted'];
  return h('span', { class: `pill ${cls}` }, label);
}

function catalogDecls(item: CatalogItem): HTMLElement | null {
  const ids = (item.decls ?? []).map(n => G.byName.get(n)).filter((x): x is number => x !== undefined);
  if (!ids.length) return null;
  const box = h('div', { class: 'decl-chips' });
  for (const i of ids) {
    const b = h('button', { class: 'decl-chip mono', type: 'button' }, shortName(G.data.decls[i].name));
    b.onclick = () => select(i);
    box.append(b);
  }
  return box;
}

function renderOverview() {
  document.body.classList.remove('detail-open');
  const s = G.data.stats;
  const goals = h('div', { class: 'cards' });
  for (const g of G.data.goals) {
    goals.append(h('div', { class: 'card' },
      h('div', { class: 'card-head' }, h('span', { class: 'mono goal-id' }, g.id ?? ''), h('span', { class: 'card-title' }, g.title), statusPill(g.status)),
      h('p', { class: 'card-body doc' }, inlineMd(g.summary ?? '')),
      catalogDecls(g),
      g.doc ? h('a', { class: 'doc-link mono', href: docUrl(g.doc.split('#')[0]), target: '_blank', rel: 'noopener' }, `${g.doc.split('#')[0]} ↗`) : null));
  }
  const cats = h('div', { class: 'list' });
  const catCounts = new Map<string, number>();
  for (const d of G.data.decls) catCounts.set(d.category, (catCounts.get(d.category) ?? 0) + 1);
  for (const c of CATEGORIES) {
    const dot = h('span', { class: 'dot' });
    dot.style.background = `var(${c.color})`;
    cats.append(h('div', { class: 'list-row static' }, dot, h('span', { class: 'name' }, c.label), h('span', { class: 'right mono' }, String(catCounts.get(c.id) ?? 0))));
  }
  const axCounts = new Map<string, number>();
  for (const d of G.data.decls) {
    if (d.kind !== 'theorem') continue;
    const key = d.axioms.length ? d.axioms.join(', ') : 'none';
    axCounts.set(key, (axCounts.get(key) ?? 0) + 1);
  }
  const axList = h('div', { class: 'list' });
  [...axCounts].sort((a, b) => b[1] - a[1]).forEach(([k, v]) =>
    axList.append(h('div', { class: 'list-row static' }, h('span', { class: 'mono name small' }, k), h('span', { class: 'right mono' }, String(v)))));
  const hubs = h('div', { class: 'list' });
  for (const i of G.hubs.slice(0, 8)) hubs.append(declLink(i, `↓${G.inc[i].length}`));
  els.detail.replaceChildren(
    h('div', { class: 'detail-head' }, h('div', { class: 'kind-line' }, h('span', { class: 'mono muted' }, 'OVERVIEW')),
      h('h2', { class: 'decl-name' }, 'Exact placer in Lean 4'),
      h('p', { class: 'muted intro' }, `${s.decls} declarations, ${s.typeEdges} statement edges and ${s.proofEdges} proof-only edges, read from the Lean environment. Click a node, or press `,
        h('kbd', {}, '⌘K'), ' to search.')),
    h('div', { class: 'section-label' }, 'GOALS'), goals,
    h('div', { class: 'section-label' }, 'BY CATEGORY'), cats,
    h('div', { class: 'section-label' }, 'THEOREMS BY AXIOMS'), axList,
    h('div', { class: 'section-label' }, 'MOST USED'), hubs);
}

// ---------------------------------------------------------------- drawer: roadmap + unproved

function renderDrawer() {
  const road = h('div', { class: 'roadmap' });
  G.data.roadmap.forEach((r, idx) => {
    if (idx) road.append(h('span', { class: 'chevron' }, '›'));
    const step = h('div', { class: `road-step ${r.status ?? ''}` },
      h('div', { class: 'road-head' }, h('span', { class: 'mono road-id' }, r.id ?? ''), statusPill(r.status),
        ...(r.prs ?? []).map(p => h('a', { class: 'mono pr', href: `${G.data.meta.repo}/pull/${p}`, target: '_blank', rel: 'noopener' }, `#${p}`))),
      h('div', { class: 'road-title doc' }, inlineMd(r.title)));
    road.append(step);
  });
  const unproved = h('div', { class: 'unproved' });
  for (const u of G.data.unproved) {
    unproved.append(h('div', { class: 'diff-card' },
      h('div', { class: 'diff-title doc' }, inlineMd(u.title)),
      h('div', { class: 'diff-body muted' }, h('span', { class: 'chip-label' }, 'CHECKED BY '), inlineMd(u.checkedBy ?? '—')),
      u.doc ? h('a', { class: 'doc-link mono', href: docUrl(u.doc), target: '_blank', rel: 'noopener' }, `${u.doc} ↗`) : null));
  }
  els.drawer.replaceChildren(
    h('div', { class: 'drawer-col' }, h('div', { class: 'section-label' }, 'ROADMAP', h('span', { class: 'muted' }, 'M0–M6')), road),
    h('div', { class: 'drawer-col' }, h('div', { class: 'section-label' }, 'NOT PROVED', h('span', { class: 'muted' }, String(G.data.unproved.length))), unproved));
}

// ---------------------------------------------------------------- status bar

const perfEl = h('span', { class: 'status-item mono' });
const infoEl = h('span', { class: 'status-item mono' });
let layoutInfo = '';

function updateStatus() {
  let nv = 0, ne = 0;
  for (let i = 0; i < visible.length; i++) nv += visible[i];
  const list = state.mode === 'ego' ? egoEdges : G.edges;
  for (const e of list) if (edgeOk(e) && visible[e.src] && visible[e.dst]) ne++;
  infoEl.textContent = state.mode === 'ego' ? `ego · ${egoInfo}` : `${nv} nodes · ${ne} edges · ${layoutInfo}`;
}

function updateStatusPerf() {
  perfEl.textContent = `draw ${lastDrawMs.toFixed(1)} ms`;
}

function renderStatus() {
  const done = G.data.roadmap.filter(r => r.status === 'done').length;
  const roadBtn = h('button', { class: 'status-btn', type: 'button', title: 'Roadmap and the list of what is not proved' },
    h('span', { class: 'mono' }, `ROADMAP ${done}/${G.data.roadmap.length}`),
    h('span', { class: 'sep' }, '·'),
    h('span', { class: 'mono' }, `NOT PROVED ${G.data.unproved.length}`),
    h('span', { class: 'chev' }, state.drawer ? '▾' : '▴'));
  roadBtn.onclick = () => {
    state.drawer = !state.drawer;
    els.drawer.hidden = !state.drawer;
    renderStatus();
    requestAnimationFrame(resize);
  };
  const s = G.data.stats;
  els.status.replaceChildren(
    h('span', { class: `status-item ${s.sorry || s.native ? 'bad' : 'good'}` }, '●', h('span', { class: 'mono' }, s.sorry || s.native ? ' axiom warnings' : ' standard axioms only')),
    infoEl, perfEl, h('span', { class: 'grow' }), roadBtn);
}

// ---------------------------------------------------------------- search palette

let paletteIndex = 0;
let paletteResults: number[] = [];

function searchDecls(q: string): number[] {
  const s = q.trim().toLowerCase();
  if (!s) return G.hubs.slice(0, 0).concat(G.data.decls.filter(d => d.audited).slice(0, 30).map(d => d.id));
  const scored: [number, number][] = [];
  for (const d of G.data.decls) {
    const name = shortName(d.name).toLowerCase();
    const last = name.split('.').pop()!;
    let score = -1;
    if (last === s || name === s) score = 0;
    else if (last.startsWith(s)) score = 1;
    else if (name.includes(s)) score = 2;
    else if (d.statement.toLowerCase().includes(s)) score = 3;
    else if (d.doc?.toLowerCase().includes(s)) score = 4;
    if (score >= 0) scored.push([d.id, score * 1000 + name.length]);
  }
  return scored.sort((a, b) => a[1] - b[1]).slice(0, 80).map(x => x[0]);
}

function openPalette() {
  const input = h('input', { class: 'palette-input', type: 'text', placeholder: 'Theorem or definition name, or text in a statement or docstring', 'aria-label': 'Search declarations', spellcheck: 'false' });
  const results = h('div', { class: 'palette-results', role: 'listbox' });
  const foot = h('div', { class: 'palette-foot mono muted' }, '↑↓ move · ↵ select · ⇧↵ ego · esc close');
  const box = h('div', { class: 'palette', role: 'dialog', 'aria-label': 'Search' }, input, results, foot);
  els.palette.replaceChildren(box);
  els.palette.hidden = false;
  const renderResults = () => {
    paletteResults = searchDecls(input.value);
    paletteIndex = Math.min(paletteIndex, Math.max(0, paletteResults.length - 1));
    results.replaceChildren(...paletteResults.map((i, j) => {
      const d = G.data.decls[i];
      const row = h('div', { class: `palette-row ${j === paletteIndex ? 'active' : ''}`, role: 'option' },
        h('span', { class: `tag kind-${kindGroup(d.kind)}` }, KIND_TAG[d.kind] ?? '··'),
        h('span', { class: 'mono name' }, shortName(d.name)),
        h('span', { class: 'right mono muted' }, moduleShort(G.data.modules[d.module].name)));
      row.onmouseenter = () => { paletteIndex = j; results.querySelectorAll('.active').forEach(e => e.classList.remove('active')); row.classList.add('active'); };
      row.onclick = () => { closePalette(); select(i); };
      return row;
    }));
    if (!paletteResults.length) results.append(h('div', { class: 'empty' }, 'No match'));
    results.querySelector('.active')?.scrollIntoView({ block: 'nearest' });
  };
  input.oninput = () => { paletteIndex = 0; renderResults(); };
  input.onkeydown = e => {
    if (e.key === 'ArrowDown') { paletteIndex = Math.min(paletteResults.length - 1, paletteIndex + 1); renderResults(); e.preventDefault(); }
    else if (e.key === 'ArrowUp') { paletteIndex = Math.max(0, paletteIndex - 1); renderResults(); e.preventDefault(); }
    else if (e.key === 'Enter') {
      const i = paletteResults[paletteIndex];
      if (i !== undefined) {
        closePalette();
        if (e.shiftKey) { select(i, { refocus: false }); void enterEgo(i); } else select(i);
      }
    } else if (e.key === 'Escape') closePalette();
  };
  els.palette.onclick = e => { if (e.target === els.palette) closePalette(); };
  renderResults();
  input.focus();
}

function closePalette() {
  els.palette.hidden = true;
  els.palette.replaceChildren();
}

function bindKeys() {
  window.addEventListener('keydown', e => {
    const typing = (e.target as HTMLElement)?.tagName === 'INPUT';
    if ((e.key === 'k' || e.key === 'K') && (e.metaKey || e.ctrlKey)) { e.preventDefault(); if (els.palette.hidden) openPalette(); else closePalette(); return; }
    if (typing) return;
    if (e.key === '/') { e.preventDefault(); openPalette(); }
    else if (e.key === 'Escape') {
      if (!els.palette.hidden) closePalette();
      else if (state.mode === 'ego') void leaveEgo();
      else select(null);
    } else if (e.key === 'e' || e.key === 'E') { if (state.mode === 'ego') void leaveEgo(); else void enterEgo(); }
    else if (e.key === 'f' || e.key === 'F') fitVisible();
  });
}

// ---------------------------------------------------------------- boot

async function boot() {
  skeleton();
  els.stage.append(h('div', { class: 'loading mono' }, 'loading formal.json…'));
  // Graphviz (module anchors, ego view) loads while the data downloads.
  void loadViz();
  let data: FormalData;
  try {
    const res = await fetch(`${import.meta.env.BASE_URL}formal/formal.json`);
    if (!res.ok) throw new Error(`${res.status}`);
    data = await res.json() as FormalData;
  } catch (err) {
    els.stage.querySelector('.loading')!.replaceWith(h('div', { class: 'loading mono' },
      `No data (formal/formal.json: ${String(err)}). Run: cd formal && lake exe site-export --out ../tools/nbt-viewer/public/formal/formal.json`));
    return;
  }
  G = buildGraph(data);
  const n = data.decls.length;
  visible = new Uint8Array(n);
  refreshColors();
  renderChips(); renderCrumbs();
  els.stage.querySelector('.loading')!.textContent = `laying out ${n} declarations…`;
  await new Promise(r => setTimeout(r, 0));
  L = await globalLayout(G);
  layoutInfo = `layout ${(L.ms.anchors + L.ms.force).toFixed(0)} ms (dot ${L.ms.anchors.toFixed(0)} + force ${L.ms.forceWork.toFixed(0)} in worker)`;
  (window as unknown as Record<string, unknown>).__formalLayoutMs = L.ms;
  els.stage.querySelector('.loading')?.remove();
  px = Float64Array.from(L.x);
  py = Float64Array.from(L.y);
  recomputeVisible();
  renderRail(); renderSegments(); renderTools(); renderLegend(); renderDetail(); renderDrawer(); renderStatus();
  bindCanvas(); bindKeys();
  new ResizeObserver(() => resize()).observe(els.stage);
  resize();
  fit([...Array(n).keys()], false);
  updateStatus();
  readHash();
  window.addEventListener('hashchange', () => readHash());
}

void boot();
