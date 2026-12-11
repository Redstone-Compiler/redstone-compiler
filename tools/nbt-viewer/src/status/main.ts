// `/status`: every number is a minimum over a set of layouts (docs/formal_site_design.md §8).
// A relaxation (a superset of Spec) gives lower bounds, a subset (Φ, a witness) upper bounds,
// and a claim is as strong as the weakest link it rests on.
//
// Data, written into `public/status/` by `scripts/prepare-status.mjs`:
//   claims.json               formal/site/claims.json merged with docs/spec_relations.json, plus the
//                             computed `strength` / `weakest` of every relation and endpoint
//   fast_optimal_status.json  run values of tools/fast_opt_status/run.py (times of static/geo)

import '../formal/style.css';
import './style.css';
import { graphHref, navTabs } from '../formal/nav';

// ---------------------------------------------------------------- types

type Status = 'proved' | 'measured' | 'argued' | 'assumed' | 'unknown' | 'false';
interface SetDef { id: string; name: string; desc: string; role: string; docs?: string[]; source: string }
interface Relation {
  id: string; from: string; to: string; kind: string; status: Status; title: string; note: string;
  evidence: string[]; evidenceExt?: string[]; hyps: string[]; hypText: string[]; deps: string[];
  docs?: string[]; rust?: string[]; strength: Status; weakest: string[]; source: string;
}
interface Assumption {
  id: string; status: Status; title: string; summary: string; checkedBy?: string; docs?: string[];
  rust?: string[]; evidence?: string[]; scope?: string; strength: Status;
}
interface Endpoint {
  id: string; side: 'lower' | 'upper'; value: number | null; ge?: boolean; status: Status; title: string;
  evidence: string[]; evidenceExt?: string[]; hyps: string[]; hypText: string[]; deps: string[];
  docs?: string[]; rust?: string[]; run?: 'static' | 'geo'; check?: string; size?: string; note?: string;
  strength: Status; weakest: string[]; source?: string;
}
interface Interval {
  instance: string; mode: string; box: string; note?: string; lower: Endpoint; upper: Endpoint; alts: Endpoint[]; source: string;
}
interface View {
  statuses: { id: Status; title: string; summary: string }[];
  sets: SetDef[]; relations: Relation[]; assumptions: Assumption[];
  observations: { id: string; title: string; summary: string; docs?: string[] }[];
  intervals: Interval[];
  generated: { spec: string | null };
}
interface StatusRow {
  case: string; mode: string; static: number;
  geo: { exact: number | null; lower: number | null; secs: number | null; visits: number | null } | null;
}
interface StatusJson { meta: { when: string; host: string; commit: string }; rows: StatusRow[] }

const REPO = 'https://github.com/Redstone-Compiler/redstone-compiler';
const ORDER: Status[] = ['proved', 'measured', 'argued', 'assumed', 'unknown', 'false'];
const KO: Record<Status, string> = { proved: '증명', measured: '측정', argued: '논증', assumed: '가정', unknown: '모름', false: '거짓' };
const MODE_KO: Record<string, string> = { spec: 'Spec', 'spec-any': 'Spec (모든 핀)', 'phi-default': 'Φ 기본', 'phi-merged': 'Φ 병합' };
const MODE_ORDER = ['spec', 'spec-any', 'phi-default', 'phi-merged'];
const KIND_SYM: Record<string, string> = { subset: '⊆', 'strict-subset': '⊊', superset: '⊇', equal: '≈', none: '∥' };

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
function s<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {}, text?: string): SVGElementTagNameMap[K] {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text !== undefined) el.textContent = text;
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
function badge(st: Status, text?: string, onClick?: () => void, title?: string): HTMLElement {
  const el = h(onClick ? 'button' : 'span', { class: `badge st-${st}`, title: title ?? KO[st] }, text ?? KO[st]);
  if (onClick) { (el as HTMLButtonElement).type = 'button'; el.onclick = onClick; }
  return el;
}
function leanLink(name: string, ext = false): HTMLElement {
  const short = name.split('.').slice(-2).join('.');
  if (ext) return h('span', { class: 'lean-link ext', title: `${name} (RedstoneFormal 밖)` }, short);
  return h('a', { class: 'lean-link', href: graphHref(name), title: `${name}: 의존 그래프에서 열기` }, short);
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
  return h('span', { class: 'rust-ref', title: `Rust 테스트 ${name}` }, name);
}
function fmtSecs(x: number | null | undefined): string {
  if (x == null) return '—';
  if (x < 0.001) return '<1 ms';
  if (x < 1) return `${Math.round(x * 1000)} ms`;
  return `${x.toFixed(1)} s`;
}
const fmtVal = (e: Endpoint) => (e.value === null ? '?' : `${e.ge ? '≥' : ''}${e.value}`);

// ---------------------------------------------------------------- state

let V: View;
let S: StatusJson | null = null;
const setById = new Map<string, SetDef>();
const relById = new Map<string, Relation>();
const asmById = new Map<string, Assumption>();
const epById = new Map<string, { ep: Endpoint; iv: Interval }>();
const relNo = new Map<string, number>();
/** Elements that represent an id (map badges, list rows, number-line markers). */
const marks = new Map<string, Element[]>();
let detail: HTMLElement;
let current: string | null = null;
/** Instance filter of the number lines; `?inst=<name>` opens one instance. */
let shownInstance = new URLSearchParams(location.search).get('inst') ?? 'all';
let renderLines: () => void = () => {};

function mark(id: string, el: Element) {
  if (!marks.has(id)) marks.set(id, []);
  marks.get(id)!.push(el);
}
const setName = (id: string) => setById.get(id)?.name ?? id;
const relText = (r: Relation) => `${setName(r.from)} ${KIND_SYM[r.kind] ?? r.kind} ${setName(r.to)}`;
function titleOf(id: string): string {
  const r = relById.get(id); if (r) return relText(r);
  const a = asmById.get(id); if (a) return a.title;
  const e = epById.get(id); if (e) return `${e.iv.instance} · ${MODE_KO[e.iv.mode] ?? e.iv.mode} · ${e.ep.side === 'lower' ? '하한' : '상한'} ${fmtVal(e.ep)}`;
  return id;
}
function strengthOf(id: string): Status {
  return relById.get(id)?.strength ?? asmById.get(id)?.strength ?? epById.get(id)?.ep.strength ?? 'unknown';
}
/** Who depends on this relation/assumption (directly). */
function dependents(id: string): string[] {
  const out: string[] = [];
  for (const r of V.relations) if (r.deps.includes(id)) out.push(r.id);
  for (const [eid, { ep }] of epById) if (ep.deps.includes(id)) out.push(eid);
  return out;
}

// ---------------------------------------------------------------- selection and detail card

function select(id: string | null, scroll = false) {
  current = id;
  for (const els of marks.values()) for (const el of els) el.classList.remove('sel');
  if (id) for (const el of marks.get(id) ?? []) el.classList.add('sel');
  renderDetail();
  if (id) {
    const url = new URL(location.href);
    url.hash = id;
    history.replaceState(null, '', url);
    if (scroll) {
      const el = (marks.get(id) ?? [])[0] as HTMLElement | undefined;
      el?.scrollIntoView?.({ block: 'center' });
    }
  }
}

function idChip(id: string): HTMLElement {
  return badge(strengthOf(id), titleOf(id), () => select(id, true), `${id}: ${KO[strengthOf(id)]}`);
}

function evidenceGroups(lean: string[] = [], ext: string[] = [], rust: string[] = [], docs: string[] = []): HTMLElement {
  const box = h('div', {});
  const group = (k: string, items: HTMLElement[]) => {
    if (items.length) box.append(h('div', { class: 'ev-group' }, h('div', { class: 'k' }, k), h('div', { class: 'ev-list' }, ...items)));
  };
  group('Lean 정리', [...lean.map(n => leanLink(n)), ...ext.map(n => leanLink(n, true))]);
  group('Rust 테스트', rust.map(rustRef));
  group('문서', docs.map(docLink));
  return box;
}

function strengthLine(own: Status, strength: Status, weakest: string[]): HTMLElement {
  const line = h('div', { class: 'strength' },
    h('span', { class: 'k' }, '이 고리'), badge(own),
    h('span', { class: 'k' }, '→ 계산한 강도'), badge(strength));
  if (weakest.length) {
    const chain = h('div', { class: 'chain' }, h('span', { class: 'k' }, '가장 약한 고리까지'));
    weakest.forEach((w, i) => { if (i) chain.append(h('span', { class: 'arrow' }, '→')); chain.append(idChip(w)); });
    line.append(chain);
  }
  return line;
}

function hypsBlock(deps: string[], text: string[]): HTMLElement | null {
  if (!deps.length && !text.length) return null;
  const box = h('div', { class: 'ev-group' }, h('div', { class: 'k' }, '기대는 것 (가설)'));
  const list = h('div', { class: 'ev-list' });
  for (const d of deps) list.append(idChip(d));
  for (const t of text) list.append(h('span', { class: 'hyp-text' }, t));
  box.append(list);
  return box;
}

function renderDetail() {
  detail.replaceChildren();
  const id = current;
  if (!id) {
    detail.append(h('div', { class: 'empty-note' }, '지도의 관계(번호)나 수직선의 끝점을 누르면 근거가 여기에 나온다.'));
    return;
  }
  const r = relById.get(id);
  const a = asmById.get(id);
  const e = epById.get(id);
  if (r) {
    detail.append(
      h('div', { class: 'd-kind' }, `관계 ${relNo.get(r.id) ?? ''}`),
      h('h3', {}, relText(r)),
      h('div', { class: 'd-sub' }, r.title),
      strengthLine(r.status, r.strength, r.weakest),
      r.note ? h('p', { class: 'sum' }, md(r.note)) : '',
      hypsBlock(r.deps, r.hypText) ?? '',
      evidenceGroups(r.evidence, r.evidenceExt, r.rust, r.docs),
      r.source === 'spec' ? h('div', { class: 'd-src' }, '출처: docs/spec_relations.json') : '',
    );
  } else if (a) {
    const deps = dependents(a.id);
    detail.append(
      h('div', { class: 'd-kind' }, a.scope === 'global' ? '전역 전제' : '가정·전제'),
      h('h3', {}, a.title),
      h('div', { class: 'strength' }, h('span', { class: 'k' }, '상태'), badge(a.status)),
      h('p', { class: 'sum' }, md(a.summary)),
      a.checkedBy ? h('p', { class: 'checked' }, h('b', {}, '확인: '), md(a.checkedBy)) : '',
      evidenceGroups(a.evidence, [], a.rust, a.docs),
    );
    if (deps.length) {
      const list = h('div', { class: 'ev-list' });
      for (const d of deps) list.append(idChip(d));
      detail.append(h('div', { class: 'ev-group' }, h('div', { class: 'k' }, `이것에 직접 기대는 것 (${deps.length})`), list));
    }
  } else if (e) {
    const { ep, iv } = e;
    const row = S?.rows.find(x => `${x.case}.${({ default: 'phi-default', merged: 'phi-merged' } as Record<string, string>)[x.mode]}` === `${iv.instance}.${iv.mode}`);
    let run: HTMLElement | string = '';
    if (row && ep.run === 'static') run = h('div', { class: 'run-line' }, `실행: 정적 ${row.static} (${S!.meta.commit})`);
    if (row && ep.run === 'geo' && row.geo) {
      run = h('div', { class: 'run-line' }, `실행: geo ${row.geo.exact ?? `≥ ${row.geo.lower}`}, ${fmtSecs(row.geo.secs)}`
        + `${row.geo.visits ? `, ${row.geo.visits.toLocaleString()} 방문` : ''} (${S!.meta.commit})`);
    }
    const meta = [ep.check && `검사 ${ep.check}`, ep.size && `크기 ${ep.size}`].filter(Boolean).join(' · ');
    detail.append(
      h('div', { class: 'd-kind' }, `${iv.instance} · ${iv.box} · ${MODE_KO[iv.mode] ?? iv.mode} · ${ep.side === 'lower' ? '하한' : '상한'}`),
      h('h3', {}, h('span', { class: 'big' }, fmtVal(ep)), ' ', ep.title),
      strengthLine(ep.status, ep.strength, ep.weakest),
      ep.note ? h('p', { class: 'sum' }, md(ep.note)) : '',
      meta ? h('div', { class: 'run-line' }, meta) : '', run,
      hypsBlock(ep.deps, ep.hypText) ?? '',
      evidenceGroups(ep.evidence, ep.evidenceExt, ep.rust, ep.docs),
    );
    const others = [iv.lower, iv.upper, ...iv.alts].filter(x => x !== ep && x.value !== null);
    if (others.length) {
      const list = h('div', { class: 'ev-list' });
      for (const o of others) list.append(idChip(o.id));
      detail.append(h('div', { class: 'ev-group' }, h('div', { class: 'k' }, '같은 행의 다른 근거'), list));
    }
  } else {
    detail.append(h('div', { class: 'empty-note' }, `알 수 없는 id: ${id}`));
  }
}

// ---------------------------------------------------------------- header

function header(): HTMLElement {
  const themeBtn = h('button', { class: 'icon-btn', type: 'button', title: '밝은/어두운 테마', 'aria-label': 'Toggle theme' }, '◐');
  themeBtn.onclick = () => {
    const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('formal-theme', next); } catch { /* private mode */ }
  };
  const chips = h('div', { class: 'chips' });
  if (S) {
    chips.append(h('span', { class: 'chip', title: `fast_optimal_status.json: ${S.meta.host}` },
      h('span', { class: 'chip-label' }, 'RUN'), h('span', { class: 'chip-value' }, `${S.meta.commit} · ${S.meta.when.slice(0, 10)}`)));
  }
  return h('header', { class: 'topbar' },
    h('div', { class: 'top-left' }, h('span', { class: 'brand' }, 'λ'), navTabs('status'),
      h('nav', { class: 'crumbs' }, h('span', { class: 'crumb muted' }, 'redstone-compiler'), h('span', { class: 'sep' }, '/'),
        h('span', { class: 'crumb current' }, 'status'))),
    h('div', { class: 'top-right' }, chips, themeBtn));
}

function legend(): HTMLElement {
  const row = h('div', { class: 'legend-row' });
  for (const st of V.statuses) row.append(h('span', { title: st.summary }, badge(st.id), ' ', st.summary.split('.')[0]));
  return row;
}

// ---------------------------------------------------------------- set-inclusion map

/** Badge positions of the relations the map knows (viewBox 800 × 470). Others are list-only. */
const REL_POS: Record<string, [number, number]> = {
  'spec~physics': [606, 222],
  'phi-default~spec': [132, 196],
  'spec~phi-default': [104, 330],
  'phi-merged~spec': [448, 196],
  'spec~phi-merged': [476, 330],
  'phi-merged~phi-default': [290, 186],
  'phi-default~phi-merged': [290, 372],
};
const RELAX = ['classnet', 'static-bound', 'cnf', 'class-cnf'];

function mapSection(): HTMLElement {
  const W = 800, H = 470;
  const svg = s('svg', { class: 'map-svg', viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': '집합 포함 지도' });
  const addBadge = (rel: Relation, x: number, y: number, r = 12) => {
    const g = s('g', { class: `rel-badge st-${rel.strength}`, tabindex: 0 });
    g.append(s('title', {}, `${relNo.get(rel.id)}. ${relText(rel)}: ${KO[rel.strength]}`));
    g.append(s('circle', { cx: x, cy: y, r }));
    g.append(s('text', { x, y: y + 4, 'text-anchor': 'middle' }, String(relNo.get(rel.id))));
    g.addEventListener('click', ev => { ev.stopPropagation(); select(rel.id); });
    mark(rel.id, g);
    svg.append(g);
  };
  // relaxations: outer dashed region with one card per relaxation set
  svg.append(s('rect', { class: 'reg-relax', x: 8, y: 8, width: 572, height: 454, rx: 18 }));
  svg.append(s('text', { class: 'reg-label', x: 24, y: 30 }, '완화 (바깥) — 최소가 하한'));
  const relaxSets = RELAX.filter(id => setById.has(id));
  const cw = 128, cgap = 8, cx0 = 24, cy = 42;
  const rowsFor = ['spec', 'phi-default', 'phi-merged'];
  const shortName: Record<string, string> = { spec: 'Spec', 'phi-default': '기본', 'phi-merged': '병합' };
  relaxSets.forEach((sid, i) => {
    const x = cx0 + i * (cw + cgap);
    const g = s('g', { class: 'relax-card' });
    g.append(s('rect', { x, y: cy, width: cw, height: 62, rx: 9 }));
    g.append(s('title', {}, setById.get(sid)!.desc));
    g.append(s('text', { class: 'card-title', x: x + cw / 2, y: cy + 17, 'text-anchor': 'middle' }, setName(sid)));
    svg.append(g);
    rowsFor.forEach((from, j) => {
      const rel = relById.get(`${from}~${sid}`);
      const bx = x + 22 + j * 42, by = cy + 36;
      if (rel) addBadge(rel, bx, by, 10);
      else svg.append(s('circle', { class: 'rel-none', cx: bx, cy: by, r: 10 }));
      svg.append(s('text', { class: 'mini', x: bx, y: by + 22, 'text-anchor': 'middle' }, shortName[from]));
    });
  });
  // Spec
  svg.append(s('rect', { class: 'reg-spec', x: 36, y: 128, width: 516, height: 318, rx: 16 }));
  svg.append(s('text', { class: 'reg-label strong', x: 52, y: 152 }, 'Spec — 기준 문제'));
  svg.append(s('text', { class: 'reg-sub', x: 52, y: 170 }, setById.get('spec')?.source === 'spec'
    ? '의미론: Lean S0 (시뮬레이터 아님) · docs/spec_relations.json' : '정의 중 (pending)'));
  // Φ default / merged: overlapping, neither claimed inside the other
  svg.append(s('ellipse', { class: 'reg-phi d', cx: 222, cy: 290, rx: 142, ry: 98 }));
  svg.append(s('ellipse', { class: 'reg-phi m', cx: 358, cy: 290, rx: 142, ry: 98 }));
  svg.append(s('text', { class: 'reg-label strong', x: 150, y: 286, 'text-anchor': 'middle' }, 'Φ 기본'));
  svg.append(s('text', { class: 'reg-label strong', x: 430, y: 286, 'text-anchor': 'middle' }, 'Φ 병합'));
  svg.append(s('text', { class: 'reg-sub', x: 150, y: 304, 'text-anchor': 'middle' }, '안쪽 — 원소가 상한'));
  svg.append(s('text', { class: 'reg-sub', x: 430, y: 304, 'text-anchor': 'middle' }, '안쪽 — 원소가 상한'));
  svg.append(s('text', { class: 'reg-sub', x: 290, y: 294, 'text-anchor': 'middle' }, '겹침'));
  // physics
  svg.append(s('line', { class: 'link', x1: 552, y1: 222, x2: 640, y2: 222 }));
  svg.append(s('rect', { class: 'reg-phys', x: 640, y: 170, width: 150, height: 104, rx: 12 }));
  svg.append(s('text', { class: 'reg-label strong', x: 715, y: 205, 'text-anchor': 'middle' }, '물리'));
  svg.append(s('text', { class: 'reg-sub', x: 715, y: 224, 'text-anchor': 'middle' }, 'Rust 시뮬레이터'));
  svg.append(s('text', { class: 'reg-sub', x: 715, y: 241, 'text-anchor': 'middle' }, '(≈ 마인크래프트, 가정)'));
  for (const [id, [x, y]] of Object.entries(REL_POS)) {
    const rel = relById.get(id);
    if (rel) addBadge(rel, x, y);
  }
  svg.addEventListener('click', () => select(null));

  // relation list: the same numbers, readable names
  const list = h('ol', { class: 'rel-list' });
  for (const r of V.relations) {
    const li = h('li', { class: 'rel-row', tabindex: '0' },
      h('span', { class: `num st-${r.strength}` }, String(relNo.get(r.id))),
      h('span', { class: 'rel-name' }, relText(r)),
      badge(r.strength),
      r.status !== r.strength ? h('span', { class: 'muted small' }, `(고리 ${KO[r.status]})`) : '');
    li.onclick = () => select(r.id);
    li.onkeydown = ev => { if (ev.key === 'Enter') select(r.id); };
    mark(r.id, li);
    list.append(li);
  }
  return h('section', { class: 'panel-box' },
    h('h2', {}, '1. 집합 포함 지도'),
    h('p', { class: 'lede' }, '각 IR은 한 인스턴스의 배치 집합이다. ',
      h('b', {}, '바깥 = 하한, 안쪽 = 상한'),
      ': Spec을 넓힌 집합(완화)의 최소는 Spec 최적의 하한이고, 안쪽 집합의 원소(증인)는 상한이다. 번호는 집합 사이 관계이고 색은 계산한 강도다.'),
    h('div', { class: 'map-wrap' }, svg, list));
}

// ---------------------------------------------------------------- per-instance number lines

function lineSection(): HTMLElement {
  const instances = [...new Set(V.intervals.map(i => i.instance))];
  const picker = h('div', { class: 'seg' });
  const body = h('div', { class: 'lines' });
  const btn = (id: string, text: string) => {
    const b = h('button', { type: 'button', class: id === shownInstance ? 'on' : '' }, text);
    b.onclick = () => { shownInstance = id; renderLines(); };
    return b;
  };
  renderLines = () => {
    picker.replaceChildren(btn('all', '모두'), ...instances.map(i => btn(i, i)));
    body.replaceChildren();
    for (const m of [...marks.keys()]) if (epById.has(m)) marks.delete(m);
    for (const inst of instances) {
      if (shownInstance !== 'all' && shownInstance !== inst) continue;
      body.append(instanceBlock(inst, shownInstance !== 'all'));
    }
    if (current) for (const el of marks.get(current) ?? []) el.classList.add('sel');
  };
  renderLines();
  return h('section', { class: 'panel-box' },
    h('h2', {}, '2. 인스턴스별 수직선'),
    h('p', { class: 'lede' }, '한 행이 한 집합의 최소 블록 수다: [하한, 상한]. 끝점 색은 계산한 강도, 점선은 그쪽 끝을 모른다는 뜻이다. ',
      '작은 눈금은 같은 행의 다른(더 약하거나 더 작은) 근거다. 끝점을 누르면 근거 사슬이 나온다.'),
    picker, body);
}

function instanceBlock(inst: string, big: boolean): HTMLElement {
  const rows = V.intervals.filter(i => i.instance === inst)
    .sort((a, b) => MODE_ORDER.indexOf(a.mode) - MODE_ORDER.indexOf(b.mode));
  const vals = rows.flatMap(r => [r.lower, r.upper, ...r.alts]).map(e => e.value).filter((v): v is number => v !== null);
  const lo = Math.max(0, Math.min(...vals) - 1);
  const hi = Math.max(...vals) + 2;
  const boxes = [...new Set(rows.map(r => r.box).filter(b => b !== '—'))];
  const block = h('div', { class: `inst${big ? ' big' : ''}` });
  block.append(h('div', { class: 'line-row axis-row' },
    h('div', { class: 'inst-head' }, h('b', {}, inst), boxes.length ? h('div', { class: 'muted small' }, boxes.join(', ')) : ''),
    axisSvg(lo, hi), h('div', {})));
  for (const iv of rows) block.append(lineRow(iv, lo, hi, big));
  return block;
}

const LW = 640, PAD_L = 16, PAD_R = 26;
const xOf = (lo: number, hi: number) => (v: number) => PAD_L + ((v - lo) / (hi - lo)) * (LW - PAD_L - PAD_R);
const tickStep = (lo: number, hi: number) => (hi - lo > 24 ? 5 : hi - lo > 12 ? 2 : 1);

/** Shared scale of an instance: integer block counts above its rows. */
function axisSvg(lo: number, hi: number): SVGSVGElement {
  const x = xOf(lo, hi);
  const svg = s('svg', { class: 'line-svg axis-svg', viewBox: `0 0 ${LW} 18` });
  const step = tickStep(lo, hi);
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    svg.append(s('text', { class: 'gridlab', x: x(v), y: 13, 'text-anchor': 'middle' }, String(v)));
  }
  return svg;
}

function lineRow(iv: Interval, lo: number, hi: number, big: boolean): HTMLElement {
  const W = LW, H = big ? 40 : 32, padL = PAD_L, padR = PAD_R, y = big ? 24 : 19;
  const x = xOf(lo, hi);
  const svg = s('svg', { class: 'line-svg', viewBox: `0 0 ${W} ${H}` });
  svg.append(s('line', { class: 'axis', x1: padL, y1: y, x2: W - padR, y2: y }));
  const step = tickStep(lo, hi);
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    svg.append(s('line', { class: 'grid', x1: x(v), y1: y - 3, x2: x(v), y2: y + 3 }));
  }
  const L = iv.lower, U = iv.upper;
  const hasL = L.value !== null, hasU = U.value !== null;
  if (hasL && hasU) {
    svg.append(s('line', { class: 'span', x1: x(L.value!), y1: y, x2: x(U.value!), y2: y }));
  } else if (hasL) {
    svg.append(s('line', { class: 'span open', x1: x(L.value!), y1: y, x2: W - padR, y2: y }));
    svg.append(s('text', { class: 'q', x: W - padR + 8, y: y + 4 }, '?'));
  } else if (hasU) {
    svg.append(s('line', { class: 'span open', x1: padL, y1: y, x2: x(U.value!), y2: y }));
  } else {
    svg.append(s('line', { class: 'span open', x1: padL, y1: y, x2: W - padR, y2: y }));
  }
  const marker = (e: Endpoint, main: boolean, closed = false) => {
    if (e.value === null) return;
    // a closed interval draws `[` and `]` side by side so both colours stay visible
    const cx = x(e.value) + (closed ? (e.side === 'lower' ? -3 : 3) : 0);
    const g = s('g', { class: `ep st-${e.strength}${main ? ' main' : ' alt'}`, tabindex: 0 });
    g.append(s('title', {}, `${e.side === 'lower' ? '하한' : '상한'} ${fmtVal(e)}: ${e.title} — ${KO[e.strength]}`));
    if (main) {
      // [ for the lower end, ] for the upper end
      const d = e.side === 'lower' ? `M${cx + 5} ${y - 9} H${cx} V${y + 9} H${cx + 5}` : `M${cx - 5} ${y - 9} H${cx} V${y + 9} H${cx - 5}`;
      g.append(s('rect', { class: 'hit', x: cx - 9, y: y - 12, width: 18, height: 24 }));
      g.append(s('path', { d }));
      if (!(closed && e.side === 'upper')) g.append(s('text', { class: 'val', x: x(e.value), y: y - 12, 'text-anchor': 'middle' }, fmtVal(e)));
    } else {
      const dy = e.side === 'lower' ? 7 : -7;
      g.append(s('circle', { cx, cy: y + dy, r: 3.6 }));
    }
    g.addEventListener('click', ev => { ev.stopPropagation(); select(e.id); });
    mark(e.id, g);
    svg.append(g);
  };
  for (const a of iv.alts) marker(a, false);
  const closed = hasL && hasU && L.value === U.value;
  marker(L, true, closed);
  marker(U, true, closed);

  const sum = h('div', { class: 'row-sum' });
  const part = (e: Endpoint, word: string) => {
    if (e.value === null) return h('span', { class: 'muted' }, `${word} 모름`);
    const b = badge(e.strength, `${word} ${fmtVal(e)} · ${KO[e.strength]}`, () => select(e.id));
    mark(e.id, b);
    return b;
  };
  if (!hasL && !hasU) {
    sum.append(h('span', { class: 'muted small', title: iv.note ?? '' }, '하한·상한 모름'));
  } else {
    if (hasL && hasU && L.value === U.value) sum.append(h('span', { class: 'closed' }, '같음 '));
    sum.append(part(L, '하한'), ' ', part(U, '상한'));
    // when a headline end is weaker than proved, also show the best proved interval of the row
    if (L.strength !== 'proved' || U.strength !== 'proved') {
      const proved = [L, U, ...iv.alts].filter(e => e.strength === 'proved' && e.value !== null);
      const pl = proved.filter(e => e.side === 'lower').map(e => e.value!);
      const pu = proved.filter(e => e.side === 'upper').map(e => e.value!);
      if (pl.length || pu.length) {
        sum.append(' ', h('span', { class: 'proved-iv', title: '증명된 끝점만으로 된 구간' },
          `증명 [${pl.length ? Math.max(...pl) : '?'}, ${pu.length ? Math.min(...pu) : '?'}]`));
      }
    }
  }
  const label = h('div', { class: 'row-label' }, MODE_KO[iv.mode] ?? iv.mode);
  if (iv.note) label.title = iv.note;
  const row = h('div', { class: `line-row mode-${iv.mode}` }, label, svg, sum);
  if (iv.note && big) row.append(h('div', { class: 'row-note' }, md(iv.note)));
  return row;
}

// ---------------------------------------------------------------- notes and premises

function notesSection(): HTMLElement {
  const box = h('section', { class: 'panel-box' }, h('h2', {}, '3. 읽기 전에'));
  for (const o of V.observations) {
    box.append(h('div', { class: 'obs' }, h('b', {}, o.title), ' ', md(o.summary), ' ', ...(o.docs ?? []).map(docLink)));
  }
  const list = h('div', { class: 'ev-list asm-list' });
  for (const st of ORDER) for (const a of V.assumptions.filter(x => x.status === st)) list.append(idChip(a.id));
  box.append(h('details', { class: 'asm' }, h('summary', {}, `가정·전제 ${V.assumptions.length}개 (약한 것부터는 아래, 누르면 오른쪽에 나온다)`), list));
  return box;
}

// ---------------------------------------------------------------- boot

async function boot() {
  const app = document.getElementById('app')!;
  const base = import.meta.env.BASE_URL;
  try {
    V = await (await fetch(`${base}status/claims.json`)).json();
  } catch (err) {
    app.append(header(), h('div', { class: 'empty-note' }, `status/claims.json을 읽지 못했다: ${err}`));
    return;
  }
  try {
    const r = await fetch(`${base}status/fast_optimal_status.json`);
    if (r.ok) S = await r.json();
  } catch { /* optional */ }
  for (const x of V.sets) setById.set(x.id, x);
  V.relations.forEach((r, i) => { relById.set(r.id, r); relNo.set(r.id, i + 1); });
  for (const a of V.assumptions) asmById.set(a.id, a);
  for (const iv of V.intervals) for (const ep of [iv.lower, iv.upper, ...iv.alts]) epById.set(ep.id, { ep, iv });

  detail = h('aside', { class: 'side-card panel-box' });
  const intro = h('div', { class: 'intro' },
    h('h1', {}, '무엇이 어디까지 증명됐나'),
    h('p', { class: 'lede' }, '모든 숫자는 어떤 배치 집합 위의 최소다. ', h('b', {}, '바깥 = 하한, 안쪽 = 상한.'),
      ' 주장의 강도는 손으로 붙이지 않고, 기대는 고리 중 가장 약한 것으로 계산한다. ',
      h('b', {}, 'Spec의 의미론은 Lean S0'), '이다(Rust 시뮬레이터가 아니다; 둘은 SwitchGap 허용 세계에서 같다고 측정했다).'),
    legend());
  const main = h('div', { class: 'col' }, intro, mapSection(), lineSection(), notesSection());
  app.append(header(), h('div', { class: 'page' }, h('div', { class: 'layout' }, main, detail)));

  const fromHash = () => {
    const id = decodeURIComponent(location.hash.slice(1));
    if (!id) { renderDetail(); return; }
    const e = epById.get(id);
    if (e && shownInstance !== 'all' && shownInstance !== e.iv.instance) { shownInstance = e.iv.instance; renderLines(); }
    if (relById.has(id) || asmById.has(id) || e) select(id, true);
    else {
      // an interval id `<instance>.<mode>` selects its lower end
      const iv = V.intervals.find(i => `${i.instance}.${i.mode}` === id);
      if (iv) select(iv.lower.id, true); else renderDetail();
    }
  };
  window.addEventListener('hashchange', fromHash);
  fromHash();
}

boot();
