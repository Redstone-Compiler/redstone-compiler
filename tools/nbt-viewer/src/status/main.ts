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

function mark(id: string, el: Element) {
  if (!marks.has(id)) marks.set(id, []);
  marks.get(id)!.push(el);
}
const setName = (id: string) => setById.get(id)?.name ?? id;
const relText = (r: Relation) => `${setName(r.from)} ${KIND_SYM[r.kind] ?? r.kind} ${setName(r.to)}`;
function titleOf(id: string): string {
  const st0 = setById.get(id); if (st0 && !relById.has(id)) return st0.name;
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
    detail.append(h('div', { class: 'empty-note' }, '상자나 화살표를 누르면 근거가 여기에 나온다.'));
    return;
  }
  if (renderIrDetail(id)) return;
  const r = relById.get(id);
  const a = asmById.get(id);
  const e = epById.get(id);
  if (r) {
    detail.append(
      h('div', { class: 'd-kind' }, '관계'),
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
  } else if (setById.has(id)) {
    const st = setById.get(id)!;
    const rels = V.relations.filter(x => x.from === id || x.to === id);
    const list = h('div', { class: 'ev-list' });
    for (const x of rels) list.append(idChip(x.id));
    detail.append(
      h('div', { class: 'd-kind' }, '집합'),
      h('h3', {}, st.name),
      h('p', { class: 'sum' }, md(st.desc)),
      evidenceGroups([], [], [], st.docs),
      rels.length ? h('div', { class: 'ev-group' }, h('div', { class: 'k' }, `이 집합의 관계 (${rels.length})`), list) : '',
    );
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


// ---------------------------------------------------------------- IR spine

/**
 * The IR spine (docs/ir_hierarchy.md), read from `formal/ir.json` that `lake exe site-export`
 * writes from `formal/RedstoneFormal/IR/Registry.lean`. Three levels around the hub World/Spec:
 * IRs above it find layouts (they need soundness: a solution decodes into Spec), IRs below it
 * prove impossibility (they need completeness: every Spec member gets in). Each bridge is one
 * edge, and its status is computed by Lean: proved, false (negation proved) or open.
 */
interface IrRef { name: string; file: string; audited: boolean }
interface IrNode { id: string; name: string; level: 'above' | 'world' | 'below'; note: string; file: string; sets: IrRef[]; formats?: string[]; experimental?: boolean }
interface IrBridge {
  id: string; ir: string; from: string; to: string; kind: string; direction: string; spine: boolean;
  status: 'proved' | 'false' | 'open'; note: string; statement: IrRef; theorem: IrRef | null; negation: IrRef | null;
  hypotheses: { decls: string[]; claims: string[] };
  conditional?: { binder: string; claim: string }[]; counterexample?: string; variants?: { decl: string; label: string }[];
}
interface IrLateral { id: string; from: string; to: string; status: string; theorems: string[]; note: string }
interface IrSpine { irs: IrNode[]; bridges: IrBridge[]; lateral?: IrLateral[]; rules: string[]; stats: Record<string, number>; meta: { sha: string; doc: string } }

let IRS: IrSpine | null = null;
const irById = new Map<string, IrNode>();
const bridgeById = new Map<string, IrBridge>();

const IR_KO: Record<string, [string, string]> = {
  phi: ['Φ 배정', '배치기 모델 · κ'],
  cnf: ['CNF', 'SAT 입력'],
  witness: ['증인', '직접 적은 배치'],
  'phi-on': ['PhiOn', '경우 일부만 (실험)'],
  'survivor-wit': ['생존 증인 Wit', '실험'],
  spec: ['World · Spec', '기준 (hub)'],
  realizes: ['Realizes', '탐색 트리 S0–S4의 명세'],
  'exact-layout': ['DustExact 배치', '탐색 트리 S5의 명세'],
  'static-bound': ['정적 하한', '개수 요약'],
  'classnet-merged': ['병합 네트워크', 'ClassNetM · 전체 어휘'],
  'classnet-default': ['기본 네트워크', 'ClassNet'],
  'classnet-merged-netlist': ['병합 네트워크', '넷리스트 어휘 (실험)'],
  'geo-cert': ['GeoCert 트리', '실험'],
  frontier: ['경계 요약', '실험'],
};
const KIND_KO: Record<string, string> = {
  sound: '건전', complete: '완전', optComplete: '최소 보존', contains: '포함',
  projects: '사영', transfers: '하한 이전', refutes: '반박 이전',
  containsUpTo: '비용 이하로 포함', transfersUpTo: '하한 이전',
};
const ST_IR: Record<string, { cls: Status; mark: string; ko: string }> = {
  proved: { cls: 'proved', mark: '✓', ko: '증명' },
  false: { cls: 'false', mark: '✗', ko: '거짓' },
  open: { cls: 'unknown', mark: '?', ko: '열림' },
};
const SPINE_POS: Record<string, [number, number]> = {
  witness: [200, 105], 'survivor-wit': [370, 105], phi: [550, 105], cnf: [760, 105], 'phi-on': [940, 105],
  realizes: [290, 330], spec: [550, 330], 'exact-layout': [810, 330],
  'static-bound': [130, 575], 'classnet-merged': [300, 575], 'classnet-default': [470, 575],
  'classnet-merged-netlist': [640, 575], 'geo-cert': [810, 575], frontier: [980, 575],
};
const SNW = 148, SNH = 44;

function bridgeTitle(b: IrBridge): string {
  return `${IR_KO[b.from]?.[0] ?? b.from} → ${IR_KO[b.to]?.[0] ?? b.to}: ${KIND_KO[b.kind] ?? b.kind} ${ST_IR[b.status].ko}`;
}

function spineSection(): HTMLElement {
  const box = h('section', { class: 'panel-box stack-box' });
  if (!IRS) {
    box.append(h('h2', {}, 'IR 계층'), h('div', { class: 'empty-note' }, 'formal/ir.json이 없다 (lake exe site-export가 만든다).'));
    return box;
  }
  const W = 1100, H = 640;
  const svg = s('svg', { class: 'stack-svg spine-svg', viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'IR 계층과 다리' });
  const defs = s('defs');
  const mk = s('marker', { id: 'spn-arrow', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' });
  mk.append(s('path', { d: 'M1 1L9 5L1 9', fill: 'none', stroke: 'context-stroke', 'stroke-width': 1.6, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
  defs.append(mk);
  svg.append(defs);

  const bands: [number, number, string, string, string][] = [
    [20, 170, 'ly-phi', '위 · 배치를 찾는 IR', '해를 풀면 정답이어야 한다 → 건전성'],
    [200, 460, 'ly-spec', 'World · 기준', '최종 숫자는 여기 (Spec) 기준으로만'],
    [490, 630, 'ly-mrelax', '아래 · 불가능을 증명하는 IR', '모든 정답이 들어와야 한다 → 완전성'],
  ];
  for (const [y0, y1, cls, t, sub] of bands) {
    svg.append(s('rect', { class: `band ${cls}`, x: 8, y: y0, width: W - 16, height: y1 - y0, rx: 14 }));
    svg.append(s('text', { class: 'band-title', x: 24, y: y0 + 26 }, t));
    svg.append(s('text', { class: 'band-sub', x: 24, y: y0 + 44 }, sub));
  }

  const pos = (id: string) => { const [x, y] = SPINE_POS[id] ?? [W / 2, H / 2]; return { x, y }; };
  const pairKey = (b: IrBridge) => [b.from, b.to].sort().join('|');
  const groups = new Map<string, IrBridge[]>();
  for (const b of IRS.bridges) { const k = pairKey(b); if (!groups.has(k)) groups.set(k, []); groups.get(k)!.push(b); }
  const edgeLayer = s('g'), chipLayer = s('g');
  const byNode = new Map<string, Element[]>();
  const tag = (k: string, el: Element) => { if (!byNode.has(k)) byNode.set(k, []); byNode.get(k)!.push(el); };

  for (const l of IRS.lateral ?? []) {
    if (!(l.from in SPINE_POS) || !(l.to in SPINE_POS)) continue;
    const a = pos(l.from), c = pos(l.to);
    const d = `M${a.x} ${a.y} C${a.x} ${(a.y + c.y) / 2}, ${c.x} ${(a.y + c.y) / 2}, ${c.x} ${c.y}`;
    const g = s('g', { class: 'lateral-g' });
    g.append(s('title', {}, `옆 다리 (World를 거치지 않음): ${l.id}\n${l.note}`), s('path', { class: 'lateral', d }));
    edgeLayer.append(g);
    tag(l.from, g); tag(l.to, g);
  }
  for (const list of groups.values()) {
    list.forEach((b, k) => {
      const a = pos(b.from), c = pos(b.to), n = list.length;
      const off = (k - (n - 1) / 2) * 24;
      const dx = c.x - a.x, dy = c.y - a.y;
      let x1: number, y1: number, x2: number, y2: number, c1x: number, c1y: number, c2x: number, c2y: number;
      const horiz = Math.abs(dx) > Math.abs(dy) * 1.4;
      if (horiz) {
        const r = dx > 0 ? 1 : -1;
        x1 = a.x + r * SNW / 2; x2 = c.x - r * SNW / 2; y1 = a.y + off; y2 = c.y + off;
        [c1x, c1y, c2x, c2y] = [(x1 + x2) / 2, y1, (x1 + x2) / 2, y2];
      } else {
        const r = dy > 0 ? 1 : -1;
        y1 = a.y + r * SNH / 2; y2 = c.y - r * SNH / 2; x1 = a.x + off; x2 = c.x + off;
        [c1x, c1y, c2x, c2y] = [x1, (y1 + y2) / 2, x2, (y1 + y2) / 2];
      }
      const d = `M${x1} ${y1} C${c1x} ${c1y}, ${c2x} ${c2y}, ${x2} ${y2}`;
      const st = ST_IR[b.status];
      // chips of one pair are stacked along the edge, one row each
      let mx: number, my: number;
      if (horiz) {
        mx = (x1 + x2) / 2 + (k - (n - 1) / 2) * 0; my = bez(0.5, y1, c1y, c2y, y2);
      } else {
        // a bundle of three or more gets one tidy column of chips on its centre line;
        // other chips sit just before the arrow head, where the targets are spread out
        my = n >= 3 ? (y1 + y2) / 2 + (k - (n - 1) / 2) * 24 : y2 - Math.sign(y2 - y1) * (34 + k * 24);
        mx = n >= 3 ? (a.x + c.x) / 2 : bez(solveT(my, y1, c1y, c2y, y2), x1, c1x, c2x, x2);
      }
      const g = s('g', { class: `edge-g st-${st.cls}${b.spine ? '' : ' off-spine'}`, tabindex: 0 });
      g.append(s('title', {}, bridgeTitle(b)),
        s('path', { class: `edge st-${st.cls}`, d, 'marker-end': 'url(#spn-arrow)' }),
        s('path', { class: 'edge-hit', d }));
      edgeLayer.append(g);
      const nh = b.hypotheses.decls.length + b.hypotheses.claims.length;
      const cond = (b.conditional ?? []).length > 0;
      const label = `${KIND_KO[b.kind] ?? b.kind} ${st.mark}${cond ? '*' : ''}${nh ? ` · ${nh}` : ''}`;
      const cw = 16 + [...label].length * 9;
      const cg = s('g', { class: `edge-chip st-${st.cls}`, tabindex: 0 });
      cg.append(s('title', {}, bridgeTitle(b) + (b.note ? `\n${b.note}` : '')),
        s('rect', { x: mx - cw / 2, y: my - 10, width: cw, height: 20, rx: 10 }),
        s('text', { x: mx, y: my + 4, 'text-anchor': 'middle' }, label));
      chipLayer.append(cg);
      for (const el of [g, cg]) {
        el.addEventListener('click', ev => { ev.stopPropagation(); select(b.id); });
        el.addEventListener('mouseenter', () => focus([g, cg]));
        el.addEventListener('mouseleave', () => focus(null));
        mark(b.id, el); tag(b.from, el); tag(b.to, el);
      }
    });
  }
  svg.append(edgeLayer);
  for (const ir of IRS.irs) {
    if (!(ir.id in SPINE_POS)) continue;
    const { x, y } = pos(ir.id);
    const [ko, sub] = IR_KO[ir.id] ?? [ir.name, ''];
    const g = s('g', { class: `node${ir.id === 'spec' ? ' node-spec' : ''}${ir.experimental ? ' node-exp' : ''}`, tabindex: 0 });
    g.append(s('title', {}, `${ir.name}\n${ir.note}`),
      s('rect', { x: x - SNW / 2, y: y - SNH / 2, width: SNW, height: SNH, rx: 9 }),
      s('text', { class: 'n-title', x, y: y - 3, 'text-anchor': 'middle' }, ko),
      s('text', { class: 'n-sub', x, y: y + 13, 'text-anchor': 'middle' }, sub));
    g.addEventListener('click', ev => { ev.stopPropagation(); select(`ir:${ir.id}`); });
    g.addEventListener('mouseenter', () => focus(byNode.get(ir.id) ?? []));
    g.addEventListener('mouseleave', () => focus(null));
    mark(`ir:${ir.id}`, g);
    svg.append(g);
  }
  svg.append(chipLayer);
  const focus = (els: Element[] | null) => {
    svg.classList.toggle('focusing', !!els);
    for (const el of svg.querySelectorAll('.lit')) el.classList.remove('lit');
    if (els) for (const el of els) el.classList.add('lit');
  };

  const stats = IRS.stats;
  box.append(
    h('div', { class: 'stack-key' },
      h('span', {}, h('b', {}, `다리 ${IRS.bridges.length}개`), ` · 증명 ${stats.proved ?? 0} · 거짓 ${stats.false ?? 0} · 열림 ${stats.open ?? 0} · 거짓 중 ${(stats as any).sharedCounterexamples?.nand8?.length ?? 0}개는 같은 반례(8블록 NAND)`,
        ' · 상태는 Lean이 계산 (정리가 있으면 증명, 부정이 증명되면 거짓, 둘 다 없으면 열림)'),
      h('span', {}, h('b', {}, '선'), ' ', badge('proved', '✓ 증명'), ' ', badge('false', '✗ 거짓 (반례)'), ' ', badge('unknown', '? 열림'),
        ' · * = 컴파일된 검사기 실행에 기댐 · 칩의 숫자 = 기대는 조건 수 · 흐린 점선 = World를 거치지 않는 옆 다리 · 점선 상자 = 다리 없는 실험 IR')),
    svg);
  return box;
}

function renderIrDetail(id: string): boolean {
  const b = bridgeById.get(id);
  const ir = id.startsWith('ir:') ? irById.get(id.slice(3)) : undefined;
  const ref = (r: IrRef | null | undefined) => (r ? leanLink(r.name) : '');
  if (b) {
    const st = ST_IR[b.status];
    const hyp = h('div', { class: 'ev-list' });
    for (const d of b.hypotheses.decls) hyp.append(leanLink(d));
    for (const c of b.hypotheses.claims) hyp.append(asmById.has(c) ? idChip(c) : h('span', { class: 'hyp-text' }, c));
    detail.append(
      h('div', { class: 'd-kind' }, `다리 · ${b.spine ? 'World를 거침' : 'World를 거치지 않음'}`),
      h('h3', {}, bridgeTitle(b)),
      h('div', { class: 'strength' }, h('span', { class: 'k' }, '상태 (Lean 계산)'), badge(st.cls, `${st.mark} ${st.ko}`)),
      b.note ? h('p', { class: 'sum' }, md(b.note)) : '',
      b.counterexample ? h('p', { class: 'sum' }, h('b', {}, '반례: '), b.counterexample) : '',
      (b.conditional ?? []).length ? h('p', { class: 'sum' }, h('b', {}, '조건부: '), (b.conditional ?? []).map(c => `${c.binder} → ${c.claim}`).join(', ')) : '',
      h('div', { class: 'ev-group' }, h('div', { class: 'k' }, '명제'), h('div', { class: 'ev-list' }, ref(b.statement))),
      b.theorem ? h('div', { class: 'ev-group' }, h('div', { class: 'k' }, '증명'), h('div', { class: 'ev-list' }, ref(b.theorem))) : '',
      b.negation ? h('div', { class: 'ev-group' }, h('div', { class: 'k' }, '반박 (부정의 증명)'), h('div', { class: 'ev-list' }, ref(b.negation))) : '',
      hyp.childElementCount ? h('div', { class: 'ev-group' }, h('div', { class: 'k' }, '기대는 것'), hyp) : '',
      evidenceGroups([], [], [], [IRS!.meta.doc]),
    );
    return true;
  }
  if (ir) {
    const list = h('div', { class: 'ev-list' });
    for (const x of IRS!.bridges.filter(x => x.ir === ir.id)) {
      const st = ST_IR[x.status];
      list.append(badge(st.cls, `${KIND_KO[x.kind] ?? x.kind} ${st.mark}`, () => select(x.id), bridgeTitle(x)));
    }
    detail.append(
      h('div', { class: 'd-kind' }, `IR · ${({ above: '위', world: 'World', below: '아래' } as Record<string, string>)[ir.level]}`),
      h('h3', {}, ir.name),
      ir.note ? h('p', { class: 'sum' }, md(ir.note)) : '',
      ir.experimental ? h('p', { class: 'sum' }, '실험 IR: World로 가는 다리가 아직 없어서 이 IR의 숫자는 결과로 세지 않는다.') : '',
      h('div', { class: 'ev-group' }, h('div', { class: 'k' }, 'Lean 정의'), h('div', { class: 'ev-list' }, ...ir.sets.map(r => leanLink(r.name)))),
      (ir.formats ?? []).length ? h('div', { class: 'ev-group' }, h('div', { class: 'k' }, '증명서 형식'), h('div', { class: 'ev-list' }, ...(ir.formats ?? []).map(n => leanLink(n)))) : '',
      list.childElementCount ? h('div', { class: 'ev-group' }, h('div', { class: 'k' }, '다리'), list) : '',
    );
    return true;
  }
  return false;
}

// ---------------------------------------------------------------- layer stack

/**
 * One long picture of every set and every relation (docs/formal_site_design.md §8).
 * Rows are layers, from the game at the top to the model and its relaxations at the bottom.
 * An edge points from the smaller set to the bigger one (⊆), so an arrow into Spec from below
 * is soundness and an arrow from Spec down is completeness. Colour and dash are the edge's own
 * status; a small number on the chip counts the hypotheses it carries.
 * Positions are fixed by hand so the picture does not move between builds.
 */
interface Layer { title: string; sub: string; y: number; cls: string }
const LAYERS: Layer[] = [
  { title: '물리', sub: '게임과 그 흉내', y: 70, cls: 'ly-phys' },
  { title: 'Spec', sub: 'Lean S0로 정의한 정답', y: 260, cls: 'ly-spec' },
  { title: 'Spec을 감싸는 완화', sub: '하한 = 진짜 최소의 하한', y: 450, cls: 'ly-relax' },
  { title: '배치기 모델 Φ', sub: '건전, 그러나 불완전', y: 640, cls: 'ly-phi' },
  { title: 'Φ만 감싸는 완화', sub: '하한 = 모델 안 최소의 하한', y: 830, cls: 'ly-mrelax' },
];
/** set id → [layer, x, label, sub]. `minecraft` and `rsdsl` are not sets of the data; their edges are the global premises. */
const NODES: Record<string, [number, number, string, string]> = {
  minecraft: [0, 450, '마인크래프트', '실제 게임'],
  physics: [0, 700, 'Rust 시뮬레이터', '차분 테스트 상대'],
  'spec-face': [1, 450, 'Spec (면 핀)', 'facePins'],
  spec: [1, 700, 'Spec (경계 핀)', 'phiPins · 기준'],
  'spec-any': [1, 950, 'Spec (모든 핀)', 'anyPins'],
  'static-bound': [2, 250, '정적 하한', 'blockBoundSupp'],
  'torch-bound': [2, 390, '토치 하한', 'TorchBound'],
  classnet: [2, 530, '클래스 네트워크', 'ClassNetM · 전체 어휘'],
  'trees-s0s4': [2, 960, '탐색 트리 S0–S4', 'NoLayoutWithin'],
  realizes: [2, 1100, 'Search.Realizes', '트리의 명세'],
  rsdsl: [3, 250, 'rsdsl Φ', '배치기 실제 규칙'],
  'phi-default': [3, 560, 'Φ 기본', 'PhiAdm formula'],
  'phi-merged': [3, 840, 'Φ 병합', 'PhiAdm mergedDust'],
  witnesses: [3, 1100, 'Lean 증인', 'nand8 · xor14 · …'],
  'classnet-default': [4, 250, '클래스 네트워크', '기본 · GeoTight/Cert'],
  'trees-s5': [4, 420, '탐색 트리 S5', 'DustExact'],
  lrat: [4, 590, 'LRAT 인증서', 'lrat-check'],
  cnf: [4, 760, 'Rust CNF', 'SAT 입력'],
  'class-cnf': [4, 930, '클래스 CNF', 'N3'],
  'classnetm-netlist': [4, 1100, '클래스 네트워크', '병합 · 넷리스트 어휘'],
};
const NW = 132, NH = 48;

interface Edge {
  id: string; small: string; big: string; sym: string; status: Status; hyps: string[];
  title: string; strict: boolean; arrow: boolean;
}

function stackEdges(): Edge[] {
  const strict = new Set(V.relations.filter(r => r.kind === 'strict-subset').map(r => `${r.from}|${r.to}`));
  const out: Edge[] = [];
  for (const r of V.relations) {
    if (r.kind === 'strict-subset') continue; // folded into its base edge as ⊊
    if (!(r.from in NODES) || !(r.to in NODES)) continue;
    let small = r.from, big = r.to, sym = '⊆', arrow = true;
    if (r.kind === 'superset') { small = r.to; big = r.from; }
    if (r.kind === 'equal') { sym = '≈'; arrow = false; }
    if (r.kind === 'none') { sym = '⊄'; arrow = false; }
    if (r.status === 'false' && r.kind === 'subset') sym = '⊄';
    const isStrict = strict.has(`${r.from}|${r.to}`);
    if (isStrict && sym === '⊆') sym = '⊊';
    out.push({ id: r.id, small, big, sym, status: r.status, hyps: r.deps.filter(d => !d.endsWith('.strict')),
      title: `${setName(r.from)} ${KIND_SYM[r.kind] ?? r.kind} ${setName(r.to)} — ${KO[r.status]}`, strict: isStrict, arrow });
  }
  // global premises as edges of their own (click opens the assumption)
  const g = (id: string, a: string, b: string, t: string) => {
    const asm = asmById.get(id);
    if (asm) out.push({ id, small: a, big: b, sym: '≈', status: asm.status, hyps: [], title: `${t} — ${KO[asm.status]}`, strict: false, arrow: false });
  };
  g('A-minecraft', 'physics', 'minecraft', 'Rust 시뮬레이터 ≈ 마인크래프트');
  g('A-transcription', 'rsdsl', 'phi-default', 'rsdsl Φ ≈ Lean Φ 기본 (전사)');
  g('A-transcription', 'rsdsl', 'phi-merged', 'rsdsl Φ ≈ Lean Φ 병합 (전사)');
  return out;
}

const bez = (u: number, p0: number, p1: number, p2: number, p3: number) =>
  (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u * u * p2 + u ** 3 * p3;
/** Parameter where one coordinate of a monotone cubic reaches `target`. */
function solveT(target: number, p0: number, p1: number, p2: number, p3: number): number {
  const up = p3 > p0;
  let lo = 0, hi = 1;
  for (let it = 0; it < 30; it++) {
    const mid = (lo + hi) / 2;
    if ((bez(mid, p0, p1, p2, p3) < target) === up) lo = mid; else hi = mid;
  }
  return lo;
}

function stackSection(): HTMLElement {
  const W = 1180, H = 910;
  const svg = s('svg', { class: 'stack-svg', viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': '층과 관계' });
  const defs = s('defs');
  const mk = s('marker', { id: 'stk-arrow', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' });
  mk.append(s('path', { d: 'M1 1L9 5L1 9', fill: 'none', stroke: 'context-stroke', 'stroke-width': 1.6, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
  defs.append(mk);
  svg.append(defs);

  // layer bands with their labels in the left gutter
  for (const [i, L] of LAYERS.entries()) {
    svg.append(s('rect', { class: `band ${L.cls}`, x: 8, y: L.y - 70, width: W - 16, height: 140, rx: 14 }));
    svg.append(s('text', { class: 'band-title', x: 24, y: L.y - 4 }, `${i + 1}. ${L.title}`));
    svg.append(s('text', { class: 'band-sub', x: 24, y: L.y + 16 }, L.sub));
  }

  const pos = (id: string) => { const [l, x] = NODES[id]; return { x, y: LAYERS[l].y, l }; };
  const edges = stackEdges();
  // pairs of edges between the same two nodes are drawn side by side
  const pairKey = (e: Edge) => [e.small, e.big].sort().join('|');
  const pairCount = new Map<string, number>();
  for (const e of edges) pairCount.set(pairKey(e), (pairCount.get(pairKey(e)) ?? 0) + 1);
  const pairSeen = new Map<string, number>();

  const edgeLayer = s('g', { class: 'edges' });
  const chipLayer = s('g', { class: 'chips' });
  const byNode = new Map<string, Element[]>();
  const byHyp = new Map<string, Element[]>();
  const tag = (m: Map<string, Element[]>, k: string, el: Element) => { if (!m.has(k)) m.set(k, []); m.get(k)!.push(el); };
  const chipSpots: [number, number][] = [];

  for (const e of edges) {
    const a = pos(e.small), b = pos(e.big);
    const key = pairKey(e);
    const n = pairCount.get(key)!, k = pairSeen.get(key) ?? 0;
    pairSeen.set(key, k + 1);
    const off = n > 1 ? (k - (n - 1) / 2) * 30 : 0;
    let d: string, mx: number, my: number;
    if (a.l === b.l) {
      // same layer: an arc under the boxes
      const y = a.y + NH / 2, dip = 44 + Math.abs(off);
      const x1 = a.x + off / 2, x2 = b.x + off / 2;
      d = `M${x1} ${y} C${x1} ${y + dip}, ${x2} ${y + dip}, ${x2} ${y}`;
      mx = (x1 + x2) / 2; my = y + dip * 0.75;
    } else {
      const down = b.y > a.y; // arrow goes down when the bigger set sits lower
      const y1 = a.y + (down ? NH / 2 : -NH / 2), y2 = b.y + (down ? -NH / 2 : NH / 2);
      const x1 = a.x + off, x2 = b.x + off;
      const c = (y2 - y1) * 0.45;
      d = `M${x1} ${y1} C${x1} ${y1 + c}, ${x2} ${y2 - c}, ${x2} ${y2}`;
      // the chip sits in the first gap after the smaller set, never on a box
      const gapY = (LAYERS[a.l].y + LAYERS[a.l + (down ? 1 : -1)].y) / 2;
      const u = solveT(gapY, y1, y1 + c, y2 - c, y2);
      mx = bez(u, x1, x1, x2, x2); my = gapY;
    }
    for (let it = 0; it < 12 && chipSpots.some(([px, py]) => Math.abs(px - mx) < 50 && Math.abs(py - my) < 20); it++) mx += 26;
    chipSpots.push([mx, my]);
    const path = s('path', { class: `edge st-${e.status}`, d, ...(e.arrow ? { 'marker-end': 'url(#stk-arrow)' } : {}) });
    const hit = s('path', { class: 'edge-hit', d });
    const eg = s('g', { class: `edge-g st-${e.status}`, tabindex: 0 });
    eg.append(s('title', {}, e.title), path, hit);
    edgeLayer.append(eg);

    const label = e.sym + (e.status === 'false' ? ' ✗' : '') + (e.hyps.length ? ` · ${e.hyps.length}` : '');
    const cw = 14 + label.length * 7.5;
    const cg = s('g', { class: `edge-chip st-${e.status}`, tabindex: 0 });
    cg.append(s('title', {}, e.title + (e.hyps.length ? `\n조건 ${e.hyps.length}개: ${e.hyps.map(titleOf).join(', ')}` : '')));
    cg.append(s('rect', { x: mx - cw / 2, y: my - 10, width: cw, height: 20, rx: 10 }));
    cg.append(s('text', { x: mx, y: my + 4, 'text-anchor': 'middle' }, label));
    chipLayer.append(cg);

    for (const el of [eg, cg]) {
      el.addEventListener('click', ev => { ev.stopPropagation(); select(e.id); });
      mark(e.id, el);
      tag(byNode, e.small, el); tag(byNode, e.big, el);
      for (const h0 of e.hyps) tag(byHyp, h0, el);
      if (e.id.startsWith('A-')) tag(byHyp, e.id, el);
    }
  }
  svg.append(edgeLayer);

  // nodes on top of the edges, chips on top of everything
  const nodeLayer = s('g', { class: 'nodes' });
  for (const [id, [l, x, label, sub]] of Object.entries(NODES)) {
    const y = LAYERS[l].y;
    const g = s('g', { class: `node ${LAYERS[l].cls}${id === 'spec' ? ' node-spec' : ''}`, tabindex: 0 });
    g.append(s('title', {}, setById.get(id)?.desc ?? label));
    g.append(s('rect', { x: x - NW / 2, y: y - NH / 2, width: NW, height: NH, rx: 9 }));
    g.append(s('text', { class: 'n-title', x, y: y - 3, 'text-anchor': 'middle' }, label));
    g.append(s('text', { class: 'n-sub', x, y: y + 13, 'text-anchor': 'middle' }, sub));
    g.addEventListener('click', ev => { ev.stopPropagation(); if (setById.has(id)) select(id); });
    g.addEventListener('mouseenter', () => focusOn(byNode.get(id) ?? []));
    g.addEventListener('mouseleave', () => focusOn(null));
    mark(id, g);
    nodeLayer.append(g);
  }
  svg.append(nodeLayer, chipLayer);

  const focusOn = (els: Element[] | null) => {
    svg.classList.toggle('focusing', !!els);
    for (const el of svg.querySelectorAll('.lit')) el.classList.remove('lit');
    if (els) for (const el of els) el.classList.add('lit');
  };
  stackFocus = (hyp: string | null) => focusOn(hyp ? byHyp.get(hyp) ?? [] : null);

  const key = h('div', { class: 'stack-key' },
    h('span', {}, h('b', {}, '화살표'), ' 작은 집합 → 큰 집합 (⊆). Φ에서 Spec으로 올라가는 ⊆ = 건전성, Spec에서 Φ로 내려가는 ⊄ = 불완전성.'),
    h('span', {}, h('b', {}, '색'), ' ', ...ORDER.map(st => badge(st)), ' · 칩의 숫자 = 기대는 조건 수'));
  return h('section', { class: 'panel-box stack-box' }, key, svg);
}

let stackFocus: (hyp: string | null) => void = () => {};

function asmSection(): HTMLElement {
  const box = h('section', { class: 'panel-box' },
    h('h2', {}, '기대는 조건'),
    h('p', { class: 'lede' }, '올려 두면 그 조건에 기대는 화살표만 밝아진다. 누르면 오른쪽에 설명이 나온다.'));
  for (const st of ORDER) {
    const list = V.assumptions.filter(a => a.status === st);
    if (!list.length) continue;
    const row = h('div', { class: 'asm-row' }, h('span', { class: 'asm-k' }, badge(st)));
    for (const a of list) {
      const chip = h('button', { class: `asm-chip st-${st}`, type: 'button', title: a.summary }, a.title);
      chip.onclick = () => select(a.id, false);
      chip.onmouseenter = () => stackFocus(a.id);
      chip.onmouseleave = () => stackFocus(null);
      mark(a.id, chip);
      row.append(chip);
    }
    box.append(row);
  }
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
  try {
    const r = await fetch(`${base}formal/ir.json`);
    if (r.ok) IRS = await r.json();
  } catch { /* optional */ }
  for (const x of IRS?.irs ?? []) irById.set(x.id, x);
  for (const x of IRS?.bridges ?? []) bridgeById.set(x.id, x);
  for (const x of V.sets) setById.set(x.id, x);
  V.relations.forEach((r, i) => { relById.set(r.id, r); relNo.set(r.id, i + 1); });
  for (const a of V.assumptions) asmById.set(a.id, a);
  for (const iv of V.intervals) for (const ep of [iv.lower, iv.upper, ...iv.alts]) epById.set(ep.id, { ep, iv });

  detail = h('aside', { class: 'side-card panel-box' });
  const intro = h('div', { class: 'intro' },
    h('h1', {}, 'IR 계층: 건전성·완전성'),
    h('p', { class: 'lede' }, '배치를 담는 표현(IR)이 상자 하나, 기준 World(Spec)로 가는 다리 정리 하나가 화살표 하나다. 위쪽 IR은 건전해야 쓸모 있고, 아래쪽 IR은 완전해야 쓸모 있다. 누르면 오른쪽에 Lean 정리가 나온다.'));
  const sets = h('details', { class: 'panel-box more' }, h('summary', {}, '자세히: 집합과 관계 전부 (층별)'), stackSection());
  const main = h('div', { class: 'col' }, intro, spineSection(), sets, asmSection());
  app.append(header(), h('div', { class: 'page' }, h('div', { class: 'layout' }, main, detail)));

  const fromHash = () => {
    const id = decodeURIComponent(location.hash.slice(1));
    if (!id) { renderDetail(); return; }
    const e = epById.get(id);
    if (relById.has(id) || asmById.has(id) || setById.has(id) || bridgeById.has(id) || irById.has(id.replace(/^ir:/, '')) || e) select(id, true);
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
