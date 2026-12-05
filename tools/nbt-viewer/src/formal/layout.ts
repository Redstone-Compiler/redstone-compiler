// Layouts for the declaration graph.
//
// * Global view: Graphviz `dot` places one anchor per module along the import DAG
//   (foundations on the left), then d3-force places every declaration around its module's
//   anchor. Whole-graph `dot` was measured at 9.2 s with a 77:1 aspect ratio and `sfdp` at
//   3.1 s in Node; this runs the force part in a Web Worker (docs/formal_site_design.md,
//   "구현 결과").
// * Ego view: `dot` (left to right, dependencies on the left) on the selected neighbourhood.
//
// Both are deterministic: d3-force gets a fixed-seed random source and deterministic
// initial positions, so the same `formal.json` always gives the same picture.

import type { Viz } from '@viz-js/viz';
import { runForce, type ForceInput, type ForceOutput } from './force';
import { shortName, type Graph } from './data';

let vizPromise: Promise<Viz> | null = null;
export function loadViz(): Promise<Viz> {
  vizPromise ??= import('@viz-js/viz').then(m => m.instance());
  return vizPromise;
}

export interface GlobalLayout {
  x: Float64Array;
  y: Float64Array;
  radius: Float64Array;
  anchors: { x: number; y: number; r: number }[];
  /** anchors: dot; force: wall time until positions arrive; forceWork: simulation time. */
  ms: { anchors: number; force: number; forceWork: number };
}

export function nodeRadius(g: Graph, i: number): number {
  const d = g.data.decls[i];
  const base = d.kind === 'theorem' ? 4 : 3.2;
  return base + Math.sqrt(g.inc[i].length) * 0.85;
}

/** Extra spacing between module anchors, so neighbouring clusters do not merge. */
const SPREAD = 1.35;

export async function globalLayout(g: Graph, ticks = 300): Promise<GlobalLayout> {
  const t0 = performance.now();
  const mods = g.data.modules;
  const idx = new Map(mods.map((m, i) => [m.name, i]));
  const counts = g.moduleCounts.map(c => c.theorems + c.others);
  // Module anchors: dot on the import DAG; node size grows with the module's declarations.
  let src = 'digraph M { rankdir=LR; nodesep=0.5; ranksep=1.1; node [shape=circle fixedsize=true label=""];\n';
  mods.forEach((_, i) => {
    const w = Math.max(0.6, Math.sqrt(Math.max(1, counts[i])) / 3.4);
    src += `m${i} [width=${w.toFixed(3)}];\n`;
  });
  mods.forEach((m, i) => {
    for (const imp of m.imports) {
      const j = idx.get(imp);
      if (j !== undefined && counts[i] > 0 && counts[j] > 0) src += `m${j} -> m${i};\n`;
    }
  });
  src += '}';
  const viz = await loadViz();
  const out = viz.renderJSON(src, { engine: 'dot' }) as unknown as {
    objects?: { name: string; pos?: string; width?: string }[]; bb: string;
  };
  const anchors = mods.map(() => ({ x: 0, y: 0, r: 0 }));
  for (const o of out.objects ?? []) {
    const m = /^m(\d+)$/.exec(o.name);
    if (!m || !o.pos) continue;
    const [x, y] = o.pos.split(',').map(Number);
    anchors[Number(m[1])] = { x: x * SPREAD, y: -y * SPREAD, r: (Number(o.width ?? 1) * 72) / 2 };
  }
  const t1 = performance.now();

  const n = g.data.decls.length;
  const radius = new Float64Array(n);
  const inp: ForceInput = {
    ax: new Float64Array(n), ay: new Float64Array(n), r: radius, module: new Int32Array(n),
    x0: new Float64Array(n), y0: new Float64Array(n),
    src: Int32Array.from(g.edges, e => e.src), dst: Int32Array.from(g.edges, e => e.dst), ticks,
  };
  const perModule = new Map<number, number>();
  for (const d of g.data.decls) {
    const a = anchors[d.module];
    const k = perModule.get(d.module) ?? 0;
    perModule.set(d.module, k + 1);
    // Golden-angle spiral around the anchor: a deterministic, already spread start.
    const ang = k * 2.399963;
    const rr = 7 * Math.sqrt(k + 0.5);
    radius[d.id] = nodeRadius(g, d.id);
    inp.ax[d.id] = a.x; inp.ay[d.id] = a.y; inp.module[d.id] = d.module;
    inp.x0[d.id] = a.x + rr * Math.cos(ang); inp.y0[d.id] = a.y + rr * Math.sin(ang);
  }
  const forced = await forceInWorker(inp).catch(() => runForce(inp));
  const t2 = performance.now();
  return { x: forced.x, y: forced.y, radius, anchors, ms: { anchors: t1 - t0, force: t2 - t1, forceWork: forced.ms } };
}

/** Run the force layout off the main thread so the page stays responsive meanwhile. */
function forceInWorker(inp: ForceInput): Promise<ForceOutput> {
  return new Promise((resolve, reject) => {
    let w: Worker;
    try {
      w = new Worker(new URL('./layout.worker.ts', import.meta.url), { type: 'module' });
    } catch (e) { reject(e); return; }
    w.onmessage = (ev: MessageEvent<ForceOutput>) => { resolve(ev.data); w.terminate(); };
    w.onerror = e => { reject(e); w.terminate(); };
    w.postMessage(inp);
  });
}

export interface EgoLayout {
  x: Map<number, number>;
  y: Map<number, number>;
  /** Spline control points per edge key `src>dst`, in world coordinates. */
  splines: Map<string, number[]>;
  ms: number;
}

const CHAR_W = 7.2; // monospace 12px label width estimate, in points

export async function egoLayout(g: Graph, nodes: number[], edges: { src: number; dst: number }[],
  center: number): Promise<EgoLayout> {
  const t0 = performance.now();
  const viz = await loadViz();
  let src = 'digraph E { rankdir=LR; nodesep=0.12; ranksep=0.7; splines=true; '
    + 'node [shape=box fixedsize=true height=0.32 label=""]; edge [arrowhead=none];\n';
  for (const i of nodes) {
    const label = shortName(g.data.decls[i].name);
    const w = (label.length * CHAR_W + 22) / 72;
    src += `n${i} [width=${w.toFixed(3)}${i === center ? ' group=c' : ''}];\n`;
  }
  // Dependencies on the left: an edge goes from dst (used) to src (user).
  for (const e of edges) src += `n${e.dst} -> n${e.src};\n`;
  src += '}';
  const out = viz.renderJSON(src, { engine: 'dot' }) as unknown as {
    objects?: { name: string; pos?: string }[];
    edges?: { tail: number; head: number; pos?: string }[];
    bb: string;
  };
  const objName: string[] = [];
  const x = new Map<number, number>();
  const y = new Map<number, number>();
  for (const o of out.objects ?? []) {
    objName.push(o.name);
    const m = /^n(\d+)$/.exec(o.name);
    if (!m || !o.pos) continue;
    const [px, py] = o.pos.split(',').map(Number);
    x.set(Number(m[1]), px);
    y.set(Number(m[1]), -py);
  }
  const splines = new Map<string, number[]>();
  for (const e of out.edges ?? []) {
    if (!e.pos) continue;
    const tail = Number(objName[e.tail]?.slice(1));
    const head = Number(objName[e.head]?.slice(1));
    const pts: number[] = [];
    for (const tok of e.pos.split(' ')) {
      if (tok.startsWith('e,') || tok.startsWith('s,')) continue;
      const [px, py] = tok.split(',').map(Number);
      pts.push(px, -py);
    }
    // Graph edge `head -> tail` in dot is our edge src=head(user)... keep a key by (user>used).
    splines.set(`${head}>${tail}`, pts);
  }
  return { x, y, splines, ms: performance.now() - t0 };
}
