// Types and derived indices for `formal.json` (written by `lake exe site-export`,
// see formal/SiteExport.lean and docs/formal_site_design.md).

export interface ModuleInfo {
  name: string;
  file: string;
  imports: string[];
  doc: string | null;
}

export interface Decl {
  id: number;
  name: string;
  kind: string;
  module: number;
  range: [number, number];
  statement: string;
  doc: string | null;
  typeDeps: number[];
  proofDeps: number[];
  axioms: string[];
  sorry: boolean;
  native: boolean;
  audited: boolean;
  category: string;
  categoryAuto: boolean;
}

export interface CatalogItem {
  id?: string;
  title: string;
  status?: string;
  summary?: string;
  doc?: string;
  prs?: number[];
  decls?: string[];
  checkedBy?: string;
}

export interface FormalData {
  meta: { sha: string; lean: string; repo: string };
  stats: Record<string, unknown> & {
    decls: number; theorems: number; definitions: number; typeEdges: number; proofEdges: number;
    sorry: number; native: number; audited: number; auditGuards: number;
  };
  modules: ModuleInfo[];
  decls: Decl[];
  goals: CatalogItem[];
  roadmap: CatalogItem[];
  unproved: CatalogItem[];
}

export const PREFIX = 'RedstoneFormal.';

export function shortName(name: string): string {
  return name.startsWith(PREFIX) ? name.slice(PREFIX.length) : name;
}

export function moduleShort(name: string): string {
  const parts = name.split('.');
  return parts[parts.length - 1];
}

/** Edge `src` uses `dst`. kind 0: the statement uses it, 1: only the proof/body uses it. */
export interface Edge { src: number; dst: number; kind: 0 | 1 }

export interface Graph {
  data: FormalData;
  edges: Edge[];
  /** Outgoing edge indices (what a declaration uses). */
  out: number[][];
  /** Incoming edge indices (who uses a declaration). */
  inc: number[][];
  byName: Map<string, number>;
  moduleCounts: { theorems: number; others: number }[];
  hubs: number[];
}

export function buildGraph(data: FormalData): Graph {
  const n = data.decls.length;
  const edges: Edge[] = [];
  const out: number[][] = Array.from({ length: n }, () => []);
  const inc: number[][] = Array.from({ length: n }, () => []);
  for (const d of data.decls) {
    for (const t of d.typeDeps) edges.push({ src: d.id, dst: t, kind: 0 });
    for (const t of d.proofDeps) edges.push({ src: d.id, dst: t, kind: 1 });
  }
  edges.forEach((e, i) => { out[e.src].push(i); inc[e.dst].push(i); });
  const byName = new Map(data.decls.map(d => [d.name, d.id]));
  const moduleCounts = data.modules.map(() => ({ theorems: 0, others: 0 }));
  for (const d of data.decls) {
    if (d.kind === 'theorem') moduleCounts[d.module].theorems++;
    else moduleCounts[d.module].others++;
  }
  const hubs = data.decls.map(d => d.id).sort((a, b) => inc[b].length - inc[a].length).slice(0, 10);
  return { data, edges, out, inc, byName, moduleCounts, hubs };
}

export const KIND_TAG: Record<string, string> = {
  theorem: 'Th', def: 'Df', inductive: 'In', structure: 'St', class: 'Cl', instance: 'Ic',
  opaque: 'Op', axiom: 'Ax', other: '··',
};

export type KindGroup = 'theorem' | 'def' | 'type' | 'instance';

export function kindGroup(kind: string): KindGroup {
  if (kind === 'theorem') return 'theorem';
  if (kind === 'inductive' || kind === 'structure' || kind === 'class') return 'type';
  if (kind === 'instance') return 'instance';
  return 'def';
}

export const CATEGORIES: { id: string; label: string; color: string }[] = [
  { id: 'g2', label: 'Preservation (G2)', color: '--ok' },
  { id: 'counterexample', label: 'Counterexample', color: '--fail' },
  { id: 'physics', label: 'Physics', color: '--sky' },
  { id: 'spec', label: 'Spec · encoding', color: '--violet' },
  { id: 'lemma', label: 'Lemma', color: '--teal' },
  { id: 'definition', label: 'Definition', color: '--muted-fg' },
];

/** Dependencies (`dir` 'up') or users ('down') of `start` within `depth` steps. */
export function reach(g: Graph, start: number, depth: number, dir: 'up' | 'down',
  edgeOk: (e: Edge) => boolean, nodeOk: (i: number) => boolean): Map<number, number> {
  const dist = new Map<number, number>([[start, 0]]);
  let frontier = [start];
  for (let k = 1; k <= depth && frontier.length; k++) {
    const next: number[] = [];
    for (const v of frontier) {
      for (const ei of dir === 'up' ? g.out[v] : g.inc[v]) {
        const e = g.edges[ei];
        if (!edgeOk(e)) continue;
        const w = dir === 'up' ? e.dst : e.src;
        if (dist.has(w) || !nodeOk(w)) continue;
        dist.set(w, k);
        next.push(w);
      }
    }
    frontier = next;
  }
  return dist;
}
