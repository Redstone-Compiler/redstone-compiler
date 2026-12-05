// The d3-force part of the global layout, as a pure function so it can run in a worker
// (layout.worker.ts) and, as a fallback, on the main thread.

import { forceCollide, forceLink, forceManyBody, forceSimulation, forceX, forceY } from 'd3-force';
import type { SimulationLinkDatum, SimulationNodeDatum } from 'd3-force';

export interface ForceInput {
  /** Per node: anchor x/y, radius, module, initial x/y. */
  ax: Float64Array; ay: Float64Array; r: Float64Array; module: Int32Array;
  x0: Float64Array; y0: Float64Array;
  /** Edge endpoints. */
  src: Int32Array; dst: Int32Array;
  ticks: number;
}

export interface ForceOutput { x: Float64Array; y: Float64Array; ms: number }

interface SimNode extends SimulationNodeDatum { id: number }

function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export function runForce(inp: ForceInput): ForceOutput {
  const t0 = performance.now();
  const n = inp.ax.length;
  const nodes: SimNode[] = Array.from({ length: n }, (_, i) => ({ id: i, x: inp.x0[i], y: inp.y0[i] }));
  const deg = new Int32Array(n);
  for (let e = 0; e < inp.src.length; e++) { deg[inp.src[e]]++; deg[inp.dst[e]]++; }
  const links: SimulationLinkDatum<SimNode>[] = Array.from(inp.src, (s, e) => ({ source: s, target: inp.dst[e] }));
  const sim = forceSimulation(nodes)
    .randomSource(lcg(7))
    .force('link', forceLink<SimNode, SimulationLinkDatum<SimNode>>(links)
      .id(d => d.id)
      .distance(26)
      .strength(l => {
        const s = (l.source as SimNode).id;
        const t = (l.target as SimNode).id;
        // Edges inside a module pull; edges across modules barely do (anchors place modules).
        return (inp.module[s] === inp.module[t] ? 0.5 : 0.04) / Math.min(deg[s], deg[t]);
      }))
    .force('charge', forceManyBody<SimNode>().strength(-22).distanceMax(220).theta(0.9))
    .force('x', forceX<SimNode>(d => inp.ax[d.id]).strength(0.14))
    .force('y', forceY<SimNode>(d => inp.ay[d.id]).strength(0.14))
    .force('collide', forceCollide<SimNode>(d => inp.r[d.id] + 3).iterations(2))
    .stop();
  for (let i = 0; i < inp.ticks; i++) sim.tick();
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (const nd of nodes) { x[nd.id] = nd.x ?? 0; y[nd.id] = nd.y ?? 0; }
  return { x, y, ms: performance.now() - t0 };
}
