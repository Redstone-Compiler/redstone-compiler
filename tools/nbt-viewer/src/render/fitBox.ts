import { vec2, vec3 } from 'gl-matrix';

/** The unobstructed rectangle in CSS pixels, relative to the canvas. */
export type ViewArea = {
  width: number;
  height: number;
  left: number;
  right: number;
  top: number;
  bottom: number;
};

/** Fit all eight corners using the same vertical field of view as Deepslate. */
export function fitBox(size: [number, number, number], rotation: vec2, area: ViewArea) {
  const { width, height, left, right, top, bottom } = area;
  if (right <= left || bottom <= top || width <= 0 || height <= 0) return;
  const focal = height / (2 * Math.tan(35 * Math.PI / 180));
  const origin = vec3.create();
  const corners: vec3[] = [];
  for (let i = 0; i < 8; i++) {
    const p = vec3.fromValues(...size);
    for (let axis = 0; axis < 3; axis++) p[axis] *= (i & (1 << axis)) ? 0.5 : -0.5;
    vec3.rotateY(p, p, origin, rotation[0]);
    vec3.rotateX(p, p, origin, rotation[1]);
    corners.push(p);
  }

  // Each corner must satisfy lo <= (position + offset) / (distance - z) <= hi.
  // Intersect the translation ranges and center within the available slack.
  function bounds(axis: number, lo: number, hi: number) {
    const min = Math.max(...corners.map(p => -p[axis] - lo * p[2]));
    const max = Math.min(...corners.map(p => -p[axis] - hi * p[2]));
    return {
      distance: (min - max) / (hi - lo),
      offset: (d: number) => ((lo + hi) * d + min + max) / 2,
    };
  }
  const x = bounds(0, (left - width / 2) / focal, (right - width / 2) / focal);
  const y = bounds(1, (height / 2 - bottom) / focal, (height / 2 - top) / focal);
  const distance = Math.max(5, x.distance, y.distance);
  // Keep the normal framing if a tiny sliver would place blocks beyond the far plane.
  if (distance > 400 || corners.some(p => distance - p[2] >= 500)) return;
  return { distance, offset: vec3.fromValues(x.offset(distance), y.offset(distance), 0) };
}
