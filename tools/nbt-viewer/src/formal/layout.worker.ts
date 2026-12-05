import { runForce, type ForceInput } from './force';

self.onmessage = (ev: MessageEvent<ForceInput>) => {
  const out = runForce(ev.data);
  (self as unknown as Worker).postMessage(out, [out.x.buffer, out.y.buffer]);
};
