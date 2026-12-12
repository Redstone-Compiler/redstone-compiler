import type { StructureBlock } from '../types';

type WasmModule = {
  default: (moduleOrPath?: string | URL | Request | Response | WebAssembly.Module) => Promise<unknown>;
  NbtSimulator: {
    new (nbtBytes: Uint8Array): WasmSimulator;
    graph_dot(nbtBytes: Uint8Array): RawGraphDotInfo;
    graph_dot_with_outputs(nbtBytes: Uint8Array, metadataJson: string): RawGraphDotInfo;
    selected_graph_dot(nbtBytes: Uint8Array, folded: boolean, nodeIds: number[]): RawGraphDotInfo;
    selected_nbt(nbtBytes: Uint8Array, folded: boolean, nodeIds: number[]): unknown;
    with_trace(nbtBytes: Uint8Array, traceEnabled: boolean): WasmSimulator;
    trace_init(nbtBytes: Uint8Array): TraceReport;
  };
};

type WasmSimulator = {
  history_snapshots(): SnapshotInfo[];
  history_trace(): TraceEntry[];
  history_waveform(): Waveform;
  switches(): SwitchInfo[];
  snapshots(): SnapshotInfo[];
  set_trace_enabled(enabled: boolean): void;
  structure(): unknown;
  trace(): TraceEntry[];
  set_switches(states: Array<[[number, number, number], boolean]>): unknown;
  toggle_switch(x: number, y: number, z: number, isOn: boolean): unknown;
  waveform(): Waveform;
};

export type SwitchInfo = {
  pos: [number, number, number];
  is_on: boolean;
};

export type TraceEntry = {
  cycle: number;
  event_id?: number;
  event_type: string;
  target_position: [number, number, number];
  direction: string;
  block_before: string;
  current_queue_len: number;
  next_queue_len: number;
};

export type TraceReport = {
  ok: boolean;
  error?: string;
  trace: TraceEntry[];
  snapshots: SnapshotInfo[];
  waveform: Waveform;
};

export type SnapshotInfo = {
  cycle: number;
  root: unknown;
};

export type Waveform = {
  cycles: number[];
  signals: WaveformSignal[];
};

export type WaveformSignal = {
  position: [number, number, number];
  kind: string;
  property: string;
  label: string;
  max_value: number;
  values: number[];
};

type RawGraphDotInfo = {
  raw_world_dot: string;
  raw_world_dot_without_tags: string;
  folded_world_dot: string;
  folded_world_dot_without_tags: string;
  logic_dot: string;
  logic_dot_without_tags: string;
  simplified_logic_dot: string;
  simplified_logic_dot_without_tags: string;
  high_level_logic_dot: string;
  high_level_logic_dot_without_tags: string;
};

export type GraphDotInfo = {
  rawWorldDot: string;
  rawWorldDotWithoutTags: string;
  foldedWorldDot: string;
  foldedWorldDotWithoutTags: string;
  logicDot: string;
  logicDotWithoutTags: string;
  simplifiedLogicDot: string;
  simplifiedLogicDotWithoutTags: string;
  highLevelLogicDot: string;
  highLevelLogicDotWithoutTags: string;
};

export class NbtSimulationError extends Error {
  constructor(
    message: string,
    readonly trace: TraceEntry[],
    readonly snapshots: SnapshotInfo[],
    readonly waveform: Waveform,
    readonly historyTrace: TraceEntry[] = trace,
    readonly historySnapshots: SnapshotInfo[] = snapshots,
    readonly historyWaveform: Waveform = waveform,
  ) {
    super(message);
    this.name = 'NbtSimulationError';
  }
}

export const emptyWaveform: Waveform = {
  cycles: [],
  signals: [],
};

const wasmModulePath = 'wasm/nbt-sim/nbt_sim_wasm.js';
const wasmBinaryPath = 'wasm/nbt-sim/nbt_sim_wasm_bg.wasm';
const wasmAssetVersion = import.meta.env.DEV ? String(Date.now()) : 'bus-1';

let wasmModulePromise: Promise<WasmModule> | undefined;

function resolveAssetPath(path: string): string {
  const url = new URL(`${import.meta.env.BASE_URL}${path}`, window.location.origin);
  if (wasmAssetVersion) url.searchParams.set('v', wasmAssetVersion);
  return url.href;
}

function loadWasmModule(): Promise<WasmModule> {
  wasmModulePromise ??= import(/* @vite-ignore */ resolveAssetPath(wasmModulePath)) as Promise<WasmModule>;
  return wasmModulePromise;
}

function renderPosToRustPos(pos: [number, number, number]): [number, number, number] {
  return [pos[2], pos[0], pos[1]];
}

function samePos(a: [number, number, number], b: [number, number, number]): boolean {
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
}

export class NbtSimulation {
  private constructor(
    private readonly sim: WasmSimulator,
    private traceEnabled: boolean,
  ) {}

  static async graphDot(nbtBytes: Uint8Array, metadataJson?: string): Promise<GraphDotInfo> {
    const wasm = await loadWasmModule();
    await wasm.default(resolveAssetPath(wasmBinaryPath));
    const graphDot = metadataJson
      ? wasm.NbtSimulator.graph_dot_with_outputs(nbtBytes, metadataJson)
      : wasm.NbtSimulator.graph_dot(nbtBytes);

    return mapGraphDotInfo(graphDot);
  }

  static async selectedGraphDot(nbtBytes: Uint8Array, folded: boolean, nodeIds: number[]): Promise<GraphDotInfo> {
    const wasm = await loadWasmModule();
    await wasm.default(resolveAssetPath(wasmBinaryPath));
    const graphDot = wasm.NbtSimulator.selected_graph_dot(nbtBytes, folded, nodeIds);

    return mapGraphDotInfo(graphDot);
  }

  static async selectedNbt(nbtBytes: Uint8Array, folded: boolean, nodeIds: number[]): Promise<unknown> {
    const wasm = await loadWasmModule();
    await wasm.default(resolveAssetPath(wasmBinaryPath));

    return wasm.NbtSimulator.selected_nbt(nbtBytes, folded, nodeIds);
  }

  static async create(nbtBytes: Uint8Array, traceEnabled = true): Promise<NbtSimulation> {
    const wasm = await loadWasmModule();
    await wasm.default(resolveAssetPath(wasmBinaryPath));

    try {
      return new NbtSimulation(wasm.NbtSimulator.with_trace(nbtBytes, traceEnabled), traceEnabled);
    } catch (error) {
      const report = wasm.NbtSimulator.trace_init(nbtBytes);
      throw new NbtSimulationError(report.error ?? getErrorMessage(error), report.trace, report.snapshots, report.waveform);
    }
  }

  setTraceEnabled(enabled: boolean): void {
    if (this.traceEnabled === enabled) return;
    this.traceEnabled = enabled;
    this.sim.set_trace_enabled(enabled);
  }

  structure(): unknown {
    return this.sim.structure();
  }

  trace(): TraceEntry[] {
    return this.sim.trace();
  }

  snapshots(): SnapshotInfo[] {
    return this.sim.snapshots();
  }

  waveform(): Waveform {
    return this.sim.waveform();
  }

  historyTrace(): TraceEntry[] {
    return this.sim.history_trace();
  }

  historySnapshots(): SnapshotInfo[] {
    return this.sim.history_snapshots();
  }

  historyWaveform(): Waveform {
    return this.sim.history_waveform();
  }

  getSwitch(block: StructureBlock): SwitchInfo | undefined {
    if (block.palette.name !== 'minecraft:lever') return undefined;

    const rustPos = renderPosToRustPos(block.pos);
    return this.sim.switches().find(item => samePos(item.pos, rustPos));
  }

  toggleSwitch(block: StructureBlock): unknown | undefined {
    const current = this.getSwitch(block);
    if (!current) return undefined;

    return this.setSwitch(block, !current.is_on);
  }

  setSwitch(block: StructureBlock, isOn: boolean): unknown | undefined {
    const current = this.getSwitch(block);
    if (!current || current.is_on === isOn) return undefined;

    const [x, y, z] = current.pos;
    return this.drive(() => this.sim.toggle_switch(x, y, z, isOn));
  }

  setBus(states: Array<[StructureBlock, boolean]>): unknown {
    return this.drive(() => this.sim.set_switches(
      states.map(([block, on]) => [renderPosToRustPos(block.pos), on]),
    ));
  }

  private drive(apply: () => unknown): unknown {
    try {
      return apply();
    } catch (error) {
      throw new NbtSimulationError(
        getErrorMessage(error),
        this.trace(),
        this.snapshots(),
        this.waveform(),
        this.historyTrace(),
        this.historySnapshots(),
        this.historyWaveform(),
      );
    }
  }
}

function mapGraphDotInfo(graphDot: RawGraphDotInfo): GraphDotInfo {
  return {
    rawWorldDot: graphDot.raw_world_dot,
    rawWorldDotWithoutTags: graphDot.raw_world_dot_without_tags,
    foldedWorldDot: graphDot.folded_world_dot,
    foldedWorldDotWithoutTags: graphDot.folded_world_dot_without_tags,
    logicDot: graphDot.logic_dot,
    logicDotWithoutTags: graphDot.logic_dot_without_tags,
    simplifiedLogicDot: graphDot.simplified_logic_dot,
    simplifiedLogicDotWithoutTags: graphDot.simplified_logic_dot_without_tags,
    highLevelLogicDot: graphDot.high_level_logic_dot,
    highLevelLogicDotWithoutTags: graphDot.high_level_logic_dot_without_tags,
  };
}

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
