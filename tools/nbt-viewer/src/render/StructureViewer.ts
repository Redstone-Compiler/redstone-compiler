import { mat4, vec2, vec3 } from 'gl-matrix';
import { BlockState, Structure } from 'deepslate/core';
import { StructureRenderer } from 'deepslate/render';
import type { StructureBlock, StructureModel } from '../types';
import { MinecraftResources } from './mcmeta';
import { BoundingBoxRenderer, type ViewerBoundingBox } from './BoundingBoxRenderer';
import { RouteRenderer, type ViewerRoute } from './RouteRenderer';
import { fitBox, type ViewArea } from './fitBox';

type SelectionHandler = (block: StructureBlock | undefined) => void;
type BoundingBoxSelectionHandler = (box: ViewerBoundingBox | undefined) => void;
type BoundingBoxHoverHandler = (
  box: ViewerBoundingBox | undefined,
  clientX: number,
  clientY: number,
) => void;
type RouteSelectionHandler = (route: ViewerRoute | undefined) => void;
type RouteHoverHandler = (
  route: ViewerRoute | undefined,
  clientX: number,
  clientY: number,
) => void;
type DragMode = 'move' | 'rotate';
type SetStructureOptions = {
  preserveView?: boolean;
  preserveSelection?: boolean;
};

const ROTATION_DRAG_SCALE = 300;
const CLICK_DRAG_THRESHOLD_PX = 5;
const KEYBOARD_MOVE_SPEED = 0.0008;
const PAN_MOVE_SPEED = 0.001;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function samePos(a: [number, number, number], b: vec3): boolean {
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
}

function createDeepslateStructure(model: StructureModel): Structure {
  return new Structure(
    model.size,
    model.palette.map(entry => new BlockState(entry.name, entry.properties)),
    model.blocks.map(block => ({
      pos: block.pos,
      state: block.state,
    })),
  );
}

/** A named block to mark: an input switch, an output, or a carry block. */
export type ViewerPin = {
  label: string;
  pos: [number, number, number];
  kind: 'input' | 'output' | 'carry';
};

const PIN_COLORS: Record<ViewerPin['kind'], [number, number, number]> = {
  input: [0.3, 0.9, 0.45],
  output: [1, 0.55, 0.2],
  carry: [0.35, 0.65, 1],
};

export class StructureViewer {
  private readonly gl: WebGLRenderingContext;
  private readonly resourcesPromise = MinecraftResources.load();
  private readonly boundingBoxRenderer: BoundingBoxRenderer;
  private readonly routeRenderer: RouteRenderer;
  private readonly pinRenderer: BoundingBoxRenderer;
  private readonly pinLayer: HTMLDivElement;
  private pins: Array<{ pin: ViewerPin; label: HTMLElement }> = [];
  private pinsVisible = true;
  private renderer?: StructureRenderer;
  private structure = Structure.EMPTY;
  private model?: StructureModel;
  private selectedBlock?: vec3;
  private isolatedBox?: ViewerBoundingBox;
  private isolatedBlockKeys?: Set<string>;
  private blocksVisible = true;
  private gridVisible = true;
  private traceHighlights: vec3[] = [];
  private onSelect: SelectionHandler = () => undefined;
  private onBoundingBoxSelect: BoundingBoxSelectionHandler = () => undefined;
  private onBoundingBoxHover: BoundingBoxHoverHandler = () => undefined;
  private onRouteSelect: RouteSelectionHandler = () => undefined;
  private onRouteHover: RouteHoverHandler = () => undefined;
  private frame = 0;
  private dragMode?: DragMode;
  private dragPos?: vec2;
  private clickPointerId?: number;
  private clickStart?: vec2;
  private clickDragged = false;
  private readonly activePointers = new Map<number, vec2>();
  private lastFrameTime = 0;
  private readonly movement = new Set<string>();
  private cPos = vec3.create();
  private cRot = vec2.fromValues(0.4, 0.6);
  private cDist = 10;
  private userRotated = false;

  constructor(private readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl', {
      alpha: false,
      antialias: false,
      preserveDrawingBuffer: true,
    });
    if (!gl) throw new Error('WebGL is unavailable.');
    this.gl = gl;
    this.boundingBoxRenderer = new BoundingBoxRenderer(gl);
    this.routeRenderer = new RouteRenderer(gl);
    this.pinRenderer = new BoundingBoxRenderer(gl);
    this.pinLayer = document.createElement('div');
    this.pinLayer.className = 'pin-layer';
    canvas.insertAdjacentElement('afterend', this.pinLayer);

    canvas.addEventListener('contextmenu', event => event.preventDefault());
    canvas.addEventListener('pointerdown', event => this.onPointerDown(event));
    canvas.addEventListener('pointermove', event => this.onPointerMove(event));
    canvas.addEventListener('pointerup', event => this.onPointerUp(event));
    canvas.addEventListener('pointercancel', event => this.onPointerUp(event));
    canvas.addEventListener('pointerleave', event => {
      this.clearOverlayHover();
      this.onPointerUp(event);
    });
    canvas.addEventListener('wheel', event => this.onWheel(event), { passive: false });
    window.addEventListener('keydown', event => this.onKeyDown(event));
    window.addEventListener('keyup', event => this.onKeyUp(event));
    window.addEventListener('resize', () => this.render());

    void this.initialize();
  }

  setSelectionHandler(handler: SelectionHandler): void {
    this.onSelect = handler;
  }

  /** Marks named blocks (inputs, outputs) with a colored box and a label. */
  setPins(pins: ViewerPin[]): void {
    this.pinRenderer.setBoxes(
      pins.map((pin, index) => ({
        id: `pin-${index}`,
        label: pin.label,
        min: [pin.pos[0] - 0.04, pin.pos[1] - 0.04, pin.pos[2] - 0.04],
        max: [pin.pos[0] + 1.04, pin.pos[1] + 1.04, pin.pos[2] + 1.04],
        color: PIN_COLORS[pin.kind],
      })),
    );
    this.pinLayer.replaceChildren();
    this.pins = pins.map(pin => {
      const label = document.createElement('span');
      label.className = `pin-label pin-${pin.kind}`;
      label.textContent = pin.label;
      this.pinLayer.append(label);
      return { pin, label };
    });
    this.render();
  }

  /** Points the camera at a box of `size` from the origin, as a new structure would. */
  fitView(size: [number, number, number], area?: ViewArea): void {
    vec3.set(this.cPos, -size[0] / 2, -size[1] / 2, -size[2] / 2);
    this.cDist = Math.max(5, vec3.distance([0, 0, 0], this.cPos) * 1.7);
    if (area) {
      // Spread successive carry stages horizontally until the user chooses an angle.
      if (!this.userRotated) {
        const alongZ = size[2] > size[0];
        vec2.set(this.cRot, alongZ ? -1.25 : 0.4, alongZ ? 0.72 : 0.6);
      }
      const fit = fitBox(size, this.cRot, area);
      if (fit) {
        this.cDist = fit.distance;
        this.rotateCameraVector(fit.offset);
        vec3.add(this.cPos, this.cPos, fit.offset);
      }
    }
    this.render();
  }

  setPinsVisible(visible: boolean): void {
    this.pinsVisible = visible;
    this.pinLayer.classList.toggle('hidden', !visible);
    this.render();
  }

  setBoundingBoxes(
    boxes: ViewerBoundingBox[],
    handler?: BoundingBoxSelectionHandler,
    hoverHandler?: BoundingBoxHoverHandler,
  ): void {
    this.clearBoundingBoxHover();
    this.boundingBoxRenderer.setBoxes(boxes);
    this.onBoundingBoxSelect = handler ?? (() => undefined);
    this.onBoundingBoxHover = hoverHandler ?? (() => undefined);
    this.render();
  }

  setHoveredBoundingBoxId(id: string | undefined): void {
    if (this.boundingBoxRenderer.setHoveredId(id)) this.render();
  }

  setRoutes(
    routes: ViewerRoute[],
    handler?: RouteSelectionHandler,
    hoverHandler?: RouteHoverHandler,
  ): void {
    this.clearRouteHover();
    this.routeRenderer.setRoutes(routes);
    this.onRouteSelect = handler ?? (() => undefined);
    this.onRouteHover = hoverHandler ?? (() => undefined);
    this.render();
  }

  setRelatedRouteIds(ids: Iterable<string>): void {
    if (this.routeRenderer.setRelatedIds(ids)) this.render();
  }

  setSelectedRouteId(id: string | undefined): void {
    if (this.routeRenderer.setSelectedId(id)) this.render();
  }

  setIsolatedBoundingBox(box: ViewerBoundingBox | undefined): void {
    this.isolatedBox = box;
    this.boundingBoxRenderer.setSelectedId(box?.id);
    this.selectedBlock = undefined;
    this.onSelect(undefined);
    this.applyVisibleStructure();
  }

  setIsolatedBlockPositions(positions: Array<[number, number, number]> | undefined): void {
    this.isolatedBlockKeys = positions
      ? new Set(positions.map(position => position.join(',')))
      : undefined;
    this.selectedBlock = undefined;
    this.onSelect(undefined);
    this.applyVisibleStructure();
  }

  setBlocksVisible(visible: boolean): void {
    if (this.blocksVisible === visible) return;
    this.blocksVisible = visible;
    if (!visible) {
      this.selectedBlock = undefined;
      this.onSelect(undefined);
    }
    this.render();
  }

  setGridVisible(visible: boolean): void {
    if (this.gridVisible === visible) return;
    this.gridVisible = visible;
    this.render();
  }

  async setStructure(model: StructureModel, options: SetStructureOptions = {}): Promise<void> {
    this.model = model;
    if (!options.preserveView) {
      this.isolatedBox = undefined;
      this.isolatedBlockKeys = undefined;
      this.boundingBoxRenderer.setSelectedId(undefined);
    }
    this.structure = createDeepslateStructure(this.visibleModel(model));

    if (!this.renderer) {
      const resources = await this.resourcesPromise;
      this.renderer = new StructureRenderer(this.gl, this.structure, resources, {
        useInvisibleBlockBuffer: false,
      });
    } else {
      this.renderer.setStructure(this.structure);
    }

    if (!options.preserveView) this.fitView(model.size);

    if (!options.preserveSelection) {
      this.selectedBlock = undefined;
    }

    this.traceHighlights = [];
    this.render();
  }

  private visibleModel(model: StructureModel): StructureModel {
    const box = this.isolatedBox;
    const blockKeys = this.isolatedBlockKeys;
    if (!box && !blockKeys) return model;
    return {
      ...model,
      blocks: model.blocks.filter(block => {
        const insideBox = !box || block.pos.every(
          (value, axis) => value >= box.min[axis] && value < box.max[axis],
        );
        return insideBox && (!blockKeys || blockKeys.has(block.pos.join(',')));
      }),
    };
  }

  private applyVisibleStructure(): void {
    if (!this.model) return;
    this.structure = createDeepslateStructure(this.visibleModel(this.model));
    this.renderer?.setStructure(this.structure);
    this.render();
  }

  setTraceHighlights(positions: Array<[number, number, number]>): void {
    this.traceHighlights = positions.map(pos => vec3.fromValues(pos[0], pos[1], pos[2]));
    this.render();
  }

  setSelectedBlock(block: StructureBlock | undefined): void {
    this.selectedBlock = block ? vec3.fromValues(block.pos[0], block.pos[1], block.pos[2]) : undefined;
    this.render();
  }

  private async initialize(): Promise<void> {
    const resources = await this.resourcesPromise;
    this.renderer = new StructureRenderer(this.gl, this.structure, resources, {
      useInvisibleBlockBuffer: false,
    });
    this.render();
  }

  private onPointerDown(event: PointerEvent): void {
    if (event.pointerType === 'mouse' && event.button !== 0 && event.button !== 2) return;

    event.preventDefault();
    try {
      this.canvas.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic pointer events used by tests may not have a browser-managed active pointer.
    }
    const pos = vec2.fromValues(event.clientX, event.clientY);
    this.activePointers.set(event.pointerId, pos);

    if (this.activePointers.size === 1) {
      this.dragMode = event.button === 2 ? 'move' : 'rotate';
      this.dragPos = vec2.clone(pos);
      if (event.button === 0) {
        this.clickPointerId = event.pointerId;
        this.clickStart = vec2.clone(pos);
        this.clickDragged = false;
      }
    } else {
      this.dragMode = 'move';
      this.dragPos = undefined;
      this.clearClickCandidate();
    }
  }

  private onPointerMove(event: PointerEvent): void {
    if (event.pointerType === 'mouse' && this.activePointers.size === 0) {
      this.updateOverlayHover(event.offsetX, event.offsetY, event.clientX, event.clientY);
      return;
    }

    const currentPos = this.activePointers.get(event.pointerId);
    if (!currentPos) return;

    if (this.clickPointerId === event.pointerId && this.clickStart) {
      const pointerPos = vec2.fromValues(event.clientX, event.clientY);
      if (vec2.distance(this.clickStart, pointerPos) >= CLICK_DRAG_THRESHOLD_PX) {
        this.clickDragged = true;
      }
    }

    event.preventDefault();

    const previousGesture = this.getTouchGesture();
    vec2.set(currentPos, event.clientX, event.clientY);
    const currentGesture = this.getTouchGesture();

    if (previousGesture && currentGesture) {
      const previousDistance = vec2.distance(previousGesture[0], previousGesture[1]);
      const currentDistance = vec2.distance(currentGesture[0], currentGesture[1]);
      const previousCenter = this.midpoint(previousGesture[0], previousGesture[1]);
      const currentCenter = this.midpoint(currentGesture[0], currentGesture[1]);

      if (previousDistance > 0 && currentDistance > 0) {
        this.cDist = clamp(this.cDist * (previousDistance / currentDistance), 2, 400);
      }
      this.moveCameraByDrag(currentCenter[0] - previousCenter[0], currentCenter[1] - previousCenter[1]);
      this.render();
      return;
    }

    if (!this.dragPos) return;

    const dx = (event.clientX - this.dragPos[0]) / ROTATION_DRAG_SCALE;
    const dy = (event.clientY - this.dragPos[1]) / ROTATION_DRAG_SCALE;
    vec2.set(this.dragPos, event.clientX, event.clientY);

    if (this.dragMode === 'move') {
      this.moveCameraByDrag(dx * 100, dy * 100);
      this.render();
      return;
    }

    const cameraPosition = this.getCameraPosition();
    this.userRotated = true;
    this.cRot[0] = (this.cRot[0] + dx) % (Math.PI * 2);
    this.cRot[1] = clamp(this.cRot[1] + dy, -Math.PI / 2, Math.PI / 2);
    this.setCameraPosition(cameraPosition);
    this.render();
  }

  private onPointerUp(event: PointerEvent): void {
    const shouldSelect = event.type === 'pointerup'
      && this.clickPointerId === event.pointerId
      && !this.clickDragged
      && this.activePointers.size === 1;
    if (this.clickPointerId === event.pointerId) this.clearClickCandidate();

    this.activePointers.delete(event.pointerId);
    if (this.canvas.hasPointerCapture(event.pointerId)) {
      this.canvas.releasePointerCapture(event.pointerId);
    }

    if (this.activePointers.size === 0) {
      this.endDrag();
      if (shouldSelect) this.selectBlock(event.offsetX, event.offsetY);
      return;
    }

    const remainingPointer = this.activePointers.values().next().value as vec2 | undefined;
    if (remainingPointer) {
      this.dragMode = 'rotate';
      this.dragPos = vec2.clone(remainingPointer);
    }
  }

  private endDrag(): void {
    this.activePointers.clear();
    this.dragMode = undefined;
    this.dragPos = undefined;
  }

  private clearClickCandidate(): void {
    this.clickPointerId = undefined;
    this.clickStart = undefined;
    this.clickDragged = false;
  }

  private getTouchGesture(): [vec2, vec2] | undefined {
    if (this.activePointers.size < 2) return undefined;

    const [first, second] = Array.from(this.activePointers.values());
    return [vec2.clone(first), vec2.clone(second)];
  }

  private midpoint(a: vec2, b: vec2): vec2 {
    return vec2.fromValues((a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
  }

  private onWheel(event: WheelEvent): void {
    event.preventDefault();
    this.cDist = clamp(this.cDist + event.deltaY * 0.02, 2, 400);
    this.render();
  }

  private onKeyDown(event: KeyboardEvent): void {
    if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) return;
    if (!this.isMovementKey(event.code)) return;

    event.preventDefault();
    this.movement.add(event.code);
    this.render();
  }

  private onKeyUp(event: KeyboardEvent): void {
    if (!this.isMovementKey(event.code)) return;

    event.preventDefault();
    this.movement.delete(event.code);
  }

  private isMovementKey(code: string): boolean {
    return ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'ShiftRight'].includes(code);
  }

  private selectBlock(x: number, y: number): void {
    if (!this.renderer || !this.model) return;

    this.resize();
    const selectedRoute = this.pickRoute(x, y);
    if (selectedRoute) {
      this.routeRenderer.setSelectedId(selectedRoute.id);
      this.boundingBoxRenderer.setSelectedId(this.isolatedBox?.id);
      this.clearOverlayHover();
      this.selectedBlock = undefined;
      this.onSelect(undefined);
      this.onRouteSelect(selectedRoute);
      this.render();
      return;
    }

    this.routeRenderer.setSelectedId(undefined);
    this.onRouteSelect(undefined);
    const selectedBox = this.pickBoundingBox(x, y);
    if (selectedBox) {
      this.boundingBoxRenderer.setSelectedId(selectedBox.id);
      this.clearBoundingBoxHover();
      this.selectedBlock = undefined;
      this.onSelect(undefined);
      this.onBoundingBoxSelect(selectedBox);
      this.render();
      return;
    }

    this.boundingBoxRenderer.setSelectedId(undefined);
    this.onBoundingBoxSelect(undefined);
    if (!this.blocksVisible) {
      this.selectedBlock = undefined;
      this.onSelect(undefined);
      this.render();
      return;
    }
    this.clearFrame();
    this.renderer.drawColoredStructure(this.getViewMatrix());

    const color = new Uint8Array(4);
    this.gl.readPixels(x, this.canvas.height - y, 1, 1, this.gl.RGBA, this.gl.UNSIGNED_BYTE, color);

    if (color[3] === 255) {
      this.selectedBlock = vec3.fromValues(color[0], color[1], color[2]);
      this.onSelect(this.model.blocks.find(block => samePos(block.pos, this.selectedBlock!)));
    } else {
      this.selectedBlock = undefined;
      this.onSelect(undefined);
    }

    this.render();
  }

  private updateOverlayHover(x: number, y: number, clientX: number, clientY: number): void {
    if (!this.renderer || !this.model) return;

    this.resize();
    const hoveredRoute = this.pickRoute(x, y);
    if (hoveredRoute) {
      this.clearBoundingBoxHover();
      this.canvas.style.cursor = 'pointer';
      this.onRouteHover(hoveredRoute, clientX, clientY);
      if (this.routeRenderer.setHoveredId(hoveredRoute.id)) this.render();
      return;
    }

    this.clearRouteHover();
    const hoveredBox = this.pickBoundingBox(x, y);
    this.canvas.style.cursor = hoveredBox ? 'pointer' : '';
    this.onBoundingBoxHover(hoveredBox, clientX, clientY);
    if (this.boundingBoxRenderer.setHoveredId(hoveredBox?.id)) this.render();
  }

  private clearBoundingBoxHover(): void {
    this.onBoundingBoxHover(undefined, 0, 0);
    if (this.boundingBoxRenderer.setHoveredId(undefined)) this.render();
  }

  private clearRouteHover(): void {
    this.onRouteHover(undefined, 0, 0);
    if (this.routeRenderer.setHoveredId(undefined)) this.render();
  }

  private clearOverlayHover(): void {
    this.canvas.style.cursor = '';
    this.clearBoundingBoxHover();
    this.clearRouteHover();
  }

  private pickBoundingBox(x: number, y: number): ViewerBoundingBox | undefined {
    return this.boundingBoxRenderer.pick(
      x,
      y,
      this.getViewMatrix(),
      this.canvas.clientWidth,
      this.canvas.clientHeight,
    );
  }

  private pickRoute(x: number, y: number): ViewerRoute | undefined {
    return this.routeRenderer.pick(
      x,
      y,
      this.getViewMatrix(),
      this.canvas.clientWidth,
      this.canvas.clientHeight,
    );
  }

  private getViewMatrix(): mat4 {
    const viewMatrix = mat4.create();
    mat4.translate(viewMatrix, viewMatrix, [0, 0, -this.cDist]);
    mat4.rotateX(viewMatrix, viewMatrix, this.cRot[1]);
    mat4.rotateY(viewMatrix, viewMatrix, this.cRot[0]);
    mat4.translate(viewMatrix, viewMatrix, this.cPos);
    return viewMatrix;
  }

  private resize(): void {
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    if (!width || !height || !this.renderer) return;

    const pixelRatio = Math.min(window.devicePixelRatio, 2);
    const displayWidth = Math.floor(width * pixelRatio);
    const displayHeight = Math.floor(height * pixelRatio);

    if (this.canvas.width !== displayWidth || this.canvas.height !== displayHeight) {
      this.canvas.width = displayWidth;
      this.canvas.height = displayHeight;
    }

    this.renderer.setViewport(0, 0, this.canvas.width, this.canvas.height);
    this.boundingBoxRenderer.setViewport(0, 0, this.canvas.width, this.canvas.height);
    this.routeRenderer.setViewport(0, 0, this.canvas.width, this.canvas.height);
    this.pinRenderer.setViewport(0, 0, this.canvas.width, this.canvas.height);
  }

  private render(): void {
    if (this.frame) return;

    this.frame = requestAnimationFrame(time => {
      this.frame = 0;
      if (!this.renderer) return;

      this.updateMovement(time);
      this.resize();
      this.clearFrame();
      const viewMatrix = this.getViewMatrix();
      if (this.gridVisible) this.renderer.drawGrid(viewMatrix);
      if (this.blocksVisible) this.renderer.drawStructure(viewMatrix);
      this.routeRenderer.draw(viewMatrix);
      this.boundingBoxRenderer.draw(viewMatrix);
      if (this.blocksVisible) {
        for (const block of this.traceHighlights) {
          this.renderer.drawOutline(viewMatrix, block);
        }
        if (this.selectedBlock) {
          this.renderer.drawOutline(viewMatrix, this.selectedBlock);
        }
      }
      if (this.pinsVisible) {
        this.pinRenderer.draw(viewMatrix);
        this.placePinLabels(viewMatrix);
      }

      if (this.movement.size > 0) {
        this.render();
      }
    });
  }

  /** Keeps each pin's label just above its block on screen. */
  private placePinLabels(viewMatrix: mat4): void {
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    for (const { pin, label } of this.pins) {
      const point = this.pinRenderer.projectPoint(
        [pin.pos[0] + 0.5, pin.pos[1] + 1.1, pin.pos[2] + 0.5],
        viewMatrix,
        width,
        height,
      );
      label.classList.toggle('hidden', !point);
      if (point) label.style.transform = `translate(${point[0]}px, ${point[1]}px) translate(-50%, -100%)`;
    }
  }

  dispose(): void {
    if (this.frame) cancelAnimationFrame(this.frame);
    this.movement.clear();
  }

  private clearFrame(): void {
    this.gl.clearColor(0.063, 0.075, 0.086, 1);
    this.gl.clearDepth(1);
    this.gl.clear(this.gl.COLOR_BUFFER_BIT | this.gl.DEPTH_BUFFER_BIT);
  }

  private updateMovement(time: number): void {
    const delta = this.lastFrameTime === 0 ? 0 : Math.min(64, time - this.lastFrameTime);
    this.lastFrameTime = time;
    if (this.movement.size === 0 || delta === 0) return;

    const direction = this.getKeyboardMovementDirection();
    if (vec3.squaredLength(direction) === 0) return;

    vec3.normalize(direction, direction);
    vec3.scale(direction, direction, delta * Math.max(0.01, this.cDist * KEYBOARD_MOVE_SPEED));
    this.moveCamera(direction);
  }

  private getKeyboardMovementDirection(): vec3 {
    const direction = vec3.create();
    const cameraDirection = vec3.create();

    if (this.movement.has('KeyW')) cameraDirection[2] -= 1;
    if (this.movement.has('KeyS')) cameraDirection[2] += 1;
    if (this.movement.has('KeyA')) cameraDirection[0] -= 1;
    if (this.movement.has('KeyD')) cameraDirection[0] += 1;
    if (vec3.squaredLength(cameraDirection) > 0) {
      vec3.normalize(cameraDirection, cameraDirection);
      this.rotateCameraVector(cameraDirection);
      vec3.add(direction, direction, cameraDirection);
    }

    if (this.movement.has('Space')) direction[1] += 1;
    if (this.movement.has('ShiftLeft') || this.movement.has('ShiftRight')) direction[1] -= 1;

    return direction;
  }

  private moveCameraByDrag(dx: number, dy: number): void {
    const direction = vec3.fromValues(dx, -dy, 0);
    if (vec3.squaredLength(direction) === 0) return;

    vec3.scale(direction, direction, Math.max(0.01, this.cDist * PAN_MOVE_SPEED));
    this.rotateCameraVector(direction);
    vec3.negate(direction, direction);
    this.moveCamera(direction);
  }

  private moveCamera(direction: vec3): void {
    const cameraPosition = this.getCameraPosition();
    vec3.add(cameraPosition, cameraPosition, direction);
    this.setCameraPosition(cameraPosition);
  }

  private getCameraPosition(): vec3 {
    const cameraOffset = vec3.fromValues(0, 0, this.cDist);
    this.rotateCameraVector(cameraOffset);
    return vec3.sub(cameraOffset, cameraOffset, this.cPos);
  }

  private setCameraPosition(cameraPosition: vec3): void {
    const cameraOffset = vec3.fromValues(0, 0, this.cDist);
    this.rotateCameraVector(cameraOffset);
    vec3.sub(this.cPos, cameraOffset, cameraPosition);
  }

  private rotateCameraVector(direction: vec3): void {
    vec3.rotateX(direction, direction, [0, 0, 0], -this.cRot[1]);
    vec3.rotateY(direction, direction, [0, 0, 0], -this.cRot[0]);
  }
}
