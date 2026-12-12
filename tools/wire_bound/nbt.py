"""Minimal reader for the repository's structure NBT files (gzip, zlib or raw).

Only what `tools/wire_bound/run.py` needs: the block kind at each cell in compiler
coordinates (x, y, z with z up) and the direction of the block a lever or torch hangs on.
The axis mapping follows `src/nbt/mod.rs` (`nbt_to_world`: NBT pos = (y, z, x)) and the
`facing` mapping of `nbt_palette_to_block`.
"""

import gzip
import struct
import zlib

SOLIDS = {
    "minecraft:stone", "minecraft:stone_bricks", "minecraft:mossy_cobblestone",
    "minecraft:red_wool", "minecraft:green_wool", "minecraft:blue_wool",
    "minecraft:cobblestone", "minecraft:oak_planks", "minecraft:oak_wall_sign",
    "minecraft:dirt", "minecraft:grass_block", "minecraft:sandstone",
}

# NBT `facing` of a wall lever / wall torch -> compiler direction of the supporting block.
# (`nbt_palette_to_block`: east -> South (y-1), west -> North (y+1), south -> West (x-1),
#  north -> East (x+1).)
FACING = {"east": (0, -1, 0), "west": (0, 1, 0), "south": (-1, 0, 0), "north": (1, 0, 0)}


class _Reader:
    def __init__(self, data):
        self.d = data
        self.i = 0

    def take(self, fmt):
        size = struct.calcsize(fmt)
        v = struct.unpack_from(fmt, self.d, self.i)
        self.i += size
        return v[0]

    def string(self):
        n = self.take(">H")
        s = self.d[self.i:self.i + n].decode("utf-8", "replace")
        self.i += n
        return s

    def payload(self, tag):
        if tag == 1:
            return self.take(">b")
        if tag == 2:
            return self.take(">h")
        if tag == 3:
            return self.take(">i")
        if tag == 4:
            return self.take(">q")
        if tag == 5:
            return self.take(">f")
        if tag == 6:
            return self.take(">d")
        if tag == 7:
            n = self.take(">i")
            v = list(self.d[self.i:self.i + n])
            self.i += n
            return v
        if tag == 8:
            return self.string()
        if tag == 9:
            inner = self.take(">b")
            n = self.take(">i")
            return [self.payload(inner) for _ in range(n)]
        if tag == 10:
            out = {}
            while True:
                t = self.take(">b")
                if t == 0:
                    return out
                name = self.string()
                out[name] = self.payload(t)
        if tag == 11:
            n = self.take(">i")
            return [self.take(">i") for _ in range(n)]
        if tag == 12:
            n = self.take(">i")
            return [self.take(">q") for _ in range(n)]
        raise ValueError(f"unknown NBT tag {tag}")


def _decompress(raw):
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw)
    try:
        return zlib.decompress(raw)
    except zlib.error:
        return raw


def load(path):
    """Returns {(x, y, z): (kind, support_dir)} for the non-air cells.

    kind is one of solid, dust, torch, repeater, switch, other; support_dir is the offset of
    the cell the component stands or hangs on (None for solids and unknown blocks).
    """
    with open(path, "rb") as f:
        data = _decompress(f.read())
    r = _Reader(data)
    tag = r.take(">b")
    r.string()
    root = r.payload(tag)
    palette = []
    for p in root["palette"]:
        name = p["Name"]
        props = p.get("Properties", {}) or {}
        if name == "minecraft:air":
            palette.append(None)
        elif name in SOLIDS:
            palette.append(("solid", None))
        elif name == "minecraft:redstone_wire":
            palette.append(("dust", (0, 0, -1)))
        elif name == "minecraft:repeater":
            palette.append(("repeater", (0, 0, -1)))
        elif name == "minecraft:redstone_torch":
            palette.append(("torch", (0, 0, -1)))
        elif name == "minecraft:redstone_wall_torch":
            palette.append(("torch", FACING.get(props.get("facing"))))
        elif name == "minecraft:lever":
            face = props.get("face")
            if face == "floor":
                d = (0, 0, -1)
            elif face == "ceiling":
                d = (0, 0, 1)
            else:
                d = FACING.get(props.get("facing"))
            palette.append(("switch", d))
        else:
            palette.append(("other", None))
    world = {}
    for b in root["blocks"]:
        kind = palette[b["state"]]
        if kind is None:
            continue
        py, pz, px = b["pos"]
        world[(px, py, pz)] = kind
    return world
