"""Deterministic side mounts for the stored adders. Only structure NBT is emitted."""
import gzip
import shutil
import struct

import nbt


def encode(value):
    """Minimal writer for the compiler's size/blocks/palette subset."""
    if type(value) is int:
        return 3, struct.pack(">i", value)
    if isinstance(value, str):
        raw = value.encode()
        return 8, struct.pack(">H", len(raw)) + raw
    if isinstance(value, list):
        tags, values = zip(*(encode(v) for v in value))
        if len(set(tags)) != 1:
            raise ValueError("mixed tag list")
        return 9, struct.pack(">Bi", tags[0], len(tags)) + b"".join(values)
    if isinstance(value, dict):
        result = bytearray()
        for key, v in value.items():
            tag, raw = encode(v)
            result.extend(bytes([tag]) + encode(key)[1] + raw)
        return 10, bytes(result) + b"\0"
    raise ValueError(f"unexpected structure tag: {type(value)}")


def repair(src, dest, *, shared=False):
    """Keep every pin. Prefer existing solids, then try -x first (away from the wire)."""
    reader = nbt._Reader(nbt._decompress(src.read_bytes()))
    tag = reader.take(">b")
    reader.string()
    data = reader.payload(tag)
    if set(data) != {"size", "palette", "blocks"}:
        raise ValueError("unsupported structure")
    w = nbt.load(src)
    sy, sz, sx = data["size"]
    changes = []
    palette = data["palette"]

    def state(item):
        if item not in palette:
            palette.append(item)
        return palette.index(item)

    for block in list(data["blocks"]):
        y, z, x = block["pos"]
        p = x, y, z
        kind, d = w.get(p, ("air", None))
        if kind != "switch":
            continue
        old = tuple(a+b for a,b in zip(p, d))
        if w.get(old, ("air",))[0] == "solid":
            continue
        choices = []
        for j, (facing, delta) in enumerate(nbt.FACING.items()):
            q = tuple(a+b for a,b in zip(p, delta))
            if not (0 <= q[0] < sx and 0 <= q[1] < sy):
                continue
            k = w.get(q, ("air",))[0]
            if shared:
                # A lever on the opposite face can share this support.
                other = tuple(a + b for a, b in zip(q, delta))
                if w.get(other, ("air",))[0] != "switch":
                    continue
            if k in ("solid", "air"):
                choices.append((k == "air", facing != "south", j, facing, q))
        if not choices:
            raise ValueError(f"no side mount at {p}")
        add, _, _, facing, q = min(choices)
        if add:
            data["blocks"].append(dict(state=state({"Name": "minecraft:stone_bricks"}),
                                       pos=[q[1], q[2], q[0]]))
            w[q] = ("solid", None)
        block["state"] = state(dict(Name="minecraft:lever", Properties=dict(
            facing=facing, face="wall", powered="false")))
        changes.append(dict(lever=p, old=old, new=q, added=add))
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Fixed gzip metadata makes the digest independent of the run time.
    with dest.open("wb") as out, gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as f:
        f.write(b"\x0a\x00\x00" + encode(data)[1])
    shutil.copyfile(src.with_suffix(".interface.json"), dest.with_suffix(".interface.json"))
    return changes
