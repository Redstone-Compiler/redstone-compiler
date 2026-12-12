#!/usr/bin/env python3
"""Convert an `s3-search-tree/1` (or `s2-search-tree/1`) certificate for budget `b` into an
`anytime-search-tree/1` certificate (docs/anytime_bounds.md §4).

Budget-relative leaves (`quota`, `bound`, `budget`) become open leaves `{"leaf": "open"}`
(the checker computes `lb`, which exceeds `b` wherever S3 accepted them); every lemma gets the
claimed value `b + 1`. Everything else is copied. `lake exe anytime-check` on the result must
print `L` >= `b + 1`: a consistency test of the anytime checker against S3 trees.

usage: from_s3.py IN.json OUT.json [--witness WIT.json]
"""
import json
import sys


def main() -> None:
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(__doc__)
    src, dst = args[0], args[1]
    with open(src) as f:
        d = json.load(f)
    if d.get("format") not in ("s3-search-tree/1", "s2-search-tree/1"):
        sys.exit(f"unsupported format {d.get('format')}")
    b = d["budget"]
    nodes = []
    for n in d["nodes"]:
        leaf = n.get("leaf")
        if leaf in ("quota", "bound", "budget"):
            nodes.append({"leaf": "open"})
        elif "prop" in n:
            sys.exit("prop nodes are not part of the anytime format")
        else:
            nodes.append(n)
    out = {
        "format": "anytime-search-tree/1",
        "box": d["box"],
        "inputs": d["inputs"],
        "outputs": d["outputs"],
        "fuel": 6,
        "nodes": nodes,
        "lemmas": [{"dom": l["dom"], "value": b + 1, "root": l["root"]} for l in d["lemmas"]],
        "root": d["root"],
    }
    if "--witness" in args:
        with open(args[args.index("--witness") + 1]) as f:
            out["witness"] = json.load(f)
    with open(dst, "w") as f:
        json.dump(out, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
