#!/usr/bin/env python3
"""Turn small `geo-cert/1` files into Lean terms checked by `decide` in the kernel.

Usage: python3 tools/geo_cert/to_lean.py target/geo-cert/not-default-b3.json ... > out.lean

Writes, per certificate, an `Inst`, a `Tree` and a theorem
`<name>_bound : ∀ P net, Matches I P → ClassNet P net → b ≤ P.inputs.length + cost net`
whose certificate check is evaluated by the kernel (`decide`, no `native_decide`).
Only for small trees (the A tier); larger trees go through `lake exe geo-cert-check`.
"""
import json
import sys


def atom(a):
    if a[0] == "A":
        return f"(.att {a[1]} (.S {a[2]} {a[3]}))"
    k, c, h = a
    if k == "S":
        return f"(.node (.S {c} {h}))"
    return f"(.node (.{k} {c}))"


def lst(xs):
    return "[" + ", ".join(xs) + "]"


def main():
    for path in sys.argv[1:]:
        d = json.load(open(path))
        name = d["name"].replace("-", "_")
        table = [atom(a) for a in d["table"]]
        built = []
        for n in d["tree"]:
            if "leaf" in n:
                cls = lst([lst([table[i] for i in c]) for c in n["leaf"]])
                built.append(f"(.leaf {cls})")
            else:
                built.append(f"(.split {table[n['split']]} {built[n['yes']]} {built[n['no']]})")
        merged = "true" if d["merged"] else "false"
        print(f"/-- `{d['name']}`: {len(d['tree'])} tree nodes. -/")
        print(f"def {name}_inst : Inst := {{ N := {d['N']}, inputs := {lst(map(str, d['inputs']))}, "
              f"outputs := {lst(map(str, d['outputs']))}, merged := {merged}, vocab := {lst(map(str, d['vocab']))} }}")
        print()
        print(f"def {name}_tree : Tree :=\n  {built[-1]}")
        print()
        print(f"theorem {name}_check : checkCert {name}_inst {d['bound']} {name}_tree = true := by decide")
        print()
        print(f"/-- Every `ClassNet` of the instance has `levers + cost ≥ {d['bound']}` (kernel-checked). -/")
        print(f"theorem {name}_bound {{P : Problem}} {{net : Net}} (hM : Matches {name}_inst P)")
        print(f"    (h : ClassNet P net) : {d['bound']} ≤ P.inputs.length + cost net :=")
        print(f"  check_sound hM h {name}_check")
        print()


if __name__ == "__main__":
    main()
