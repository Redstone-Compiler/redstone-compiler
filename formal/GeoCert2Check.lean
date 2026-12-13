import Lean.Data.Json
import RedstoneFormal.Domain.GeoCertIv
import RedstoneFormal.SpecCert

/-!
# `lake exe geo-cert2-check`: certificates with survivor leaves (track G-cert2)

Reads `geo-cert-text/2` files written by `geo_cert.rs` (`geo_cert2_emit`), builds an `Inst`,
a rule list and a `Tree2`, and runs `GeoCert2.checkCert2Fast` (equal to `checkCert2` by
`checkCert2Fast_eq`). By `GeoCert2.check2_sound`, `phi_cert_bound_default'` (rules
`xor2`) and `phi_cert2_bound_merged` (no rules, `contrib` false, merged instance) a VERIFIED file is a block
lower bound for every Φ solution of the instance. This file (text → `Inst`, rules, `Tree2`)
is part of the trusted base, as is the claim that the file's instance is the one meant
(`docs/geometric_network_bound.md` 14절).

**Format.** Line 1 is a JSON header `{format, name, N, inputs, outputs, merged, vocab, bound,
rules, contrib, table}` (`rules` is `"xor2"` for `GeoCert2.xorRules` or `"none"`; `contrib` is the
checker's `cs` switch; `table` lists the atoms as in `geo-cert/1`). Every further line is one tree node, children first (a stack machine):

* `l C1 C2 …`: a leaf (`Tree2.leaf`), clauses separated by spaces, a clause is atom indices
  separated by commas, `-` is the empty clause;
* `v I C1 C2 …`: a survivor leaf with rule `I` (`Tree2.sv`);
* `s X`: pops `no`, then `yes`, pushes `Tree2.split X yes no`.

At the end the stack holds the root alone. The text format replaces JSON for size: the
`geo-cert/1` parser held 12 GB for the 702 MB XOR2 b15 file.

**Fit clauses and interference leaves** (`docs/spec_relations.md` 8절). Optional header keys
`fit` and `iv` (default `false`). When either is `true` the file is checked by
`GeoCertIv.checkCertIvFast` (equal to `checkCertIv` by `checkCertIvFast_eq`; sound by
`GeoCertIv.checkIv_sound_m`, chained to `Spec` by `Spec.spec_certIv_bound`), and lines
`i W C1 C2 …` are interference leaves (`Tree3.iv`): `W` is `-` or `t.s.h.k` witnesses
separated by `;`.

**Header binding.** A fit/iv run reports a `Spec` bound only when the header matches the
hypotheses of `Spec.xor2_spec_certIvFast_bound` exactly: instance `= Spec.xor2FullInst`
(decided equality), `contrib = true`, no rules and `bound ≤ 30`. Then it prints
`SPEC xor2 2x6x4 ≥ b (xor2_spec_certIvFast_bound)`; otherwise it prints the parsed instance
and says no `Spec` theorem applies.
-/

open Lean
open RedstoneFormal.Domain.Net
open RedstoneFormal.Domain.GeoCert
open RedstoneFormal.Domain.GeoCert2
open RedstoneFormal.Domain.GeoCertIv

namespace RedstoneFormal.GeoCert2Check

def nat (j : Json) (k : String) : Except String Nat := do (← j.getObjVal? k).getNat?

def natList (j : Json) (k : String) : Except String (List Nat) := do
  (← (← j.getObjVal? k).getArr?).toList.mapM fun x => x.getNat?

def parseAtom (j : Json) : Except String Atom := do
  match (← j.getArr?).toList with
  | [k, c, h] =>
    let c ← c.getNat?
    let h ← h.getNat?
    match ← k.getStr? with
    | "T" => return .node (.T c)
    | "S" => return .node (.S c h)
    | "D" => return .node (.D c)
    | "R" => return .node (.R c)
    | s => throw s!"unknown node kind {s}"
  | [k, i, s, h] =>
    if (← k.getStr?) != "A" then throw "a four-field atom is an attachment [\"A\", lever, s, h]"
    return .att (← i.getNat?) (.S (← s.getNat?) (← h.getNat?))
  | _ => throw "an atom is [kind, class, strong] or [\"A\", lever, s, h]"

structure Header where
  name : String
  inst : Inst
  bound : Nat
  rules : List Rule
  ruleName : String
  cs : Bool
  fit : Bool
  iv : Bool
  table : Array Atom

def parseHeader (text : String) : Except String Header := do
  let j ← Json.parse text
  let fmt ← j.getObjValAs? String "format"
  if fmt != "geo-cert-text/2" then throw s!"unknown format {fmt}"
  let inst : Inst := {
    N := ← nat j "N"
    inputs := ← natList j "inputs"
    outputs := ← natList j "outputs"
    merged := ← j.getObjValAs? Bool "merged"
    vocab := ← natList j "vocab" }
  let rn ← j.getObjValAs? String "rules"
  let rules ← match rn with
    | "xor2" => pure xorRules
    | "none" => pure []
    | s => throw s!"unknown rule set {s}"
  let table ← (← (← j.getObjVal? "table").getArr?).mapM parseAtom
  let flag (k : String) : Bool := (j.getObjValAs? Bool k).toOption.getD false
  return ⟨← j.getObjValAs? String "name", inst, ← nat j "bound", rules, rn,
    ← j.getObjValAs? Bool "contrib", flag "fit", flag "iv", table⟩

def atomAt (table : Array Atom) (s : String) : Except String Atom :=
  match s.toNat? with
  | some i => if h : i < table.size then pure table[i] else throw s!"no table entry {i}"
  | none => throw s!"bad atom index {s}"

def parseClause (table : Array Atom) (s : String) : Except String (List Atom) :=
  if s == "-" then pure [] else (s.splitOn ",").mapM (atomAt table)

def parseWit (s : String) : Except String (List (Nat × Nat × Nat × Nat)) :=
  if s == "-" then pure [] else (s.splitOn ";").mapM fun w =>
    match (w.splitOn ".").map String.toNat? with
    | [some t, some s, some h, some k] => pure (t, s, h, k)
    | _ => throw s!"bad witness {w}"

/-- One tree line onto the stack. -/
def step (table : Array Atom) (st : Array Tree3) (line : String) : Except String (Array Tree3) := do
  match line.splitOn " " |>.filter (· ≠ "") with
  | "l" :: cls => return st.push (.leaf (← cls.mapM (parseClause table)))
  | "v" :: i :: cls =>
    match i.toNat? with
    | some i => return st.push (.sv i (← cls.mapM (parseClause table)))
    | none => throw s!"bad rule index {i}"
  | "i" :: w :: cls => return st.push (.iv (← parseWit w) (← cls.mapM (parseClause table)))
  | ["s", x] =>
    let x ← atomAt table x
    match st.back?, st.pop.back? with
    | some no, some yes => return st.pop.pop.push (.split x yes no)
    | _, _ => throw "split with fewer than two subtrees"
  | _ => throw s!"bad line {line}"

/-- Diagnostics only (not part of the verdict): the first failing check on the path. -/
partial def findBad (I : Inst) (cs : Bool) (b : Nat) (rules : List Rule) :
    List Atom → List Atom → Tree2 → Option String
  | pos, neg, .leaf cls =>
    if leafOkV (validX I cs) I b pos neg cls then none
    else some s!"leaf pos={repr pos} neg={repr neg} cls={repr cls}"
  | pos, neg, .sv i cls =>
    if svOkV (validX I cs) I b rules pos neg i cls then none
    else some s!"survivor leaf {i} pos={repr pos} neg={repr neg} cls={repr cls}"
  | pos, neg, .split x y n =>
    if decide (x ∈ pos) then some s!"split on present {repr x}"
    else match findBad I cs b rules (x :: pos) neg y with
      | some e => some e
      | none => findBad I cs b rules pos (x :: neg) n

/-- A `Tree3` without interference leaves as a `Tree2` (an interference leaf becomes an
empty plain leaf, which `checkCert2` only judges more strictly). -/
def toTree2 : Tree3 → Tree2
  | .leaf cls => .leaf cls
  | .sv i cls => .sv i cls
  | .iv _ _ => .leaf []
  | .split x y n => .split x (toTree2 y) (toTree2 n)

partial def readTree (h : IO.FS.Handle) (table : Array Atom) (st : Array Tree3) (n : Nat)
    (svs : Nat) : IO (Except String (Array Tree3 × Nat × Nat)) := do
  let line ← h.getLine
  if line.isEmpty then return .ok (st, n, svs)
  let line := line.trimAsciiEnd.toString
  if line.isEmpty then readTree h table st n svs
  else
    match step table st line with
    | .error e => return .error s!"line {n + 2}: {e}"
    | .ok st' => readTree h table st' (n + 1) (if line.startsWith "v" || line.startsWith "i" then svs + 1 else svs)

end RedstoneFormal.GeoCert2Check

open RedstoneFormal.GeoCert2Check in
def main (args : List String) : IO UInt32 := do
  -- `geo-cert2-check FILE.txt ...` (or a directory of `.txt` files)
  let targets := if args.isEmpty then ["../target/geo-cert2"] else args
  let mut files : Array System.FilePath := #[]
  for t in targets do
    let path : System.FilePath := t
    if ← path.isDir then
      for e in ← path.readDir do
        if e.path.extension == some "txt" then files := files.push e.path
    else files := files.push path
  files := files.qsort (·.toString < ·.toString)
  if files.isEmpty then
    IO.eprintln "no certificates; run `cargo test --release --no-default-features --lib geo_cert::tests::geo_cert2_emit -- --ignored` first"
    return 2
  let mut bad := 0
  for f in files do
    let t0 ← IO.monoMsNow
    let h ← IO.FS.Handle.mk f .read
    let hdr ← h.getLine
    match parseHeader hdr with
    | .error e =>
      IO.println s!"{f}: PARSE ERROR {e}"
      bad := bad + 1
    | .ok H =>
      match ← readTree h H.table #[] 0 0 with
      | .error e =>
        IO.println s!"{f}: PARSE ERROR {e}"
        bad := bad + 1
      | .ok (st, n, svs) =>
        if st.size != 1 then
          IO.println s!"{f}: PARSE ERROR {st.size} trees left on the stack"
          bad := bad + 1
        else
          let t3 := st[0]?.getD (.leaf [])
          let t := toTree2 t3
          let t1 ← IO.monoMsNow
          let ok := if H.fit || H.iv then
              checkCertIvFast H.inst H.cs H.fit H.bound H.rules H.table.toList t3
            else checkCert2Fast H.inst H.cs H.bound H.rules H.table.toList t
          let t2 ← IO.monoMsNow
          let verdict := if ok then "VERIFIED" else "REJECTED"
          IO.println s!"{H.name}: {verdict} bound={H.bound} rules={H.ruleName} contrib={H.cs} fit={H.fit} iv={H.iv} nodes={n} sv_iv_leaves={svs} parse={t1 - t0}ms check={t2 - t1}ms"
          if ok && (H.fit || H.iv) then
            if decide (H.inst = RedstoneFormal.Spec.xor2FullInst) && H.cs && H.rules.isEmpty &&
                H.bound ≤ 30 then
              IO.println s!"SPEC xor2 2x6x4 ≥ {H.bound} (xor2_spec_certIvFast_bound)"
            else
              IO.println s!"  no Spec theorem binds this header (needs xor2FullInst, contrib, no rules, bound ≤ 30): inst={reprStr H.inst} contrib={H.cs} rules={H.rules.length} bound={H.bound}"
          if !ok then
            bad := bad + 1
            if !(H.fit || H.iv) then
              if let some e := findBad H.inst H.cs H.bound H.rules [] [] t then
                IO.println s!"  first failure: {e}"
  return if bad == 0 then 0 else 1
