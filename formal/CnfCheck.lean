import RedstoneFormal.CnfVocab

/-!
# `lake exe cnf-check`: compare the Rust Φ CNF with the Lean regrounding

`cnf-check DIR/NAME` reads `NAME.vcnf` and `NAME.cnf` written by
`cnf_grounding_dump` (`exact/cnf_grounding.rs`), regrounds the supported rule
families in Lean (`CnfRules.lean`) and reports, per Rust rule label, how many
clauses the regrounding accounts for. See `docs/cnf_grounding_check.md`.

Exit code 0 when `Report.ok` holds (every pre-propagation clause accepted, the fixed literals
agree, the replayed unit propagation reproduces the final CNF exactly, the meaning table is
well founded and dead tuples stay dead; `CnfCompose.check_sound`), the instance is well
formed (`Inst.wf`, read by `CnfPhi.no_phi_layout_of_lrat_wf`) and its mirror tuples are those
of a symmetry of the instance (`Inst.mirrorOk`, read by `CnfVocab.no_phiInst_of_lrat`); 1
otherwise.
-/

open RedstoneFormal.CnfGround

/-- Clauses of a DIMACS file as integer lists (comments and the header skipped). -/
def readDimacs (text : String) : Nat × Array (List Int) := Id.run do
  let mut out : Array (List Int) := #[]
  let mut cur : List Int := []
  let mut vars := 0
  for line in text.splitOn "\n" do
    if line.startsWith "p cnf" then
      vars := ((words line)[2]?.bind String.toNat?).getD 0
    else if line.startsWith "c" then pure ()
    else
      for w in words line do
        match parseInt? w with
        | some 0 => out := out.push cur.reverse; cur := []
        | some l => cur := l :: cur
        | none => pure ()
  return (vars, out)

def main (args : List String) : IO UInt32 := do
  let [stem] := args
    | IO.eprintln "usage: cnf-check DIR/NAME   (reads NAME.vcnf and NAME.cnf)"; return 1
  let t0 ← IO.monoMsNow
  let vtext ← IO.FS.readFile (stem ++ ".vcnf")
  let ctext ← IO.FS.readFile (stem ++ ".cnf")
  let (numVars, final) := readDimacs ctext
  let dump ← match parseDump vtext with
    | .ok d => pure d
    | .error e => IO.eprintln s!"parse error: {e}"; return 1
  let t1 ← IO.monoMsNow
  let report ← match check dump final numVars with
    | .ok r => pure r
    | .error e => IO.eprintln s!"check error: {e}"; return 1
  let t2 ← IO.monoMsNow
  if !report.problems.isEmpty then
    for p in report.problems do IO.println s!"UNSUPPORTED {p}"
    return 1
  IO.println s!"instance {stem}: vars={numVars} final={final.size} pre={report.preTotal} accepted={report.accepted}"
  for (label, ok, bad, msg) in report.familyStats do
    IO.println s!"  lean family [{label}] items={ok} failed={bad}{if msg.isEmpty then "" else " first: " ++ msg}"
  for (label, n, g, j) in report.byLabel.qsort (fun a b => a.2.1 > b.2.1) do
    let tag := if g + j == n then "covered" else "UNCOVERED"
    IO.println s!"  rust label [{label}] clauses={n} regrounded={g} junction-def={j} {tag}"
  for (fam, n) in report.omitted do
    IO.println s!"  lean-only [{fam}] {n} regrounded clauses not in the Rust CNF"
  IO.println s!"  fixed literals agree: {report.fixedAgree}"
  IO.println s!"  unit propagation reproduces the final CNF: {report.propagateAgree} (native suffix {report.nativeSuffix})"
  IO.println s!"  meaning order well founded: {report.wellFounded}"
  IO.println s!"  dead Feeds tuples stay dead under the final tables: {report.deadAgree}"
  IO.println s!"  time: parse {t1 - t0} ms, check {t2 - t1} ms, total {t2 - t0} ms"
  let wf := dump.inst.wf
  IO.println s!"  instance well formed (cells inside and distinct, domains distinct): {wf}"
  let mirrorOk := dump.inst.mirrorOk
  IO.println s!"  mirror tuples are a symmetry of the instance ({dump.inst.mirrorGroups.length} groups, {dump.inst.mirror.length} tuples): {mirrorOk}"
  -- `report.ok` is the verdict `CnfCompose.check_sound` is about, `wf` the extra one
  -- `CnfPhi.no_phi_layout_of_lrat_wf` reads, `mirrorOk` the one `CnfVocab.no_phiInst_of_lrat`
  -- reads
  let ok := report.ok && wf && mirrorOk
  IO.println (if ok then "ALL ACCEPTED" else "NOT ALL ACCEPTED")
  return (if ok then 0 else 1)
