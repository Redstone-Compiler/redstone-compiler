import Lean
import RedstoneFormal

/-!
# `lake exe site-export`: the data behind the `/formal` page

Walks the `Environment` of `RedstoneFormal` and writes one JSON file with every user
declaration (theorems, definitions, inductives, structures, instances), its
pretty-printed signature, docstring, source range, axioms, Audit flag, and two kinds of
dependency edges kept apart:

* `typeDeps`: user declarations that the *statement* (the type) mentions;
* `proofDeps`: user declarations that the *proof or body* (the value) mentions and the
  statement does not.

Auto-generated constants (`match_N`, `proof_N`, `eq_N`, constructors, recursors,
projections, `casesOn`, `noConfusion`, ...) are not nodes. Their own dependencies are
followed transitively and attributed to the user declaration they belong to, so an
edge through `foo.match_1` still appears as an edge of `foo`.

`formal/site/catalog.json` adds what cannot be read off the environment (roadmap,
unproved list, category overrides). Every declaration name it mentions must exist,
otherwise the export exits with status 1, like an Audit drift.

`formal/site/claims.json` is the claims catalog of the `/status` page (sets, relations
between sets, per-instance bound intervals, assumptions). Every name it lists under
`"evidence"` (or the older `"lean"`) must resolve to exactly one declaration (its full name, or
a unique suffix after a dot); names under `"evidenceExt"`/`"leanExt"` must exist in the
imported environment (for example the LRAT checker of the Lean distribution). The same check
runs on `docs/spec_relations.json` (`--spec`) when that file exists. A missing or ambiguous
name exits with status 1. The resolved names, with the claims that cite them, go into
`formal.json` under `claims` so the graph page can link back to `/status/`.

Claim ids: an object's `id`; otherwise a relation `{from, to}` is `<from>~<to>`, an interval
`{instance, mode}` is `<instance>.<mode>` and its `lower`/`upper` endpoints add `.lo`/`.up`
(the same convention as `scripts/prepare-status.mjs`).

`ir.json` (next to `--out`, or `--ir PATH`) is the IR spine of `RedstoneFormal.IR.Registry`
(`docs/ir_hierarchy.md`): IRs with their level and Lean sets, bridges with direction, theorem,
hypotheses and a status computed here (`irJson`). A missing name, an unguarded theorem or an
unknown assumption id exits with status 1.

Usage (from `formal/`):

    lake exe site-export [--out PATH] [--sha SHA] [--catalog PATH] [--claims PATH] [--spec PATH] [--ir PATH]

It also writes `formal-sources.json` (module name → source text) next to `--out`; the
page fetches it only when a code view is opened.

Design and measurements: `docs/formal_site_design.md`.
-/

open Lean Meta

namespace RedstoneFormal.SiteExport

def ownRoot : Name := `RedstoneFormal

def moduleOf? (env : Environment) (n : Name) : Option Name := do
  let idx ← env.getModuleIdxFor? n
  let m := env.header.moduleNames[idx.toNat]!
  if ownRoot.isPrefixOf m then some m else none

/-- Name suffixes of constants that Lean or `deriving` generates. -/
def autoSuffixes : List String :=
  ["casesOn", "recOn", "rec", "below", "brecOn", "binductionOn", "ibelow", "noConfusion",
   "noConfusionType", "eq_def", "injEq", "inj", "sizeOf_spec", "ext_iff", "ext", "mk",
   "induct", "ctorIdx", "toCtorIdx", "ofNat", "toNat", "ofNat_toNat", "toNat_ofNat"]

def isAutoName (n : Name) : Bool :=
  match n with
  | .str _ s =>
    autoSuffixes.contains s || s.startsWith "match_" || s.startsWith "proof_" ||
    s.startsWith "eq_" || s.startsWith "_" || s.startsWith "instDecidableEq" ||
    s.startsWith "instRepr" || s.startsWith "instBEq" || s.startsWith "instHashable" ||
    s.startsWith "instInhabited" || s.startsWith "instNonempty" ||
    s.startsWith "noConfusion" || s.startsWith "ctorElim"
  | .num _ _ => true
  | .anonymous => true

def kindOf (env : Environment) (n : Name) (ci : ConstantInfo) : String :=
  if isClass env n then "class"
  else if isStructure env n then "structure"
  else if isInstanceCore env n then "instance"
  else match ci with
    | .thmInfo _ => "theorem"
    | .defnInfo _ => "def"
    | .opaqueInfo _ => "opaque"
    | .axiomInfo _ => "axiom"
    | .inductInfo _ => "inductive"
    | _ => "other"

def lastString (n : Name) : String :=
  match n with
  | .str _ s => s
  | _ => n.toString

def containsSub (s sub : String) : Bool := (s.splitOn sub).length > 1

/-- Automatic category of a theorem by name and module (design §1.2). The catalog overrides it. -/
def autoCategory (kind : String) (name module : Name) : String :=
  if kind != "theorem" then "definition" else
  let s := lastString name
  let m := lastString module
  if containsSub s "_not_preserving" || s.endsWith "_fails" || containsSub s "counterexample" ||
      containsSub s "_rejects_" then "counterexample"
  else if containsSub s "_preserving" || s == "L1" || s == "C04" || s.startsWith "L2_" ||
      s.startsWith "C12_" || s.startsWith "regionCut_" || s.startsWith "oldRegionCut" then "g2"
  else if ["Physics", "Examples", "DiffFixtures", "Tick", "TickExamples", "Uniqueness",
      "Convergence", "Certificate", "CertExamples"].contains m then "physics"
  else if ["Encoding", "Phi", "Modes"].contains m then "spec"
  else "lemma"

/-- `#print axioms X` guards of `Audit.lean`, read from their expected messages. -/
def auditedNames (auditSrc : String) : Std.HashSet Name := Id.run do
  let mut out : Std.HashSet Name := {}
  for line in auditSrc.splitOn "\n" do
    match line.splitOn "info: '" with
    | _ :: rest :: _ =>
      -- Names may contain `'`: cut at the message text, not at the first quote.
      match rest.splitOn "' depends on axioms", rest.splitOn "' does not depend on any axioms" with
      | n :: _ :: _, _ => out := out.insert n.toName
      | _, n :: _ :: _ => out := out.insert n.toName
      | _, _ => pure ()
    | _ => pure ()
  return out

structure Args where
  out : System.FilePath := "site-data/formal.json"
  sha : Option String := none
  catalog : System.FilePath := "site/catalog.json"
  claims : System.FilePath := "site/claims.json"
  spec : System.FilePath := "../docs/spec_relations.json"
  ir : Option System.FilePath := none

def parseArgs : List String → Args → Except String Args
  | [], a => pure a
  | "--out" :: p :: rest, a => parseArgs rest { a with out := p }
  | "--sha" :: s :: rest, a => parseArgs rest { a with sha := some s }
  | "--catalog" :: p :: rest, a => parseArgs rest { a with catalog := p }
  | "--claims" :: p :: rest, a => parseArgs rest { a with claims := p }
  | "--spec" :: p :: rest, a => parseArgs rest { a with spec := p }
  | "--ir" :: p :: rest, a => parseArgs rest { a with ir := some p }
  | x :: _, _ => throw s!"unknown argument {x}; usage: site-export [--out PATH] [--sha SHA] [--catalog PATH] [--claims PATH] [--spec PATH] [--ir PATH]"

/-- Collect user-node dependencies of `e`, following auto-generated constants of our
modules transitively (their dependencies are charged to the declaration they belong to). -/
partial def userDeps (env : Environment) (isNode : Name → Bool) (self : Name) (e : Expr)
    (visited : IO.Ref (Std.HashSet Name)) (acc : IO.Ref (Std.HashSet Name)) : IO Unit := do
  for c in e.getUsedConstants do
    if c == self then continue
    if isNode c then
      acc.modify (·.insert c)
    else if (moduleOf? env c).isSome then
      if (← visited.get).contains c then continue
      visited.modify (·.insert c)
      let some ci := env.find? c | continue
      userDeps env isNode self ci.type visited acc
      if let some v := ci.value? (allowOpaque := true) then
        userDeps env isNode self v visited acc

def sortedNames (s : Std.HashSet Name) : Array Name :=
  s.toArray.qsort (fun a b => a.toString < b.toString)

def gitSha : IO String := do
  try
    let out ← IO.Process.output { cmd := "git", args := #["rev-parse", "HEAD"] }
    return out.stdout.trimAscii.toString
  catch _ => return "unknown"

def fail (msg : String) : IO UInt32 := do
  IO.eprintln s!"site-export: {msg}"
  return 1

/-- Names (as strings) mentioned by catalog entries under `field` (arrays of strings). -/
def catalogNames (j : Json) : Array String := Id.run do
  let mut out := #[]
  for key in ["roadmap", "unproved", "goals"] do
    if let .ok (.arr items) := j.getObjVal? key then
      for it in items do
        if let .ok (.arr ds) := it.getObjVal? "decls" then
          for d in ds do
            if let .ok s := d.getStr? then out := out.push s
  if let .ok (.obj m) := j.getObjVal? "categories" then
    for (k, _) in m.toArray do out := out.push k
  return out

/-- A name the claims catalog cites, with the claim (nearest enclosing object with an id,
see `claimId`) that cites it. `ext` marks names under `"evidenceExt"`/`"leanExt"`
(outside `RedstoneFormal`). -/
structure ClaimRef where
  claim : String
  title : String
  name : String
  ext : Bool

/-- The claim id of an object: its `id`, else `<from>~<to>` for a relation, else
`<instance>.<mode>` for an interval. -/
def claimId (j : Json) : Option String :=
  match j.getObjValAs? String "id" with
  | .ok i => some i
  | .error _ =>
    match j.getObjValAs? String "from", j.getObjValAs? String "to" with
    | .ok f, .ok t => some s!"{f}~{t}"
    | _, _ =>
      match j.getObjValAs? String "instance", j.getObjValAs? String "mode" with
      | .ok i, .ok m => some s!"{i}.{m}"
      | _, _ => none

/-- Every string under an `"evidence"`/`"lean"` (or `"evidenceExt"`/`"leanExt"`) key. The
endpoints `lower`/`upper` of an interval without their own id get `<interval>.lo`/`.up`. -/
partial def claimRefs (j : Json) (owner : String × String) (acc : Array ClaimRef) : Array ClaimRef :=
  match j with
  | .arr xs => xs.foldl (fun a x => claimRefs x owner a) acc
  | .obj m =>
    let owner := match claimId j with
      | some i => (i, (j.getObjValAs? String "title").toOption.getD
          ((j.getObjValAs? String "name").toOption.getD i))
      | none => owner
    m.toArray.foldl (fun a (k, v) =>
      if k == "lean" || k == "leanExt" || k == "evidence" || k == "evidenceExt" then
        match v with
        | .arr ns => ns.foldl (fun a n => match n.getStr? with
            | .ok s => a.push { claim := owner.1, title := owner.2, name := s,
                                ext := k == "leanExt" || k == "evidenceExt" }
            | .error _ => a) a
        | _ => a
      else if (k == "lower" || k == "upper") && (claimId v).isNone then
        let sfx := if k == "lower" then ".lo" else ".up"
        claimRefs v (owner.1 ++ sfx, owner.2 ++ (if k == "lower" then " (하한)" else " (상한)")) a
      else claimRefs v owner a) acc
  | _ => acc

/-- Full names of the nodes that a catalog name denotes: the name itself, or every node
whose name ends with `.` followed by it. -/
def resolveClaimName (nodeStrs : Array String) (s : String) : Array String :=
  nodeStrs.filter fun n => n == s || n.endsWith ("." ++ s)

/-- Source path of a module (`formal/...lean`). -/
def modulePath (m : Name) : String :=
  "formal/" ++ "/".intercalate (m.components.map (·.toString)) ++ ".lean"

/-- The four rules of the IR spine (`docs/ir_hierarchy.md`). -/
def irRules : List String := [
  "Every IR declares its level and its bridges to World: upper IRs decode to Spec members with the same block count (and the reverse, completeness, is what their lower bounds need); world-level sets contain Spec (possibly up to cost); lower IRs receive every Spec member with cost at most its blocks.",
  "Bridges go through World; there are no lateral bridges. Proved links between other sets are listed under `lateral` and carry no numbers.",
  "Final numbers are reported on Spec only.",
  "Experimental IRs may exist unbridged but are marked so (`experimental`)."]

/-- Allowed bridge kinds per level, with their direction. -/
def kindOk (level : RedstoneFormal.IR.Level) (kind dir : String) : Bool :=
  match level with
  | .above => (kind == "sound" && dir == "down") ||
      ((kind == "complete" || kind == "optComplete") && dir == "up")
  | .world => (kind == "contains" || kind == "containsUpTo") && dir == "up"
  | .below => (kind == "projects" || kind == "transfers" || kind == "transfersUpTo") && dir == "up"

/--
The conclusion check of a bridge theorem. After the `∀`/`→` telescope of `thm`'s type, a proof
(`neg = false`) must conclude the statement constant `stmt` itself (up to `whnfR`), and a
refutation (`neg = true`) must conclude `¬ stmt …` (or `stmt … → False`). Returns an error, if
any, and the residual hypotheses: the other `Prop` binders that are not instances, with their
binder name and head constant.
-/
def analyzeBridgeThm (stmt thm : Name) (neg : Bool) :
    MetaM (Option String × Array (Name × Option Name)) := do
  let some ci := (← getEnv).find? thm | return (some s!"{thm} not in the environment", #[])
  forallTelescope ci.type fun xs body => do
    let mut res : Array (Name × Option Name × FVarId) := #[]
    for x in xs do
      let d ← x.fvarId!.getDecl
      if d.binderInfo.isInstImplicit then continue
      if ← isProp d.type then
        res := res.push (d.userName, d.type.getAppFn.constName?, x.fvarId!)
    let headIs (e : Expr) : MetaM Bool := do
      if e.getAppFn.isConstOf stmt then return true
      return (← whnfR e).getAppFn.isConstOf stmt
    let out := res.map fun (n, h, _) => (n, h)
    if neg then
      if body.isAppOfArity ``Not 1 then
        if ← headIs body.appArg! then return (none, out)
        return (some s!"negation {thm}: concludes ¬ of something other than {stmt}", out)
      if body.isConstOf ``False then
        if let some (_, _, fv) := res.back? then
          if ← headIs (← fv.getType) then return (none, out.pop)
      return (some s!"negation {thm}: does not conclude ¬ {stmt}", out)
    else
      if body.isAppOfArity ``Not 1 then
        return (some s!"theorem {thm}: concludes a negation, not {stmt}", out)
      if ← headIs body then return (none, out)
      return (some s!"theorem {thm}: does not conclude {stmt} (it only mentions it, or not at all)", out)

/--
`ir.json`: the IR spine of `RedstoneFormal.IR.Registry`. A bridge is `proved` when `thm` passes
`analyzeBridgeThm`, `false` when `neg` does, `open` when neither is given; both must carry an
`Audit.lean` guard, and every residual hypothesis must be covered by `hypDecls` (head constant)
or `conditional` (binder name, with a claims-catalog assumption). Levels, kinds and directions
must agree (`kindOk`); an IR without bridges must be `experimental`. Laterals must name audited
theorems. All problems are returned; the export fails on any.
-/
def irJson (env : Environment) (audited : Std.HashSet Name) (assumptions : Array String)
    (sha : String) (ctx : Core.Context) : IO (Json × Array String × String) := do
  let mut problems : Array String := #[]
  let declOf (n : Name) : Json :=
    match moduleOf? env n with
    | some m => Json.mkObj [("name", toJson n.toString), ("file", toJson (modulePath m)),
        ("audited", toJson (audited.contains n))]
    | none => Json.mkObj [("name", toJson n.toString), ("file", Json.null), ("audited", toJson false)]
  let irs := RedstoneFormal.IR.irs
  let bridges := RedstoneFormal.IR.bridges
  let ids := irs.map (·.id)
  if ids.eraseDups.length != ids.length then problems := problems.push "duplicate IR ids"
  let bids := bridges.map (·.id)
  if bids.eraseDups.length != bids.length then problems := problems.push "duplicate bridge ids"
  let mut irsJ : Array Json := #[]
  for ir in irs do
    for n in ir.sets ++ ir.formats do
      unless env.contains n do problems := problems.push s!"IR {ir.id}: {n} not in the environment"
    unless env.header.moduleNames.contains ir.module do
      problems := problems.push s!"IR {ir.id}: module {ir.module} not imported"
    let nb := (bridges.filter (·.ir == ir.id)).length
    if nb == 0 && !ir.experimental && ir.id != "spec" then
      problems := problems.push s!"IR {ir.id}: no bridge to World and not marked experimental"
    if nb > 0 && ir.experimental then
      problems := problems.push s!"IR {ir.id}: marked experimental but has bridges"
    irsJ := irsJ.push <| Json.mkObj [
      ("id", toJson ir.id), ("name", toJson ir.name), ("level", toJson ir.level.toString),
      ("sets", Json.arr (ir.sets.toArray.map declOf)), ("file", toJson (modulePath ir.module)),
      ("formats", Json.arr (ir.formats.toArray.map declOf)),
      ("experimental", toJson ir.experimental), ("note", toJson ir.note)]
  let mut nProved := 0
  let mut nFalse := 0
  let mut nOpen := 0
  let mut nCond := 0
  let mut shared : Std.HashMap String (Array String) := {}
  let mut brJ : Array Json := #[]
  for b in bridges do
    match irs.find? (·.id == b.ir) with
    | none => problems := problems.push s!"bridge {b.id}: unknown IR {b.ir}"
    | some ir =>
      unless kindOk ir.level b.kind b.dir do
        problems := problems.push s!"bridge {b.id}: kind {b.kind} / direction {b.dir} not allowed at level {ir.level.toString}"
    unless env.contains b.statement do
      problems := problems.push s!"bridge {b.id}: statement {b.statement} not in the environment"
    if b.thm.isSome && b.neg.isSome then
      problems := problems.push s!"bridge {b.id}: both a proof and a refutation"
    let target := match b.thm, b.neg with
      | some t, _ => some (t, false)
      | none, some t => some (t, true)
      | none, none => none
    let mut residual : Array (Name × Option Name) := #[]
    if let some (t, isNeg) := target then
      unless audited.contains t do problems := problems.push s!"bridge {b.id}: {t} has no Audit.lean guard"
      let cstate : Core.State := { env }
      let ((err, res), _) ← ((analyzeBridgeThm b.statement t isNeg).run' {} {} : CoreM _).toIO ctx cstate
      if let some e := err then problems := problems.push s!"bridge {b.id}: {e}"
      residual := res
    for (n, h) in residual do
      let byDecl := match h with | some c => b.hypDecls.contains c | none => false
      let byCond := b.conditional.any (·.1 == n.toString)
      unless byDecl || byCond do
        problems := problems.push s!"bridge {b.id}: residual hypothesis {n} (head {h}) is neither in hypDecls nor conditional"
    for (c, claim) in b.conditional do
      unless residual.any (·.1.toString == c) do
        problems := problems.push s!"bridge {b.id}: conditional {c} is not a hypothesis of the theorem"
      unless assumptions.contains claim do
        problems := problems.push s!"bridge {b.id}: unknown assumption id {claim}"
    for n in b.alsoBy ++ b.hypDecls ++ b.variants.map (·.1) do
      unless env.contains n do problems := problems.push s!"bridge {b.id}: {n} not in the environment"
    for c in b.hypClaims do
      unless assumptions.contains c do problems := problems.push s!"bridge {b.id}: unknown assumption id {c}"
    let status := if b.thm.isSome then "proved" else if b.neg.isSome then "false" else "open"
    if status == "proved" then nProved := nProved + 1
    else if status == "false" then nFalse := nFalse + 1
    else nOpen := nOpen + 1
    unless b.conditional.isEmpty do nCond := nCond + 1
    if b.counterexample != "" then
      shared := shared.insert b.counterexample ((shared.getD b.counterexample #[]).push b.id)
    let (frm, to) := if b.dir == "down" then (b.ir, "spec") else ("spec", b.ir)
    brJ := brJ.push <| Json.mkObj [
      ("id", toJson b.id), ("ir", toJson b.ir), ("from", toJson frm), ("to", toJson to),
      ("direction", toJson b.dir), ("kind", toJson b.kind), ("spine", toJson true),
      ("statement", declOf b.statement), ("args", toJson b.args),
      ("theorem", match b.thm with | some t => declOf t | none => Json.null),
      ("negation", match b.neg with | some t => declOf t | none => Json.null),
      ("alsoBy", Json.arr (b.alsoBy.toArray.map declOf)),
      ("variants", Json.arr (b.variants.toArray.map fun (n, l) =>
        Json.mkObj [("decl", declOf n), ("label", toJson l)])),
      ("hypotheses", Json.mkObj [
        ("decls", Json.arr (b.hypDecls.toArray.map (toJson ·.toString))),
        ("claims", toJson b.hypClaims)]),
      ("conditional", Json.arr (b.conditional.toArray.map fun (c, a) =>
        Json.mkObj [("binder", toJson c), ("claim", toJson a)])),
      ("residual", Json.arr (residual.map fun (n, h) =>
        Json.mkObj [("binder", toJson n.toString), ("head", toJson (h.map (·.toString)))])),
      ("status", toJson status), ("counterexample", toJson b.counterexample),
      ("parametric", toJson b.parametric),
      ("affects", toJson b.affects), ("note", toJson b.note)]
  let mut latJ : Array Json := #[]
  for l in RedstoneFormal.IR.laterals do
    unless ids.contains l.src do problems := problems.push s!"lateral {l.id}: unknown source IR {l.src}"
    for t in l.theorems do
      unless env.contains t do problems := problems.push s!"lateral {l.id}: {t} not in the environment"
      unless audited.contains t do problems := problems.push s!"lateral {l.id}: {t} has no Audit.lean guard"
    latJ := latJ.push <| Json.mkObj [
      ("id", toJson l.id), ("from", toJson l.src), ("to", toJson l.dst), ("spine", toJson false),
      ("status", toJson "proved"), ("theorems", Json.arr (l.theorems.toArray.map declOf)),
      ("note", toJson l.note)]
  let nExp := (irs.filter (·.experimental)).length
  let stats := Json.mkObj [
    ("bridges", toJson bridges.length), ("proved", toJson nProved), ("false", toJson nFalse),
    ("open", toJson nOpen), ("conditional", toJson nCond),
    ("irs", toJson irs.length), ("experimental", toJson nExp),
    ("lateral", toJson RedstoneFormal.IR.laterals.length),
    ("sharedCounterexamples", Json.mkObj (shared.toList.map fun (k, v) => (k, toJson v)))]
  let out := Json.mkObj [
    ("meta", Json.mkObj [("sha", toJson sha), ("schema", toJson "ir-spine/2"),
      ("doc", toJson "docs/ir_hierarchy.md"), ("registry", toJson "formal/RedstoneFormal/IR/Registry.lean")]),
    ("levels", toJson ["above", "world", "below"]), ("hub", toJson "spec"),
    ("rules", toJson irRules), ("irs", Json.arr irsJ), ("bridges", Json.arr brJ),
    ("lateral", Json.arr latJ), ("stats", stats)]
  let summary := s!"{irs.length} IRs ({nExp} experimental), {bridges.length} bridges (proved {nProved}, \
    false {nFalse}, open {nOpen}; {nCond} conditional), {RedstoneFormal.IR.laterals.length} laterals"
  return (out, problems, summary)

unsafe def run (args : Args) : IO UInt32 := do
  let t0 ← IO.monoMsNow
  initSearchPath (← findSysroot)
  enableInitializersExecution
  let env ← importModules #[{ module := ownRoot }] {} (loadExts := true)
  let tImport ← IO.monoMsNow
  -- catalog
  let catalogSrc ← IO.FS.readFile args.catalog
  let catalog ← match Json.parse catalogSrc with
    | .ok j => pure j
    | .error e => do IO.eprintln s!"site-export: {args.catalog}: {e}"; return 1
  let auditSrc ← IO.FS.readFile "RedstoneFormal/Audit.lean"
  let audited := auditedNames auditSrc
  -- choose nodes
  -- Print statements as a reader of the sources sees them: inside `RedstoneFormal`, with
  -- `RedstoneFormal.Physics` open (as `Audit.lean` and most files do).
  let ctx : Core.Context := {
    fileName := "<site-export>"
    fileMap := default
    maxHeartbeats := 0
    currNamespace := ownRoot
    openDecls := [OpenDecl.simple ownRoot [], OpenDecl.simple `RedstoneFormal.Physics []] }
  let cstate : Core.State := { env }
  let mut nodeNames : Array Name := #[]
  let mut ranges : Std.HashMap Name DeclarationRanges := {}
  for (n, ci) in env.constants.map₁.toList do
    let some _ := moduleOf? env n | continue
    if n.isInternalDetail || isAutoName n then continue
    if ci matches .ctorInfo _ || ci matches .recInfo _ || ci matches .quotInfo _ then continue
    if env.isProjectionFn n || isAuxRecursor env n || isNoConfusion env n then continue
    let (r?, _) ← (findDeclarationRanges? n : CoreM _).toIO ctx cstate
    let some r := r? | continue
    nodeNames := nodeNames.push n
    ranges := ranges.insert n r
  nodeNames := nodeNames.qsort (fun a b => a.toString < b.toString)
  let mut ids : Std.HashMap Name Nat := {}
  for i in [0:nodeNames.size] do ids := ids.insert nodeNames[i]! i
  let isNode := fun n => ids.contains n
  -- catalog name check
  let mut missing := #[]
  for s in catalogNames catalog do
    if !isNode s.toName then missing := missing.push s
  if !missing.isEmpty then
    return ← fail s!"{args.catalog} names declarations that do not exist: {missing.toList}"
  -- claims catalog (/status page): every cited name must resolve to exactly one node
  let claimsSrc ← IO.FS.readFile args.claims
  let claimsJ ← match Json.parse claimsSrc with
    | .ok j => pure j
    | .error e => do IO.eprintln s!"site-export: {args.claims}: {e}"; return 1
  -- docs/spec_relations.json (written by the Spec track) is optional; when present, its
  -- names are checked like the catalog's and its relations get /status chips too.
  let specJ ← if ← args.spec.pathExists then
      match Json.parse (← IO.FS.readFile args.spec) with
      | .ok j => pure (some j)
      | .error e => do IO.eprintln s!"site-export: {args.spec}: {e}"; return 1
    else pure none
  let refs := claimRefs claimsJ ("", "") #[]
  let refs := match specJ with
    | some j => claimRefs j ("", "") refs
    | none => refs
  let nodeStrs := nodeNames.map (·.toString)
  let mut claimProblems : Array String := #[]
  let mut byDecl : Std.HashMap String (Array Json) := {}
  for r in refs do
    if r.ext then
      if !env.contains r.name.toName then
        claimProblems := claimProblems.push s!"{r.name} (claim {r.claim}): not in the environment"
      continue
    match resolveClaimName nodeStrs r.name with
    | #[full] =>
      let entry := Json.mkObj [("id", toJson r.claim), ("title", toJson r.title)]
      let old := byDecl.getD full #[]
      unless old.any (fun e => (e.getObjValAs? String "id").toOption == some r.claim) do
        byDecl := byDecl.insert full (old.push entry)
    | #[] => claimProblems := claimProblems.push s!"{r.name} (claim {r.claim}): no such declaration"
    | many =>
      claimProblems := claimProblems.push s!"{r.name} (claim {r.claim}): ambiguous, qualify it: {many.toList}"
  if !claimProblems.isEmpty then
    return ← fail s!"{args.claims} / {args.spec}: {claimProblems.size} bad Lean name(s):\n  {"\n  ".intercalate claimProblems.toList}"
  let catOverride : Std.HashMap Name String := Id.run do
    let mut m := {}
    if let .ok (.obj o) := catalog.getObjVal? "categories" then
      for (k, v) in o.toArray do
        if let .ok s := v.getStr? then m := m.insert k.toName s
    return m
  -- modules
  let mut modNames : Array Name := #[]
  for m in env.header.moduleNames do
    if ownRoot.isPrefixOf m then modNames := modNames.push m
  let mut modIdx : Std.HashMap Name Nat := {}
  for i in [0:modNames.size] do modIdx := modIdx.insert modNames[i]! i
  let mut modulesJson : Array Json := #[]
  let mut sources : Array (String × Json) := #[]
  for m in modNames do
    let some idx := env.getModuleIdx? m | continue
    let imports := env.header.moduleData[idx.toNat]!.imports.filterMap fun i =>
      if ownRoot.isPrefixOf i.module then some (toJson i.module.toString) else none
    let doc := (getModuleDoc? env m).bind (·[0]?) |>.map (·.doc)
    let path := (m.components.map (·.toString)).foldl (· ++ "/" ++ ·) "" |>.drop 1
    -- Module source text, for the page's code view (a separate, lazily fetched file).
    let srcFile : System.FilePath := s!"{path}.lean"
    if ← srcFile.pathExists then
      sources := sources.push (m.toString, toJson (← IO.FS.readFile srcFile))
    modulesJson := modulesJson.push <| Json.mkObj [
      ("name", toJson m.toString), ("file", toJson s!"formal/{path}.lean"),
      ("imports", Json.arr imports), ("doc", toJson doc)]
  -- declarations
  let mut decls : Array Json := #[]
  let mut nTheorem := 0
  let mut nDef := 0
  let mut nSorry := 0
  let mut nNative := 0
  let mut nEdgesType := 0
  let mut nEdgesProof := 0
  let mut nAudited := 0
  for i in [0:nodeNames.size] do
    let n := nodeNames[i]!
    let some ci := env.find? n | continue
    let some m := moduleOf? env n | continue
    let kind := kindOf env n ci
    let typeAcc ← IO.mkRef ({} : Std.HashSet Name)
    let proofAcc ← IO.mkRef ({} : Std.HashSet Name)
    userDeps env isNode n ci.type (← IO.mkRef {}) typeAcc
    if let some v := ci.value? (allowOpaque := true) then
      userDeps env isNode n v (← IO.mkRef {}) proofAcc
    let tDeps := sortedNames (← typeAcc.get)
    let tSet ← typeAcc.get
    let pDeps := (sortedNames (← proofAcc.get)).filter (!tSet.contains ·)
    nEdgesType := nEdgesType + tDeps.size
    nEdgesProof := nEdgesProof + pDeps.size
    let ((sig, axs), _) ← (do
        let fmt ← (PrettyPrinter.ppSignature n).run' {} {}
        let axs ← collectAxioms n
        pure (fmt.fmt.pretty 100, axs) : CoreM _).toIO ctx cstate
    let axs := axs.qsort (fun a b => a.toString < b.toString)
    let usesSorry := axs.contains ``sorryAx
    let usesNative := axs.contains `Lean.ofReduceBool || axs.contains `Lean.trustCompiler || axs.contains `Lean.ofReduceNat
    if usesSorry then nSorry := nSorry + 1
    if usesNative then nNative := nNative + 1
    if kind == "theorem" then nTheorem := nTheorem + 1 else nDef := nDef + 1
    let isAudited := audited.contains n
    if isAudited then nAudited := nAudited + 1
    let doc ← findDocString? env n
    let r := ranges[n]!
    let category := catOverride[n]?.getD (autoCategory kind n m)
    decls := decls.push <| Json.mkObj [
      ("id", toJson i), ("name", toJson n.toString), ("kind", toJson kind),
      ("module", toJson (modIdx[m]?.getD 0)),
      ("range", toJson [r.range.pos.line, r.range.endPos.line]),
      ("statement", toJson sig), ("doc", toJson doc),
      ("typeDeps", toJson (tDeps.map (ids[·]!))),
      ("proofDeps", toJson (pDeps.map (ids[·]!))),
      ("axioms", toJson (axs.map (·.toString))),
      ("sorry", toJson usesSorry), ("native", toJson usesNative),
      ("audited", toJson isAudited), ("category", toJson category),
      ("categoryAuto", toJson !catOverride.contains n)]
  -- Audit guards that name something that is not a node (should not happen)
  let unknownAudit := (audited.toArray.filter (!isNode ·)).map (·.toString)
  let sha ← match args.sha with
    | some s => pure s
    | none => gitSha
  let tEnd ← IO.monoMsNow
  let stats := Json.mkObj [
    ("decls", toJson nodeNames.size), ("theorems", toJson nTheorem), ("definitions", toJson nDef),
    ("typeEdges", toJson nEdgesType), ("proofEdges", toJson nEdgesProof),
    ("sorry", toJson nSorry), ("native", toJson nNative), ("audited", toJson nAudited),
    ("auditGuards", toJson audited.size), ("auditNotNodes", toJson unknownAudit),
    ("importMs", toJson (tImport - t0)), ("totalMs", toJson (tEnd - t0))]
  let metaJ := Json.mkObj [
    ("sha", toJson sha), ("lean", toJson Lean.versionString),
    ("repo", toJson "https://github.com/Redstone-Compiler/redstone-compiler"),
    ("sources", toJson "formal-sources.json")]
  let out := Json.mkObj [
    ("meta", metaJ), ("stats", stats), ("modules", Json.arr modulesJson),
    ("decls", Json.arr decls),
    ("goals", (catalog.getObjValD "goals")), ("roadmap", (catalog.getObjValD "roadmap")),
    ("unproved", (catalog.getObjValD "unproved")),
    ("claims", Json.mkObj [("refs", toJson refs.size),
      ("byDecl", Json.mkObj (byDecl.toList.map fun (k, v) => (k, Json.arr v)))])]
  -- Every check runs before anything is written: a failing export writes nothing.
  if nSorry > 0 || nNative > 0 then
    return ← fail "sorryAx or native evaluation axioms found"
  -- IR spine (`ir.json`)
  let assumptionIds : Array String := match claimsJ.getObjVal? "assumptions" with
    | .ok (.arr xs) => xs.filterMap fun a => (a.getObjValAs? String "id").toOption
    | _ => #[]
  let (irOut, irProblems, irSummary) ← irJson env audited assumptionIds sha ctx
  if !irProblems.isEmpty then
    return ← fail s!"IR registry: {irProblems.size} problem(s):\n  {"\n  ".intercalate irProblems.toList}"
  let irPath := args.ir.getD (args.out.withFileName "ir.json")
  if let some dir := args.out.parent then IO.FS.createDirAll dir
  IO.FS.writeFile args.out out.compress
  let srcOut := args.out.withFileName "formal-sources.json"
  IO.FS.writeFile srcOut (Json.mkObj sources.toList).compress
  if let some dir := irPath.parent then IO.FS.createDirAll dir
  IO.FS.writeFile irPath irOut.pretty
  IO.println s!"site-export: IR spine {irSummary} → {irPath}"
  IO.println s!"site-export: {nodeNames.size} decls ({nTheorem} theorems, {nDef} other), \
    {nEdgesType} statement edges, {nEdgesProof} proof edges, sorry {nSorry}, native {nNative}, \
    audited {nAudited}/{audited.size}, claims {refs.size} names ({byDecl.size} decls), import {tImport - t0} ms, total {tEnd - t0} ms → {args.out}"
  return 0

end RedstoneFormal.SiteExport

unsafe def main (argv : List String) : IO UInt32 := do
  match RedstoneFormal.SiteExport.parseArgs argv {} with
  | .error e => IO.eprintln e; return 2
  | .ok a => RedstoneFormal.SiteExport.run a
