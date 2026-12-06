import RedstoneFormal.CnfRules

/-!
# Track V-CNF, part 3: the regrounding check

Reads a dump of `cnf_grounding.rs` (the instance, the meaning tables, the
clauses before and after the final unit propagation) and

1. builds the *meaning tables* `Tables`: which atom each named variable is
   (enumerated from the Lean domains, so a dumped name is used only to find the
   variable), which conjunction/disjunction each Tseitin variable is, which
   prefix count each sequential-counter variable is;
2. regrounds the supported rule families (`CnfRules.lean`) through the rsdsl
   encoder mirror (`CnfGround.lean`), folding fixed literals exactly when rsdsl
   would, and collects the clauses it must emit;
3. accepts each pre-propagation Rust clause that is (a) a regrounded clause,
   (b) a definition clause of a junction, or reports it uncovered;
4. replays the final unit propagation and compares the result with the CNF the
   solver receives.

`CnfSound.lean` states what acceptance means.
-/

namespace RedstoneFormal.CnfGround

open RedstoneFormal.Physics

/-! ## Meaning tables -/

/-- What a CNF variable stands for. -/
inductive Meaning where
  | tru
  /-- `lit ≡ x` where `lit = ±v` (a preferred choice member is a negated variable). -/
  | atom (x : Atom) (pos : Bool)
  /-- `lit ≡ AND/OR children` where `lit = ±v` (the sign is stored). -/
  | junc (pos : Bool) (isAnd : Bool) (cs : List Lit)
  /-- Counter variable: at least `j + 1` of the first `i + 1` literals of `lits`. -/
  | ctr (lits : List Lit) (i j : Nat)
  deriving Inhabited, Repr

structure Tables where
  numVars : Nat
  /-- Indexed by variable. -/
  meaning : Array (Option Meaning)
  atomVar : Std.HashMap String Lit
  junc : Std.HashMap (Bool × List Lit) Lit
  counters : Counters
  deriving Inhabited

/-! ## The dump -/

structure Dump where
  inst : Inst
  params : List (String × String)
  facts : List (String × List (List String))
  domains : List (String × List String)
  atoms : Array (Lit × String)
  juncs : Array (Lit × Bool × List Lit)
  ctrs : Array Counter
  labels : Std.HashMap Nat String
  fixed : List Lit
  pre : Array (Nat × List Lit)
  post : Array Nat
  deriving Inhabited

def parseInt? (s : String) : Option Int :=
  if s.startsWith "-" then (s.drop 1).toNat?.map (fun n => -(n : Int)) else s.toNat?.map (·)

def parsePos? (s : String) : Option Pos :=
  match (s.splitOn ",").mapM parseInt? with
  | some [x, y, z] => some ⟨x, y, z⟩
  | _ => none

def parseClass? (s : String) : Option Nat := if s.startsWith "#" then (s.drop 1).toNat? else none

def parseAttach? : String → Option Attach
  | "Floor" => some .floor | "East" => some (.wall .east) | "West" => some (.wall .west)
  | "North" => some (.wall .north) | "South" => some (.wall .south) | _ => none

def words (l : String) : List String := (l.splitOn " ").filter (· ≠ "")

/-- Parse the `.vcnf` text (format: `cnf_grounding.rs`). -/
def parseDump (text : String) : Except String Dump := do
  let mut params := []
  let mut facts : Std.HashMap String (Array (List String)) := {}
  let mut domains := []
  let mut atoms := #[]
  let mut juncs := #[]
  let mut ctrs := #[]
  let mut labels : Std.HashMap Nat String := {}
  let mut fixed := []
  let mut pre := #[]
  let mut post := #[]
  let mut grid := (0, 0, 0)
  for line in text.splitOn "\n" do
    match words line with
    | "grid" :: "Cell" :: w :: l :: h :: _ => grid := (w.toNat!, l.toNat!, h.toNat!)
    | "domain" :: name :: _ :: vs => domains := domains ++ [(name, vs)]
    | "param" :: name :: v :: _ => params := params ++ [(name, v)]
    | "row" :: name :: vs => facts := facts.insert name ((facts.getD name #[]).push vs)
    | "fact" :: name :: _ => facts := facts.insert name (facts.getD name #[])
    | "atom" :: v :: rest =>
        atoms := atoms.push ((parseInt? v).getD 0, " ".intercalate rest)
    | "junc" :: l :: kind :: cs =>
        juncs := juncs.push ((parseInt? l).getD 0, kind == "and", cs.filterMap parseInt?)
    | "ctr" :: k :: first :: ls =>
        ctrs := ctrs.push { lits := ls.filterMap parseInt?, k := k.toNat!, first := first.toNat! }
    | "label" :: id :: rest => labels := labels.insert id.toNat! (" ".intercalate rest)
    | "fixed" :: l :: _ => fixed := fixed ++ [(parseInt? l).getD 0]
    | "pre" :: id :: ls => pre := pre.push (id.toNat!, ls.filterMap parseInt?)
    | "post" :: id :: _ => post := post.push id.toNat!
    | _ => pure ()
  let dom (n : String) := (domains.lookup n).getD []
  let classes := dom "Class"
  let outputs := dom "Output"
  let cls (s : String) : Except String Nat := match parseClass? s with
    | some k => pure k | none => throw s!"bad class {s}"
  let outIdx (s : String) : Except String Nat := match outputs.idxOf? s with
    | some k => pure k | none => throw s!"bad output {s}"
  let rows (n : String) := (facts.getD n #[]).toList
  let mut on := Array.replicate classes.length 0
  for r in rows "on" do
    match r with
    | [j, k] => do
      let j ← cls j
      on := on.set! j (on[j]! ||| (1 <<< k.toNat!))
    | _ => throw "bad on row"
  let single (n : String) : Except String (List Nat) :=
    (rows n).mapM fun r => match r with | [j] => cls j | _ => throw s!"bad {n} row"
  let switchSite ← (rows "switch_site").mapM fun r => match r with
    | [c, a, k] => match parsePos? c, parseAttach? a, parseClass? k with
      | some c, some a, some k => pure (c, a, k)
      | _, _, _ => throw "bad switch_site"
    | _ => throw "bad switch_site"
  let outputSite ← (rows "output_site").mapM fun r => match r with
    | [o, c] => do pure (← outIdx o, (parsePos? c).getD ⟨0, 0, 0⟩)
    | _ => throw "bad output_site"
  let outputClass ← (rows "output_class").mapM fun r => match r with
    | [o, j] => do pure (← outIdx o, ← cls j)
    | _ => throw "bad output_class"
  let outs (n : String) : Except String (List Nat) :=
    (rows n).mapM fun r => match r with | [o] => outIdx o | _ => throw s!"bad {n}"
  let mirror ← (rows "mirror").mapM fun r => match r with
    | [g, i, c, m] => match parsePos? c, parsePos? m with
      | some c, some m => pure (g.toNat!, i.toNat!, c, m)
      | _, _ => throw "bad mirror"
    | _ => throw "bad mirror"
  let param (n : String) := params.lookup n
  let inst : Inst := {
    W := grid.1, L := grid.2.1, H := grid.2.2
    cases := (dom "Case").length
    on := on
    unpowered := ← single "unpowered"
    inputClass := ← single "input_class"
    present := ← single "present"
    switchSite := switchSite
    outputs := outputs.length
    outputSite := outputSite
    outputClass := outputClass
    driving := ← outs "driving"
    solidOutput := ← outs "solid_output"
    mirror := mirror
    rankLevels := ((param "rank_levels").getD "24").toNat!
    stageLevels := ((param "stage_levels").getD "24").toNat!
    maxBlocks := (param "max_blocks").bind String.toNat?
    mirrorTorches := param "mirror_torches" == some "true" }
  return { inst, params, facts := facts.toList.map (fun (n, rs) => (n, rs.toList)), domains,
           atoms, juncs, ctrs, labels, fixed, pre, post }

/-! ## Supported configuration -/

/-- Parameters this regrounding transcribes, with the value it assumes. -/
def supportedParams : List (String × String) :=
  [("raw_truth_bits", "false"), ("compact_signal_labels", "false"), ("grouped_torch_truth", "false"),
   ("share_pair_tests", "false"), ("bus_label_equality", "false"), ("grouped_feed_coverage", "false"),
   ("stage_output_search", "false"), ("source_observations", "false"), ("sparse_solid_covers", "false"),
   ("graph_scope", "false"), ("graph_mask_power", "false"), ("case_rank_levels", "0"),
   ("lazy_dust_merge", "false"), ("binary_case_ranks", "false"), ("repeater_driving_outputs", "false"),
   ("allow_unpowered_wires", "false"), ("symmetry_breaking", "false"),
   ("canonical_source_ranks", "false"), ("min_torches", "0"), ("min_blocks", "0"),
   ("require_useful", "false"), ("timing", "false"), ("max_repeaters", "none")]

/-- Facts that must be empty in a supported instance. -/
def emptyFacts : List String :=
  ["omitted_electrical", "fixed", "deletion_kind", "retained_sig", "given_sig", "soft", "graph_wire",
   "graph_torch", "ghost", "seam", "carry_site", "increasing", "decreasing", "output_delay", "cut",
   "partial_output", "rank_cell"]

def configProblems (d : Dump) : List String :=
  (supportedParams.filterMap fun (n, v) => match d.params.lookup n with
    | some v' => if v' == v then none else some s!"param {n} = {v'} (supported: {v})"
    | none => none) ++
  (emptyFacts.filterMap fun n => match d.facts.lookup n with
    | some rs => if rs.isEmpty then none else some s!"fact {n} has {rs.length} rows"
    | none => none) ++
  (if ((d.domains.lookup "WarmCase").getD []).isEmpty then [] else ["WarmCase is not empty"])

/-! ## Building the tables -/

/-- Junction lookups, each confirmed against the meaning table. -/
def Tables.J (T : Tables) : Junctions where
  table := T.junc
  ok l isAnd cs := match T.meaning[l.natAbs]? with
    | some (some (.junc pos a cs')) => pos == decide (l > 0) && a == isAnd && cs' == cs
    | _ => false

def Tables.setMeaning (T : Tables) (v : Nat) (m : Meaning) : Except String Tables := do
  if v == 0 || v > T.numVars then throw s!"variable {v} out of range"
  match T.meaning[v]! with
  | some old => throw s!"variable {v} has two meanings: {repr old} and {repr m}"
  | none => return { T with meaning := T.meaning.set! v (some m) }

/-- Atoms the Lean domains expect, except `Contrib` (added once `Feeds` is known). -/
def baseAtoms (I : Inst) (same : List (Nat × Nat)) : List Atom :=
  I.cells.flatMap (fun c =>
    ((I.kindDomain c).map (.kind c)) ++ (I.sigDomain.map (.sig c)) ++
    ((List.range I.rankLevels).map fun v => .rank c (v + 1)) ++
    ((List.range I.stageLevels).map fun v => .stage c (v + 1))) ++
  same.map fun (g, i) => .same g i

/-- Register expected atoms: each must be dumped, under a variable nothing else claims. -/
def Tables.addAtoms (T : Tables) (xs : List Atom) : Except String Tables := do
  let mut T := T
  for x in xs do
    match T.atomVar.get? x.key with
    | some l => T ← T.setMeaning l.natAbs (.atom x (l > 0))
    | none => throw s!"atom {x.key} is not in the dump"
  return T

/-- The tables before `Contrib`. -/
def baseTables (d : Dump) (numVars : Nat) (same : List (Nat × Nat)) : Except String Tables := do
  let mut T : Tables := { numVars, meaning := Array.replicate (numVars + 1) none,
                          atomVar := {}, junc := {}, counters := {} }
  T ← T.setMeaning 1 .tru
  for (v, key) in d.atoms do
    T := { T with atomVar := T.atomVar.insert key v }
  T ← T.addAtoms (baseAtoms d.inst same)
  for (l, isAnd, cs) in d.juncs do
    let cs := sortLits cs
    T ← T.setMeaning l.natAbs (.junc (l > 0) isAnd cs)
    T := { T with junc := T.junc.insert (isAnd, cs) l }
  for c in d.ctrs do
    T := { T with counters := T.counters.insert (sortLits c.lits, c.k) c }
    let n := c.lits.length
    if c.k == 1 then
      for i in [0:n-1] do
        T ← T.setMeaning (c.first + i) (.ctr c.lits i 0)
    else
      let mut next := c.first
      for i in [0:n] do
        for j in [0:min c.k (i + 1)] do
          T ← T.setMeaning next (.ctr c.lits i j)
          next := next + 1
  return T

/-! ## Regrounding -/

structure St where
  fixed : Std.HashMap Nat Bool := {}
  /-- Regrounded clauses, with the family that produced them first. -/
  clauses : Std.HashMap (List Lit) String := {}
  /-- Per family: items regrounded, items that failed (and one message). -/
  stats : Array (String × Nat × Nat × String) := #[]
  deriving Inhabited

def St.fixedVal (S : St) (l : Lit) : Option Bool :=
  (S.fixed.get? l.natAbs).map fun b => if l > 0 then b else !b

/-- The value of an atom outside the box (rsdsl `@outside(Air)`, `none` cells). -/
def outsideOf (I : Inst) : Atom → Option Bool
  | .kind c m => if I.inside c then none else some (m == .air)
  | .sig c j => if I.inside c then none else some j.isNone
  | .rank c _ | .stage c _ => if I.inside c then none else some false
  | .contrib s t _ _ => if I.inside s && I.inside t then none else some false
  | .same _ _ => none

/-- Resolve an atom: a constant outside the box, a fixed value, or its confirmed literal. -/
def resolveAtom (I : Inst) (T : Tables) (S : St) (x : Atom) : G F :=
  match outsideOf I x with
  | some b => pure (.const b)
  | none =>
    match T.atomVar.get? x.key with
    | none => throw s!"atom {x.key} is not in the dump"
    | some l =>
      match T.meaning[l.natAbs]? with
      | some (some (.atom y pos)) =>
        if y == x && pos == decide (l > 0) then
          match S.fixedVal l with
          | some b => pure (.const b)
          | none => pure (.lit l)
        else throw s!"atom {x.key} names literal {l}, which is {repr y}"
      | _ => throw s!"atom {x.key}: literal {l} is not registered"

/-- Resolve a raw formula to rsdsl's `F`, folding fixed literals (`lit_f`). -/
def resolve (I : Inst) (T : Tables) (S : St) : RF → G F
  | .c b => pure (.const b)
  | .atom x => resolveAtom I T S x
  | .not f => do pure (← resolve I T S f).neg
  | .and fs => do pure (F.mkAnd (← fs.attach.mapM fun ⟨f, _⟩ => resolve I T S f))
  | .or fs => do pure (F.mkOr (← fs.attach.mapM fun ⟨f, _⟩ => resolve I T S f))
  | .imp a b => do pure (F.imp (← resolve I T S a) (← resolve I T S b))
  | .iff a b => do pure (F.iff (← resolve I T S a) (← resolve I T S b))
  | .named f => do
    let g ← resolve I T S f
    match g with
    | .const _ => pure g
    | _ => pure (.lit (← needLit T.J g))

/-- rsdsl `fix_lit` (sibling options are not fixed: no supported instance fixes an option). -/
def St.fix (S : St) (l : Lit) : St :=
  if l == 0 then S else { S with fixed := S.fixed.insert l.natAbs (l > 0) }

/-! ### Cardinality clauses, accepted by meaning -/

/-- The counter meaning of a positive variable. -/
def Tables.ctrOf (T : Tables) (v : Lit) : Option (List Lit × Nat × Nat) :=
  if v > 0 then match T.meaning[v.natAbs]? with
    | some (some (.ctr L i j)) => some (L, i, j)
    | _ => none
  else none

/--
`c` holds whenever at most `k` of `lits` hold and the counter variables mean what
the table says. The shapes are those of rsdsl `at_most` (pairwise, units, the
sequential counter and its ladder); a clause of any other shape is not accepted.
-/
def cardValid (T : Tables) (lits : List Lit) (k : Int) (c : List Lit) : Bool :=
  let mem (x : Lit) := lits.contains x
  let same (L : List Lit) := sortLits L == sortLits lits
  -- `[-x, v]`: `x` is in the prefix `v` counts (`j = 0`), a tautology of the meaning
  let incl (y v : Lit) := y != 0 && match T.ctrOf v with
    | some (L, i, j) => j == 0 && (L.take (i + 1)).contains (-y)
    | none => false
  -- `[-u, v]`: prefix counts grow
  let mono (y v : Lit) := y < 0 && match T.ctrOf (-y), T.ctrOf v with
    | some (L, i, j), some (L', i', j') => L == L' && j == j' && i ≤ i'
    | _, _ => false
  -- `[-x, -u]`: `u` saw `j + 1 ≥ k` of the first `i + 1`, `x` comes later
  let over (y z : Lit) := y != 0 && z < 0 && match T.ctrOf (-z) with
    | some (L, i, j) => same L && ((j + 1 : Nat) : Int) ≥ k && (L.drop (i + 1)).contains (-y)
    | none => false
  -- `[-x, -u, v]`: `u` = prefix `i` ≥ `j + 1`, `x` = the next literal, `v` = prefix `i+1` ≥ `j + 2`
  let step (y z w : Lit) := y != 0 && z < 0 && match T.ctrOf (-z), T.ctrOf w with
    | some (L, i, j), some (L', i', j') => L == L' && i' == i + 1 && j' == j + 1 && L[i + 1]? == some (-y)
    | _, _ => false
  if k < 0 then true else
  match c with
  | [y] => k == 0 && y != 0 && mem (-y)
  | [y, z] =>
    (k ≤ 1 && y != 0 && z != 0 && y != z && mem (-y) && mem (-z)) ||
    incl y z || incl z y || mono y z || mono z y || over y z || over z y
  | [y, z, w] =>
    step y z w || step y w z || step z y w || step z w y || step w y z || step w z y
  | _ => false

/-- A clause and, for cardinality clauses, the demand `count(lits) ≤ k` it is accepted under. -/
abbrev Tagged := List Lit × Option (List Lit × Int)

/-- rsdsl `F::card` folding: the demand as one formula when it is trivial or extreme. -/
def cardFold (items : List F) (op : CardOp) (k : Int) : Option F :=
  let n : Int := items.length
  let all := F.mkAnd items
  let none := F.mkAnd (items.map F.neg)
  match op with
  | .le => if k < 0 then some (.const false) else if k ≥ n then some (.const true)
           else if k == 0 then some none else Option.none
  | .ge => if k ≤ 0 then some (.const true) else if k > n then some (.const false)
           else if k == n then some all else if k == 1 then some (F.mkOr items) else Option.none
  | .eq => if k < 0 || k > n then some (.const false) else if k == 0 then some none
           else if k == n then some all else Option.none

/-- `at_most` clauses, each tagged with the demand `count(lits) ≤ k` it is accepted under. -/
def tagAtMost (C : Counters) (lits : List Lit) (k : Int) (pairwise : Bool) : G (List Tagged) := do
  return (← atMost C lits k pairwise).map (·, some (lits, k))

/-- rsdsl `F::card` folding, then `Encoder::card`. -/
def cardClauses (J : Junctions) (C : Counters) (items : List F) (op : CardOp) (k : Int)
    (pairwise : Bool) : G (List Tagged × Option F) := do
  match cardFold items op k with
  | some f => return ((← require J f).map (·, Option.none), some f)
  | Option.none =>
    let n : Int := items.length
    let lits ← items.mapM (needLit J)
    let neg := lits.map (- ·)
    let atLeastOne : List Tagged := (normClause lits).toList.map (·, Option.none)
    -- `count(lits) ≤ k` and `count(¬lits) ≤ n - k`, each clause tagged with its demand
    let upper := tagAtMost C lits k pairwise
    let lower := tagAtMost C neg (n - k) pairwise
    match op with
    | .le => return (← upper, Option.none)
    | .ge => if k == 1 then return (atLeastOne, Option.none) else return (← lower, Option.none)
    | .eq => if k == 1 then return (atLeastOne ++ (← upper), Option.none)
             else return ((← upper) ++ (← lower), Option.none)

/-- The literals `require` fixes: a literal, or the literals of a conjunction. -/
def fixedBy : F → List Lit
  | .lit l => [l]
  | .and items => items.filterMap fun f => match f with | .lit l => some l | _ => none
  | _ => []

/-- Clauses of one item; updates the fixed set like rsdsl. -/
def itemClauses (I : Inst) (T : Tables) (S : St) : Item → G (List Tagged × St)
  | .req f => do
    let g ← resolve I T S f
    let cls ← require T.J g
    return (cls.map (·, none), (fixedBy g).foldl St.fix S)
  | .card items op k pw => do
    let fs ← items.mapM (resolve I T S)
    let (cls, folded) ← cardClauses T.J T.counters fs op k pw
    let S := match folded with
      | some g => (fixedBy g).foldl St.fix S
      | none => S
    return (cls, S)
  | .choice opts => do
    let lits ← opts.mapM fun x => do
      match ← resolve I T S (.atom x) with
      | .lit l => pure l
      | _ => throw s!"choice option {x.key} is folded"
    return ((normClause lits).toList.map (·, none) ++
      ((← atMost T.counters lits 1 false).map (·, some (lits, 1))), S)
  | .chain xs => do
    let lits ← xs.mapM fun x => do
      match ← resolve I T S (.atom x) with
      | .lit l => pure l
      | _ => throw s!"integer literal {x.key} is folded"
    let pairs := (lits.zip (lits.drop 1)).filterMap fun (prev, l) => normClause [-l, prev]
    return (pairs.map (·, none), S)

/-- Is a regrounded clause accepted (a cardinality clause only when `cardValid` says so)? -/
def taggedOk (T : Tables) : Tagged → Bool
  | (c, some (lits, k)) => cardValid T lits k c
  | (_, none) => true

/-- Record the clauses of one item: accepted ones go into `S.clauses` under `label`. -/
def St.addClauses (T : Tables) (label : String) :
    St × Nat × String → List Tagged → St × Nat × String
  | acc, [] => acc
  | (S, bad, msg), t :: rest =>
    if !taggedOk T t then
      St.addClauses T label (S, bad + 1,
        if msg.isEmpty then s!"cardinality clause {t.1} not accepted by meaning" else msg) rest
    else if S.clauses.contains t.1 then St.addClauses T label (S, bad, msg) rest
    else St.addClauses T label ({ S with clauses := S.clauses.insert t.1 label }, bad, msg) rest

/-- One item of a family (functional form of the regrounding loop). -/
def St.item (I : Inst) (T : Tables) (label : String) :
    St × Nat × Nat × String → Item → St × Nat × Nat × String
  | (S, ok, bad, msg), it =>
    match itemClauses I T S it with
    | .ok (cls, S') =>
      let (S'', bad', msg') := St.addClauses T label (S', bad, msg) cls
      (S'', ok + 1, bad', msg')
    | .error e => (S, ok, bad + 1, if msg.isEmpty then e else msg)

/-- Reground one family; failures are counted, not fatal. -/
def St.family (S : St) (I : Inst) (T : Tables) (fam : Family) : St :=
  let (S, ok, bad, msg) := fam.2.foldl (St.item I T fam.1) (S, 0, 0, "")
  { S with stats := S.stats.push (fam.1, ok, bad, msg) }

/-- `Feeds` tuples: contributions grouped by key in first-contribution order. -/
def feedTuples (I : Inst) : List ((Pos × Pos × Source × Sink) × RF) := Id.run do
  let mut order : Array (Pos × Pos × Source × Sink) := #[]
  let mut parts : Std.HashMap String (List RF) := {}
  for ((s, t, f, j), r) in feedContribs I do
    if I.inside s && I.inside t then
      let k := (Atom.contrib s t f j).key
      if !parts.contains k then order := order.push (s, t, f, j)
      parts := parts.insert k (parts.getD k [] ++ [r])
  return order.toList.map fun (s, t, f, j) =>
    ((s, t, f, j), RF.named (.or (parts.getD (Atom.contrib s t f j).key [])))

/-! ## The whole check -/

structure Report where
  problems : List String := []
  /-- Per Rust label: pre clauses, accepted as regrounded, accepted as junction definitions. -/
  byLabel : Array (String × Nat × Nat × Nat) := #[]
  familyStats : Array (String × Nat × Nat × String) := #[]
  /-- Regrounded clauses the Rust CNF does not contain (per Lean family). -/
  omitted : Array (String × Nat) := #[]
  fixedAgree : Bool := false
  /-- The replayed unit propagation reproduces the final CNF, without extra clauses. -/
  propagateAgree : Bool := false
  /-- Clauses after the reproduced prefix (`dsl.rs` native suffix); must be 0. -/
  nativeSuffix : Nat := 0
  preTotal : Nat := 0
  accepted : Nat := 0
  /-- `Tables.meaningOk`: every junction's children and every counter's literals use
  smaller variables, variable 1 is the constant true and variable 0 means nothing, so
  the meaning assignment (`CnfCompose.asg`) is well founded. -/
  wellFounded : Bool := false
  /-- Every `Feeds` tuple dropped as dead (folds to false) also folds to false under the
  final tables (`Prepared.deadOk`). -/
  deadAgree : Bool := false
  /-- The verdict `cnf-check` exits on; `CnfCompose.check_sound` states what it means. -/
  ok : Bool := false
  deriving Inhabited

/-- The definition clauses of a junction literal `l ≡ AND/OR cs`. -/
def junctionDefs (l : Lit) (isAnd : Bool) (cs : List Lit) : List (List Lit) :=
  if isAnd then (cs.map fun c => [-l, c]) ++ [l :: cs.map (- ·)]
  else [(-l) :: cs] ++ (cs.map fun c => [l, -c])

/-- The definition clauses of every junction confirmed by the meaning table, normalised. -/
def junctionClauses (T : Tables) : Std.HashSet (List Lit) :=
  Std.HashSet.ofList (T.junc.toList.flatMap fun (key, l) =>
    if T.J.ok l key.1 key.2 then (junctionDefs l key.1 key.2).filterMap normClause else [])

/-- What the soundness proof reads off the meaning table, checked at run time. -/
def Tables.meaningOk (T : Tables) : Bool :=
  (match T.meaning[0]? with | some none => true | _ => false) &&
  (match T.meaning[1]? with | some (some Meaning.tru) => true | _ => false) &&
  (List.range T.meaning.size).all fun v => match T.meaning[v]? with
    | some (some (.junc _ _ cs)) => cs.all (·.natAbs < v)
    | some (some (.ctr L _ _)) => L.all (·.natAbs < v)
    | _ => true

/-- A tuple formula that folds to false (the `Feeds` tuple does not exist). -/
def isDead (I : Inst) (T : Tables) (r : RF) : Bool :=
  match resolve I T {} r with
  | .ok (.const false) => true
  | _ => false

abbrev Tuple := (Pos × Pos × Source × Sink) × RF

/-- All rule families of a supported instance, given the live `Feeds` tuples. -/
def allFamilies (I : Inst) (live : List Tuple) : List Family :=
  declFamilies I ++ earlyFamilies I ++ lateFamilies I live

/-- The regrounding state after all families. -/
structure Prepared where
  /-- The tables before `Contrib` (they decide which tuples are live). -/
  T0 : Tables
  T : Tables
  tuples : List Tuple
  live : List Tuple
  S : St
  /-- Every tuple dead under the base tables is dead under the final ones. -/
  deadOk : Bool

def prepare (d : Dump) (numVars : Nat) : Except String Prepared := do
  let I := d.inst
  let syms := ((d.domains.lookup "Sym").getD []).filterMap String.toNat?
  let orders := ((d.domains.lookup "Order").getD []).filterMap String.toNat?
  let same := syms.flatMap fun g => orders.map fun i => (g, i)
  let T0 ← baseTables d numVars same
  -- the order of `Feeds` tuples only decides which conjunction rsdsl distributes;
  -- take it from the dump (the order of its `Contrib` atoms), the tuples themselves from Lean
  let feedRank : Std.HashMap String Nat := Id.run do
    let mut m : Std.HashMap String Nat := {}
    for (_, key) in d.atoms do
      if key.startsWith "Contrib " && !m.contains key then m := m.insert key m.size
    return m
  let rankOf (t : Tuple) : Nat :=
    let ((s, t', f, j), _) := t
    feedRank.getD (Atom.contrib s t' f j).key feedRank.size
  let tuples := (feedTuples I).mergeSort (fun a b => rankOf a ≤ rankOf b)
  -- which tuples exist: the contribution formula does not fold to false
  let live := tuples.filter fun x => !isDead I T0 x.2
  let T ← T0.addAtoms (live.map fun ((s, t, f, j), _) => Atom.contrib s t f j)
  let S := (allFamilies I live).foldl (fun S fam => S.family I T fam) {}
  return { T0, T, tuples, live, S, deadOk := tuples.all fun x => !isDead I T0 x.2 || isDead I T x.2 }

/-- A pre-propagation clause is accepted: regrounded, the constant `[1]`, or a junction definition. -/
def acceptKey (S : St) (defs : Std.HashSet (List Lit)) (c : List Lit) : Bool :=
  let key := (normClause c).getD c
  S.clauses.contains key || key == [1] || defs.contains key

/-- The final CNF is the traced unit propagation of `pre` (strict, prefix, suffix length). -/
def finalVerdict (fixed : List Lit) (pre : List (List Lit)) (finalCnf : Array (List Lit))
    (numVars : Nat) : Bool × Bool × Nat :=
  match propagate numVars fixed pre.toArray with
  | some (_, _, trace) =>
    -- the proved checker, not `propagate`, decides
    match checkTrace (Std.HashSet.ofList fixed) (Std.HashSet.ofList pre) trace.toList {} with
    | some asg =>
      let expected := expectedFinal pre asg numVars
      let n := expected.length
      (finalCnf.toList == expected, n ≤ finalCnf.size && finalCnf.toList.take n == expected,
       finalCnf.size - n)
    | none => (false, false, 0)
  | none => (finalCnf.toList == pre, finalCnf.toList == pre, 0)

/-- Per-label counts for the report (not part of the verdict). -/
def labelCounts (d : Dump) (S : St) (defs : Std.HashSet (List Lit)) :
    Std.HashMap Nat (Nat × Nat × Nat) × Nat × Std.HashMap String Nat := Id.run do
  let mut byLabel : Std.HashMap Nat (Nat × Nat × Nat) := {}
  let mut seen : Std.HashSet (List Lit) := {}
  let mut accepted := 0
  for (id, c) in d.pre do
    let (n, g, j) := byLabel.getD id (0, 0, 0)
    let key := (normClause c).getD c
    seen := seen.insert key
    if S.clauses.contains key then
      byLabel := byLabel.insert id (n + 1, g + 1, j); accepted := accepted + 1
    else if key == [1] then
      -- variable 1 is the constant true (`Meaning.tru`)
      byLabel := byLabel.insert id (n + 1, g, j + 1); accepted := accepted + 1
    else if defs.contains key then
      byLabel := byLabel.insert id (n + 1, g, j + 1); accepted := accepted + 1
    else byLabel := byLabel.insert id (n + 1, g, j)
  let mut omitted : Std.HashMap String Nat := {}
  for (c, fam) in S.clauses.toList do
    if !seen.contains c then omitted := omitted.insert fam (omitted.getD fam 0 + 1)
  return (byLabel, accepted, omitted)

def check (d : Dump) (finalCnf : Array (List Lit)) (numVars : Nat) : Except String Report := do
  let I := d.inst
  let probs := configProblems d
  if !probs.isEmpty then return { problems := probs }
  let P ← prepare d numVars
  let T := P.T
  let S := P.S
  let defs := junctionClauses T
  let (byLabel, accepted, omitted) := labelCounts d S defs
  -- fixed values and the final unit propagation
  let leanFixed := S.fixed.toList.map (fun (v, b) => if b then (v : Int) else -(v : Int))
  let fixedAgree := sortLits leanFixed == sortLits d.fixed
  let pre := (d.pre.map (·.2)).toList
  let (strict, prefixOk, suffix) := finalVerdict d.fixed pre finalCnf numVars
  let allAccepted := pre.all (acceptKey S defs)
  let meaningOk := T.meaningOk
  -- DIMACS has no literal 0 inside a clause; the LRAT bridge needs it (`dimacsCnf_eval`)
  let finalNoZero := finalCnf.toList.all fun c => !c.contains 0
  return { byLabel := byLabel.toList.toArray.map (fun (id, (n, g, j)) => (d.labels.getD id s!"#{id}", n, g, j)),
           familyStats := S.stats, omitted := omitted.toList.toArray,
           fixedAgree, propagateAgree := prefixOk, nativeSuffix := suffix,
           preTotal := d.pre.size, accepted,
           wellFounded := meaningOk, deadAgree := P.deadOk,
           ok := allAccepted && fixedAgree && strict && meaningOk && P.deadOk && finalNoZero }

end RedstoneFormal.CnfGround
