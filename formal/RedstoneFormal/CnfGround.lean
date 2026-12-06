import Std.Data.HashMap
import Std.Data.HashSet

/-!
# Track V-CNF, part 1: the rsdsl CNF encoder, restated in Lean

The Exact placer's solver input is produced by the rsdsl grounder
(`crates/rsdsl/src/formula.rs`, `ground.rs`) from `exact_placer.rsdsl`. This file
restates, as executable Lean functions, the encoder steps a grounded rule goes
through:

* `F`, `junction`, `F.neg`, `F.imp`, `F.iff`: the formula IR with rsdsl's
  normalisation (flatten, fold constants, stable sort with literals first,
  drop duplicate literals, a complementary pair decides the junction);
* `litOf`: Tseitin naming, by *lookup* in the junction table the Rust side
  dumped (`Program::junction_definitions`) instead of creating variables;
* `require`: rsdsl `Encoder::require` (distribution of one conjunction, the
  shared disjunction name);
* `atMost`: rsdsl `Encoder::at_most` (pairwise or a sequential counter whose
  first auxiliary the Rust side recorded);
* `normClause`: rsdsl `Encoder::clause_with`;
* `propagate`: rsdsl `Encoder::propagate_units`.

Nothing here is trusted. `CnfSound.lean` proves that whatever these functions
produce is satisfied by the *meaning assignment* (`CnfSound.asg`) of any atom
valuation that satisfies the grounded formulas, and the checker
(`CnfCheck.lean`, `lake exe cnf-check`) compares the result with the CNF the Rust
side wrote. See `docs/cnf_grounding_check.md`.
-/

namespace RedstoneFormal.CnfGround

/-- A CNF literal: a nonzero integer, variable `natAbs`, sign = polarity. Variable 1
is the constant true (`Encoder::new` adds the unit clause `1`). -/
abbrev Lit := Int

/-- rsdsl `F` without cardinalities (those only occur at the top of a `require`). -/
inductive F where
  | const (b : Bool)
  | lit (l : Lit)
  | and (fs : List F)
  | or (fs : List F)
  deriving Repr, Inhabited, BEq

namespace F

/-- The sort key of `F::junction`: literals first, by variable then sign. -/
def key : F → Nat × Nat × Int
  | .lit l => (0, l.natAbs, l)
  | _ => (1, 0, 0)

def keyLe (a b : F) : Bool :=
  let (a0, a1, a2) := a.key
  let (b0, b1, b2) := b.key
  a0 < b0 || (a0 == b0 && (a1 < b1 || (a1 == b1 && a2 ≤ b2)))

/-- Does `f` need flattening inside a junction of kind `isAnd`? -/
def nested (isAnd : Bool) : F → Bool
  | .and _ => isAnd
  | .or _ => !isAnd
  | .const _ => true
  | .lit l => l == 1 || l == -1
  /- cardinalities are not part of this IR -/

/-- The flattening pass of `F::junction`; `none` means the junction is decided (zero). -/
def flatten (isAnd : Bool) : List F → Option (List F)
  | [] => some []
  | f :: rest =>
    match f with
    | .const b => if b == isAnd then flatten isAnd rest else none
    | .lit l =>
      if l == (if isAnd then 1 else -1) then flatten isAnd rest
      else if l == (if isAnd then -1 else 1) then none
      else (flatten isAnd rest).map (f :: ·)
    | .and inner => if isAnd then (flatten isAnd rest).map (inner ++ ·)
        else (flatten isAnd rest).map (f :: ·)
    | .or inner => if !isAnd then (flatten isAnd rest).map (inner ++ ·)
        else (flatten isAnd rest).map (f :: ·)

/-- `dedup_by` on adjacent equal literals. -/
def dedupLits : List F → List F
  | a :: b :: rest =>
    match a, b with
    | .lit x, .lit y => if x == y then dedupLits (b :: rest) else a :: dedupLits (b :: rest)
    | _, _ => a :: dedupLits (b :: rest)
  | l => l

/-- Adjacent complementary literals. -/
def complementary : List F → Bool
  | a :: b :: rest =>
    (match a, b with
     | .lit x, .lit y => x == -y && x != 0
     | _, _ => false) || complementary (b :: rest)
  | _ => false

/-- rsdsl `F::junction`. -/
def junction (isAnd : Bool) (items : List F) : F :=
  let zero := F.const (!isAnd)
  let flat := if items.any (nested isAnd) then flatten isAnd items else some items
  match flat with
  | none => zero
  | some items =>
    let items := if items.length > 1 then dedupLits (items.mergeSort keyLe) else items
    if items.length > 1 && complementary items then zero
    else match items with
      | [] => .const isAnd
      | [f] => f
      | _ => if isAnd then .and items else .or items

def mkAnd (fs : List F) : F := junction true fs
def mkOr (fs : List F) : F := junction false fs

/-- rsdsl `F::not`. -/
def neg : F → F
  | .const b => .const (!b)
  | .lit l => .lit (-l)
  | .and fs => junction false (fs.attach.map fun ⟨f, _⟩ => neg f)
  | .or fs => junction true (fs.attach.map fun ⟨f, _⟩ => neg f)

def imp (a b : F) : F := mkOr [a.neg, b]

/-- rsdsl `F::iff`. -/
def iff (a b : F) : F :=
  match a, b with
  | .const x, other => if x then other else other.neg
  | other, .const x => if x then other else other.neg
  | _, _ => mkAnd [imp a b, imp b a]

end F

/-! ## Tseitin names by lookup -/

/--
The junctions the encoder made, keyed by `(isAnd, sorted children)`. A hit is used
only after `ok` confirms it against the meaning table (so the soundness proof never
reasons about the hash map).
-/
structure Junctions where
  table : Std.HashMap (Bool × List Lit) Lit := {}
  ok : Lit → Bool → List Lit → Bool := fun _ _ _ => false

/-- Sorted children, as rsdsl keys its caches (`sort_unstable` on integers). -/
def sortLits (ls : List Lit) : List Lit := ls.mergeSort (fun a b => decide (a ≤ b))

/-- Collect the child literals of a junction as `lit_of` does; `none` = decided (zero). -/
def childStep (isAnd : Bool) (acc : Option (List Lit)) (l : Lit) : Option (List Lit) :=
  match acc with
  | none => none
  | some out =>
    if l == (if isAnd then -1 else 1) then none
    else if l == (if isAnd then 1 else -1) || out.contains l then some out
    else if l != 0 && out.contains (-l) then none
    else some (out ++ [l])

def childLits (isAnd : Bool) (cs : List Lit) : Option (List Lit) :=
  cs.foldl (childStep isAnd) (some [])

/--
rsdsl `Encoder::lit_of`, answering with the literal the encoder chose. `none`
means the junction is not in the dumped table: the Lean grounding asked for a
formula the Rust grounding never named, so the instance is rejected.
-/
def litOf (J : Junctions) : F → Option Lit
  | .const true => some 1
  | .const false => some (-1)
  | .lit l => some l
  | .and fs => go true (fs.attach.map fun ⟨f, _⟩ => litOf J f)
  | .or fs => go false (fs.attach.map fun ⟨f, _⟩ => litOf J f)
where
  go (isAnd : Bool) (cs : List (Option Lit)) : Option Lit :=
    let unit : Lit := if isAnd then 1 else -1
    let zero : Lit := if isAnd then -1 else 1
    match cs.mapM id with
    | none => none
    | some cs =>
      if cs.contains zero then some zero
      else match childLits isAnd cs with
        | none => some zero
        | some [] => some unit
        | some [l] => some l
        | some ls =>
          let key := sortLits ls
          match J.table.get? (isAnd, key) with
          | some l => if J.ok l isAnd key then some l else none
          | none => none

/-! ## Clauses -/

/-- rsdsl `clause_with`: `none` when the clause is satisfied or a tautology. -/
def normClause (ls : List Lit) : Option (List Lit) :=
  if ls.contains 1 then none
  else
    let ls := (ls.filter (· != -1)).mergeSort
      (fun a b => a.natAbs < b.natAbs || (a.natAbs == b.natAbs && a ≤ b))
    let ls := ls.eraseDups
    if ls.any (fun l => l != 0 && ls.contains (-l)) then none
    else if ls.isEmpty then some [-1] else some ls

/-- Everything grounding can fail on: a junction the Rust side never named. -/
abbrev G := Except String

def needLit (J : Junctions) (f : F) : G Lit :=
  match litOf J f with
  | some l => if l == 0 then throw "literal 0" else pure l
  | none => throw s!"no junction for {repr f}"

/-- A flat part of the distributed conjunction: a literal or a flat disjunction. -/
def flatPart : F → Option (List Lit)
  | .lit l => some [l]
  | .or inner => inner.mapM (fun q => match q with | .lit l => some l | _ => none)
  | _ => none

/-- `ls ++ [needLit c | c ∈ cs]`. -/
def appendLits (J : Junctions) (ls : List Lit) : List F → G (List Lit)
  | [] => pure ls
  | c :: cs => do appendLits J (ls ++ [← needLit J c]) cs

/-- The distributed conjunction is a literal-or-flat-disjunction list of ≤ 64 parts. -/
def distributable : F → Bool
  | .and parts => parts.length ≤ 64 && parts.all (fun p => (flatPart p).isSome)
  | _ => false

/-- The parts of the distributed conjunction. -/
def andParts : Option F → List F
  | some (.and ps) => ps
  | _ => []

/-- rsdsl's shared-OR naming: many parts times many other literals name the other literals once. -/
def shareOr (J : Junctions) (parts : List F) (ls : List Lit) : G (List Lit) :=
  if (parts.length - 1) * (ls.length - 1) > 2 then
    do pure [← needLit J (F.mkOr (ls.map F.lit))]
  else pure ls

/-- rsdsl `require` on a disjunction (literals first, then compounds). -/
def requireOr (J : Junctions) (items : List F) : G (List (List Lit)) := do
  let lits := items.filterMap (fun f => match f with | .lit l => some l | _ => none)
  let compound := items.filter (fun f => match f with | .lit _ => false | _ => true)
  match compound.findIdx? distributable with
  | none => return (normClause (← appendLits J lits compound)).toList
  | some i =>
    -- `swap_remove`: the last compound moves to `i`; only the set of others matters
    let ls ← appendLits J lits (compound.eraseIdx i)
    let parts := andParts compound[i]?
    let ls ← shareOr J parts ls
    return parts.flatMap fun p => (normClause (ls ++ (flatPart p).getD [])).toList

/-- An item of a normalised `And` (a literal or an `Or`; never an `And`). -/
def requireItem (J : Junctions) : F → G (List (List Lit))
  | .const true => pure []
  | .const false => pure [[-1]]
  | .lit l => pure ((normClause [l]).toList)
  | .or items => requireOr J items
  | g => do pure ((normClause [← needLit J g]).toList)

/-- rsdsl `Encoder::require` on a normalised formula without cardinalities. -/
def require (J : Junctions) : F → G (List (List Lit))
  | .and items => do
      let parts ← items.mapM (requireItem J)
      pure parts.flatten
  | f => requireItem J f

/-! ## Cardinality -/

/-- A sequential counter the Rust side recorded: literals (in its order), `k`, first auxiliary. -/
structure Counter where
  lits : List Lit
  k : Nat
  first : Nat
  deriving Repr, Inhabited

/-- Counters keyed by `(sorted literals, k)`. -/
abbrev Counters := Std.HashMap (List Lit × Nat) Counter

/-- The clauses of the sequential counter at `first` (rsdsl `at_most`, `k ≥ 1`, not pairwise). -/
def counterClauses (c : Counter) : List (List Lit) := Id.run do
  let lits := c.lits.toArray
  let n := lits.size
  let k := c.k
  let mut out : Array (List Lit) := #[]
  if k == 1 then
    -- prefix[i] = first + i, for i < n - 1
    let p := fun (i : Nat) => (Int.ofNat (c.first + i))
    out := out.push [-lits[0]!, p 0]
    for i in [1:n-1] do
      out := out.push [-lits[i]!, p i]
      out := out.push [-(p (i-1)), p i]
      out := out.push [-lits[i]!, -(p (i-1))]
    out := out.push [-lits[n-1]!, -(p (n-2))]
    return out.toList.filterMap normClause
  -- current[j] at index i: allocated in order, width min(k, i+1)
  let mut next := c.first
  let mut prev : Array Lit := #[]
  for i in [0:n] do
    let lit := lits[i]!
    let width := min k (i + 1)
    let mut cur : Array Lit := #[]
    for _ in [0:width] do
      cur := cur.push (Int.ofNat next)
      next := next + 1
    out := out.push [-lit, cur[0]!]
    for j in [0:width] do
      if j < prev.size then out := out.push [-(prev[j]!), cur[j]!]
      if j > 0 && j - 1 < prev.size then out := out.push [-lit, -(prev[j-1]!), cur[j]!]
    if prev.size == k then out := out.push [-lit, -(prev[k-1]!)]
    prev := cur
  return out.toList.filterMap normClause

/-- rsdsl `Encoder::at_most(lits, k, force_pairwise)` (unguarded). -/
def atMost (C : Counters) (lits : List Lit) (k : Int) (pairwise : Bool) : G (List (List Lit)) := do
  let lits := lits.filter (· != -1)
  let forced := (lits.filter (· == 1)).length
  let lits := lits.filter (· != 1)
  let k := k - forced
  if k < 0 then return [[-1]]
  let n := lits.length
  if k ≥ n then return []
  if k == 0 then return lits.filterMap (fun l => normClause [-l])
  if k == 1 && (n ≤ 6 || pairwise) then
    let mut out := []
    for i in [0:n] do
      for j in [i+1:n] do
        out := out ++ (normClause [-lits[i]!, -lits[j]!]).toList
    return out
  match C.get? (sortLits lits, k.toNat) with
  | some c => return counterClauses c
  | none => throw s!"no counter for k={k} over {lits.length} literals"

/-! ## Unit propagation (`Encoder::propagate_units`) -/

/-- Value of a literal under a partial assignment (`1`, `-1`, `0` = open). -/
@[inline] def litValue (val : Array Int) (l : Lit) : Int :=
  let v := val.getD l.natAbs 0
  if l > 0 then v else -v

/--
rsdsl `propagate_units`: at most 64 rounds over the clauses in order, assigning
the open literal of every clause with one open literal; then satisfied clauses
are dropped, false literals removed, and every assigned variable appended as a
unit. `none` on a conflict (rsdsl then leaves the CNF unchanged).
-/
def propagate (numVars : Nat) (fixed : List Lit) (clauses : Array (List Lit)) :
    Option (Array (List Lit) × Array Int × Array (Lit × Option (List Lit))) := Id.run do
  let mut val : Array Int := Array.replicate (numVars + 1) 0
  let mut trace : Array (Lit × Option (List Lit)) := #[]
  for l in fixed do
    val := val.set! l.natAbs (if l > 0 then 1 else -1)
    trace := trace.push (l, none)
  let mut changed := true
  let mut rounds := 0
  while changed && rounds < 64 do
    changed := false
    rounds := rounds + 1
    for c in clauses do
      let mut sat := false
      let mut openCount := 0
      let mut openLit : Lit := 0
      for l in c do
        if !sat then
          let v := litValue val l
          if v == 1 then sat := true
          else if v == 0 then
            openCount := openCount + 1
            openLit := l
      if !sat then
        if openCount == 0 then return none
        if openCount == 1 then
          val := val.set! openLit.natAbs (if openLit > 0 then 1 else -1)
          trace := trace.push (openLit, some c)
          changed := true
  let mut out : Array (List Lit) := #[]
  for c in clauses do
    if !(c.any fun l => litValue val l == 1) then
      out := out.push (c.filter fun l => litValue val l == 0)
  for v in [1:numVars+1] do
    let x := val[v]!
    if x != 0 then out := out.push [if x > 0 then (v : Int) else -(v : Int)]
  return some (out, val, trace)

/-! ## A checkable account of the final CNF

`propagate` above is only used to *produce* a trace. What is trusted is the small
checker below, proved sound in `CnfSound.lean` (`checkTrace_sound`,
`expectedFinal_sound`): every traced literal is a fixed literal or is forced by a
pre-propagation clause whose other literals are already false, and every final
clause is a traced unit or a pre-propagation clause with only traced-false
literals removed.
-/

/-- One trace step: a fixed literal, or a literal forced by a clause of `pre`. -/
def stepOk (fixed : Std.HashSet Lit) (pre : Std.HashSet (List Lit)) (asg : Std.HashSet Lit) :
    Lit × Option (List Lit) → Bool
  | (l, none) => l != 0 && fixed.contains l
  | (l, some c) => l != 0 && pre.contains c && c.contains l &&
      c.all (fun m => m == l || (m != 0 && asg.contains (-m)))

/-- Replay a trace; `none` if a step is not justified. -/
def checkTrace (fixed : Std.HashSet Lit) (pre : Std.HashSet (List Lit)) :
    List (Lit × Option (List Lit)) → Std.HashSet Lit → Option (Std.HashSet Lit)
  | [], asg => some asg
  | st :: rest, asg =>
    if stepOk fixed pre asg st then checkTrace fixed pre rest (asg.insert st.1) else none

/-- The CNF that the traced assignment leaves: reduced unsatisfied clauses, then units. -/
def expectedFinal (pre : List (List Lit)) (asg : Std.HashSet Lit) (numVars : Nat) : List (List Lit) :=
  (pre.filter (fun c => !(c.any asg.contains))).map (fun c => c.filter (fun l => !asg.contains (-l) && !asg.contains l)) ++
  ((List.range numVars).map (fun (v : Nat) => v + 1)).filterMap (fun (v : Nat) =>
    if asg.contains (v : Int) then some [(v : Int)]
    else if asg.contains (-(v : Int)) then some [-(v : Int)] else none)

end RedstoneFormal.CnfGround
