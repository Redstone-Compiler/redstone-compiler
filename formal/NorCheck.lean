import Lean.Data.Json

/-!
# Exhaustive combinational equivalence of two NOR graphs

`nor-check reference.json mapped.json` checks a pair of topologically ordered
graphs. The first rows are the named primary inputs in least-significant-bit
order. Each later row is a NOR of earlier rows. Bit q of a packed natural is
the value of the signal on assignment q. The executable checks all assignments
at once, using `2^n` bits per row for n inputs.

`check_sound` establishes that acceptance preserves the ordered port names
and the scalar Boolean outputs for every assignment. The JSON parser and
execution of compiled Lean code are trusted. This checker does not interpret
RTL or physical layouts.
-/

namespace RedstoneFormal.NorCheck

def mask (n : Nat) : Nat := (1 <<< (2 ^ n)) - 1

/-- Extending a table by one variable doubles the period. The new variable
is high in the upper half and old variables repeat in both halves. -/
def inputMask : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, i =>
      if i = n then mask n <<< (2 ^ n)
      else
        let m := inputMask n i
        (m &&& mask n) ||| (m <<< (2 ^ n))

private theorem mask_bit (n q : Nat) : (mask n).testBit q = decide (q < 2^n) := by
  simp [mask, Nat.shiftLeft_eq, Nat.testBit_two_pow_sub_one]

private theorem input_bit (n i q : Nat) (h : q < 2 ^ n) :
    (inputMask n i).testBit q = q.testBit i := by
  induction n generalizing q with
  | zero =>
    have : q = 0 := by simpa using h
    simp [this, inputMask]
  | succ n ih =>
    rw [Nat.pow_succ] at h
    by_cases lo : q < 2 ^ n
    · by_cases e : i = n
      · subst i
        simp [inputMask, Nat.testBit_lt_two_pow lo, Nat.not_le.mpr lo]
      · simp [inputMask, e, mask_bit, lo, Nat.not_le.mpr lo, ih q lo]
    · have hi : q ≥ 2 ^ n := by omega
      have r : q - 2 ^ n < 2 ^ n := by omega
      by_cases e : i = n
      · subst i
        have top : q.testBit n = true := by
          rw [← Nat.add_sub_of_le hi, Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow r]
          rfl
        simp [inputMask, hi, mask_bit, r, top]
      · have same : q.testBit i = (q - 2 ^ n).testBit i := by
          by_cases j : i < n
          · exact (congrArg (fun x => Nat.testBit x i) (Nat.add_sub_of_le hi)).symm.trans
              (Nat.testBit_two_pow_add_gt j _)
          · have le := Nat.pow_le_pow_right (n := 2) (by decide) (show n + 1 ≤ i by omega)
            rw [Nat.pow_succ] at le
            rw [Nat.testBit_lt_two_pow (show q < 2 ^ i by omega),
              Nat.testBit_lt_two_pow (show q - 2 ^ n < 2 ^ i by omega)]
        simp [inputMask, e, mask_bit, hi, lo, ih _ r, same]

abbrev Rows := List (List Nat)
abbrev Ports := List (String × Nat)

def packedRow (n : Nat) (values : Array Nat) (sources : List Nat) : Array Nat :=
  values.push (if sources.isEmpty then inputMask n values.size else
    mask n ^^^ sources.foldl (fun bits j => bits ||| values[j]?.getD 0) 0)

/-- Empty rows read input bits. Other rows compute the negation of the
disjunction of their sources. Validation rejects all out-of-bounds reads. -/
def scalarRow (q : Nat) (values : Array Bool) (sources : List Nat) : Array Bool :=
  values.push (if sources.isEmpty then q.testBit values.size else
    !(sources.foldl (fun bit j => bit || values[j]?.getD false) false))

def packed (n : Nat) (rows : Rows) (outputs : Ports) : List Nat :=
  let vs := rows.foldl (packedRow n) #[]
  outputs.map fun (_, i) => vs[i]?.getD 0

def scalar (q : Nat) (rows : Rows) (outputs : Ports) : List Bool :=
  let vs := rows.foldl (scalarRow q) #[]
  outputs.map fun (_, i) => vs[i]?.getD false

private def lane (q v : Nat) := v.testBit q

private theorem lane_get (q : Nat) (vs : Array Nat) (j : Nat) :
    (vs.map (lane q))[j]?.getD false = lane q (vs[j]?.getD 0) := by
  rw [Array.getElem?_map, ← Option.getD_map (lane q) 0]
  simp [lane]

private theorem lane_row (n q : Nat) (h : q < 2 ^ n) (vs : Array Nat) (ss : List Nat) :
    scalarRow q (vs.map (lane q)) ss = (packedRow n vs ss).map (lane q) := by
  simp only [scalarRow, packedRow, Array.map_push, Array.size_map]
  split
  · simp [lane, input_bit _ _ _ h]
  · have hfold :
        ss.foldl (fun bit j => bit || (vs.map (lane q))[j]?.getD false) (lane q 0) =
        lane q (ss.foldl (fun bits j => bits ||| vs[j]?.getD 0) 0) := by
      apply List.foldl_hom
      intro x y
      rw [lane_get]
      simp [lane]
    simp [lane, mask_bit, h] at hfold ⊢
    rw [hfold]

theorem scalar_eq (n q : Nat) (h : q < 2 ^ n) (rows : Rows) (out : Ports) :
    scalar q rows out = (packed n rows out).map (lane q) := by
  have hr :
      rows.foldl (scalarRow q) ((#[] : Array Nat).map (lane q)) =
      (rows.foldl (packedRow n) #[]).map (lane q) :=
    List.foldl_hom _ (lane_row n q h)
  simp only [Array.map_empty] at hr
  simp only [scalar, packed, hr, List.map_map, Function.comp_def, lane_get]

theorem packed_sound (n : Nat) (a b : Rows) (u v : Ports)
    (eq : packed n a u = packed n b v) (q : Nat) (h : q < 2 ^ n) :
    scalar q a u = scalar q b v := by
  rw [scalar_eq n q h, scalar_eq n q h, eq]

structure Plan where
  inputs : List String
  rows : Rows
  outputs : Ports
  deriving Lean.FromJson

def validate (p : Plan) : Except String Unit := do
  let n := p.inputs.length
  unless 1 ≤ n && n ≤ 20 do throw "expected 1 to 20 inputs"
  unless p.inputs.Nodup && p.inputs.all (!·.isEmpty) do throw "empty or duplicate input name"
  let size := p.rows.length
  unless n ≤ size do throw "missing input rows"
  for ss in p.rows, i in [0:size] do
    unless ss.isEmpty == (i < n) do throw s!"row {i} must be empty exactly for inputs"
    unless ss.all (· < i) do throw s!"row {i} has a self or forward reference"
  if p.outputs.isEmpty then throw "no outputs"
  let names := p.outputs.map Prod.fst
  unless names.Pairwise (· < ·) do throw "outputs must have strictly increasing names"
  for (name, i) in p.outputs do
    if name.isEmpty || p.inputs.contains name then throw s!"invalid output name '{name}'"
    unless i < size do throw s!"output {name} refers to missing row {i}"

private def mismatch (ports : Ports) (a b : List Nat) : String := Id.run do
  for (name, _) in ports, x in a, y in b do
    if x != y then
      let q := (x ^^^ y).log2
      return s!"{name} differs at input {q}, reference {x.testBit q}, mapped {y.testBit q}"
  return "output count mismatch"

def check (ref mapped : Plan) : Except String Nat :=
  match validate ref, validate mapped with
  | .error e, _ => .error s!"reference graph: {e}"
  | _, .error e => .error s!"mapped graph: {e}"
  | .ok (), .ok () =>
    let n := ref.inputs.length
    let a := packed n ref.rows ref.outputs
    let b := packed n mapped.rows mapped.outputs
    if ref.inputs ≠ mapped.inputs then .error "input names or order differ"
    else if ref.outputs.map Prod.fst ≠ mapped.outputs.map Prod.fst then
      .error "output names or order differ"
    else if a = b then .ok (2 ^ n)
    else .error (mismatch ref.outputs a b)

/-- Acceptance preserves the ordered interface and the Boolean value of
every output, on every assignment within the reported exhaustive count. -/
theorem check_sound (ref mapped : Plan) (cases : Nat) (ok : check ref mapped = .ok cases) :
    ref.inputs = mapped.inputs ∧
    ref.outputs.map Prod.fst = mapped.outputs.map Prod.fst ∧
    cases = 2 ^ ref.inputs.length ∧
    ∀ q < cases, scalar q ref.rows ref.outputs = scalar q mapped.rows mapped.outputs := by
  unfold check at ok
  split at ok
  · contradiction
  · contradiction
  · dsimp only at ok
    split at ok
    · contradiction
    next hi =>
      split at ok
      · contradiction
      next ho =>
        split at ok
        next eq =>
          injection ok with h
          subst cases
          exact ⟨Decidable.of_not_not hi, Decidable.of_not_not ho, rfl, packed_sound _ _ _ _ _ eq⟩
        · contradiction

-- Two extra inversions preserve the function. Removing one, introducing
-- a cycle or changing the port contract must each invalidate the result.
private def simple : Plan := ⟨["a","b"], [[],[],[0,1]], [("y",2)]⟩
#guard (check simple {simple with rows := [[],[],[1,0],[2],[3]], outputs := [("y",4)]}).toOption == some 4
#guard (check simple {simple with rows := [[],[],[0,1],[2]], outputs := [("y",3)]}).toOption.isNone
#guard (check simple {simple with rows := [[],[],[0,1],[3]]}).toOption.isNone
#guard (check simple {simple with inputs := ["b","a"]}).toOption.isNone
#guard (check simple {simple with outputs := [("z",2)]}).toOption.isNone

def readPlan (file : String) : IO Plan := do
  let text ← IO.FS.readFile file
  match Lean.Json.parse text >>= Lean.fromJson? with
  | .ok p => pure p
  | .error e => throw (IO.userError s!"{file} {e}")

end RedstoneFormal.NorCheck

open RedstoneFormal.NorCheck

def main (args : List String) : IO UInt32 := do
  let [a, b] := args | do
    IO.eprintln "usage: nor-check reference.json mapped.json"
    return 2
  try
    match check (← readPlan a) (← readPlan b) with
    | .ok cases =>
      IO.println s!"ACCEPTED {cases} assignments, equal named NOR outputs"
      return 0
    | .error reason =>
      IO.eprintln s!"REJECTED {reason}"
      return 1
  catch e =>
    IO.eprintln s!"REJECTED {e}"
    return 1
