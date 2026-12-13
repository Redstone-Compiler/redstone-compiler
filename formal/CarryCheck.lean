import Lean.Data.Json
import RedstoneFormal.SpecWire

/-!
# Compose local carry tables against the adder specification

`carry-check path.json` reads e.g. `{"width":2,"slices":[[6,8],[150,232]]}`.
Slices start at bit zero. Each pair consists of the sum and outgoing carry
masks in the existing `Search.Lib.ttFn` convention. Row numbers are
`a + 2*b` at the low end and `a + 2*b + 4*cin` elsewhere.

`check_sound` proves all output functions of the accepted ripple composition
agree with `Spec.adderOuts` for every operand pair. This theorem begins at
the parsed tables. The link from measurements to the masks, isolation of
physical seams, settling and the saved NBT need their own checks.
-/

namespace RedstoneFormal.CarryCheck

open Search.Lib

abbrev Slice := Nat × Nat

structure Certificate where
  width : Nat
  slices : List Slice
  deriving Lean.FromJson

private def expected (low : Bool) : Slice := if low then (6, 8) else (150, 232)

private def valid : List Slice → Bool → Bool
  | [], _ => true
  | t :: ts, low => t == expected low && valid ts false

def check (c : Certificate) : Bool :=
  0 < c.width && c.width == c.slices.length && valid c.slices true

/-- Read both output bits from the supplied pair of masks. -/
def readSlice (t : Slice) (low a b cin : Bool) : Bool × Bool :=
  let n := if low then 2 else 3
  let row := a.toNat + 2 * b.toNat + 4 * cin.toNat
  (ttFn n t.1 row, ttFn n t.2 row)

private theorem local_sound :
    ∀ low a b cin : Bool, (low = true → cin = false) →
      let out := readSlice (expected low) low a b cin
      out.1.toNat + 2 * out.2.toNat = a.toNat + b.toNat + cin.toNat := by
  decide

private def lsb (a : Nat) : Bool := a % 2 == 1

private theorem split_lsb (a : Nat) : (lsb a).toNat + 2 * (a / 2) = a := by
  unfold lsb
  rcases (show a % 2 = 0 ∨ a % 2 = 1 by omega) with h | h <;> simp [h] <;> omega

/-- Read one operand bit at a time. The empty suffix returns the final
carry as the most significant output bit. -/
def ripple : List Slice → Bool → Nat → Nat → Bool → Nat
  | [], _, _, _, cin => cin.toNat
  | t :: ts, low, a, b, cin =>
    let out := readSlice t low (lsb a) (lsb b) cin
    out.1.toNat + 2 * ripple ts false (a / 2) (b / 2) out.2

private theorem ripple_sound (ts : List Slice) (low : Bool) (a b : Nat) (cin : Bool)
    (ok : valid ts low = true) (hc : low = true → cin = false)
    (ha : a < 2 ^ ts.length) (hb : b < 2 ^ ts.length) :
    ripple ts low a b cin = a + b + cin.toNat := by
  induction ts generalizing low a b cin with
  | nil =>
    simp at ha hb
    simp [ripple, ha, hb]
  | cons t ts ih =>
    simp only [valid, Bool.and_eq_true, beq_iff_eq] at ok
    rw [List.length_cons, Nat.pow_succ] at ha hb
    rw [ripple, ok.1, ih false _ _ _ ok.2 (by simp) (by omega) (by omega)]
    have h := local_sound low (lsb a) (lsb b) cin hc
    have h₁ := split_lsb a
    have h₂ := split_lsb b
    dsimp only at h ⊢
    omega

/-- Acceptance gives the full unsigned sum including its high carry. -/
theorem check_sum (c : Certificate) (ok : check c = true)
    (a b : Nat) (ha : a < 2 ^ c.width) (hb : b < 2 ^ c.width) :
    ripple c.slices true a b false = a + b := by
  simp only [check, Bool.and_eq_true, beq_iff_eq] at ok
  rw [ok.1.2] at ha hb
  simpa using ripple_sound c.slices true a b false ok.2 (by simp) ha hb

/-- The same bit ordering as in the pinned wiring certificates. -/
def outputs (c : Certificate) : List (Nat → Bool) :=
  (List.range (c.width + 1)).map fun j x =>
    (ripple c.slices true (x % 2 ^ c.width) ((x / 2 ^ c.width) % 2 ^ c.width) false).testBit j

theorem check_sound (c : Certificate) (ok : check c = true) :
    outputs c = Spec.adderOuts c.width := by
  unfold outputs Spec.adderOuts
  congr 1
  funext j x
  have h : 0 < 2 ^ c.width := Nat.pow_pos (by decide)
  rw [check_sum c ok _ _ (Nat.mod_lt _ h) (Nat.mod_lt _ h)]

/-- The final carry depends on all sixteen input bits. This supplies the
hub premise of the existing pinned wiring bounds for any implementation
that separately satisfies their physical layout hypotheses. -/
theorem carry8_hub (c : Certificate) (ok : check c = true) (width : c.width = 8) :
    Spec.Hub 16 (outputs c) 8 := by
  rw [check_sound c ok, width]
  exact Spec.adder8_hub

#guard check ⟨1, [(6, 8)]⟩
#guard check ⟨8, (6, 8) :: List.replicate 7 (150, 232)⟩
#guard !check ⟨0, []⟩
#guard !check ⟨8, [(6, 8)]⟩
#guard !check ⟨1, [(150, 232)]⟩
#guard !check ⟨2, [(6, 8), (150, 104)]⟩
#guard !check ⟨2, [(6, 8), (232, 150)]⟩

end RedstoneFormal.CarryCheck

open RedstoneFormal.CarryCheck

def main (args : List String) : IO UInt32 := do
  let [path] := args | do
    IO.eprintln "usage: carry-check slices.json"
    return 2
  try
    let text ← IO.FS.readFile path
    let cert : Certificate ← IO.ofExcept (Lean.Json.parse text >>= Lean.fromJson?)
    unless check cert do
      IO.eprintln "REJECTED width or carry masks do not match the unsigned ripple contract"
      return 1
    IO.println s!"ACCEPTED {cert.width} slices, equal to Spec.adderOuts"
    return 0
  catch e =>
    IO.eprintln s!"REJECTED {e}"
    return 1
