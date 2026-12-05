import RedstoneFormal.PhiCheck

/-!
# Exact solutions checked by the kernel, and a repeater ring

* `inv_*`: the inverter of `Examples.lean` as a Kind assignment with Φ's
  per-case power. The kernel checks the Φ hypotheses (`decide`), S-a gives
  the settled state for both lever inputs, its decoded dust levels are the
  expected 15 and 14, and with a timing stage G1 gives uniqueness.
* `ring_*`: four repeaters and four blocks in a ring, with a lever on one block.
  It satisfies the eager Φ of `Order.lean` (`EagerPhi`, rank and stage on, all
  guards) and S-a, but with the lever off the ring has a second settled state
  (all repeaters on), so no stage function makes it `Staged`, and no `Stage`
  satisfies the timing rules. Default Φ orders only the chosen contributions;
  the feed from the last repeater back into the first block is not one.
-/

namespace RedstoneFormal.Geo

open Physics

theorem bool_cases (q : Bool) : q ∈ [false, true] := by cases q <;> simp

/-! ## The inverter -/

/-- The inverter of `Examples.lean`; the lever carries the single class `()`. -/
def invKinds : List (Pos × Kind Unit) :=
  [ (Physics.lever, .switch (.wall .east) ()),
    (Physics.support, .solid),
    (Physics.torch, .torch (.wall .west)),
    (dust₁, .dust),
    (dust₂, .dust),
    (⟨3, 0, 0⟩, .solid),
    (⟨4, 0, 0⟩, .solid) ]

def invκ (p : Pos) : Kind Unit := ((invKinds.find? (fun x => x.1 == p)).map (·.2)).getD .air

def invCells : List Pos := invKinds.map (·.1)

/-- The lever's class is on exactly in case `true`. -/
def invOn : Unit → Bool → Bool := fun _ q => q

/-- Φ's `Powered[q, ·]`: lever and its block follow `q`, torch, dust and dust supports `!q`. -/
def invPw (q : Bool) (p : Pos) : Bool :=
  if p = Physics.lever ∨ p = Physics.support then q
  else if p ∈ [Physics.torch, dust₁, dust₂, ⟨3, 0, 0⟩, ⟨4, 0, 0⟩] then !q else false

/-- A timing stage: lever and block 0, the rest 1. -/
def invStage : List (Pos × Nat) :=
  [(Physics.torch, 1), (dust₁, 1), (dust₂, 1), (⟨3, 0, 0⟩, 1), (⟨4, 0, 0⟩, 1)]

theorem inv_fin : FiniteWorld (decode invκ) invCells := by
  intro p hp
  have hnone : invKinds.find? (fun x => x.1 == p) = none := by
    rw [List.find?_eq_none]
    intro x hx heq
    apply hp
    exact List.mem_map.2 ⟨x, hx, by simpa using heq⟩
  simp [decode, invκ, hnone, decodeKind]

/-- `decode` gives back the world of `Examples.lean`. -/
theorem decode_inv : decode invκ = inverter := by
  funext p
  by_cases hp : p ∈ invCells
  · revert p; decide
  · have hsame : inverterBlocks.map (·.1) = invCells := rfl
    rw [inv_fin p hp]
    exact (World.ofList_air (by rw [hsame]; exact hp)).symm

theorem inv_support : Support (decode invκ) := support_of_check inv_fin (by decide)

theorem inv_phi : PhiSA Mode.formula (decode invκ) invPw :=
  phiSA_of_check (cases := [false, true]) inv_fin inv_support bool_cases (by decide)

theorem inv_reach : Reach15 (decode invκ) invPw :=
  reach15_of_check (cases := [false, true]) (K := 1) inv_fin bool_cases (by decide)

theorem inv_switch : ∀ q c a k, invκ c = .switch a k → invPw q c = invOn k q := by
  intro q c a k h
  have hc : c ∈ invCells := by
    refine Classical.byContradiction fun hc => ?_
    have := inv_fin c hc
    simp [decode, h, decodeKind] at this
  have key : ∀ c ∈ invCells, ∀ q : Bool,
      (match invκ c with
       | .switch _ k => invPw q c == invOn k q
       | _ => true) = true := by decide
  have := key c hc q
  rw [h] at this
  simpa using this

/-- **S-a on the inverter**: for both lever inputs the decoded Φ state is settled. -/
theorem inv_settled (q : Bool) :
    Settled (decode invκ) (decodeState (decode invκ) (invPw q)) (inputOf invκ invOn q) :=
  settled_of_phi_kind inv_support modeOK_formula inv_phi inv_reach inv_switch q

/-- The decoded state is the expected one of `Examples.lean` (kernel computation). -/
theorem inv_decoded (b : Bool) :
    ∀ p ∈ invCells,
      (isGate (decode invκ) p = true →
        (decodeState (decode invκ) (invPw b)).lit p = (inverterState b).lit p) ∧
      ((decode invκ p).isDust = true →
        (decodeState (decode invκ) (invPw b)).level p = (inverterState b).level p) := by
  cases b <;> decide

theorem inv_feedsStaged : FeedsStaged (decode invκ) (lookupNat invStage) :=
  feedsStaged_of_check inv_fin inv_support (by decide)

theorem inv_torchStaged : TorchStaged (decode invκ) (lookupNat invStage) :=
  torchStaged_of_check inv_fin (by decide)

/-- **G1 on the inverter** (S-b): every settled state agrees with the decoded one. -/
theorem inv_unique (q : Bool) (st : State) (h : Settled (decode invκ) st (invPw q)) :
    GateAgree (decode invκ) st (decodeState (decode invκ) (invPw q)) ∧
    DustAgree (decode invκ) st (decodeState (decode invκ) (invPw q)) :=
  (g1_combinational inv_fin inv_support modeOK_formula inv_phi inv_reach inv_feedsStaged
    inv_torchStaged q).2.1 st h

/-! ## A repeater ring: default Φ does not imply `Staged` -/

def ringL : Pos := ⟨-1, 0, 1⟩
def ringB : Pos := ⟨0, 0, 1⟩
def ringR1 : Pos := ⟨1, 0, 1⟩
def ringC : Pos := ⟨2, 0, 1⟩
def ringR2 : Pos := ⟨2, 1, 1⟩
def ringD : Pos := ⟨2, 2, 1⟩
def ringR3 : Pos := ⟨1, 2, 1⟩
def ringE : Pos := ⟨0, 2, 1⟩
def ringR4 : Pos := ⟨0, 1, 1⟩

/--
```
y=2:  E ← R3 ← D        (z = 1; repeaters stand on blocks at z = 0)
y=1:  R4        R2
y=0:  B → R1 → C        lever L on the west face of B
```
-/
def ringBlocks : List (Pos × Block) :=
  [ (ringL, .switch (.wall .east)),
    (ringB, .solid), (ringR1, .repeater .west),
    (ringC, .solid), (ringR2, .repeater .south),
    (ringD, .solid), (ringR3, .repeater .east),
    (ringE, .solid), (ringR4, .repeater .north),
    (⟨1, 0, 0⟩, .solid), (⟨2, 1, 0⟩, .solid), (⟨1, 2, 0⟩, .solid), (⟨0, 1, 0⟩, .solid) ]

def ringW : World := World.ofList ringBlocks

def ringCells : List Pos := ringBlocks.map (·.1)

def ringLoop : List Pos := [ringL, ringB, ringR1, ringC, ringR2, ringD, ringR3, ringE, ringR4]

/-- Φ's power: the lever and the whole ring follow the lever. -/
def ringPw (q : Bool) (p : Pos) : Bool := q && decide (p ∈ ringLoop)

/-- The chosen contributions: everything but `R4 → B`. -/
def ringContrib : List (Feed Pos) :=
  [ ⟨ringL, ringB, .switch, .solid⟩, ⟨ringB, ringR1, .solid, .repeater⟩,
    ⟨ringR1, ringC, .repeater, .solid⟩, ⟨ringC, ringR2, .solid, .repeater⟩,
    ⟨ringR2, ringD, .repeater, .solid⟩, ⟨ringD, ringR3, .solid, .repeater⟩,
    ⟨ringR3, ringE, .repeater, .solid⟩, ⟨ringE, ringR4, .solid, .repeater⟩ ]

def ringRank : List (Pos × Nat) := [(ringB, 1), (ringC, 1), (ringD, 1), (ringE, 1)]

def ringStage : List (Pos × Nat) :=
  [(ringR1, 1), (ringC, 1), (ringR2, 2), (ringD, 2), (ringR3, 3), (ringE, 3), (ringR4, 4)]

def ringJ : Justification Pos := listJ ringContrib ringRank ringStage

/-- `rank_levels = stage_levels = 24` (the construct/compact defaults), no merged dust. -/
def ringCfg : OrderConfig := ⟨24, 24, false⟩

theorem ring_fin : FiniteWorld ringW ringCells := finite_ofList ringBlocks

theorem ring_support : Support ringW := support_of_check ring_fin (by decide)

theorem ring_pw_mem : ∀ q c, ringPw q c = true → c ∈ ringCells := by
  intro q c h
  simp only [ringPw, Bool.and_eq_true, decide_eq_true_eq] at h
  have : ∀ c ∈ ringLoop, c ∈ ringCells := by decide
  exact this c h.2

/-- **The ring satisfies the eager Φ** (all guards, rank and stage order on). -/
theorem ring_eager :
    EagerPhi Mode.formula ringCfg (kindsOf ringW) (torchesOf ringW) (toElectrical ringW ringPw)
      ringJ where
  sound := sound_of_check (cases := [false, true]) ring_fin ring_support bool_cases (by decide)
  torch := torch_of_check (cases := [false, true]) ring_fin bool_cases (by decide)
  strong := strongExplained_geo
  order := order_of_check ringCfg (by decide)
  torchStage := torchStage_of_check ring_fin ringCfg (by decide)
  bounded := bounded_of_check ringCfg (by decide) (by decide)
  coverage := coverage_of_check (cases := [false, true]) ring_fin bool_cases (by decide)
  unpowered := fun _ _ h => h.elim
  kinds := kinds_of_check (cases := [false, true]) bool_cases ring_pw_mem (by decide)

theorem ring_reach : Reach15 ringW ringPw :=
  reach15_of_check (cases := [false, true]) (K := 0) ring_fin bool_cases (by decide)

/-- S-a holds on the ring: Φ's state (everything off when the lever is off) is settled. -/
theorem ring_settled_off :
    Settled ringW (decodeState ringW (ringPw false)) (ringPw false) :=
  settled_of_phi ring_support modeOK_formula (phiSA_of_eager ring_eager (fun _ h => h))
    ring_reach false

/-- The second settled state: lever off, the four repeaters hold each other on. -/
def ringOn : State where
  lit p := decide (p ∈ [ringR1, ringR2, ringR3, ringR4])
  level _ := 0

theorem ring_settled_on : Settled ringW ringOn (ringPw false) :=
  settled_of_settledOn ring_fin (by decide)

/-- **No stage function makes the ring `Staged`.** -/
theorem ring_not_staged : ∀ stage, ¬ Staged ringW (ringPw false) stage :=
  not_staged_of_two_settled ring_settled_off ring_settled_on (g := ringR1) (by decide)
    (by decide)

/-- With `timing`, Φ would reject the ring: no `Stage` satisfies the timing rules. -/
theorem ring_no_timing (J : Justification Pos) :
    ¬ TimingRules (toElectrical ringW ringPw) (torchesOf ringW) J := by
  intro h
  have hT : TorchStaged ringW J.stage := by
    intro t a ht
    have hc : t ∈ ringCells := by
      refine Classical.byContradiction fun hc => ?_; rw [ring_fin t hc] at ht; cases ht
    have : ∀ t ∈ ringCells, (ringW t).isTorch = false := by decide
    have := this t hc
    rw [ht] at this; cases this
  exact ring_not_staged _
    (staged_of_timing ring_support (feedsStaged_of_timing h) ring_fin hT _)

end RedstoneFormal.Geo
