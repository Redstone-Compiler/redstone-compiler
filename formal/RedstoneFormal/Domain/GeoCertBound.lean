import RedstoneFormal.Domain.GeoCert
import RedstoneFormal.Domain.GeoPhiBridge

/-!
# Certified class-network bounds as block lower bounds (track G-cert)

The chain physics → projection → certificate → bound, `docs/geometric_network_bound.md`
11절:

* `phys_cert_bound`: S0 physics with the two G0 hypotheses (`DustUniform`,
  `WireRanked`), any mode. `class_network_bound_sound` (G0) + `check_sound`.
* `phi_cert_bound_default`: default-mode Φ solutions, no extra hypotheses beyond G1's.
  `phi_class_network_bound_default` (D10) + `check_sound`.

In both, an accepted certificate `checkCert I b t = true` for the instance `I` (lever
classes, output masks, mode, a vocabulary list containing every cell class) gives
`b ≤ blocks`.
-/

namespace RedstoneFormal.Domain.GeoCert

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain.Net
  RedstoneFormal.Domain.Proj RedstoneFormal.Domain.PhiNet

section Phys

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos} {stage ρ : Pos → Nat}
  {K : Nat} {enc : Nat → Pos → Bool} {ls : List Pos} {merged : Bool}

/--
**Physics → projection → certificate.** Under the hypotheses of
`phys_projects_to_network` (G0), an accepted certificate for the projected instance is a
block lower bound.
-/
theorem phys_cert_bound (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {I : Inst} (hvoc : ∀ c, w c ≠ .air → cls w sel N c ∈ I.vocab)
    (hU : DustUniform w sel N) (hW : WireRanked w sel N ρ K merged)
    (hN : N = I.N) (hin : ls.map (cls w sel N) = I.inputs) (hout' : outs.map (·.2) = I.outputs)
    (hm : merged = I.merged) {b : Nat} {t : Tree} (hc : checkCert I b t = true) :
    b ≤ blocks w cells :=
  class_network_bound_sound (vocab := (· ∈ I.vocab)) hfin hS hga hsel hll hln hlin hout hvoc hU hW
    (check_bound ⟨hN, hin, hout', hm, fun _ h => h⟩ hc)

end Phys

section Phi

variable {w : World} {pw : Nat → Pos → Bool} {cfg : OrderConfig} {J : Justification Pos}
  {cells : List Pos} {stage : Pos → Nat} {N : Nat} {ls : List Pos}

/--
**Φ → projection → certificate (default mode).** Every default-mode Φ solution (the
hypotheses of `phi_class_network_bound_default`) has at least `b` blocks when a
certificate for its instance is accepted.
-/
theorem phi_cert_bound_default (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (hrank : cfg.RankOn) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → pw k p = pw k q) → p = q)
    {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) N = o.2)
    {I : Inst} (hvoc : ∀ c, w c ≠ .air → toMask (fun k => pw k c) N ∈ I.vocab)
    (hN : N = I.N) (hin : ls.map (cls w (phiSel w pw) N) = I.inputs)
    (hout' : outs.map (·.2) = I.outputs) (hm : I.merged = false)
    {b : Nat} {t : Tree} (hc : checkCert I b t = true) :
    b ≤ blocks w cells :=
  phi_class_network_bound_default (vocab := (· ∈ I.vocab)) hfin hS hΦ hgiven hrank h15 hga hll
    hln hlin hout hvoc (fun net h _ => by
      have := check_sound ⟨hN, hin, hout', hm.symm, fun _ h => h⟩ h hc
      simpa [probOf] using this)

end Phi

end RedstoneFormal.Domain.GeoCert
