/-!
# The electrical fragment of the Exact placer's constraint system Φ

This file restates, over abstract cells and truth-table cases, the part of
`src/transform/place_and_route/local_placer/exact/exact_placer.rsdsl` that
relates power across a candidate power relation `Feeds(src, dst, from, to)`:

* rule "건전성: 원천이 켜지면 받는 쪽도 켜짐" (`Soundness` below),
* rule "토치는 받침 블록의 반대, 받침보다 높은 단계" (`TorchRule`).

Geometry (which `Feeds` exist for a given block assignment κ) is *not*
modelled here: `feeds` is an arbitrary predicate. Every lemma proved over
this file therefore holds for every geometry, i.e. for every box size and
every block assignment the grounder can produce. Lemmas that need a
geometric fact (for example that flat dust feeds come in both directions)
take it as an explicit hypothesis.

The per-case view `powered q c` is the semantic core. The model's other
encodings (`Sig` one-hot classes, `compact_signal_labels`, `raw_truth_bits`)
must each be shown to encode exactly this view; those encoding lemmas are
listed in `docs/lean_exact_placer_verification.md` and are not proved here.
-/

namespace RedstoneFormal

/-- The `from` component of `Feeds`, i.e. the kind of the sending cell. -/
inductive Source where
  | dust
  | torch
  | repeater
  | solid
  | switch
  deriving DecidableEq, Repr

/-- The `to` component of `Feeds`, i.e. how the receiving cell reads power. -/
inductive Sink where
  | dust
  | repeater
  | solid
  deriving DecidableEq, Repr

/-- One candidate power relation `Feeds(src, dst, from, to)`. -/
structure Feed (Cell : Type) where
  src : Cell
  dst : Cell
  source : Source
  sink : Sink

/--
Which per-case implications of the soundness rule the current configuration
grounds. `forward f j` means "if the source is on, the sink is on" is
required for feeds of that kind; `reverse f j` means the converse is too.

The rsdsl rule decides this from configuration flags (`merged_dust()`,
`graph_mask_power`, `bus_label_equality`, ...). Lemmas below state exactly
which entries they need, so that a flag change that removes an implication
is visible as an unprovable hypothesis instead of a silently wrong pruning.
-/
structure Mode where
  forward : Source → Sink → Bool
  reverse : Source → Sink → Bool

/--
The configuration that `docs/exact_placer_constraint_formula.md` describes
(`3e9a4cc`, every guard active): every feed is forward-sound and every
non-solid sink also gets the reverse implication.
-/
def Mode.formula : Mode where
  forward _ _ := true
  reverse _ j := j != .solid

/--
`merged_dust()` (`case_rank_levels > 0 or lazy_dust_merge`) with the default
`bus_label_equality = false`: dust sinks keep only the forward implication,
so a dust line may be the OR of several sources. Repeater sinks keep both.
-/
def Mode.mergedDust : Mode where
  forward _ _ := true
  reverse _ j := j == .repeater

/-- One candidate solution `E`, projected onto the electrical variables. -/
structure Electrical (Cell Case : Type) where
  /-- `Feeds(src, dst, from, to)`: the relation is present in this layout. -/
  feeds : Feed Cell → Prop
  /-- `Powered[k, c]`: the cell is on in truth row `k`. -/
  powered : Case → Cell → Prop
  /-- `Strong[k, c]`: the solid cell is strongly powered in row `k`. -/
  strong : Case → Cell → Prop
  /-- `Cut[s, t]`: the relation crosses a sequential state cut. -/
  cut : Cell → Cell → Prop

variable {Cell Case : Type}

namespace Electrical

variable (E : Electrical Cell Case)

/-- `Open`: a non-solid sink across a state cut is exempt from soundness. -/
def isOpen (e : Feed Cell) : Prop :=
  e.sink ≠ .solid ∧ E.cut e.src e.dst

/--
The value a feed delivers in case `q`: dust beside a block reads only the
block's strong power; every other relation reads the sender's power.
-/
def delivered (q : Case) (e : Feed Cell) : Prop :=
  if e.source = .solid ∧ e.sink = .dust then E.strong q e.src else E.powered q e.src

/-- Rule "건전성": the per-case implications the mode grounds. -/
def Soundness (m : Mode) : Prop :=
  ∀ (e : Feed Cell) (q : Case), E.feeds e → ¬ E.isOpen e →
    (m.forward e.source e.sink = true → E.delivered q e → E.powered q e.dst) ∧
    (m.reverse e.source e.sink = true → E.powered q e.dst → E.delivered q e)

end Electrical

/--
Torches and their supports. `support t` is `step(t, dir(a))` for the
torch's attachment `a`; it is only meaningful where `torch t` holds.
-/
structure Torches (Cell : Type) where
  torch : Cell → Prop
  support : Cell → Cell

/-- Rule "토치는 받침 블록의 반대": a torch is on exactly when its support is off. -/
def TorchRule (E : Electrical Cell Case) (T : Torches Cell) : Prop :=
  ∀ (t : Cell) (q : Case), T.torch t → (E.powered q t ↔ ¬ E.powered q (T.support t))

/--
The `Sig[c] is Carry(k)` view: every cell's power is the truth table of its
class, `Powered[k, c] ↔ on(sig c, k)`. (With `raw_truth_bits` the class is
derived from the power instead; the equation is the same.)
-/
def Labelled (E : Electrical Cell Case) {Class : Type}
    (on : Class → Case → Prop) (sig : Cell → Class) : Prop :=
  ∀ (q : Case) (c : Cell), E.powered q c ↔ on (sig c) q

end RedstoneFormal

/-!
## Transcription record

`Phi.lean`, `Modes.lean`, `Encoding.lean` and the geometric Φ files (`GeoPhi.lean`,
`SettledA.lean`, `PhiStaged.lean`, `PhiBridge.lean`) restate the rsdsl items below by
hand. `tests/lean_rule_drift.rs` (`cargo test --release --test lean_rule_drift`)
re-extracts each item from `exact_placer.rsdsl` and fails when its text
changed: FNV-1a 64 over the item with `//` comments removed and whitespace
collapsed. When it fails, re-check the Lean statements and the mode table in
`docs/lean_exact_placer_verification.md` §4.1, then paste the hash lines the
test prints.
-/

namespace RedstoneFormal

/-- The rsdsl items this development transcribes, with the hash of their text. -/
def transcribedRsdsl : List (String × UInt64) :=
  [ -- BEGIN rsdsl-hashes
    ("rule 건전성: 원천이 켜지면 받는 쪽도 켜짐 (가루·리피터는 원천과 똑같은 신호)", 0x102afd7f4419a57d),
    ("rule 토치는 받침 블록의 반대, 받침보다 높은 단계", 0x470a01d2d1271f8d),
    ("def Powered", 0x54a8441e4344c6ac),
    ("def RawClass", 0x071911d3302927be),
    ("def Carries", 0xc95095ef1aa0e9da),
    ("def Label", 0xef8a8f9d37f6734a),
    ("def LabelsMatch", 0x6f92ca7c9e7a9f83),
    ("def SignalSubset", 0xae1d5f3986e0ff14),
    ("def CheckCase", 0x3e145b9b2eab9e05),
    ("def Cut", 0xb743481de0695ba6),
    ("def Strong", 0xf6c9667d4faccf55),
    ("fact merged_dust", 0x07efa39dd1f353dd),
    -- geometric Φ (GeoPhi.lean, SettledA.lean, PhiStaged.lean, PhiBridge.lean)
    ("rule 전원 관계: 가루 ↔ 옆 가루 / 계단 가루", 0x5ce8cc3842d66c1e),
    ("rule 전원 관계: 가루 → 받침·가리키는 블록(약전원), 뒤에서 읽는 리피터", 0xffc8d684612ed22a),
    ("rule 전원 관계: 토치 → 주변 가루·리피터, 위 블록(강전원)", 0x0e08b88744d1dc94),
    ("rule 전원 관계: 리피터 → 앞쪽 블록/가루/같은 방향 리피터", 0xa6e0696add956308),
    ("rule 전원 관계: 블록 → 읽는 리피터; 강전원 블록 → 주변 가루", 0x51898a169719fde5),
    ("rule 전원 관계: 스위치 → 붙은 블록(강전원), 주변 가루·리피터", 0x19b02b18e498f2af),
    ("rule 가루·리피터·바닥 토치는 아래 칸이 블록이어야 함", 0x3d131c6ff11bda70),
    ("rule 벽 토치·스위치는 붙은 쪽 칸이 블록이어야 함", 0xd58ecdbf6a611034),
    ("rule 스위치는 자기 입력 신호만 실음", 0x939ad71c76877d93),
    ("rule 켜진 것은 켜진 원천이 있어야 함", 0xa1f9225464c1f241),
    ("rule 정당화: 기여 관계, 순위·단계 순서", 0xf55807ffbe7385ea),
    ("rule 타이밍: 모든 전원 관계가 도착 시각 순서를 지킴", 0xfd991c3e7e57fc6a),
    ("def Stick", 0x15ec5d41d2fa1fc5),
    ("def Conn", 0x6914735c60e5abc6),
    ("def Points", 0x5068c57deccad9ec),
    ("def Hard", 0xbda007e89d9ce27c),
    -- T3b/T3c mirror closure (Domain/PhiMirror.lean, Domain/PhiMirrorTrust.lean)
    ("rule 리피터가 다른 리피터 옆구리를 치면 잠김 → 금지", 0x665c624a7e46f503),
    ("rule 스위치 옆 블록의 약전원은 토치는 무시하고 리피터는 받음 → 그런 배치 금지", 0x0a1026b53a5e11f7),
    ("fact switch_attach", 0xa0c3c3871c762f18),
    ("fn dir", 0x1bb7e5f3a4c56878),
    ("fn perp", 0xcae1e84e79b8b005),
    ("rule 입력마다 스위치는 정확히 하나", 0x97a2c54c2436e3b6),
    ("rule 출력: 허용된 위치에서 관측", 0xe2f77f9fd5e262bf),
    ("def Observe", 0xd29d0820c02cc08d),
    ("choice Kind", 0x5c0fe0fa292f234e),
    ("fact outward_ok", 0x8e378d51d32a6f97),
    ("fact mirror", 0x3c16fd950d6a5f73),
    ("rule 대칭 제거: 상자를 뒤집은 배치 가운데 사전순으로 앞선 것만", 0xf10491c1adf5cdbd),
  ] -- END rsdsl-hashes

end RedstoneFormal
