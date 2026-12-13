import RedstoneFormal.SearchCheckS5
import RedstoneFormal.SearchCheckFast
import RedstoneFormal.SearchTreeFormat

/-!
# Track S6: a fast checker for S5 trees, read straight from bytes

`checkFastS5` checks S5 search proof trees (the leaves of `SearchCheckS5.lean`:
`sem`, `comp`, `reach`, `quota`, the counting leaves, and the exact leaves `xsem`,
`xcomp`, `xdrv`) and is proved sound directly:

`checkFastS5_sound : checkFastS5 I b bs offs root threads par = true → NoExactLayoutWithin I b`.

**No tree is built.** The certificate (`s5-search-tree-bin/1`, written by Rust
`spec_search/s5_bin.rs`) stores the tree in **pre-order**, and `chkB` interprets the
bytes directly: at position `p` it reads a node tag and the node's fields
(`SearchTreeFormat.vget`/`vnext`), and a `split` carries the byte offset of its `no`
child (its `yes` child follows the fields). The lemma table is a list of byte
offsets; a lemma is its cell list followed by its tree. Soundness holds **for every
byte array and every offset table**: the proof never asks what the bytes say, only
that every accepted node is accepted for a reason. So the tree reader is not part of
the trusted base (only the instance and budget in the file header are, and the exe
prints them). Termination: `chkB` takes a depth `fuel`; a cyclic offset is rejected
when the fuel runs out.

**Leaves** are array twins of the S3–S5 leaf functions, each proved equal to the
original (`compA_eq`, `xsemA_eq`, `xcompA_eq`, `budgetA_eq` and friends), or the
original itself where it already reads an array (`reachOk`, `xdrvOk` on `arrDom`).

Parallelism as in `SearchCheckFast.lean`: lemmas in `Task`s (`parAll`, each lemma
checked against the table with bound `lim = i`), and root splits above depth `par`
check their `no` side in a `Task`.

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Search.FastS5

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search
open RedstoneFormal.Search.Core RedstoneFormal.Search.Fast
open RedstoneFormal.Geo RedstoneFormal.Search.Lib
open RedstoneFormal.SearchTreeFormat (vget vnext)
open RedstoneFormal.Search.LibPhi (DustExact NoExactLayoutWithin PhiOpt phiWitOk
  phiOpt_default_of_exact nand8Box cfgDefault)

/-! ## Counting leaves on arrays -/

/-- Cells allowing some kind of `K`. -/
def allowA (a : Array Nat) (K : Nat) : Nat := a.countP fun m => m &&& K != 0

theorem allowA_eq {I : Instance} {a : Array Nat} (h : a.size = I.box.size) (K : Nat) :
    allowA a K = allowCount I (toDom I.box a.toList) K := by
  unfold allowA allowCount
  rw [countP_eq]
  exact (count_toDom (by simpa using h) (fun m => m &&& K != 0)).symm

/-- The counting leaves `budget`, `levers`, `noOut`, `noTorch` on an array. -/
def countA (I : Instance) (b : Nat) (a : Array Nat) : Tree → Bool
  | .budget => decide (b < forcedA a)
  | .levers => decide (allowA a switchMask < I.n)
  | .noOut => !I.outs.isEmpty && allowA a outMask == 0
  | .noTorch k x y => notMonoAt I k x y && allowA a torchMask == 0
  | _ => false

theorem countA_eq {I : Instance} {a : Array Nat} (h : a.size = I.box.size) (b : Nat) (t : Tree)
    (ht : countA I b a t = true) : checkL props I b a.toList t = true := by
  cases t with
  | budget => simp only [countA, forcedA_eq h] at ht; simpa [checkL, leafOk] using ht
  | levers => simp only [countA, allowA_eq h] at ht; simpa [checkL, leafOk] using ht
  | noOut => simp only [countA, allowA_eq h] at ht; simpa [checkL, leafOk] using ht
  | noTorch k x y => simp only [countA, allowA_eq h] at ht; simpa [checkL, leafOk] using ht
  | _ => simp [countA] at ht

/-! ## Closed-component leaves on arrays -/

/-- `closedOk` with precomputed cells and `decidedF`. -/
def closedOkF (cells : List Pos) (bx : Box) (d : Dom) (km : Nat) : Bool :=
  cells.all fun p => !inK bx km p ||
    (decidedF (d p) && !(d p).testBit 0 &&
      Dir6.all.all (fun e => inK bx km (p.step e) || d (p.step e) == airMask) &&
      (d p != dustOnly || (diagOf p).all fun q => inK bx km q || !(d q).testBit 2))

theorem closedOkF_eq (bx : Box) (d : Dom) (km : Nat) :
    closedOkF bx.cells bx d km = closedOk bx d km := by
  simp only [closedOkF, closedOk, decidedF_eq]

/-- The restricted kinds (`kindsK`) from the array. -/
def kindsKF (a : Array Nat) (km : Nat) : Array Block :=
  Array.ofFn (n := a.size) fun i => if km.testBit i.1 then maskKindF a[i] else .air

theorem arrDom_posOf {bx : Box} {a : Array Nat} {i : Nat} (hi : i < bx.size) :
    arrDom bx a (posOf bx.sy bx.sz i) = a[i]! := by
  simp only [arrDom, contains_posOf hi, ite_true, cellIdx_posOf hi]

theorem kindsKF_eq {bx : Box} {a : Array Nat} (h : a.size = bx.size) (km : Nat) :
    kindsKF a km = kindsK bx (arrDom bx a) km := by
  apply Array.ext (by simp [kindsKF, kindsK, h])
  intro i h1 h2
  simp only [kindsKF, Array.size_ofFn] at h1
  simp only [kindsKF, kindsK, Array.getElem_ofFn, maskKindF_eq]
  rw [arrDom_posOf (by omega), getElem!_pos a i h1]
  rfl

/-- `swCount` with precomputed cells. -/
def swCountF (cells : List Pos) (bx : Box) (d : Dom) (km : Nat) : Nat :=
  (cells.filter fun p => inK bx km p && switchB (maskKindF (d p))).length

theorem swCountF_eq (bx : Box) (d : Dom) (km : Nat) : swCountF bx.cells bx d km = swCount bx d km := by
  simp only [swCountF, swCount, maskKindF_eq]

/-- **The closed-component leaf on an array**: `deps` are the dependency counts of the
outputs, `cells` the box cells, `N = 2 ^ n`. -/
def compA (I : Instance) (cells : List Pos) (N : Nat) (deps : List Nat) (hints : List Hint)
    (a : Array Nat) (km : Nat) : Bool :=
  let d := arrDom I.box a
  closedOkF cells I.box d km &&
    let sw := swCountF cells I.box d km
    ((deps.any fun dc => decide (sw < dc) && decide (I.n - sw < dc)) ||
      (decide (I.n ≤ sw) && deps.all (fun dc => decide (0 < dc)) &&
        worldRefutedF cells N I (arrWorldF I.box (kindsKF a km)) hints))

theorem compA_eq {I : Instance} {a : Array Nat} (h : a.size = I.box.size) (hints : List Hint)
    (km : Nat) :
    compA I I.box.cells (2 ^ I.n) (I.outs.map (depCount I.n)) hints a km =
      compOk I hints (arrDom I.box a) km := by
  simp only [compA, compOk, closedOkF_eq, swCountF_eq, List.any_map, List.all_map,
    Function.comp_def, kindsKF_eq h, arrWorldF_eq, worldRefutedF_eq, kWorld]

/-! ## Exact leaves on arrays -/

/-- `xStateOk` with precomputed cells. -/
def xStateOkF (cells : List Pos) (bx : Box) (w : World) (jh : Nat × Hint) : Bool :=
  let inp := xInp (switchesF cells w) jh.1
  let st := hintStateF bx w jh.2
  settledOn w st inp cells && violB w st cells

theorem xStateOkF_eq (bx : Box) (w : World) (jh : Nat × Hint) :
    xStateOkF bx.cells bx w jh = xStateOk bx w jh bx.cells := by
  simp only [xStateOkF, xStateOk, hintStateF, hintState, arrStateF_eq]
  rfl

/-- **The exact semantic leaf on an array.** -/
def xsemA (I : Instance) (cells : List Pos) (b : Nat) (jh : Nat × Hint) (a : Array Nat) : Bool :=
  detOkA b a && xStateOkF cells I.box (arrWorldF I.box (a.map maskKindF)) jh

theorem xsemA_eq {I : Instance} {a : Array Nat} (h : a.size = I.box.size) (b : Nat) (jh : Nat × Hint) :
    xsemA I I.box.cells b jh a = xsemOk I b jh (toDom I.box a.toList) := by
  simp only [xsemA, xsemOk, detOkA_eq h, kindsA_eq h, arrWorldF_eq, xStateOkF_eq]

/-- **The exact closed-component leaf on an array.** -/
def xcompA (I : Instance) (cells : List Pos) (jh : Nat × Hint) (a : Array Nat) (km : Nat) : Bool :=
  closedOkF cells I.box (arrDom I.box a) km &&
    xStateOkF cells I.box (arrWorldF I.box (kindsKF a km)) jh

theorem xcompA_eq {I : Instance} {a : Array Nat} (h : a.size = I.box.size) (jh : Nat × Hint) (km : Nat) :
    xcompA I I.box.cells jh a km = xcompOk I jh (arrDom I.box a) km := by
  simp only [xcompA, xcompOk, closedOkF_eq, kindsKF_eq h, arrWorldF_eq, xStateOkF_eq, kWorld]

/-! ## Reading node fields

None of these is trusted: whatever they read, the leaf that receives it re-checks. -/

/-- `k` varints from `p`, and the position after them. -/
def readNats (bs : @& ByteArray) : Nat → Nat → List Nat × Nat
  | 0, p => ([], p)
  | k + 1, p =>
    let r := readNats bs k (vnext bs p)
    (vget bs p :: r.1, r.2)

/-- A state hint `litMask #levels level*`. -/
def readHint (bs : @& ByteArray) (p : Nat) : Hint × Nat :=
  let p1 := vnext bs p
  let r := readNats bs (vget bs p1) (vnext bs p1)
  ((vget bs p, r.1), r.2)

/-- `k` state hints. -/
def readHints (bs : @& ByteArray) : Nat → Nat → List Hint
  | 0, _ => []
  | k + 1, p =>
    let r := readHint bs p
    r.1 :: readHints bs k r.2

/-- `#hints hint*`. -/
def hintsAt (bs : @& ByteArray) (p : Nat) : List Hint := readHints bs (vget bs p) (vnext bs p)

/-- An exact state `vector hint`. -/
def xStateAt (bs : @& ByteArray) (p : Nat) : Nat × Hint := (vget bs p, (readHint bs (vnext bs p)).1)

/-- A cell by its box index. -/
def cellAt (I : Instance) (bs : @& ByteArray) (p : Nat) : Pos := posOf I.box.sy I.box.sz (vget bs p)

/-- `k` walks `#cells cell*`, and the position after them. -/
def readWalks (I : Instance) (bs : @& ByteArray) : Nat → Nat → List (List Pos) × Nat
  | 0, p => ([], p)
  | k + 1, p =>
    let c := readNats bs (vget bs p) (vnext bs p)
    let r := readWalks I bs k c.2
    (c.1.map (posOf I.box.sy I.box.sz) :: r.1, r.2)

/-- A drive leaf `lever #walks walk* end at`. -/
def xdrvAt (I : Instance) (bs : @& ByteArray) (a : Array Nat) (p : Nat) : Bool :=
  let l := cellAt I bs p
  let p1 := vnext bs p
  let r := readWalks I bs (vget bs p1) (vnext bs p1)
  let e := vget bs r.2
  let q := cellAt I bs (vnext bs r.2)
  let x : XEnd := match e with
    | 0 => .lever q
    | 1 => .top q
    | _ => .lev q
  xdrvOk I (arrDom I.box a) l r.1 x

/-! ## The node interpreter -/

/-- The parameters every node reads: quota precomputation, lemma cells and bound,
instance, box cells, `2 ^ n`, output dependency counts, budget, bytes. -/
structure Env where
  qp : Nat × Nat × Nat
  L : Array (List Nat)
  lim : Nat
  I : Instance
  cells : List Pos
  N : Nat
  deps : List Nat
  b : Nat
  bs : ByteArray

/-- A leaf with tag `tag` whose fields start at `p`. -/
def leafB (E : @& Env) (tag p : Nat) (a : Array Nat) : Bool :=
  match tag with
  | 0 => checkL props E.I E.b a.toList (.bound (vget E.bs p))
  | 1 =>
    let f := vget E.bs p
    if f == E.qp.1 then quotaA E.I E.b E.qp.2 a else quotaOk E.I E.b f (toDom E.I.box a.toList)
  | 2 => countA E.I E.b a .budget
  | 3 => countA E.I E.b a .levers
  | 4 => countA E.I E.b a .noOut
  | 5 => (propagateA E.I.box.sx E.I.box.sy E.I.box.sz a (fixFuel a.size)).1
  | 6 =>
    let p1 := vnext E.bs p
    let p2 := vnext E.bs p1
    countA E.I E.b a (.noTorch (vget E.bs p) (vget E.bs p1) (vget E.bs p2))
  | 12 => semA E.I E.cells E.N E.b (hintsAt E.bs p) a
  | 13 => compA E.I E.cells E.N E.deps (hintsAt E.bs (vnext E.bs p)) a (vget E.bs p)
  | 14 => reachOk E.I E.b (arrDom E.I.box a)
  | 15 => xsemA E.I E.cells E.b (xStateAt E.bs p) a
  | 16 => xcompA E.I E.cells (xStateAt E.bs (vnext E.bs p)) a (vget E.bs p)
  | 17 => xdrvAt E.I E.bs a p
  | _ => false

/--
The tree at byte position `p`, from the array assignment `a`. Pre-order: `fix` (tag 8)
is followed by its child, `split` (tag 11: cell index, mask, offset) by its `yes`
child; its `no` child starts `offset` bytes after the fields. `ref` (tag 9) needs
`i < lim`. Above depth `par` a split checks its `no` side in a `Task`.
-/
def chkB (E : @& Env) : Nat → Nat → Nat → Array Nat → Bool
  | 0, _, _, _ => false
  | fuel + 1, par, p, a =>
    let tag := vget E.bs p
    let p1 := vnext E.bs p
    if tag = 8 then
      let r := propagateA E.I.box.sx E.I.box.sy E.I.box.sz a (fixFuel a.size)
      r.1 || chkB E fuel par p1 r.2
    else if tag = 9 then
      let i := vget E.bs p1
      if i < E.lim then
        match E.L[i]? with
        | some c => subL a.toList c
        | none => false
      else false
    else if tag = 11 then
      let k := vget E.bs p1
      let p2 := vnext E.bs p1
      let m := vget E.bs p2
      let p3 := vnext E.bs p2
      let p4 := vnext E.bs p3
      let pn := p4 + vget E.bs p3
      if k < E.I.box.size then
        match par with
        | 0 => chkB E fuel 0 p4 (narrowA a k m) && chkB E fuel 0 pn (narrowA a k (allKinds ^^^ m))
        | par + 1 =>
          let tn := Task.spawn fun _ => chkB E fuel par pn (narrowA a k (allKinds ^^^ m))
          chkB E fuel par p4 (narrowA a k m) && tn.get
      else false
    else leafB E tag p1 a

/-- Lemma cells at a byte position (`size` varints). -/
def lemmaCells (bs : ByteArray) (size p : Nat) : List Nat := (readNats bs size p).1

/-- The depth bound of every tree. -/
def treeFuel : Nat := 4096

/-- Lemma `i` (at byte position `offs[i]`: its cells, then its tree) checks against
the lemmas before it. -/
def lemmaOkB (qp : @& Nat × Nat × Nat) (L : @& Array (List Nat)) (I : @& Instance) (b : @& Nat)
    (bs : @& ByteArray) (offs : @& Array Nat) (i : Nat) : Bool :=
  match L[i]?, offs[i]? with
  | some c, some o =>
    let I' := cpI I i
    c.length == I.box.size &&
      chkB ⟨cpQ qp i, L, i, I', I'.box.cells, 2 ^ I'.n, I'.outs.map (depCount I'.n), b, bs⟩
        treeFuel 0 (readNats bs I.box.size o).2 c.toArray
  | _, _ => false

/--
**The fast S5 checker.** `offs` are the byte positions of the lemmas, `root` that of
the root tree. The lemmas run in `threads + 1` `Task`s, the root with `par` levels of
parallel splits.
-/
def checkFastS5 (I : Instance) (b : Nat) (bs : ByteArray) (offs : Array Nat) (root : Nat)
    (threads par : Nat) : Bool :=
  let qp := (quotaFuel, quotaPre I quotaFuel)
  let L := offs.map (lemmaCells bs I.box.size)
  parAll threads (List.range offs.size) (lemmaOkB qp L I b bs offs) &&
    chkB ⟨qp, L, L.size, I, I.box.cells, 2 ^ I.n, I.outs.map (depCount I.n), b, bs⟩
      treeFuel par root (baseList I.box).toArray

/-! ## Soundness -/

section Sound

variable {I : Instance} {b : Nat}

theorem ext_arr {w : World} (hreal : Realizes I w) {a : Array Nat} (hext : ExtA I.box a.toList w)
    (hlen : a.size = I.box.size) : Ext (arrDom I.box a) w := by
  have e : arrDom I.box a = arrDom I.box a.toList.toArray := by simp
  rw [e, arrDom_toArray]
  exact ext_toDom hreal hext (by simpa using hlen)

/-- What `chkB` needs of its environment. -/
structure EnvOk (E : Env) (I : Instance) (b : Nat) : Prop where
  qp : E.qp.2 = quotaPre I E.qp.1
  I_eq : E.I = I
  cells : E.cells = I.box.cells
  N : E.N = 2 ^ I.n
  deps : E.deps = I.outs.map (depCount I.n)
  b_eq : E.b = b
  L : ∀ i < E.lim, ∀ c, E.L[i]? = some c → RefutedX I b c

theorem leafB_sound {E : Env} (hE : EnvOk E I b) {w : World} (hreal : Realizes I w)
    (hx : DustExact w) (hb : blocks w I.box.cells ≤ b) (tag p : Nat) (a : Array Nat)
    (h : leafB E tag p a = true) (hext : ExtA I.box a.toList w) (hlen : a.size = I.box.size) :
    False := by
  obtain ⟨hqp, rfl, hc, hN, hdeps, rfl, -⟩ := hE
  have hlen' : a.toList.length = E.I.box.size := by simpa using hlen
  have hd := ext_toDom hreal hext hlen'
  unfold leafB at h
  dsimp only at h
  split at h
  · exact checkL_sound hreal hb _ _ h hext hlen'
  · split at h
    · rename_i hf
      simp only [beq_iff_eq] at hf
      rw [quotaA_eq hlen, hqp, ← hf, quotaFast_eq] at h
      have := quota_sound hreal hd h
      omega
    · have := quota_sound hreal hd h
      omega
  · exact checkL_sound hreal hb _ _ (countA_eq hlen _ _ h) hext hlen'
  · exact checkL_sound hreal hb _ _ (countA_eq hlen _ _ h) hext hlen'
  · exact checkL_sound hreal hb _ _ (countA_eq hlen _ _ h) hext hlen'
  · obtain ⟨hdd, -, -⟩ := propagate_sound hreal hext hlen' (fixFuel a.size)
    obtain ⟨e1, -⟩ := propagateA_eq (sx := E.I.box.sx) (sy := E.I.box.sy) (sz := E.I.box.sz) a
      (fixFuel a.size)
    rw [e1, hdd] at h
    cases h
  · exact checkL_sound hreal hb _ _ (countA_eq hlen _ _ h) hext hlen'
  · rw [hc, hN, semA_eq hlen] at h
    exact semOk_sound hreal hb hd h
  · rw [hc, hN, hdeps, compA_eq hlen] at h
    exact compOk_sound hreal (ext_arr hreal hext hlen) h
  · exact reachOk_sound hreal hb (ext_arr hreal hext hlen) h
  · rw [hc, xsemA_eq hlen] at h
    exact xsemOk_sound hreal hx hb hd h
  · rw [hc, xcompA_eq hlen] at h
    exact xcompOk_sound hreal hx (ext_arr hreal hext hlen) h
  · unfold xdrvAt at h
    exact xdrvOk_sound hreal hx (ext_arr hreal hext hlen) h
  · cases h

theorem chkB_sound {E : Env} (hE : EnvOk E I b) {w : World} (hreal : Realizes I w)
    (hx : DustExact w) (hb : blocks w I.box.cells ≤ b) :
    ∀ (fuel par p : Nat) (a : Array Nat), chkB E fuel par p a = true →
      ExtA I.box a.toList w → a.size = I.box.size → False := by
  intro fuel
  induction fuel with
  | zero => intro par p a h; simp [chkB] at h
  | succ fuel ih =>
    intro par p a h hext hlen
    have hI := hE.I_eq
    have hlen' : a.toList.length = I.box.size := by simpa using hlen
    simp only [chkB] at h
    by_cases h8 : vget E.bs p = 8
    · -- fix
      simp only [h8, ite_true] at h
      obtain ⟨hd, he, hl⟩ := propagate_sound hreal hext hlen' (fixFuel a.size)
      obtain ⟨e1, e2⟩ := propagateA_eq (sx := I.box.sx) (sy := I.box.sy) (sz := I.box.sz) a
        (fixFuel a.size)
      rw [hI] at h
      simp only [e1, hd, Bool.false_or] at h
      refine ih par _ _ h (by rw [e2]; exact he) ?_
      rw [← Array.length_toList, e2]; exact hl
    by_cases h9 : vget E.bs p = 9
    · -- ref
      simp only [h8, ite_false] at h
      simp only [h9, ite_true] at h
      generalize vget E.bs (vnext E.bs p) = i at h
      by_cases hi : i < E.lim
      case neg => simp only [hi, ite_false] at h; cases h
      simp only [hi, ite_true] at h
      split at h
      · rename_i c hc
        exact hE.L _ hi c hc w hreal hx hb (hext.sub h)
      · cases h
    by_cases h11 : vget E.bs p = 11
    · -- split
      simp only [h8, h9, ite_false] at h
      simp only [h11, ite_true] at h
      rw [hI] at h
      generalize vget E.bs (vnext E.bs p) = k at h
      generalize vget E.bs (vnext E.bs (vnext E.bs p)) = m at h
      by_cases hk : k < I.box.size
      case neg => simp only [hk, ite_false] at h; cases h
      simp only [hk, ite_true] at h
      have hp := contains_posOf hk
      have hci := cellIdx_posOf hk
      have hy : ∀ par' p' m, chkB E fuel par' p' (narrowA a k m) = true →
          m.testBit (kindIdx (w (posOf I.box.sy I.box.sz k))) = true → False := by
        intro par' p' m hq hm
        obtain ⟨he, hl⟩ := hext.narrow hlen' hp hm
        rw [hci] at he hl
        exact ih par' p' _ hq (by rw [narrowA_toList]; exact he) (by rw [narrowA_size]; exact hlen)
      have hn : ∀ par' p' m, chkB E fuel par' p' (narrowA a k (allKinds ^^^ m)) = true →
          m.testBit (kindIdx (w (posOf I.box.sy I.box.sz k))) = false → False := by
        intro par' p' m hq hm
        have hm' : (allKinds ^^^ m).testBit (kindIdx (w (posOf I.box.sy I.box.sz k))) = true := by
          simp [Nat.testBit_xor, allKinds_testBit, hm]
        exact hy par' p' _ hq hm'
      cases par with
      | zero =>
        simp only [Bool.and_eq_true] at h
        obtain ⟨h1, h2⟩ := h
        cases hm : m.testBit (kindIdx (w (posOf I.box.sy I.box.sz k)))
        · exact hn _ _ _ h2 hm
        · exact hy _ _ _ h1 hm
      | succ par =>
        simp only [Bool.and_eq_true, Task.spawn] at h
        obtain ⟨h1, h2⟩ := h
        cases hm : m.testBit (kindIdx (w (posOf I.box.sy I.box.sz k)))
        · exact hn _ _ _ h2 hm
        · exact hy _ _ _ h1 hm
    · -- leaves
      simp only [h8, h9, h11, ite_false] at h
      exact leafB_sound hE hreal hx hb _ _ a h hext hlen

/-- Every lemma of an accepted table is refuted (strong induction on its index). -/
theorem lemmasB_refuted {bs : ByteArray} {offs : Array Nat} {qp : Nat × Nat × Nat}
    (hqp : qp.2 = quotaPre I qp.1)
    (h : ∀ i < offs.size,
      lemmaOkB qp (offs.map (lemmaCells bs I.box.size)) I b bs offs i = true) :
    ∀ n : Nat, ∀ i < n, ∀ c, (offs.map (lemmaCells bs I.box.size))[i]? = some c →
      RefutedX I b c := by
  intro n
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    intro i hi c hc
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
    · exact ih i hi c hc
    · have hi' : i < offs.size := by
        rw [Array.getElem?_map] at hc
        cases he : offs[i]? with
        | none => rw [he] at hc; cases hc
        | some _ => exact (Array.getElem?_eq_some_iff.1 he).1
      have hok := h i hi'
      unfold lemmaOkB at hok
      rw [hc] at hok
      split at hok
      · rename_i c' o hc' ho
        cases hc'
        rw [cpQ_eq, cpI_eq] at hok
        simp only [Bool.and_eq_true, beq_iff_eq] at hok
        intro w hreal hx hb hext
        refine chkB_sound (E := ⟨qp, _, i, I, I.box.cells, 2 ^ I.n, I.outs.map (depCount I.n), b, bs⟩)
          ⟨hqp, rfl, rfl, rfl, rfl, rfl, ih⟩ hreal hx hb _ _ _ c.toArray hok.2
          (by simpa using hext) (by simpa using hok.1)
      · cases hok

/--
**Soundness of the fast S5 checker.** For any bytes and any offsets: an accepted
certificate shows that no exact layout (realizing `I` and `DustExact`) has at most
`b` blocks.
-/
theorem checkFastS5_sound {bs : ByteArray} {offs : Array Nat} {root threads par : Nat}
    (h : checkFastS5 I b bs offs root threads par = true) : NoExactLayoutWithin I b := by
  rintro ⟨w, hreal, hx, hb⟩
  unfold checkFastS5 at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨hl, hr⟩ := h
  have hall := parAll_sound hl
  have hlem := lemmasB_refuted (I := I) (b := b) (bs := bs) (offs := offs) rfl
    (fun i hi => hall i (List.mem_range.2 hi)) (offs.map (lemmaCells bs I.box.size)).size
  exact chkB_sound ⟨rfl, rfl, rfl, rfl, rfl, rfl, hlem⟩ hreal hx hb _ _ _ _ hr
    (by simpa using extA_base) (by simp [baseList])

end Sound

/-- **Fast S5 certificate + default-Φ witness ⇒ the default-Φ optimum.** -/
theorem phiOpt_default_of_checkFastS5 {cfg : OrderConfig} (fl : PhiMirror.Flags) {bx : Box}
    {n : Nat} {masks : List Nat} {b : Nat} {bs : ByteArray} {offs : Array Nat}
    {root threads par : Nat}
    (h : checkFastS5 (ttInst bx n masks) b bs offs root threads par = true)
    {cells : List (Pos × Nat)} (hw : phiWitOk Mode.formula cfg bx n masks (b + 1) cells = true) :
    PhiOpt Mode.formula cfg fl bx n masks (b + 1) :=
  phiOpt_default_of_exact fl (checkFastS5_sound h) hw

/-! ## The instance of a binary certificate, and the default-Φ NAND -/

/-- The reader's output functions (`SearchTreeFormat.maskFn`, literal moduli for small
`n`) are the truth-table functions of `ttInst`. -/
theorem maskFn_eq (n mask : Nat) : SearchTreeFormat.maskFn n mask = ttFn n mask := by
  funext x
  match n with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl
  | 3 => rfl
  | 4 => rfl
  | _ + 5 => rfl

/-- The instance `search-check-fast` builds from an `s5-search-tree-bin/1` header is
`ttInst`. -/
theorem binInst_eq (bx : Box) (n : Nat) (masks : List Nat) :
    (⟨bx, n, masks.map (SearchTreeFormat.maskFn n)⟩ : Instance) = ttInst bx n masks := by
  have : SearchTreeFormat.maskFn n = ttFn n := funext (maskFn_eq n)
  simp only [ttInst, this]

/-- **A VERIFIED `.s5b` certificate + default-Φ witness ⇒ the default-Φ optimum**, with the
instance exactly as `search-check-fast` reads it from the header. -/
theorem phiOpt_default_of_checkFastS5_bin {cfg : OrderConfig} (fl : PhiMirror.Flags) {bx : Box}
    {n : Nat} {masks : List Nat} {b : Nat} {bs : ByteArray} {offs : Array Nat}
    {root threads par : Nat}
    (h : checkFastS5 ⟨bx, n, masks.map (SearchTreeFormat.maskFn n)⟩ b bs offs root threads par = true)
    {cells : List (Pos × Nat)} (hw : phiWitOk Mode.formula cfg bx n masks (b + 1) cells = true) :
    PhiOpt Mode.formula cfg fl bx n masks (b + 1) := by
  rw [binInst_eq] at h
  exact phiOpt_default_of_checkFastS5 fl h hw

/-- A 9-block NAND in 2x4x3 that is a default-mode Φ solution: the library's AND
(`and_243`) without its output torch, read at the solid it inverted, through a dust on
top. Levers `a` (east wall of `(1, 2, 0)`) and `b` (floor, on `(1, 0, 1)`); the torches
`¬a` under `(1, 3, 1)` and `¬b` through the repeater into `(1, 3, 1)` OR into that solid
without any dust merge. -/
def nand9Cells : List (Pos × Nat) :=
  [(⟨0, 2, 0⟩, 13), (⟨1, 0, 1⟩, 1), (⟨1, 0, 2⟩, 12), (⟨1, 1, 1⟩, 6), (⟨1, 2, 0⟩, 1),
    (⟨1, 2, 1⟩, 10), (⟨1, 3, 0⟩, 6), (⟨1, 3, 1⟩, 1), (⟨1, 3, 2⟩, 2)]

/-- The 9-block NAND passes the default-mode witness check (kernel-checked). -/
theorem nand9_phiWit_default :
    phiWitOk Mode.formula cfgDefault nand8Box 2 [7] 9 nand9Cells = true := by
  decide +kernel

/--
**NAND2 in 2x4x3: the default-Φ optimum is 9 blocks**, for every flag setting, given
that `checkFastS5` accepts a budget-8 certificate for the instance read from its header
(`search-check-fast` prints `VERIFIED … budget 8` for `s6-nand2-2x4x3-b8.s5b`,
`docs/search_driver.md` §10). The hypothesis is the compiled checker's run; nothing
here uses SAT.
-/
theorem nand9_phiOpt_default {bs : ByteArray} {offs : Array Nat} {root threads par : Nat}
    (h : checkFastS5 ⟨nand8Box, 2, [7].map (SearchTreeFormat.maskFn 2)⟩ 8 bs offs root threads par = true)
    (fl : PhiMirror.Flags) : PhiOpt Mode.formula cfgDefault fl nand8Box 2 [7] 9 :=
  phiOpt_default_of_checkFastS5_bin fl h nand9_phiWit_default

end RedstoneFormal.Search.FastS5
