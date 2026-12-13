# `exact-core`: Aeneas로 검증한 Rust 전파와 S1 검사기 (트랙 S1)

> 과거 실험의 환경변수 명령은 [설정 변환 도구](../tools/spec_search/README.md#실험-설정)로 JSON으로 옮긴 뒤 실행한다.
> 최신 프로필과 하한은 [Spec 탐색](spec_search.md)에서 확인할 수 있다.


`docs/fast_optimal_roadmap.md` 3.2–3.4절 트랙 S의 두 번째 단계다. S0(`docs/search_proof_trees.md`)의 증명 트리 검사기 위에

1. 탐색 핵심(칸 마스크, 받침·부착 전파, 하한 잎)을 Aeneas 부분집합만 쓰는 순수 Rust crate `crates/exact-core`로 옮기고,
2. Charon/Aeneas로 Lean에 번역해 **Rust 전파 = Lean 쌍둥이 함수**와 **Rust 전파의 건전성**을 증명했고,
3. 방출기가 `exact-core`를 쓰게 바꾸고, 검사기에 전체 상자 고정점 노드 `fix`/`dead`와 칸 목록 표현을 더했다.

SAT는 이 트랙에서 쓰지 않는다.

| 파일 | 내용 |
|---|---|
| `crates/exact-core/src/lib.rs` | 순수 Rust: 상자·이웃, `prune_support`/`prune_attach`/`force_toward`/`sweep_cell`/`sweep`/`propagate`/`fix_fuel`, 하한 `block_bound_supp`(n ≤ 2, u32 비트집합, 그 밖은 0) |
| `formal-aeneas/ExactCore.lean` | Aeneas가 만든 번역(`./extract.sh`, `--check`로 최신 여부 확인) |
| `formal-aeneas/AeneasBridge/ExactCoreProp.lean` | 번역 = 쌍둥이 증명, `rust_propagate_sound`, 하한 다리 명제 `BoundAgrees` |
| `formal-aeneas/AeneasBridge/ExactCoreBound.lean` | `BoundAgrees`의 증명 `boundAgrees`(Rust `block_bound_supp` = Lean `blockBoundSupp`, 2.4절), 표현 범위 전체 `boundAgreesLe2`, 모든 입력 `boundTotal`/`boundLe`, 이어 붙인 건전성 `rust_bound_sound`(2.5절) |
| `formal/RedstoneFormal/SearchCore.lean` | Lean 쌍둥이 `Search.Core`(Rust와 같은 모양의 목록 함수), 위치↔색인 보조정리, `propagate_sound` |
| `formal/RedstoneFormal/SearchCheckS1.lean` | 칸 목록 검사기 `checkL`/`checkS1`, `checkS1_sound`, 커널 예제 |
| `formal/RedstoneFormal/SearchCheck.lean` | `Tree`에 `fix t`, `dead` 생성자 추가(S0 검사기는 이 둘을 거부) |
| `formal/SearchTreeCheck.lean` | `format: "s1-search-tree/1"`이면 `checkS1`로 검사 |
| `src/.../spec_search/fast_opt_s1.rs` | 시험 전용 방출기(S0 탐색을 `exact-core` 위로 옮김), 하한 차분 시험 |

## 1. 구조: 쌍둥이와 다리

```
Rust exact_core::propagate ──Aeneas──▶ ExactCore.lean (exact_core.propagate)
                                          │  propagate_spec  (formal-aeneas, 증명)
                                          ▼
                           Search.Core.propagate (formal, Lean 쌍둥이)
                                          │  propagate_sound (formal, 증명)
                                          ▼
                       S0 명세 Realizes / Ext 에 대해 값을 지우지 않음
```

S0 문서 7절은 "옮긴 함수를 `Propagator.run`에 넣고 `formal-aeneas`에서 `checkWith`를 부른다"를 계획했다. 실제로는 다르게 했다.

- `formal-aeneas`는 Mathlib에 의존한다. `lake exe`로 검사기를 만들려면 Mathlib 전체의 컴파일된 목적 파일이 필요해서
  이 저장소의 설정(Mathlib `.olean`만 받음)으로는 실행 파일을 만들 수 없었다. Aeneas의 루프 번역은 `partial_fixpoint`라
  커널이 평가하지도 못한다(아래 3절). 그래서 Aeneas 번역 자체를 검사기 안에서 돌리는 길은 막혔다.
- 대신 `formal/`에 Rust와 **같은 모양**의 Lean 함수(쌍둥이, `Search.Core`)를 두고, 검사기는 쌍둥이를 돌리며,
  건전성(`propagate_sound`)은 쌍둥이에 대해 `formal/`에서 증명한다. `formal-aeneas`는 "Aeneas 번역 = 쌍둥이"를 증명한다.
- `formal-aeneas`는 `formal/`을 가져오므로(`import RedstoneFormal.SearchCheckS1`) 두 정리를 이은
  `rust_propagate_sound`를 실제로 증명한다. 반대 방향(`formal/`이 `formal-aeneas`를 가져옴)은 Mathlib 때문에 하지 않는다.

그래서 검사기의 판정은 Rust를 믿지 않는다(검사기는 Lean 쌍둥이를 스스로 계산한다). Rust 쪽 증명이 주는 것은
**완전성**이다. 방출기가 `fix` 노드를 쓸 때 Rust가 계산한 마스크와 검사기가 다시 계산한 마스크가 같으므로,
방출기의 탐색이 검사기와 어긋나 트리가 거부되는 일이 없다. 그리고 Rust 전파를 다른 곳(장래의 자체 탐색기 S2)에서
가지치기에 쓸 때, 그 가지치기가 최적해를 잃지 않는다는 것이 `rust_propagate_sound`다.

## 2. 증명한 것

### 2.1 Lean 쌍둥이의 건전성 (`formal/RedstoneFormal/SearchCore.lean`)

칸 마스크 목록 `a`(색인 `(x·sy + y)·sz + z`)가 세계 `w`를 허용한다는 것은

```lean
def ExtA (bx : Box) (a : List Nat) (w : World) : Prop :=
  ∀ i < a.length, (a[i]!).testBit (kindIdx (w (posOf bx.sy bx.sz i))) = true
```

이다. 주 정리:

```lean
theorem propagate_sound (hreal : Realizes I w) {a} (hext : ExtA I.box a w)
    (hlen : a.length = I.box.size) (fuel) :
    (propagate I.box.sx I.box.sy I.box.sz a fuel).1 = false ∧
      ExtA I.box (propagate ...).2 w ∧ (propagate ...).2.length = I.box.size
```

즉 `I`를 실현하고 `a`를 확장하는 세계가 있으면 전파는 죽음(`dead`)을 보고하지 않고, 결과 마스크도 그 세계를 허용한다.
쓰는 물리 가정은 S0 명세의 `DustOnSolid`, `RepeaterOnSolid`, `Attached`(바닥 토치·레버는 아래 블록, 벽 토치·벽 레버는 붙은 블록)와
상자 밖 공기뿐이다. 하위 정리: `pruneSupport_sound`(아래가 블록일 수 없으면 가루·리피터·바닥 토치·바닥 레버 제거),
`pruneWall_sound`/`pruneAttach_sound`(붙을 칸이 블록일 수 없으면 그 방향 벽 토치·벽 레버 제거),
`forceToward_sound`(칸이 받침을 요구하는 종류뿐이면 받침 칸을 블록으로 고정), `sweepCell_sound`, `sweep_sound`, `propLoop_sound`.
위치↔색인 대응(`posOf_cellIdx`, `cellIdx_posOf`, `neighbor_spec`)은 같은 파일에 있다.

### 2.2 검사기 (`formal/RedstoneFormal/SearchCheckS1.lean`)

```lean
theorem checkS1_sound {I b t} (h : checkS1 I b t = true) : NoLayoutWithin I b
```

`checkL`은 부분 배정을 칸 마스크 목록으로 들고 다닌다. `fix t`는 `propagate`를 `fixFuel (칸 수) = 칸·17 + 1`번까지 돌리고
(바뀌는 쓸기는 종류 하나 이상을 지우므로 이 연료면 고정점에 닿는다. 다만 건전성은 연료와 무관하다), 죽으면 그 자리에서 받아들이고
아니면 `t`를 이어 검사한다. `dead`는 전파가 죽음을 보고하는 잎이다. `split`, 등록된 전파기(`prop`), 그리고 S0의 모든 잎은
목록을 `toDom`으로 `Dom`으로 바꿔 S0의 `checkAt_sound`를 그대로 재사용한다.

### 2.3 Aeneas 번역 = 쌍둥이 (`formal-aeneas/AeneasBridge/ExactCoreProp.lean`)

모든 명세는 Aeneas의 WP 형식(`f args ⦃ r => ... ⦄`)이다. 즉 **실패(패닉, 넘침, 범위 밖 색인) 없이 끝나고** 값이 쌍둥이와 같다.
가정은 `i < sx·sy·sz = masks.length ≤ usize::MAX`뿐이다.

| 정리 | 내용 |
|---|---|
| `neighbor_spec'` | `neighbor`(div/mod 좌표, 경계 검사) = `Core.neighbor` |
| `allows_solid_spec`, `prune_support_spec`, `prune_attach_spec` | 가지치기 둘 |
| `force_toward_spec` | 받침 칸 고정(상태 `CHANGED`/`DEAD`/0과 새 목록) |
| `sweep_cell_spec` | 한 칸 처리(가지치기, 상태, 다섯 방향 고정) |
| `sweep_loop_spec`, `sweep_spec` | 전체 상자 한 번 쓸기(`termination_by size − i`) |
| `propagate_loop_spec`, `propagate_spec` | 고정점 루프(`termination_by fuel − r`, `r + 1` 넘침 없음) |
| `fix_fuel_spec` | `cells·17 + 1 ≤ usize::MAX`이면 `Core.fixFuel` |
| `rust_propagate_sound` | 위 둘을 이어: Rust `propagate`는 `dead = false`, 결과가 여전히 `w`를 허용, 길이 보존 |

`#print axioms` 가드(`formal-aeneas/AeneasBridge.lean`, `formal/RedstoneFormal/Audit.lean`): 모두
`[propext, Classical.choice, Quot.sound]` 또는 그 부분집합이다. `sorry`, `native_decide`, Aeneas 모델의 공리는 없다.

### 2.4 하한 잎: Rust `block_bound_supp` = `blockBoundSupp` (`formal-aeneas/AeneasBridge/ExactCoreBound.lean`)

```lean
def BoundAgrees : Prop :=
  ∀ (n : U32) (fs : Slice U32) (fuel : U32), n.val ≤ 2 → 1 ≤ n.val →
    (∀ f ∈ fs.val, f.val < 2 ^ 2 ^ n.val) →
    block_bound_supp n fs fuel ⦃ r =>
      r.val = RedstoneFormal.Domain.blockBoundSupp n.val (vals fs.val) fuel.val ⦄

theorem boundAgrees : BoundAgrees
```

즉 입력 1–2개, 마스크가 `2^2^n` 미만인 임의의 목록, **임의의 연료**(`u32` 전체)에서 Rust 하한 함수는
실패(패닉, 넘침, 범위 밖 색인) 없이 끝나고 Lean 명세 `blockBoundSupp`(`Domain/SupportBound.lean`)와 같은 값을 낸다.
명세 자체를 바꾸지 않았고, 쌍둥이 함수도 두지 않았다. Aeneas 번역을 명세에 직접 잇는다.

증명의 짜임.

- **루프마다 접기(fold) 한 개.** 횟수 루프(`in_mask`, `add_or`, `input_clo`, `closure`, `any_one`, `expand_into`, `meets_all`)는
  `List.range' i (N − i)` 위의 `foldl`/`any`/`all`로, 슬라이스·벡터 루프(`push_unique`, `next_level`, `all_in`, `covers_at`,
  `wire_forced`, `any_supp`, `support_forced`, `masks_ok`)는 `List.drop i` 위의 것으로 적고, 루프 명세는
  `termination_by` 위의 재귀 정리 하나다(전파 쪽 `sweep_loop_spec`과 같은 방식). 비트 검사 `(c >> x) & 1 == 1`은
  `Nat.testBit`로 바꾼다(`bit_one_iff`, `bit_zero_iff`). 이 접기들이 명세의 `toMask`, `addOr`, `cloOf`, `closure`,
  `members` 필터, `(0 :: members).any`와 같다는 것은 순수 보조정리(`toMask_foldl`, `addOr_eq`, `cloOf_inputs`,
  `closure_eq`, `anyOne_eq`)다.
- **수준(level)은 집합으로만 같다.** Rust는 `push_unique`("없으면 뒤에 붙임")로 다음 수준을 만들고 명세는
  `flatMap … |>.eraseDups`다. 목록 순서는 증명하지 않고, Rust 수준 `lvlR`의 원소가 `lvl`/`lvlWF`의 원소와 같다는 것만
  증명한다(`mem_lvlR_false`, `mem_lvlR_true`). `coversAt`, `wireForced`, `supportForced`는 수준을 `any`/`all`로만 읽으므로
  이것으로 충분하다(`any_congr_mem`, `all_congr_mem`).
- **`Vec::push`의 길이 조건.** Aeneas의 `push`는 `len < usize::MAX`를 요구한다. 수준 목록은 중복이 없고 원소가
  `2^16` 미만(`Inv`)이므로 길이가 `2^16` 이하다(`Inv.length_le`, `List.Nodup.length_le_of_subset`).
- **연료 넘침.** `min_gates`는 아무 수준도 덮지 못하면 `fuel + 1`을 돌려준다. `fuel = u32::MAX`면 넘친다.
  그런데 어떤 마스크 목록이든 `d₀ ≤ 6`인 수준이 덮는다(`covers_exists`): `n = 2`는 여섯 단계
  `¬a, ¬b, ¬a∧¬b, a∧b, a∧¬b, ¬a∧b`(마스크 5, 3, 1, 8, 2, 4, 각 단계는 `mem_lvl_step` + `decide +kernel`)의 OR 폐포가
  16개 마스크 전부이고, `n = 1`은 인버터 하나로 충분하다. 그래서 루프는 `d₀`에서 멈추고(`min_gates_loop_spec`,
  `minGates_le`), `N ≤ 6`이라 `n + N + max 1 N + w + supp ≤ 17`도 넘치지 않는다.
- 공리 가드: `boundAgrees`, `block_bound_spec`, `covers_exists` 모두 `[propext, Classical.choice, Quot.sound]`
  (`formal-aeneas/AeneasBridge.lean`).

**Rust 변경(동작 동일).** `num_masks`와 `in_mask`의 `1 << n`, 루프 변수 `x`에 타입 표기가 없어 Rust가 `i32`로 추론했고,
번역에 부호 있는 시프트(`1#i32 <<< n`, `1#u32 <<< (i : I32)`)가 생겼다. 부호 있는 시프트의 Aeneas 의미론(비트벡터 기반,
음수 시프트 실패)을 다루는 대신 `let cases: u32 = 1 << n;`, `let mut x: u32 = 0;`으로 `u32`를 명시했다. 값은 `n ≤ 2`에서
같고, 공개 함수 이름과 시그니처는 그대로다. `extract.sh`로 다시 번역했고(`--check` 통과), 전파 쪽 증명은 손대지 않고 그대로 선다.

### 2.5 트랙 S1b: 표현 범위 전체와 모든 입력 (`ExactCoreBound.lean` 끝)

2.4절은 `1 ≤ n ≤ 2`만 다뤘다. S1b는 다리를 Rust 함수가 받는 **모든 입력**으로 넓혔다. Rust 코드는 바꾸지 않았다
(모듈 문서 주석 다섯 줄만 같은 줄 수로 고쳤고, `extract.sh --check`로 번역이 그대로임을 확인했다).

```lean
def BoundAgreesLe2 : Prop :=        -- n = 0 포함
  ∀ (n : U32) (fs : Slice U32) (fuel : U32), n.val ≤ 2 →
    (∀ f ∈ fs.val, f.val < 2 ^ 2 ^ n.val) →
    block_bound_supp n fs fuel ⦃ r => r.val = blockBoundSupp n.val (vals fs.val) fuel.val ⦄

def BoundTotal : Prop :=            -- 모든 u32 입력
  ∀ (n : U32) (fs : Slice U32) (fuel : U32),
    block_bound_supp n fs fuel ⦃ r =>
      r.val = if n.val ≤ 2 ∧ ∀ f ∈ fs.val, f.val < 2 ^ 2 ^ n.val then
        blockBoundSupp n.val (vals fs.val) fuel.val else 0 ⦄

def BoundLe : Prop :=
  ∀ n fs fuel, block_bound_supp n fs fuel ⦃ r => r.val ≤ blockBoundSupp n.val (vals fs.val) fuel.val ⦄

theorem boundAgreesLe2 : BoundAgreesLe2      -- 증명
theorem boundAgrees : BoundAgrees            -- 이제 boundAgreesLe2의 특수한 경우(진술은 그대로)
theorem boundTotal : BoundTotal              -- 증명
theorem boundLe : BoundLe                    -- 증명
theorem rust_bound_sound ... :               -- 증명: block_bound_support의 가설 아래
    block_bound_supp n fs fuel ⦃ r => r.val ≤ blocks w cells ⦄
```

- **`n = 0`(증명).** 2.4절의 증명에서 `1 ≤ n`을 쓴 곳은 `covers_exists`(어떤 수준이 덮는다) 하나였다. `n = 0`은 입력 없는
  토치 하나(마스크 1, `S0_mem`)의 폐포가 두 마스크를 모두 덮는다(`S0_full`, `decide +kernel`). 이것으로
  `covers_exists_le2`, `min_gates_spec_le2`, `block_bound_spec_le2`를 얻고, 옛 `min_gates_spec`/`block_bound_spec`/`boundAgrees`는
  진술을 바꾸지 않은 채 새 정리에서 한 줄로 따라 나온다.
- **모든 입력(증명).** `n > 2`면 Rust는 첫 비교에서 0을 돌려준다(`num_masks`의 `1 << (1 << n)`은 부르지 않는다).
  `n ≤ 2`인데 범위 밖 마스크가 있으면 `masks_ok`가 거짓이다(`masks_ok_spec_le2`: 결과가 참 ⇔ 모든 마스크 `< 2^2^n`).
  그래서 Rust 함수는 **어떤 `u32` 입력에서도 실패(패닉, 넘침, 범위 밖 색인) 없이 끝나고**, 값은 Lean 값 또는 0이다.
- **건전성까지(증명).** `rust_bound_sound`는 `boundLe`와 `Domain.block_bound_support`(`n ≥ 1`, 유한 세계, 부착, 가루 받침,
  모든 출력 구현)를 이어, Rust가 돌려준 값이 블록 수 이하임을 말한다. 즉 Rust 하한을 어디에 쓰든(방출기, S2 탐색기의
  가지치기) 최적해를 잃지 않는다는 것이 이제 차분 시험이 아니라 정리다.

**왜 "모든 n에서 같음"이 아닌가(논증).** 다리를 `n ≥ 3`의 등식으로 넓히려면 Rust를 바꿔야 하는데, 실패 없는 등식은
얻을 수 없다고 판단했다.

1. 마스크 집합은 `2^2^n`비트 비트집합이다. `n = 3`이면 256비트라 `u32`/`u64`/`u128` 어느 기계 정수에도 들어가지 않는다.
   "u64 폭"으로 넓혀도 표현 범위는 `n ≤ 2` 그대로다(`2^2^2 = 16 ≤ 32`가 이미 u32 안이다).
2. 여러 단어 비트집합(`Vec<u64>` 등)으로 바꾸면 수준 목록(`Vec<집합>`)의 `push`가 Aeneas 모델에서 `len < usize::MAX`를
   요구한다. 지금은 "중복 없음 + 원소 `< 2^16`"으로 길이 `≤ 2^16`을 얻지만, `n = 3`이면 같은 논증의 상한이 `2^256`이라
   `usize::MAX`를 넘는다. 실패 없음을 증명하려면 수준 크기 자체의 상한(예: `n = 4`, 깊이 20에서 `C(65536, 20) ≈ 2^259` 후보)을
   따로 증명해야 하는데, 그런 상한은 참인지조차 모른다. 마스크 자체가 `u32`이므로 어떤 경우든 `n ≤ 4`(`numMasks 5 = 2^32`)가 끝이다.
3. 실용 가치가 없다. Lean 검사기의 `bound` 잎은 `blockBoundSupp`를 스스로 계산하는데, `n = 3`에서 `lvl 3 d`는 256개 마스크의
   `d`원소 부분집합을 훑으므로 커널이 끝내지 못한다. Rust 사용처(S1 방출기 `fast_opt_s1.rs`, S2 가지치기 `fast_opt_s2.rs`)도
   `n ≤ 2` 인스턴스뿐이고, `n > 2`면 0이라 아무것도 자르지 않는다(`boundLe`, 건전).

그래서 S1b의 결론은 "crate가 표현하는 범위(`n ≤ 2`) 전체에서 등식, 그 밖에서는 0이라 항상 `≤`"이고, 이것으로 검사기의
하한 잎과 Rust 하한의 모든 사용처가 차분 시험 없이 선다.

## 3. 남은 간극 (정직하게)

1. **하한 잎은 증명으로 선다**(2.4–2.5절). Rust `block_bound_supp`는 모든 입력에서 실패 없이 끝나고, `n ≤ 2`(0 포함)이고
   마스크가 범위 안이면 Lean `blockBoundSupp`와 같으며, 그 밖에서는 0이다(`boundTotal`). `n ≥ 3`의 등식은 증명하지 않았고
   표현상 불가능하다고 논증했다(2.5절). 검사기의 `bound` 잎이 Lean `blockBoundSupp`를 스스로 계산하는 구조는 그대로다.
   증명이 더하는 것은 완전성(방출기가 Rust 값으로 고른 `bound` 잎을 검사기가 거부하지 않음)과, Rust 값을 직접 쓰는 곳의
   건전성(`rust_bound_sound`)이다. 차분 시험(`exact-core` 단위 시험, `fast_opt_s1_bound_matches_block_bound`)은 회귀 시험으로 남긴다.
   **하한 쪽 신뢰 기반**: Lean 커널, Charon/Aeneas 번역의 충실성(아래 2), Aeneas 표준 라이브러리 모델(`U32`, `Slice`, `Vec`)의
   충실성. 차분 시험은 더 이상 신뢰 기반에 없다.
2. **검사기가 도는 것은 쌍둥이다.** 쌍둥이와 Aeneas 번역의 동치는 증명했지만, Aeneas/Charon 번역이 Rust 의미론을
   충실히 옮긴다는 것은 신뢰 기반이다(stage-relax와 같음, `docs/aeneas_evaluation.md`).
3. `formal/`은 `formal-aeneas`를 가져오지 않는다. 연결은 `formal-aeneas` 쪽의 `rust_propagate_sound` 한 방향이다.
4. 등록부(`props`)에는 새 전파기를 넣지 않았다. 두 전파는 `fix` 노드가 통째로 맡는다. `prop` 노드(S0 전파기)도 S1 트리에서
   여전히 받아들인다.

## 4. 측정

16코어 Mac, 단일 스레드, 2026-12-06, 예산은 모두 최적 − 1. 노드 수는 트리 전체(잎 포함).
S1은 분기 순서와 잎 규칙이 S0와 같으므로 `split`과 잎 수는 같고, 줄어든 것은 `prop` 사슬이 `fix` 하나로 접힌 몫이다.

| 인스턴스 | 모드 | S0 노드 | S1 노드 | S0 방출 | S1 방출 | S0 Lean 검사 | S1 Lean 검사(파싱 + 검사) | 결과 |
|---|---|---|---|---|---|---|---|---|
| 인버터 1x3x2 | search | 613 | 573 | 0.2 ms | 0.13 ms | 1 + 1 ms | 0 + 1 ms | VERIFIED |
| NOR2 1x4x2 | search | 4,122 | 3,706 | 1.5 ms | 0.75 ms | 3 + 7 ms | 2 + 14 ms | VERIFIED |
| NOR2 2x5x3 | search | 926,930 | 745,128 | 0.95 s | 0.21 s | 618 + 24,627 ms | 296 + 11,452 ms | VERIFIED |
| OR2/AND2/NAND2 2x4x3 | bound | — | 1 | — | < 0.3 ms | — | 0 ms | VERIFIED |

NOR2 2x5x3 S1 트리 구성: split 249,027, fix 247,073, budget 238,556, levers 10,354, noOut 118.

관찰.

- 큰 상자에서 Lean 검사는 24.6 s → 11.5 s(2.1배), 방출은 4.5배 빨라졌다. 칸 조회가 `restrict` 사슬 대신 목록 색인이기 때문이다.
  작은 상자(NOR2 1x4x2)에서는 목록 복사 비용 때문에 오히려 느리다(7 → 14 ms).
- 노드 수는 20% 줄었을 뿐이다. 트리 크기를 지배하는 것은 `split`과 `budget` 잎이고, 이것을 줄이려면 잎이 더 강해야 한다
  (G 트랙 기하 하한, 거울 대칭, S2의 클래스 네트워크 큐브).
- 남은 검사 비용은 `fix`마다 상자 전체를 다시 쓰는 것(칸 30 × 쓸기 여러 번)과 `List.set`의 선형 비용이다.
  `Array`판 쌍둥이와 작업 목록(바뀐 칸 주변만 다시 봄)이 다음 단계다. 작업 목록은 쌍둥이와 Rust를 함께 바꾸고 다시 증명해야 한다.

## 5. 재현

```bash
cargo test --release -p exact-core
cargo test --release --no-default-features --lib local_placer::spec_search::fast_opt_s1 -- --nocapture   # target/search-trees/s1-*.json
cd formal && ~/.elan/bin/lake build && ~/.elan/bin/lake exe search-check ../target/search-trees/s1-nor2-2x5x3-search-b3.json
cd formal-aeneas && ./extract.sh --check && ~/.elan/bin/lake build
```

`S1_BIG=1`을 주면 OR/AND/NAND 2x4x3의 `search` 모드 트리도 시도한다(노드 상한 `S1_CAP`, 기본 2천만).

`formal-aeneas/.lake`가 없으면 Mathlib·Aeneas 패키지 내려받기가 필요하다(`docs/aeneas_evaluation.md`의 설치 절차).
