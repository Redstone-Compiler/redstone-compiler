# Exact 배치기의 최적성 보존(지배) 규칙: 트랙 T3

2026-12-05 밤 "Exact 입력을 1초 안에 최적 증명" 목표의 트랙 T3 기록이다. 지금까지 넣은
가지치기 절(C12, C17, C18, region cut)은 모두 **해 보존**이다. 모든 배치를 남기므로
최적 증명의 UNSAT 단계에서 탐색할 배치 수가 그대로다. 이 트랙은 **최적성 보존**(지배,
dominance) 규칙을 다룬다. 배치를 버려도 되지만, 버린 배치마다 블록 수가 같거나 적은 남은
배치가 있어야 한다. 그러면 최소 블록 수와 "예산 k 안에 배치 없음" 증명이 바뀌지 않는다.

코드: Lean `formal/RedstoneFormal/Domain/Dominance.lean`, Rust
`src/transform/place_and_route/local_placer/exact/dominance.rs`(플래그
`ExactTuning::dominance`, 기본 끔), 측정 하니스 `exact/fast_opt_dominance.rs`, V 검사
`exact/representation_loss.rs::dominance_v_census`.

용어는 [`formal_layers_plan.md`](formal_layers_plan.md)를 따른다. **증명됨**은 Lean 커널이
검사하고 `Audit.lean`이 공리를 고정한 것, **측정**은 전수 열거나 벤치마크로 본 것,
**가정**은 둘 다 아닌 것이다.

## 요약

- **규칙 네 개(D1, D1′, D2, D3)를 구현했다.** 공통 인스턴스와 작은 상자 전수 열거
  모두에서 최솟값을 바꾸지 않았다.
  - D1: 고립된 고체 금지
  - D1′: 읽히지 않는 고체 금지(D1보다 강함)
  - D2: 평행 이동 앵커
  - D3: 대칭 입력 교환의 lex-leader
- **Lean으로 증명한 것.**
  - 추상층: 지배 규칙이 최적값과 모든 예산 판정을 보존한다는 틀(`OptPreserving`,
    하강 원리, 합성, lex-leader). 규칙을 D1 → D2 → lex-leader 순서로 합성한 정리
    `dominance_pipeline`.
  - 물리층(S0): 평행 이동 불변성(`settled_comp_iff`), 읽히지 않는 고체의 무영향
    (`unread_solid_settled_iff`, D1′와 D1의 물리 근거).
  - 물리층(S0): x거울 불변성(`Mirror.settled_mirror_iff`, `Mirror.implementsAll_mirror`).
    y거울·xy거울은 후속 작업에서 증명했다(`MirrorY`, `MirrorXY`,
    [`mirror_yxy.md`](mirror_yxy.md)). 기존 거울 lex-leader 규칙의 S0 근거가 모두 정리다.
  - 반례 하나: 가루 옆 고체는 지울 수 없다.
- **증명하지 않은 것.** Φ(배치기가 실제로 찾는 집합 S)가 이 사상들에 닫혀 있다는
  사실은 측정이다. 작은 상자 10개에서 S를 전수 열거해 고체 제거·평행 이동·입력 교환의
  상이 모두 S 안에 있음을 확인했다(반례 0). 거울 대칭은 S0 쪽을 x·y·xy 모두 증명했다
  (`Mirror.settled_mirror_iff`, `MirrorY.settled_mirror_iff`, `MirrorXY.settled_mirror_iff`).
  Φ가 거울에 닫혀 있다는 것은 측정이었다([`mirror_yxy.md`](mirror_yxy.md) 3절).
  **후속(T3b):** Lean으로 옮긴 Φ에 대해서는 증명됐다(`PhiMirror.phiSet_closed`,
  `PhiMirror.mirror_rule_preserving`, [`mirror_yxy.md`](mirror_yxy.md) 6절). 기본·merged
  모드 모두다. 남은 것은 Rust CNF와 Lean 전사의 일치다.
- **속도.** 1초 목표에 기여하지 못했다. 2×4×3 AND/NAND의 최적 증명은 규칙을 다 켜도
  2.3–6.4초이고, 대부분이 최적−1 예산의 마지막 UNSAT(약 5.5초)이다. 이 UNSAT은 규칙에
  따라 ±10–20% 안에서만 움직인다. D2가 가장 일관되게 줄였고(UNSAT 5–20%), D3는 단독으로
  느렸다(최대 2.8배). 전부 켠 `place`는 8 workers NAND −13%, 1 worker AND −15%,
  나머지는 ±10% 안이다. 작은 인스턴스(OR, NOR)의 UNSAT은 2–3배 빨라졌지만 ms 단위다.
  기본값은 바꾸지 않는다(5절).
- **부수 발견.**
  1. `representation_loss.rs`의 V 열거(PR #89)에 버그가 있었다. 바닥층 레버는 첫 번째
     붙는 방향만 열거했다. 고쳤고(6절), [`representation_loss.md`](representation_loss.md)
     의 수치는 다시 재야 한다.
  2. Rust 시뮬레이터의 전이 검사는 거울 대칭이 아니다. 1×4×3 NOR의 V 배치 2개는
     정착 함수가 정확히 거울상인데도 거울상이 전이 검사에서 떨어진다(4.3절).
     **후속:** 원인은 리피터 버그(99b75e9)의 레버 구동 순서 의존이었고 고친 뒤 거울
     반례는 0이다([`mirror_yxy.md`](mirror_yxy.md) 4절).

## 1. 최적성 보존의 뜻 (Lean 추상층)

`S`는 탐색 대상 배치 집합, `cost`는 블록 수, `R`은 추가 제약이다.

```text
OptPreserving S R cost := ∀ x ∈ S, ∃ y ∈ S, R y ∧ cost y ≤ cost x
```

| 정리 | 내용 |
|---|---|
| `OptPreserving.budget` | 모든 `k`에 대해 (∃x∈S, cost x ≤ k) ↔ (∃x∈S∩R, cost x ≤ k). 최적 증명의 UNSAT 단계는 R을 더해도 같은 답 |
| `OptPreserving.min_eq` | S∩R의 최솟값은 S의 최솟값 |
| `OptPreserving.of_descent` | 위반 x마다 cost를 올리지 않고 측도 μ를 줄이는 S 안의 상이 있으면 보존(자연수 강귀납) |
| `OptPreserving.of_strict` | 위반마다 S 안에 cost가 더 작은 배치가 있으면 보존(μ = cost) |
| `OptPreserving.trans` | R₁이 보존하고 R₂가 S∩R₁에서 보존하면 R₁∧R₂도 보존 |
| `lex_leader_preserving` | S와 cost를 지키는 사상 목록 gs와 키 K: `∀g∈gs, K x ≤ K (g x)`는 보존. 군 구조가 필요 없다 |
| `lex_leader_on`, `lex_leader_partial` | 사상들이 지키는 부수 제약 A 위에서도 성립. lex-leader 조건의 일부만 걸어도 보존 |
| `lexLe_iff_bin_le` | 거울 규칙의 `Same[g,i]` 사슬이 계산하는 사전순 비교는 비트 목록의 이진값 ≤. 키를 `Nat`으로 쓸 근거 |
| `dominance_pipeline` | D1(제거, cost 감소) → D2(이동, cost 같음, μ 감소, D1 유지) → lex-leader(사상이 S·D1·D2 유지)의 합성은 보존 |

`dominance_pipeline`의 가정이 곧 Rust 규칙들을 함께 켤 때의 의무다. 2절의 표는 각
가정이 무엇으로 뒷받침되는지 적는다.

## 2. 규칙

| 규칙 | 절(Rust) | 지배하는 사상 | 물리층(S0) 근거 | Φ(S) 닫힘 |
|---|---|---|---|---|
| D1 고립 고체 | `Solid(c) ⇒ ∨_{n∈N6(c)} Component(n)` | c를 공기로: cost −1 | **증명됨** `isolated_solid_settled_iff` | **측정** 반례 0 |
| D1′ 읽히지 않는 고체 | `Solid(c) ⇒` 이웃 가루 ∨ c에 붙은 토치·레버 ∨ c에서 입력을 읽는 리피터 ∨ c 위 리피터 | c를 공기로: cost −1 | **증명됨** `unread_solid_settled_iff` | **측정** 반례 0 |
| D2 평행 이동 앵커 | 바닥(z=0)에 블록. x면(x=0 또는 x=dx−1)에 블록 또는 x=1·dx−2에 x축 리피터. y도 같음 | 한 칸 낮은 면 쪽으로 이동: cost 같음 | **증명됨** `settled_comp_iff`, `implementsAll_translate` | **측정** 반례 0(수정 후) |
| D3 입력 교환 | 넷리스트 자기동형이 a↔b를 바꾸면: b 레버가 칸 c에 있으면 a 레버가 c보다 앞 칸에 | a, b 레버 교환: cost 같음 | 입력 재명명 `implementsAll_swap_symmetric`(자명) | **측정** 반례 0 |
| (기존) 거울 lex-leader | `mirror_tuples`, 토치 위치 비교 | x, y, xy 거울 | **증명됨** x `Mirror.settled_mirror_iff`, y `MirrorY.settled_mirror_iff`, xy `MirrorXY.settled_mirror_iff`(S0) | **증명됨**(Lean Φ, `PhiMirror.phiSet_closed`, [`mirror_yxy.md`](mirror_yxy.md) 6절). Rust CNF 쪽은 **측정** 반례 0(`mirror_closure.rs`) |

적용 범위:

- D2, D3, 기존 거울 규칙은 **자유 인스턴스**에서만 켠다(`dominance::free_instance`).
  기본 핀 자리이고, 고정 칸·주어진 신호·막힌 칸·carry·구동 출력이 없어야 한다.
  거울 규칙의 조건을 함수로 뺐고, `mirror_tuples`도 이 함수를 쓴다.
- D1, D1′는 고정되지 않은 고체 칸마다 국소적으로 건다. 고체 관측(`solid_observations`,
  carry)이 있으면 끈다. 그 고체는 이웃이 아니라 계약이 읽기 때문이다.

### 2.1 D1′의 읽는 자 목록이 왜 정확한가

`Physics.lean`에서 칸 c의 고체 여부를 읽는 곳은 다음뿐이다.

1. 가루의 `conn`과 `dustNeighbors`(c가 그 가루의 이웃이거나 바로 위)
2. 토치의 받침 `blockPowered`(c가 받침)
3. 리피터 입력 `repeaterInput`(c가 입력 칸)
4. 가루의 `drivesDust`(c가 이웃)

나머지 판정(가루·토치·리피터·레버 여부)은 공기와 고체를 구별하지 못한다
(`UnreadSwap.kind`). 그래서 이웃에 가루가 없고, c에 매달린 토치가 없고, c를 입력으로
읽는 리피터가 없으면 c를 공기↔고체로 바꿔도 모든 칸의 정착 판정이 같다
(`cellSettled_iso`). 받침 규칙(가루·리피터·바닥 토치·레버는 아래·붙은 칸이 고체)은
S0 밖의 허용 조건이다. 그래서 Rust 절은 "위에 리피터", "c에 붙은 레버"를 읽는 자에
더한다. 위의 가루와 바닥 토치는 이미 목록에 있다. c 아래 토치(c를 강전원)와 c로
출력하는 리피터는 읽는 자가 아니다. c의 전원을 아무도 읽지 않기 때문이다.

반례 `DominanceExamples`: 가루 `e` 바로 위의 고체 `s`는 `e`에서 옆 블록 위 가루 `d`로
오르는 계단을 끊는다. `s`가 있으면 `e`=0이 정착이고, 지우면 정착이 아니다(`e`가 14를
읽음). 그래서 "이웃 가루 없음" 조건은 뺄 수 없다.

### 2.2 D2의 리피터 예외 (실패한 첫 버전)

첫 버전은 "x=0 또는 x=dx−1 면에 블록"만 요구했다. 1×4×3 인버터 S 전수 검사에서 반례
1개가 나왔다. 북쪽을 향한 리피터가 y=1에 있고 출력 칸 y=0이 공기인 배치다. 이 배치를
y−1로 옮기면 리피터의 출력 칸이 상자 밖으로 나간다. Φ의 `Kind` 정의역은 리피터의
입출력 칸이 상자 안이어야 한다. 그래서 x=1·dx−2(y도 같음)에 그 축의 리피터가 있는 경우를
앵커 절에 더했다. 그런 리피터가 없으면 낮은 면 쪽 이동이 정의역을 지킨다. 두 열을 모두
넣어 절이 거울 대칭이 되게 했다. 그래서 거울 lex-leader와 합성할 때 `lex_leader_on`의
가정(사상이 A를 지킴)이 선다. 수정 후 반례는 0이다.

기본 입력 자리(`default_input_sites`)는 수평 경계(x∈{0,dx−1} 또는 y∈{0,dy−1})다. 이동이
레버를 경계 밖으로 내보내지 않는 이유는 다음과 같다. x면 양쪽에 블록이 없으면 모든 레버는
y면에 있다. y면 위의 레버는 x로 옮겨도 y면에 남는다. z는 자리 제한이 없고, 받침이 있으면
z=0이 비어 있을 수 없다.

### 2.3 D3의 대칭 판정과 합성

`swappable_inputs`는 진리표로 넷 사상을 만들고 다음을 확인한다.

- 종류가 보존된다.
- 전단사다.
- a↔b를 바꾼다.
- 출력을 고정한다.
- `gate_inputs` 집합이 대응된다.

중복 진리표처럼 상이 모호하면 쓰지 않는다. 절은 "a, b 레버 중 가장 앞 칸의 것은 a"다.
레버가 여럿이어도 성립하고, 두 레버는 같은 칸에 있을 수 없다. 거울 규칙과의 합성:
키를 (토치 비트열, 첫 a 레버 칸)으로 두면 교환은 토치 비트를 바꾸지 않는다. 그래서
교환에 대한 lex-leader 조건이 정확히 이 절이다. 거울 규칙은 키의 앞부분만 비교하는
약화다. 둘 다 `lex_leader_partial`의 경우다.

## 3. Lean 정리 목록 (`Domain/Dominance.lean`)

| 층 | 정리 | 상태 |
|---|---|---|
| A | `OptPreserving.{budget,min_eq,refl,of_descent,of_strict,trans,weaken}`, `lex_leader_{preserving,on,partial}`, `dominance_pipeline`, `bin_lt`, `lexLe_iff_bin_le` | 증명됨 |
| B 평행 이동 | `translate_stepHom`, `translate_surjective`, `cellSettled_comp`, `settled_comp_iff`(임의의 단계 보존 전사 사상), `implementsAll_translate` | 증명됨 |
| B 입력 교환 | `implementsAll_relabel`, `implementsAll_swap_symmetric` | 증명됨(자명) |
| B 고체 | `cellSettled_iso`, `unread_solid_settled_iff`, `IsolatedSwap.unread`, `isolated_solid_settled_iff`, `implementsAll_remove_{unread,isolated}_solid`, `isolatedSwap_removeAt` | 증명됨 |
| B 거울 | `Mirror.{conn,points,strongPowered,dustPowered,drivesDust,dustNeighbors,dustTarget,repeaterInput,cellSettled}_mirror`, `Mirror.settled_mirror_iff`, `Mirror.implementsAll_mirror`(x ↦ −x, 동↔서 방향 재명명). `dustNeighbors`는 순서가 바뀌므로 순열(`List.Perm`)로 말하고 `foldl max`의 순열 불변(`foldl_max_perm`)으로 넘긴다 | 증명됨 |
| 반례 | `DominanceExamples.e_settled_with_solid`, `e_unsettled_without_solid` | 증명됨(`decide`) |
| B 거울 y·xy | `MirrorY.{conn,points,strongPowered,dustPowered,blockPowered,drivesDust,dustNeighbors,dustTarget,repeaterInput,cellSettled}_mirror`, `MirrorY.settled_mirror_iff`, `MirrorY.implementsAll_mirror`(y ↦ −y, 남↔북), `MirrorXY.mw_eq`(180° 회전 = x거울 ∘ y거울), `MirrorXY.settled_mirror_iff`, `MirrorXY.implementsAll_mirror`. `Domain/MirrorY.lean`, [`mirror_yxy.md`](mirror_yxy.md) | 증명됨 |
| 미착수 | Φ가 각 사상에 닫혀 있음(거울 제외) | 측정만 |
| Φ 거울 | `PhiMirror.{eagerPhi_map,founded_strong_map,PhiSol.map,phiSet_closed,blocks_mirror,mirror_rule_preserving}`: Lean Φ가 x·y·xy 상자 거울에 닫혀 있고 거울 lex-leader가 Lean Φ 위에서 최적성 보존([`mirror_yxy.md`](mirror_yxy.md) 6절) | 증명됨 |

모두 `sorry`·`native_decide` 없이 `lake build`를 통과한다. `Audit.lean`에 공리 가드를
더했다(`propext`, `Classical.choice`, `Quot.sound` 이하).

## 4. 전수 검증

### 4.1 S(Φ 해) 전수: `dominance_keeps_the_optimum_exhaustively`

자유 핀, 기본 설정이다. S는 거울 규칙을 끈 모델의 모든 `Kind` 사영이고, 레버의 입력까지
구별한다. 각 규칙은 거울 규칙을 켠 채(기본값) 켰다. 검사 항목은 다음과 같다.

- 남은 배치가 S의 부분집합이다.
- 최솟값이 같다.
- 사상의 상이 S 안에 있다(닫힘).

| 상자 | 넷리스트 | \|S\| | 최소 | 거울만 | D1 | D1′ | D2 | D3 | 전부 | 닫힘 반례 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1×3×2 | 인버터 | 136 | 3 | 91 | 59 | 22 | 90 | 91 | 21 | 0 |
| 2×3×2 | 인버터 | 144,946 | 3 | 47,904 | 12,217 | 3,103 | 47,836 | 47,904 | 3,092 | 0 |
| 1×4×3 | 인버터 | 78,542 | 3 | 39,505 | 7,428 | 2,243 | 38,865 | 39,505 | 2,160 | 0 |
| 1×4×2 | NOR | 200 | 4 | 100 | 52 | 8 | 100 | 50 | 4 | 0 |
| 1×4×2 | OR | 64 | 4 | 64 | 32 | 16 | 64 | 32 | 8 | 0 |
| 2×3×2 | NOR | 40,248 | 4 | 13,956 | 3,668 | 660 | 13,940 | 6,978 | 328 | 0 |
| 1×5×2 | OR | 392 | 4 | 388 | 68 | 26 | 380 | 194 | 9 | 0 |
| 1×6×2 | AND | 48 | 9 | 24 | 24 | 4 | 24 | 12 | 2 | 0 |
| 1×6×2 | NAND | 32 | 10 | 16 | 16 | 4 | 16 | 8 | 2 | 0 |
| 1×4×2 | XOR | 0 | – | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

"전부"는 D1′+D2+D3+거울이다. 모든 열에서 최솟값이 S와 같다. 닫힘 반례 0은 네 사상
모두다: D1·D1′ 제거, D2 이동, D3 교환. 사상이 적용된 배치는 각각 수만 개다. 이 표가 2절
"Φ(S) 닫힘" 열의 근거다. 표의 블록 수는 레버를 포함한다(`max_blocks`와 같은 단위).
`block_count`는 레버를 뺀 값이다.

### 4.2 V(물리 정답) 전수: `dominance_v_census`

`representation_loss.rs`의 V 열거(버그 수정 후)를 자유 핀으로 묶었다. 레버는 기본 자리,
출력 칸은 아무 데나다. 각 규칙을 건 최솟값과 사상의 닫힘을 본다. 거울 사상은 블록 방향도
뒤집는다.

| 상자 | 레버 | 함수 | \|V_free\| | 최소 | D1 / D1′ / D2 / 거울 lex / 전부 최소 | 닫힘 반례 (고립/읽힘/이동/거울) |
|---|---|---|---|---|---|---|
| 1×6×2 | 2 | or | 77,628 | 4 | 4 / 4 / 4 / 4 / 4 | 0/0/0/0 |
| 1×6×2 | 2 | nor | 40,040 | 4 | 4 / 4 / 4 / 4 / 4 | 0/0/0/0 |
| 1×6×2 | 2 | and | 66 | 9 | 9 / 9 / 9 / 9 / 9 | 0/0/0/0 |
| 1×6×2 | 2 | nand | 343 | 8 | 8 / 8 / 8 / 8 / 8 | 0/0/0/0 |
| 1×6×2 | 2 | xor | 0 | — | — / — / — / — / — | 0/0/0/0 |
| 1×6×2 | 2 | xnor | 0 | — | — / — / — / — / — | 0/0/0/0 |
| 1×4×3 | 2 | or | 106,165 | 4 | 4 / 4 / 4 / 4 / 4 | 0/0/0/0 |
| 1×4×3 | 2 | nor | 34,830 | 4 | 4 / 4 / 4 / 4 / 4 | 0/0/0/2 |
| 1×4×3 | 2 | and | 98 | 9 | 9 / 9 / 9 / 9 / 9 | 0/0/0/0 |
| 1×4×3 | 2 | nand | 855 | 8 | 8 / 8 / 8 / 8 / 8 | 0/0/0/0 |
| 1×4×3 | 2 | xor | 0 | — | — / — / — / — / — | 0/0/0/0 |
| 1×4×3 | 2 | xnor | 0 | — | — / — / — / — / — | 0/0/0/0 |
| 2×3×2 | 2 | or | 245,099 | 4 | 4 / 4 / 4 / 4 / 4 | 0/0/0/0 |
| 2×3×2 | 2 | nor | 174,910 | 4 | 4 / 4 / 4 / 4 / 4 | 0/0/0/0 |
| 2×3×2 | 2 | and | 514 | 9 | 9 / 9 / 9 / 9 / 9 | 0/0/0/0 |
| 2×3×2 | 2 | nand | 2,352 | 8 | 8 / 8 / 8 / 8 / 8 | 0/0/0/0 |
| 2×3×2 | 2 | xor | 0 | — | — / — / — / — / — | 0/0/0/0 |
| 2×3×2 | 2 | xnor | 0 | — | — / — / — / — / — | 0/0/0/0 |
| 1×4×3 | 1 | buffer | 400,460 | 3 | 3 / 3 / 3 / 3 / 3 | 0/0/0/0 |
| 1×4×3 | 1 | inverter | 487,096 | 3 | 3 / 3 / 3 / 3 / 3 | 0/0/0/0 |
| 2×3×2 | 1 | buffer | 634,328 | 3 | 3 / 3 / 3 / 3 / 3 | 0/0/0/0 |
| 2×3×2 | 1 | inverter | 1,336,290 | 3 | 3 / 3 / 3 / 3 / 3 | 0/0/0/0 |

최소는 레버를 포함한 블록 수다. 2026-12-06 00:14–00:16 측정(빈 V인 XOR/XNOR 행 포함).

모든 행에서 각 규칙을 건 최솟값이 V 최솟값과 같다. 고체 제거와 이동의 상은 항상 V
안이다. NAND의 V 최솟값 8은 S 최솟값 10(1×6×2)보다 작다. 이것은 표현 손실이고
([`representation_loss.md`](representation_loss.md)), 지배 규칙과는 무관하다.

### 4.3 거울 상이 V를 벗어나는 경우: 시뮬레이터 비대칭

1×4×3 NOR에서 V 배치 2개의 y거울 상이 V 밖이다(34,830개 중). 원 배치는 다음과 같다.
리피터가 북쪽을 보고 레버 둘이 z=2에 있으며, 출력은 바닥에 선 토치(0,0,2)다.

```text
z=0: (0,0) Air   (0,1) Solid  (0,2) Solid  (0,3) Solid
z=1: (0,0) Solid (0,1) Rep(N) (0,2) Dust   (0,3) Dust
z=2: (0,0) Torch (0,1) Lever(N) (0,2) Solid (0,3) Lever(S)
```

거울 상의 정착 함수(`settle_functions`)는 원 배치의 정확한 거울상이다. 정착 의미론으로는
대칭이다. 그런데 전이 검사(`j → k`, 그 사이 idle)에서 거울 상의 토치 값이 이전 입력
경우에 따라 달라진다(`transition = None`). Rust 시뮬레이터의 갱신 순서가 방향에 의존한다는
뜻이다. Minecraft의 갱신 순서도 방향 의존이라 물리적으로도 있을 법한 현상이다. 이 경우는
S0(정착 의미론)의 대칭으로 설명되지 않는다.

**후속(2026-12-06):** 이 현상은 리피터가 낡은 값을 남기던 시뮬레이터 버그(99b75e9)였다.
버그는 같은 틱에 바꾸는 두 레버의 구동 순서에 반응했고, 원 배치도 레버 순서를 바꾸면
같은 전이에서 떨어진다. 현재 시뮬레이터에서는 NOR |V_free| = 34,832, 거울 반례 0이다.
아래 함의는 당시 시뮬레이터 기준이다. 자세한 표는 [`mirror_yxy.md`](mirror_yxy.md) 4절.

함의: 기존 거울 lex-leader는 "검증된 배치 집합"에 대해서는 엄밀히 최적성 보존이 아니다.
최적 배치가 모두 이런 비대칭 배치라면 거울 규칙이 남긴 쪽이 검증에서 떨어질 수 있다.
측정한 모든 상자에서 최솟값은 바뀌지 않았다. 이 상자의 NOR 최소는 4블록이고 비대칭
배치는 11블록이다.

## 5. 속도 측정

조건: 공통 인스턴스(`fast_opt_dominance::instances`), 자유 핀, 기본 설정, 공유 CPU
잠금 안에서 직렬 실행. 같은 기계의 다른 세션 부하로 load average는 첫 측정(12-05 23시대)에서
10–70, 두 번째 측정(12-06 00:03–00:09)에서 5–13이었다. 최적값은 모든 변형에서 같다.
변형 이름: off(규칙 없음, 거울 규칙만), d1, d1b(=D1′), d2, d3, all. 첫 측정의 all은
D1+D2+D3, 두 번째 측정의 all은 `Dominance::all()` = D1′+D2+D3이다.

### 5.1 최적 증명의 마지막 UNSAT (예산 = 최적 − 1, 단일 CaDiCaL)

`DOM_BENCH_MODE=unsat`. 시드 1/2/3의 solve 시간(초)이다.

첫 측정(2026-12-05 23:23–23:27, 부하 높음):

| 인스턴스 | off | d1 | d2 | d3 | all(D1+D2+D3) |
|---|---|---|---|---|---|
| AND 2×4×3 | 5.71 / 6.24 / 6.03 | 5.91 / 5.42 / 6.03 | 4.67 / 5.84 / 6.74 | 7.27 / 17.37 / 10.92 | 6.03 / 8.88 / 6.72 |
| NAND 2×4×3 | 5.74 / 6.51 / 6.21 | 5.93 / 8.73 / 6.22 | 4.82 / 5.90 / 4.60 | 6.96 / 7.97 / 7.62 | 6.13 / 5.50 / 5.61 |
| OR 2×4×3 | 0.064 | | | | 0.02 |
| NOR 2×5×3 | 0.10 | | | | 0.035 |

두 번째 측정(2026-12-06 00:03–00:05, 부하 낮음):

| 인스턴스 | off | d1b | all(D1′+D2+D3) |
|---|---|---|---|
| AND 2×4×3 | 5.54 / 6.06 / 5.86 | 5.67 / 5.78 / 5.68 | 6.14 / 5.78 / 6.29 |
| NAND 2×4×3 | 5.54 / 5.55 / 5.93 | 5.62 / 5.69 / 5.60 | 6.28 / 5.43 / 5.69 |
| NOR 2×5×3 | 0.097 / 0.097 / 0.096 | 0.068 / 0.067 / 0.067 | 0.038 / 0.038 / 0.038 |

D1′가 더하는 절은 AND/NAND에서 24개, D2는 2개, D3는 76개다(NOR 2×5×3: 30/2/98).

### 5.2 `place` + `optimize` (최적 증명까지 wall time)

`DOM_BENCH_MODE=place`, 두 번째 측정. wall 시간(초), 시드 1/2/3. 모두 `optimal = true`.

| 인스턴스 | workers | off | d1b | d2 | all |
|---|---|---|---|---|---|
| AND 2×4×3 | 8 | 2.54 / 2.67 / 3.01 | 2.53 / 2.58 / 2.49 | | 2.58 / 2.31 / 2.62 |
| NAND 2×4×3 | 8 | 4.70 / 4.62 / 4.36 | 4.16 / 4.13 / 4.03 | | 4.20 / 3.78 / 3.96 |
| OR 2×4×3 | 8 | 0.072 / 0.078 / 0.078 | 0.061 / 0.063 / 0.064 | | 0.050 / 0.054 / 0.055 |
| NOR 2×5×3 | 8 | 0.096 / 0.086 / 0.087 | 0.078 / 0.074 / 0.074 | | 0.081 / 0.077 / 0.079 |
| AND 2×4×3 | 1 | 3.68 / 3.62 / 3.63 | 4.12 / 4.15 / 4.12 | 3.94 / 3.15 / 3.42 | 3.08 / 3.08 / 3.08 |
| NAND 2×4×3 | 1 | 5.59 / 6.07 / 6.68 | 6.40 / 6.44 / 6.35 | 5.53 / 4.86 / 5.14 | 5.78 / 5.56 / 5.63 |
| OR 2×4×3 | 1 | 0.107 / 0.108 / 0.113 | 0.172 / 0.174 / 0.170 | 0.426 / 0.430 / 0.426 | 0.069 / 0.069 / 0.069 |
| NOR 2×5×3 | 1 | 0.138 / 0.136 / 0.136 | 0.121 / 0.120 / 0.120 | 0.521 / 0.785 / 0.581 | 0.158 / 0.157 / 0.160 |

XOR 2×6×4(8 workers, 120 s, 시드 1): 세 변형 모두 시간 안에 최적을 증명하지 못했다.
찾은 배치는 off 32, d1b 28, all 35 블록(스위치 제외)이다. 한 시드라 차이를 읽을 수 없다.

### 5.3 읽기

- **1초 목표에는 기여하지 않는다.** 2×4×3 AND/NAND의 최적 증명은 규칙을 다 켜도
  2.3–6.4초다. 비용은 마지막 UNSAT(약 5.5초) 하나가 거의 다 차지하고, 이 UNSAT은
  규칙에 따라 ±10% 안에서만 움직인다. T1 노트와 같은 결론: 병목은 경우의 수(대칭)가
  아니라 기하(배선 가능성) 증명이다.
- **D2(앵커)가 가장 일관되다.** 단일 CaDiCaL UNSAT에서 AND·NAND를 평균 5–20% 줄였고,
  1-worker `place`에서도 NAND가 −15% 안팎이다. 작은 인스턴스(OR, NOR)의 1-worker
  `place`에서는 오히려 3–5배 느리다. 해를 찾는 단계에서 앵커가 첫 해를 늦춘다(ms 단위).
- **D1′는 UNSAT을 거의 바꾸지 않는다.** 2×4×3에서 절 24개뿐이고, 최적−1 예산에서는
  고체를 쓸 여유가 이미 없다. 8 workers에서 NAND −10%, 1 worker에서 AND/NAND +10%로
  방향이 갈린다.
- **D3(입력 교환)는 단독으로 느리다**(첫 측정에서 AND 최대 2.8배). 다른 규칙과 함께
  켜면 차이가 줄지만 이득이 확실하지 않다.
- **all(D1′+D2+D3)**: 8 workers NAND −13%, 1 worker AND −15%, 나머지는 ±10% 안이다.
  부하 변동(5–13)과 3시드라는 크기를 생각하면 "해가 없거나 작다"가 정직한 결론이다.
- 그래서 `ExactTuning::dominance`의 기본값은 모두 끔으로 둔다. 규칙은 최적을 바꾸지
  않음이 확인되어 있으므로 큰 인스턴스에서 따로 재볼 가치는 있다.

## 6. 부수 발견: V 열거 버그 (PR #89)

`v_census`의 첫 층 열거 `prefix()`는 레버 수를 셀 때 `w` 전체를 봤다. 그런데 `w[i]`에는
그 칸의 이전 후보가 남아 있었다. 그래서 바닥층(z=0) 칸마다 붙는 방향 중 첫 번째
(`TORCH_ATTACH` 순서 Bottom, East, West, North, South)만 열거됐다. 그 뒤 방향은 "두 번째
레버"로 보여 건너뛰었다. z≥1 칸은 재귀 인자 `used`로 세서 문제가 없었다. 거울 상이 V에
없다는 이상한 결과(1×3×2 버퍼에서 10개)를 쫓다가 찾았다. 고친 뒤(`w[..i]`) 자유 핀 V는
다음과 같이 늘었다.

| 상자 | 레버 | 함수 | 버그 | 수정 후 |
|---|---|---|---|---|
| 1×3×2 | 1 | 버퍼 | 105 | 115 |
| 1×4×2 | 1 | 인버터 | 2,505 | 2,868 |
| 2×2×2 | 1 | 인버터 | 3,708 | 4,848 |
| 2×2×2 | 2 | NOR | 444 | 504 |

[`representation_loss.md`](representation_loss.md)의 |V|, irr V, 핀별 min_V 수치는 이
버그 아래에서 쟀다. 상자 최솟값(min V 열)은 이 트랙의 재측정(4.2절)과 같다. 핀 배치별
수치와 손실 원인 비율은 다시 재야 한다(후속 작업).

## 7. 하지 않은 것과 이유

- **가루 모양 정규형.** 같은 연결을 주는 가루 경로는 서로 바꿀 수 없다. 가루의 모양
  (`points`: 직선/십자)이 이웃 블록의 약전원(`dustPowered`)을 정하고, 가루 위아래 고체가
  계단 연결을 바꾼다(2.1절 반례). 그래서 국소 정규형이 함수를 보존한다는 근거가 없다.
  안전한 형태는 "경로 전체를 같은 이웃 효과를 가진 다른 경로로 바꾼다"는 전역 조건이라
  절 하나로 쓰기 어렵다. 측정할 가치는 있으나 이번에는 손대지 않았다.
- **출력 극성.** 함수가 정해진 문제에서는 대칭이 아니다(NOT f는 다른 문제). 넷리스트
  수준의 극성 선택은 합성 단계(`exact::synthesize`)의 일이다.
- **90° 회전.** dx = dy인 상자에만 해당한다. 공통 인스턴스에 정사각 상자가 없어서
  구현하지 않았다. 거울과 같은 방향 재명명 증명이 필요하다.
- ~~**S0의 y거울·xy거울 증명.**~~ 완료: `MirrorY`, `MirrorXY`([`mirror_yxy.md`](mirror_yxy.md)).
  4.3절의 전이 검사 차이는 시뮬레이터 버그였고 고쳐졌다.
- **Φ 닫힘의 증명.** Lean `Phi.lean`의 `ElecPhi`에 대해 "고립 고체 제거·이동 후에도
  Φ를 만족한다"를 보이면 측정을 정리로 바꿀 수 있다. 큰 작업이라 측정으로 두었다.

## 8. 재현

```sh
# 정확성: S 전수(작은 상자), 공통 인스턴스의 증명된 최적
cargo test --release --lib dominance_keeps_the_optimum_exhaustively -- --nocapture
cargo test --release --lib dominance_keeps_the_proven_optimum
# V 전수(다중 코어: 공유 CPU 잠금 안에서)
REPR_BOXES=1x3x2:1,1x4x2:1,2x2x2:1,1x4x2:2,2x2x2:2,1x6x2:2,1x4x3:2,2x3x2:2,1x4x3:1,2x3x2:1 \
  cargo test --release --lib dominance_v_census -- --ignored --nocapture
# 속도 A/B
DOM_BENCH_MODE=unsat DOM_BENCH_CASES=nor_2x5x3,and,nand cargo test --release --lib benchmark_dominance -- --ignored --nocapture
DOM_BENCH_WORKERS=8 DOM_BENCH_VARIANTS=off,d1b,all cargo test --release --lib benchmark_dominance -- --ignored --nocapture
# Lean
cd formal && ~/.elan/bin/lake build
```

코드에서 켜기: `config.tuning.dominance = Dominance::all()`(D1′, D2, D3). 테스트 뒤에는
`git checkout -- test/`로 재작성된 fixture를 되돌린다.
