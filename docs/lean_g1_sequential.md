# G1 순차 회로: state cut, 고정점 명세, set/reset/hold (Lean)

조합 회로 G1([`lean_g1_combinational.md`](lean_g1_combinational.md),
[`lean_g1_sa.md`](lean_g1_sa.md), [`lean_g1_run_observation.md`](lean_g1_run_observation.md))을
래치·플립플롭으로 넓힌 기록이다. 래치는 같은 입력에 정착 상태가 여럿이어서(기억)
S-b가 성립하지 않고 `Staged`도 없다(`latch_not_staged`). 그래서 저장 상태를 추가 입력으로
보는 분할(state cut)을 정의하고, 그 아래에서 조합 G1을 그대로 재사용한다.

모든 정리는 `lake build`의 공리 가드(`formal/RedstoneFormal/Audit.lean`, 38개 추가)에 묶여
있고 `propext`, `Quot.sound`, `Classical.choice` 외의 공리, `sorry`, `native_decide`를 쓰지 않는다.
기존 정의는 바꾸지 않았다.

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/StateCut.lean` | state cut 정의, 분해, 저장값마다 S-b/S-c/존재, 명세(`SeqSpec`, `Realizes`)와 고정점 분류 |
| `formal/RedstoneFormal/SeqObservation.lean` | 레버 변경 뒤의 모든 run: 첫 두 tick, 불변식 아래 도착 시각, forced(set/reset), hold |
| `formal/RedstoneFormal/SeqExamples.lean` | `test/rs-latch-exact-2x3x3` fixture(`SR`), 커널 표, 명세 추종 정리, D 래치·DFF 명세 |
| `tests/lean_seq_differential.rs` | 같은 fixture의 Rust 시뮬레이터 실행과 비교, `tick-check`용 fixture 기록 |

## 1. state cut 의미 (`StateCut.lean`)

`C : List Pos`는 **절단 게이트** 목록이다(Rust의 state net, `docs/sequential_exact_cells.md`의
`cut(n, m)`). 저장 비트 `s`는 절단 게이트가 *보여 주는* 값이고, 나머지 회로가 그 게이트에
대해 계산하는 target이 다음 값이다.

| 정의 | 의미 |
|---|---|
| `cutInput C i s` | 레버는 `i`, 절단 위치는 `s`를 읽는 입력 |
| `CutSettled w C i s st` | 절단 게이트는 `s`를 보이고, 다른 게이트는 입력 `i`에서의 target, 가루는 정착. 절단 게이트 자신의 target은 묻지 않는다 |
| `CutFixed w C i st` | 절단 게이트도 자기 target을 보인다(다음 값 = 저장값, 고리가 닫힘) |
| `CutOf w w' C` | `w'`는 `w`의 절단 게이트를 레버로 바꾼 세계이고, 절단 밖의 모든 게이트 target과 가루 target이 **모든 상태에서** 두 세계에서 같다 |

`CutOf`는 의미론적 부가 조건이다. 일반 기하 lemma(어떤 리피터를 어떤 레버로 바꾸면 읽는
쪽이 같은가)는 증명하지 않았고, fixture에서는 칸마다 규칙을 기호 평가해 확인했다(3절).

### 정리

| 정리 | 가설 | 결론 |
|---|---|---|
| `settled_iff_cut` | 없음 | `Settled w st i ↔ CutSettled w C i st.lit st ∧ CutFixed w C i st` |
| `cutSettled_iff` | `CutOf` | `CutSettled w C i s st ↔ Settled w' st (cutInput C i s)`: 열린 세계는 저장 비트를 레버로 받는 조합 세계 |
| `staged_input` | `Staged w i stage` | 모든 입력 `i'`에 대해 `Staged w i' stage`(레버 target은 어차피 상수) |
| `cut_unique` (**저장값마다 S-b**) | `CutOf`, `FiniteWorld w'`, `Staged w'` | 같은 `(i, s)`의 두 cut-정착 상태는 게이트·가루가 모두 같다 |
| `cut_exists` | 같음 | 모든 `(i, s)`에 cut-정착 상태가 있다(`settled_exists` 재사용) |
| `cut_converges` (**저장값마다 S-c**) | `CutOf`, `Staged w'`, stage·지연 상한 | `w'`(입력 `cutInput C i s`)의 모든 run이 `costSum` tick 뒤 cut-정착(`converges` 재사용) |
| `settled_store_unique` | `CutOf`, 유한, staged | 닫힌 세계의 두 정착 상태가 절단에서 같으면 모든 게이트·가루가 같다 |
| `settled_differ_at_cut` | 같음 | 게이트 출력이 다른 두 정착 상태는 절단에서 다르다 |
| `store_occurs_iff` | 같음 | 저장 비트 `s`가 어떤 정착 상태의 것 ⇔ `(i, s)`의 cut-정착 상태가 `CutFixed` |

즉 "입력 i와 저장 상태 s를 고정하면 열린 세계는 조합 회로"이고, 조합 G1(S-b, S-c, 존재)이
`(i, s)`마다 성립한다. 닫힌 세계의 정착 상태는 저장 비트로 정확히 구분된다.

## 2. 순차 명세 (`StateCut.lean` 끝)

| 정의 | 의미 |
|---|---|
| `SeqSpec I S O` | `next : I → S → S`, `out : I → S → O` |
| `SeqIface I S O` | `inp`(입력 → 레버), `store`(저장값 → 절단 비트), `decode`(절단 비트 → 저장값), `read`(상태 → 출력) |
| `SeqIface.Coded ι C` | `decode`는 절단만 읽고, `decode ∘ store = id`, `store ∘ decode`는 절단에서 항등 |
| `Realizes w C ι spec` | 모든 `(i, s)`의 cut-정착 상태에서 절단 게이트의 target이 `store (next i s)`이고 출력이 `out i s` |

**고정점 조건**은 `next i s = s`다.

| 정리 | 결론 |
|---|---|
| `realizes_settled` | `Realizes`, `Coded`, `CutSettled … (store s) st` ⇒ (`Settled w st (inp i)` ⇔ `next i s = s`) |
| `realizes_classify` | 추가로 `CutOf`·유한·staged ⇒ 입력 `i`의 정착 상태는 정확히 `next i`의 고정점들: (1) 모든 정착 상태는 고정점을 저장하고 `out`을 읽는다, (2) 모든 고정점에 정착 상태가 있다, (3) 같은 저장값의 두 정착 상태는 같다 |

## 3. 레버 변경 뒤의 모든 run (`SeqObservation.lean`)

S2 설정: 세계가 옛 입력 `a`의 정착 상태 `sa`에 있고, tick 0에 레버를 `b`로 바꾼다(`quiet sa`).
래치는 staged가 아니므로 `converges`/`arrives`를 바로 쓸 수 없다. 두 충분조건으로 바꾼다.
모든 정리는 **모든 run**(매 tick의 모든 발화 순서)에 대한 것이다.

| 정리 | 가설 | 결론 |
|---|---|---|
| `s2_tick2` | `sa`가 `a`에서 정착, `r 0 = quiet sa`, run | tick 2에 레버는 `b`, 다른 게이트는 모두 `sa`의 값(tick 0은 아무것도 발화하지 않고 바뀐 레버만 예약, tick 1에 그것들이 발화) |
| `s2_levers` | 같음 | tick 2부터 계속 `LeversShow w b` |
| `run_stays` | 유한, run, 어느 tick에 정착 상태와 게이트 일치 | 그 뒤 계속 게이트·가루 일치 |
| `arrives_under` | `F`가 발화에 닫힘, tick `T0 ≥ 1`부터 `F`, `TimedUnder w input rep F arr`(F-상태에서만의 `Timed`), `ref` 정착·`F ref` | 게이트 `g`는 tick `T0 + arr g`부터 `ref`의 값 |
| `seq_forced` (**set/reset**) | `TimedUnder w b rep (LeversShow w b) arr`, 도착 시각 `≤ A` | tick `2 + A`부터 `b`의 정착 상태(게이트·가루) |
| `seq_hold` (**hold**) | `b`의 정착 상태 `ref`가 레버가 아닌 모든 게이트에서 `sa`와 같다 | tick 2부터 `ref` |

가설의 뜻: forced는 "레버가 `b`를 보이면 새 입력이 고리를 끊는다"(SR 래치의 set/reset),
hold는 "레버 변경이 아무 게이트의 target도 바꾸지 않는다". 입력 전이 순서에 대한 가정은
**정착 상태에서 출발**과 위 두 조건 중 하나뿐이다. 둘 다 아닌 변경(SR 래치에서 두 레버를
동시에 놓기)은 경쟁이며 다루지 않는다(Rust 검증도 입력을 하나씩 바꾼다). setup/hold 시간에
해당하는 조건은 "직전 변경 뒤 정착 상태에 도달했다"는 출발 가정이고, 그 도달 시각은
위 정리들의 tick 상한이 준다.

## 4. 예제: Exact SR 래치 fixture (`SeqExamples.lean`, namespace `SR`)

`test/rs-latch-exact-2x3x3.{rcell,nbt}`: 토치 둘, 블록 둘, 레버 둘, 교차 리피터 둘.
`U`(블록 `B` 위) = `q = NOR(r, W)`, `V`(블록 `A` 위) = `NOR(s, T)`, `T`가 `U`를 `A`로, `W`가
`V`를 `B`로 나른다. 절단은 `[T]`이고 열린 세계에서 `T`는 `A`에 붙은 레버(`wall south`)다.
블록 목록은 NBT와 같다(Rust 테스트가 확인).

| 정리 | 내용 | 방법 |
|---|---|---|
| `tS … tW`, `cS … cW` | 두 세계에서 모든 상태의 게이트 target(예: `V = ¬(T ∨ S)`) | 기호 `simp` |
| `cutOf` | `CutOf world cutWorld [T]` | 칸 목록 분해 + 위 lemma |
| `staged_cut` | 열린 래치의 stage: 레버·`T` 0, `V` 1, `W` 2, `U` 3 | 위 lemma |
| `realizes` | `spec.next (s, r) q = ¬r ∧ (s ∨ q)`(reset 우선), 출력 `U` | 위 lemma + Bool 경우 분석 |
| `cut_table` | 4입력 × 2저장 = 8개 `state i q`가 열린 래치에서 정착 | 커널 `decide` |
| `settled_table` | 8개 중 닫힌 래치에서 정착 ⇔ `next i q = q` | 커널 `decide` |
| `state_settled_iff` | 같은 사실을 일반 정리 `realizes_settled`로 | |
| `fixed_points` | 고정점: `(0,0)`에서 둘, 그 밖에는 `next i 0` 하나 | 커널 `decide` |
| `memory`, `not_staged` | `(0,0)`의 두 정착 상태(저장 0/1)가 `T`에서 다름, 닫힌 래치에는 stage 함수 없음 | |
| `classify`, `settled_eq_state` | 임의의 정착 상태는 저장 비트 `q`의 `state i q`와 게이트가 같고 `q`는 고정점 | `realizes_classify` |
| `timed` | `b ≠ (0,0)`이면 `TimedUnder … (LeversShow b)`, 도착 시각 상한 `2 + delay W + delay T` | 위 lemma |
| `forced`, `hold` | set/reset(`b ≠ (0,0)`), hold(`b = (0,0)`, `a ≠ (1,1)`) | `seq_forced`, `seq_hold` |
| **`follows_spec`** | 임의의 정착 상태에서 레버를 `b`로(두 레버 동시 해제 제외), **모든 run**이 tick `4 + delay W + delay T`부터 `state b q'`, `q' = next b q`: `T`가 `q'`를 저장, `U`가 `out b q'`, `q'`는 고정점 | |
| `race_not_hold` | `(1,1) → (0,0)`에서는 hold 조건이 깨짐(`V`가 바뀜) | 커널 `decide` |

지연은 일반 `rep`이다(Lean의 리피터 지연 단위). 상한 `4 + delay W + delay T`는 tick 0(예약),
tick 1(레버), 그리고 고리를 한 바퀴 도는 길이에서 나온다.

D 래치와 하강 edge DFF는 명세만 정의했다: `dLatchSpec`(`en`이면 `d`), `dffSpec`(마스터가
`clk` 동안 `d`를, 슬레이브가 `¬clk` 동안 마스터를 따름). `dffSpec_settles`(한 번의 `next`로
고정점), `dffSpec_falling_edge`(하강 edge에서 `d`를 표본), `dffSpec_holds`(상승 edge와
`clk = 0` 동안의 `d` 변화에 출력 불변), `dLatchSpec_follows`를 커널 `decide`로 확인했다.
edge는 "정착한 뒤 `clk` 하나만 바꾸는 두 연속 변경"으로 표현된다.

## 5. 차등 확인 (`tests/lean_seq_differential.rs`)

```sh
cargo test --release --test lean_seq_differential
cd formal && ~/.elan/bin/lake exe tick-check ../target/lean-tick-seq
```

- NBT의 블록 10개가 Lean `SR.blocks`와 같다(종류·방향·위치).
- NBT 저장 상태(`from_preserving_torch_states…`)는 Lean `state (0,0) 0`.
- 정착 경우 5개(`(0,0,0)`, `(0,0,1)`, `(1,0,1)`, `(0,1,0)`, `(1,1,0)`)마다 레버 하나씩 바꾼
  10개 전이에서 Rust의 정착 게이트 출력이 Lean `state b (next b q)`와 같고 burnout이 없다.
- 그 10개 run의 cycle별 게이트 frame을 `target/lean-tick-seq/rs-latch.jsonl`에 P5 형식으로
  쓴다. `lake exe tick-check`(Lean `runDet`를 cell 순서로 실행, 리피터 지연 `d ↦ d + 2`)의
  판정은 **10개 모두 `exact`**(모든 cycle의 frame이 같음)였다.

Rust 테스트는 release로 0.00 s(빌드 제외), `lake build` 전체는 약 7 s였다.

## 6. 남은 일

1. **`CutOf`의 일반 기하 조건.** 절단 리피터를 레버로 바꿔도 읽는 쪽이 같은 조건(옆의 가루,
   다른 축의 리피터가 없음 등)을 `GeoAgree` 식으로 증명하면 fixture마다의 기호 평가가 필요 없다.
2. **순차 S-a.** rsdsl의 `Cut[s,t]` 관계(절단 관계만 건전성·stage 순서 면제)를 가진 Φ 해에서
   `CutOf`·`Staged w'`·`Realizes`를 유도하는 것. 지금은 fixture에서 직접 증명했다.
3. **hold/forced 조건의 유도.** 변경마다 조건을 확인했다. `next`가 저장값에 의존하지 않는
   입력에서 forced가, 레버 변경이 target을 바꾸지 않는 경우에 hold가 성립한다는 일반
   진술(그리고 둘 다 아닌 경우의 hazard 분석)은 남았다. D 래치의 정적 hazard(`en` 변경 때
   `q`가 한 tick 떨어질 수 있음)가 바로 이 경계에 있다.
4. **D 래치·DFF fixture.** `test/d-latch-exact-2x3x4`, `test/dff-exact-2x6x4`(가루 포함, 절단 2개)를
   Lean 세계로 옮겨 `Realizes`와 edge 동작을 증명하는 일. 명세는 정의해 두었다.
5. **경쟁의 반례.** `(1,1) → (0,0)`이 실제로 진동하거나 순서에 따라 다른 상태로 가는 run을
   Lean에서 만들지는 않았다(hold 조건이 깨진다는 것만 보였다).
6. **모델 충실도.** 리피터 펄스 연장·잠금과 토치 burnout은 여전히 S1 밖이다. Rust에서는 위
   경쟁이 burnout으로 끝날 수 있다.
