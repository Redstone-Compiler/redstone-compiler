# 가루 병합 모드(`lazy_dust_merge`)의 건전성과 해 보존

[`representation_loss.md`](representation_loss.md)는 기본 Φ가 가루 병합 OR을 표현하지 못해 NAND 상자
최솟값이 8 → 10(또는 9)으로 커지고, `lazy_dust_merge`만 그 차이를 없앤다고 측정했다. 이 모드로
최적성을 말하려면 두 가지가 필요하다.

- **건전성(G1)**: 병합 모드의 Φ 해(와 lazy 절)를 디코딩한 세계가 물리적으로 진리표를 구현한다.
- **해 보존(G2)**: 병합 모드가 더하는 것(lazy 가루 coverage 절, lazy 루프 절)이 물리적으로 유효한
  병합 배치를 자르지 않거나, 무엇을 자르는지 정확히 안다.

이 문서는 둘을 Lean으로 진술·증명하고, 작은 상자 전수 열거로 Rust 배치기와 대조한 기록이다.
Lean 파일은 `formal/RedstoneFormal/MergedDust.lean`, Rust 측정은
`src/transform/place_and_route/local_placer/exact/representation_loss.rs`의
`representation_loss_merged_lean`이다.

분류 기호는 다음과 같다. **증명**(Lean 정리, 공리 `propext`·`Classical.choice`·`Quot.sound`만),
**가정**(정리의 명시적 가설 또는 모델링 가정), **측정**(Rust 실행 결과), **미검증**(근거 없는 추측).

## 요약

- **증명 — 병합 모드 G1.** S-a·S-b·S-c 증명은 가루 sink의 역방향 함의를 한 번도 읽지 않는다.
  그래서 기본 모드의 `g1_default`가 `Mode.mergedDust`에 그대로 성립한다(`g1_merged`,
  `g1_merged_of_check`). 가설도 같다: `FiniteWorld`, `Support`, case rank 없는 eager Φ(`EagerPhi`),
  `given` 칸 없음, `Reach15`, `GateAcyclic`(= `gate_cycle_check` 또는 `timing`).
- **증명 — lazy 루프 절은 병합 모드에서 필수다.** 병합 모드는 `Rank` 순서를 끈다(`merged_rankOff`).
  그러면 서로를 켜는 가루 두 칸이 eager 병합 Φ와 병합 모드의 경우별 가루 coverage 절을 모두
  만족한다. 그런데 어떤 입력의 어떤 정착 상태도 그 가루를 켜지 않는다(`merged_eager_not_physical`).
  즉 CNF만으로는 건전하지 않다. 이 해를 지우는 것은 region cut(lazy 루프 절)이다(`Pair.not_founded`).
  측정한 CNF∖V(최대 652개, [`representation_loss.md`](representation_loss.md) 5절)가 모두 lazy
  단계에서 지워진다는 관찰과 맞다.
- **증명 — lazy 루프 절이 지키는 것.** strong power graph에서 founded인 병합 해가 켠 가루는 모두
  유한 걸음 안에 켜진 직접 원천에 닿는다(`reach_of_founded`). `Reach15`는 여기에 "14걸음 이하"를
  더한 것이고, 이 거리 상한만 정리 밖 가설로 남는다(Φ는 15칸 감쇠를 일반 행에서 검사하지 않는다).
- **증명 — 해 보존(G2, 전기·lazy 부분).** 받침 규칙을 지키고, 경우마다 정착 상태가 있고,
  `stage_levels` 이하의 `GateAcyclic` 단계가 있고, 고립된 선이 없고, 가루 레벨이 0..15이고,
  켜진 가루가 가루 관계를 따라 0으로 감쇠하지 않는 세계를 생각하자. 그 물리적 전원 배정(+ 모든 존재
  관계를 기여로)은 eager 병합 Φ, `lazy_dust_merge`의 경우별 가루 절을 만족하고, 모든 경우에 strong·
  relay power graph에서 founded다. 따라서 lazy 루프 절이 더할 수 있는 어떤 region cut도 만족한다
  (`physical_merged`, `physical_regionCut`). founded 부분은 `FeedsStaged`만 쓴다(`physical_founded`).
  그러므로 lazy 루프 절과 gate-cycle 검사가 잃을 수 있는 물리 배치는 **구조적 게이트 고리가 있는
  배치**, 그리고 물리 배정이 Φ의 나머지 부분(아래)을 어기는 배치뿐이다.
- **증명 — 기본 모드와의 차이.** 레버 두 개 사이 가루 하나의 OR(`a=1, b=0` 정착 상태)은 병합 모드의
  모든 조건을 만족한다. 그러나 기본 모드의 가루 역방향 함의를 어긴다(`merged_keeps_or`).
  `representation_loss.md`의 원인 `M`을 Lean으로 보인 것이다.
- **정리 밖(가정·Rust 제한).** `physical_merged`는 Φ의 신호 클래스 어휘(`Sig[c] is Carry(k)`), 늘 꺼진
  선 금지(`allow_unpowered_wires = false`), "토치는 늘 꺼짐이 아닌 클래스" 규칙, `grouped_feed_coverage`,
  대칭 제거, `case_rank_levels > 0`을 다루지 않는다. 이것들이 잃는 배치는 측정으로만 셌다.
- **측정 — Rust 차등 확인(3절).** 작은 상자 전부와 1x6x2·1x4x3·2x3x2(1·2-입력, 핀 배치 전부)에서
  `S∖V = 0`이고 `min S = min V`다(NAND 8). V∖S 2,689,708개는 모두 Lean 밖 제한 특징(죽은 선, 꺼진 토치,
  상수 1)을 가졌고 특징 없는 손실은 0이다. CNF가 받고 lazy 단계가 버린 V 배치 6,445개 중 6,443개는 죽은
  가루 섬(`Pair` 현상), 2개는 리피터 고리(게이트 고리)였다.
- **측정 — 시뮬레이터가 버린 CNF 배치 18개는 Rust 시뮬레이터 버그였다(3.2절, 수정함).** 1×4×3 OR/NOR에서
  두 레버를 한 번에 바꾸는 전이(`a=1,b=0 → a=0,b=1`) 뒤 Rust 리피터가 입력 가루가 15인데 꺼진 채, 예약된
  이벤트 없이 끝났다. S0 정착 상태가 아니다. Lean S1(`lake exe tick-check`)은 같은 시작에서 리피터가 계속
  켜진 정착 상태로 간다(18건 모두 `final-differs`). Rust가 정착 시점에 입력과 어긋난 리피터를 다시
  읽도록 고친 뒤 18건은 S에 들어가고, 병합 모드 측정의 "시뮬레이터가 버린 CNF∖V"는 0이다.

## 1. 병합 모드가 바꾸는 것

`exact_placer.rsdsl`에서 `merged_dust() := case_rank_levels > 0 or lazy_dust_merge`이다. 기본 모드와 다른
점은 셋이다.

| 규칙 | 기본 모드 | 병합 모드(`lazy_dust_merge`) | Lean |
|---|---|---|---|
| "건전성" 가루 sink | 순방향 + 역방향(가루 = 원천과 같은 신호) | 순방향만(가루 = 원천들의 OR 이상) | `Mode.formula` / `Mode.mergedDust` (`SoundFlags.merged_mode`) |
| "정당화" `Rank` | `rank_levels > 0`이면 비리피터 기여에 `Rank[s] < Rank[t]` | 없음(`RankOn`이 `¬merged_dust()`를 요구) | `OrderConfig.RankOn`, `merged_rankOff` |
| "켜진 것은 켜진 원천이 있어야 함" | 켜진 블록만 경우별 원천 | 켜진 가루도 경우별로 기여 원천이 그 경우 켜짐(블록 원천은 `Strong`) | `DustCovered` |

비순환은 host의 lazy 루프 절(`acyclic::refine`)이 맡는다. 조합 인스턴스(병합 모드는 state cut·`given`·
carry를 거부한다, `dsl.rs`)에서 `LazyIndex`는 strong power graph다(`Order.lean`의 `strongGraph`).
`refine`은 모델에서 unfounded 켜진 칸이 있으면 region cut을 더한다. Lean은 region cut 전체가 Founded와
같음(`founded_iff_regionCut`)과, founded 배정은 어떤 region cut도 만족함(`regionCut_of_founded`)을
보였다. `refine`이 unfounded 칸이 없을 때만 모델을 받는다는 것은 Rust 동작이며 증명하지 않았다.

## 2. Lean 정리 (`MergedDust.lean`)

### 2.1 건전성(G1)

```text
g1_merged:  FiniteWorld w ∧ Support w ∧ EagerPhi mergedDust cfg … (toElectrical w pw) J
            ∧ (∀c. ¬J.given c) ∧ Reach15 w pw ∧ GateAcyclic w stage
            ⇒ ∀q. Settled(decode, pw q) ∧ 모든 정착 상태가 그것과 일치 ∧ 모든 S1 run이 (S+1)(D+1) tick 안에 도달
```

증명은 `g1_default hfin hS modeOK_mergedDust …` 한 줄이다. `ModeOK`(모든 순방향 + 리피터 역방향)가 S-a가
읽는 전부이기 때문이다. 이 사실은 M4b 때 이미 `modeOK_mergedDust`로 있었지만, 병합 모드 G1로 진술한 적은
없었다. `cfg`는 아무것이나 된다(`RankOn`이 꺼져도 된다). `Reach15`와 `GateAcyclic`은 정리의 가설이다.

`Reach15`가 왜 lazy 루프 절의 몫인가:

- `merged_eager_not_physical`(반례, `Pair`): 블록 두 개 위 가루 두 칸, 레버·토치 없음. Φ의 배정은 두
  가루와 두 블록을 모든 경우에 켠다. 기여는 가루↔가루와 가루→아래 블록이다.
  - eager 병합 Φ 전부(`EagerPhi Mode.mergedDust ⟨24, 24, true⟩`)를 커널 검사로 만족한다.
  - 경우별 가루 절 `DustCovered`도 만족한다(서로가 원천).
  - 그러나 임의의 입력·임의의 정착 상태에서 두 가루의 레벨은 0이다(`Pair.unlit`. 정착 방정식
    `a = b - 1`, `b = a - 1`).
  - 그래서 `Reach15`가 거짓이다(`Pair.not_reach15`. 성립하면 S-a가 켜진 정착 상태를 준다).
  - 두 power graph 모두에서 unfounded다(`Pair.not_founded`). 상자 전체에 대한 region cut 하나가 이 해를
    지운다.
- `reach_of_founded`: strong power graph에서 founded인 배정이 켠 가루 `c`는 어떤 `k`에 대해
  `reach w (pw q) k c`다. 증명은 `Supported` 귀납이다. 가루←가루 간선은 한 걸음 늘리고, 토치·리피터·
  레버 간선과 strong 간선(driver → 블록 → 가루)은 `drivesDust`를 준다. `Reach15`와의 차이는 `k ≤ 14`뿐이다.

정리하면 병합 모드 G1의 가설은 기본 모드와 같고, 그중 `Reach15`는 "lazy 루프 절(founded) + 가루 거리 15
이하"로 나뉜다. 앞쪽은 증명된 함의, 뒤쪽은 측정한 상자에서 자명한(가루 줄이 6칸 이하) 가정이다.

### 2.2 해 보존(G2)

물리 상태에서 Φ의 배정을 읽는다.

```text
physPw w st c ≔ 가루: level > 0, 블록: blockPowered, 공기: false, 그 밖: lit
physJ w stage ≔ 기여 = 존재하는 모든 Feeds, Rank = 0, Stage = stage, given·Unpowered 없음
```

가설(모두 명시적 인자):

| 가설 | 뜻 | 성격 |
|---|---|---|
| `Support w` | 받침 규칙 | rsdsl 규칙 그대로 |
| `∀q. Settled w (st q) (inp q)` | 경우마다 정착 상태 | V의 정의 |
| `GateAcyclic w stage`, `stage ≤ stage_levels` | 게이트 고리 없음 | `gate_cycle_check`가 지키는 조건 |
| `WireFed w` | 모든 가루·리피터에 들어오는 관계가 있음 | `Unpowered`를 쓰지 않으려고. 죽은 선은 이것과 별개로 Rust가 금지 |
| `NoDecay w (st q)` | 켜진 가루의 가루 이웃은 켜짐(레벨 1 → 0 감쇠 없음) | `Reach15`의 물리판. 순방향 가루→가루 건전성에 필요 |
| `level ≤ 15` | 레벨 범위 | `State` 문서의 0..15 |

결론:

- `phys_sound`: 병합 모드 "건전성"(순방향 전부, 리피터 역방향). 리피터 역방향은 리피터로 들어오는 관계가
  뒤쪽 칸 하나뿐이라는 기하(`feeds_rep_back`, `feeds_srcOf`)에서 나온다.
- `phys_phiSA`, `phys_torch`, `phys_dustCovered`: 토치 규칙, 블록·리피터 coverage, 병합 모드의 경우별
  가루 절. 가루 절은 정착 방정식에서 나온다. 켜진 가루는 구동되거나, 레벨이 하나 높은 가루 이웃이 있다
  (`lit_dust_cases`).
- `physical_founded`: `FeedsStaged`만으로 물리 배정이 strong power graph에서 founded다. 측도는
  `stage·32 + (게이트 0, 가루 16 − level, 블록 17)`이다. 토치·레버는 driver다. 리피터는 단계가 엄격히
  오른다. 가루는 구동 원천(같은 단계 이하의 게이트, 또는 강전원 블록의 driver)이나 레벨이 높은 이웃에서
  온다. 블록은 같은 단계 이하의 가루·게이트에서 온다.
- `physical_merged`: 위를 묶어 `EagerPhi Mode.mergedDust cfg … (physJ w stage)` ∧ `DustCovered` ∧ 모든 경우 founded.
- `physical_regionCut`: 모든 `S`에 대해 strong·relay graph의 region cut이 성립한다.
- `merged_keeps_or`(`OrDust`): 바닥 레버 `La`, 가루, 바닥 레버 `Lb`가 한 줄로 블록 위에 있는 세계의
  `a=1, b=0` 정착 상태. `physical_merged`의 모든 가설을 커널 검사로 채운다. 기본 모드에서는 `Lb → 가루`
  관계의 역방향 함의(가루 켜짐 ⇒ `Lb` 켜짐)가 깨진다.

**함의.** lazy 루프 절은 Φ 배정을 자를 뿐 `Kind`를 자르지 않는다. 그러니 어떤 배치의 물리 배정이 Φ의
나머지 절을 만족하면, 그 배치는 lazy 루프 절 때문에 사라지지 않는다. `physical_merged`는 그 "나머지
절" 중 전기·순서·coverage 부분을 덮는다. 나머지 손실 원인은 Lean 밖에 있다.

- 게이트 고리: `GateAcyclic`이 없으면 founded 증명이 없다. 실제로 리피터 고리는 물리 배정이 unfounded일
  수 있다(`ring_founded_not_unique`의 래치 상태). `representation_loss.md`가 기본 모드에서 본 "lazy 루프 절과
  gate-cycle 검사가 1×4×3 인버터의 옳은 고리 배치 4개를 버림"은 이 경우다. 정리가 손실을 게이트 고리
  배치 안으로 가둔다.
- 어휘(`R`), 늘 꺼진 선(`U`), 늘 꺼진 토치: Rust Φ의 표현 제한이다. Lean 전사에 없다.
- `NoDecay`/15칸: 측정한 상자에서는 자명하다.

## 3. Rust 차등 확인

`representation_loss_merged_lean`은 핀 배치마다 `LazyDustMerge` 설정으로 `S_cnf`(CNF의 `Kind` 사영 전부),
worker 루프(lazy 루프 절 → gate-cycle 검사 → 시뮬레이터)를 거친 S를 센다. V는 `representation_loss.md`와
같다. 다음을 센다.

- `S∖V`: `g1_merged`가 0을 예측한다.
- `S_cnf∖V`: 어느 단계가 지웠는지. `merged_eager_not_physical`은 CNF가 비물리 배치를 허용하고 lazy 루프
  절이 지운다고 예측한다.
- `V∖S`의 각 배치: 시뮬레이션 특징(`dead-wire`, `dead-torch`, `always-on`, `outside-vocabulary`)을 붙인다.
  CNF가 받았다가 사후 단계가 버린 배치는 `post:`로 적는다. CNF 밖 배치는 표본마다 칸을 모두 고정한 병합
  CNF에 `U`(`allow_unpowered_wires`)와 `R`(`raw_truth_bits`)을 켜서 SAT인지 본다. 특징이 하나도 없는 손실은
  `physical_merged`가 다루는 조각 안의 손실이므로 반례 후보다(게이트 고리가 없다면 0이어야 한다).

### 3.1 결과

측정 시각과 부하(2026-12-05, Apple Silicon 노트북, 다른 세션의 작업이 함께 돎): 작은 상자 22:20–22:21,
2-입력 큰 상자 22:21:48–22:25:28, 1-입력 큰 상자 22:27:26–22:29:42, load average 6–12. 한 번에 측정
하나만 돌렸다. 아래 수는 모두 **측정**이다.

열: `V` 물리 정답, `S_cnf` 병합 CNF의 `Kind` 사영, `S` worker 루프 통과, `CNF∖V` 중 lazy/gate 단계와
시뮬레이터가 지운 수, `V∖S` 중 고정 검사한 수와 `U+R`에서 SAT/UNSAT, `post` = CNF는 받았지만 사후
단계가 버린 V 배치, `무특징` = 특징 없는 손실.

| 상자 | 넷리스트 | 핀 | V | S_cnf | S | S∖V | CNF∖V lazy | CNF∖V 시뮬 | V∖S | 고정 검사 | U+R sat | U+R unsat | post | 무특징 | min V | min S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1x3x2 | buffer | 15 | 114 | 100 | 100 | 0 | 0 | 0 | 14 | 14 | 14 | 0 | 0 | 0 | 3 | 3 |
| 1x3x2 | inverter | 19 | 200 | 150 | 150 | 0 | 0 | 0 | 50 | 50 | 50 | 0 | 0 | 0 | 3 | 3 |
| 1x4x2 | buffer | 39 | 2,045 | 1,244 | 1,180 | 0 | 62 | 0 | 865 | 863 | 835 | 28 | 2 | 0 | 3 | 3 |
| 1x4x2 | inverter | 47 | 2,878 | 1,409 | 1,343 | 0 | 62 | 0 | 1,535 | 1,531 | 1,495 | 36 | 4 | 0 | 3 | 3 |
| 2x2x2 | buffer | 52 | 1,824 | 1,356 | 1,324 | 0 | 32 | 0 | 500 | 500 | 456 | 44 | 0 | 0 | 3 | 3 |
| 2x2x2 | inverter | 68 | 4,160 | 1,860 | 1,828 | 0 | 32 | 0 | 2,332 | 2,332 | 2,156 | 176 | 0 | 0 | 3 | 3 |
| 1x4x2 | or | 37 | 314 | 266 | 266 | 0 | 0 | 0 | 48 | 48 | 46 | 2 | 0 | 0 | 4 | 4 |
| 1x4x2 | nor | 15 | 152 | 108 | 108 | 0 | 0 | 0 | 44 | 44 | 44 | 0 | 0 | 0 | 4 | 4 |
| 2x2x2 | or | 110 | 940 | 804 | 804 | 0 | 0 | 0 | 136 | 136 | 128 | 8 | 0 | 0 | 4 | 4 |
| 2x2x2 | nor | 66 | 468 | 328 | 328 | 0 | 0 | 0 | 140 | 140 | 140 | 0 | 0 | 0 | 4 | 4 |
| 1x6x2 | or | 261 | 78,834 | 34,311 | 24,561 | 0 | 9,420 | 0 | 54,273 | 4,950 | 4,837 | 113 | 330 | 0 | 4 | 4 |
| 1x6x2 | nor | 113 | 34,450 | 8,790 | 6,290 | 0 | 2,192 | 0 | 28,160 | 1,937 | 1,848 | 89 | 308 | 0 | 4 | 4 |
| 1x6x2 | and | 10 | 66 | 196 | 60 | 0 | 136 | 0 | 6 | 6 | 6 | 0 | 0 | 0 | 9 | 9 |
| 1x6x2 | nand | 29 | 340 | 1,010 | 270 | 0 | 740 | 0 | 70 | 70 | 70 | 0 | 0 | 0 | 8 | 8 |
| 1x4x3 | or | 533 | 119,563 | 73,735 | 58,552 | 0 | 15,075 | 0 | 61,011 | 8,494 | 8,196 | 298 | 108 | 0 | 4 | 4 |
| 1x4x3 | nor | 280 | 35,074 | 17,279 | 15,684 | 0 | 1,511 | 0 | 19,390 | 4,098 | 4,031 | 67 | 84 | 0 | 4 | 4 |
| 1x4x3 | and | 22 | 98 | 366 | 78 | 0 | 288 | 0 | 20 | 20 | 20 | 0 | 0 | 0 | 9 | 9 |
| 1x4x3 | nand | 68 | 934 | 2,648 | 622 | 0 | 2,026 | 0 | 312 | 312 | 312 | 0 | 0 | 0 | 8 | 8 |
| 1x4x3 | buffer | 159 | 459,479 | 141,769 | 123,700 | 0 | 17,289 | 0 | 335,779 | 5,620 | 5,394 | 226 | 780 | 0 | 3 | 3 |
| 1x4x3 | inverter | 183 | 538,961 | 128,746 | 110,962 | 0 | 16,555 | 0 | 427,999 | 5,655 | 5,416 | 239 | 1,229 | 0 | 3 | 3 |
| 2x3x2 | or | 978 | 264,012 | 147,530 | 114,504 | 0 | 32,874 | 0 | 149,508 | 17,028 | 16,138 | 890 | 152 | 0 | 4 | 4 |
| 2x3x2 | nor | 818 | 158,850 | 53,806 | 47,204 | 0 | 6,266 | 0 | 111,646 | 12,230 | 11,508 | 722 | 336 | 0 | 4 | 4 |
| 2x3x2 | and | 72 | 496 | 696 | 440 | 0 | 256 | 0 | 56 | 56 | 56 | 0 | 0 | 0 | 9 | 9 |
| 2x3x2 | nand | 104 | 2,214 | 4,414 | 1,860 | 0 | 2,554 | 0 | 354 | 354 | 354 | 0 | 0 | 0 | 8 | 8 |
| 2x3x2 | buffer | 186 | 622,524 | 155,022 | 135,778 | 0 | 18,288 | 0 | 486,746 | 6,187 | 5,808 | 379 | 956 | 0 | 3 | 3 |
| 2x3x2 | inverter | 232 | 1,159,436 | 170,526 | 150,714 | 0 | 17,656 | 0 | 1,008,722 | 7,681 | 7,096 | 585 | 2,156 | 0 | 3 | 3 |

큰 상자의 V∖S는 고정 검사를 핀마다 min+2 블록 이하 전부와 그보다 큰 배치 표본 20개에만 했다. 나머지는
특징만 붙였다. 1-입력 큰 상자의 `U+R` 칸은 특징 조합별 합이다.

1×4×3 OR·NOR 두 행은 3.2절의 시뮬레이터 수정 뒤 다시 잰 값이다(2026-12-05 23:14–23:19, 2-입력 큰 상자
세 개를 다시 돌림). 수정 전 값은 OR이 V 119,539, S 58,536, 시뮬레이터 16, V∖S 61,003(고정 검사 8,506,
sat 8,208), NOR이 V 35,072, S 15,682, 시뮬레이터 2였다. 다른 행은 수정 뒤에도 모든 수가 같았다(2-입력
작은 상자 1x4x2·2x2x2 포함. 1-입력 상자는 레버가 하나라 동시 전이가 없다). V가 늘어난 것은 V도 같은
시뮬레이터로 판정하기 때문이다. OR에서 새로 V에 든 24개 중 16개가 이 18개(OR 몫)이고, 나머지 8개는 CNF
밖이다(특징 있음, 무특징 0).

관찰(측정):

1. **`S∖V = 0`**: 모든 상자, 모든 넷리스트, 모든 핀 배치에서 그렇다. `g1_merged`의 예측과 맞는다. 이 상자들은
   가루 줄이 15칸보다 훨씬 짧아 `Reach15`가 자명하고, worker 루프가 gate-cycle 검사를 켠다.
2. **CNF∖V는 거의 전부 lazy/gate 단계에서 지워진다.** 단계별로 나누지 않은 수다. 다만 gate-cycle 검사가
   모델을 다시 푼 횟수(`gate_refined_models`)는 2-입력 전 상자에서 0, 1-입력 큰 상자에서 0/10/56/0이었다.
   lazy 루프 절이 다시 푼 횟수는 상자마다 수십~수백 번이었다. `merged_eager_not_physical`이 말하는
   "CNF만으로는 비물리 배치가 남고 region cut이 지운다"와 맞는 관찰이다. 다만 지워진 배치 하나하나가
   `Pair` 모양이었는지는 확인하지 않았다(**미검증**).
3. **시뮬레이터가 버린 CNF 배치 18개(1×4×3 OR 16, NOR 2)는 Rust 시뮬레이터 버그였다.** 모두 "transition
   1→2 뒤 출력 틀림"이었다. 원인과 근거는 3.2절이다. 수정 뒤 이 열은 모든 상자에서 0이다.
4. **V∖S 전부에 Lean 밖 제한 특징이 있다.** 특징 없는 손실은 0이다(2,689,708개 중). `U+R`에서도 UNSAT인
   배치는 모두 `dead-torch`(늘 꺼진 토치)를 가졌다. 그 규칙은 `U`·`R`로 풀리지 않는 세 번째 제한이다.
5. **`post` 손실(CNF는 `Kind`를 받았지만 사후 단계가 버림) 6,445개.** 작은 상자·2-입력 큰 상자의 1,324개 전부와
   1-입력 큰 상자의 5,121개 중 5,119개가 `dead-wire`를 가졌다. 늘 꺼진 가루 섬이다. `U`가 꺼져 있으면 CNF는 그 섬을
   켜야 한다. 켤 원천이 없으니 서로를 켜는 `Pair`식 unfounded 배정밖에 없고, lazy 루프 절이 그 배정을
   자르면 `Kind`가 통째로 사라진다. `merged_eager_not_physical`이 실제 배치에서 나타난 모습이다. `WireFed`와
   `physical_merged`는 이 배치를 다루지 않는다. 그 물리 배정은 `U` 금지를 어기기 때문이다.
6. **나머지 `post` 손실 2개(1×4×3 인버터, `always-on`만).** 12블록의 리피터 고리 배치다(예: 토치
   `(0,2,0)` 위 블록에서 북·남 리피터가 블록을 돌아 고리를 이룸). 게이트 고리이므로 `GateAcyclic`
   가설 밖이다. 2.2절 "정리가 손실을 게이트 고리 배치 안으로 가둔다"는 진술에 맞는 측정이다. 기본 모드에서
   본 고리 배치 4개와 같은 종류인지 개별 대조는 하지 않았다.
7. **블록 최솟값은 모든 상자에서 `min S = min V`.** NAND 8, AND 9, OR/NOR 4, 1-입력 3.

### 3.2 시뮬레이터가 버린 18개: Rust 리피터의 정착 누락

**재현(측정).** `representation_loss_merged_rejects`(ignored)가 1×4×3 2-입력 OR/NOR의 핀 배치마다 병합 모드
worker 루프를 돌리고, CNF∖V 중 시뮬레이터가 버린 배치를 모은다. 출력은 `merged-rejects.md`(그림, 출력 칸의
전이 표, 정착 경로와 다른 끝 상태, 틀린 전이의 Rust 이벤트 기록)와 `merged-rejects.jsonl`(P5 형식. 전이 run의
시작은 검증기와 같은 상태: all-off 정착 → 경우 `j` 구동 → idle)이다. 수정 전 코드에서 18개가 그대로 나왔다.

- 18개는 (배치, 출력 칸) 쌍이고 배치는 14개다. OR-13/15, OR-14/16은 같은 배치의 다른 출력 칸(리피터 /
  그 앞 가루)이고, NOR-17·18은 OR-06·12 배치의 출력을 리피터 앞 토치로 잡은 것이다.
- 14개 모두 같은 핵을 가진다. 블록 `(0,1,2)`의 남·북 벽에 레버 `a`·`b`가 붙고, 그 아래 가루 `(0,1,1)`을
  리피터 `(0,2,1)`이 읽는다. 나머지는 가루 `(0,0,1)`, 받침, 리피터 앞의 블록·가루·토치 변형이다.

```text
1x4x3-or-01 (x = 0, 출력 = 리피터 (0,2,1), 입력은 남쪽 가루)
z=2:  y=0 La(북 벽)  y=1 #  y=2 Lb(남 벽)  y=3 .
z=1:  y=0 *          y=1 *  y=2 R(입력 남) y=3 .
z=0:  y=0 #          y=1 #  y=2 #          y=3 .
```

- **틀린 전이는 18개 모두 `1→2` 하나뿐이다**(`a=1,b=0 → a=0,b=1`, 두 레버를 한 번에). 나머지 15개 전이와
  정착 경로는 진리표대로다. 상태는 `ok`(한계 없음), burnout 없음, 진동 없음.
- **끝 상태는 정착 상태가 아니다.** 가루 `(0,1,1)`은 15(블록 `(0,1,2)`가 `b`로 강전원)인데 리피터는 꺼져
  있고 예약된 이벤트가 없다. "다른 정착 상태로 감"이 아니라, Rust가 S0을 어기는 상태를 정착했다고 보고한
  것이다. 레이아웃에 따라 리피터 앞 블록·가루·토치도 그 틀린 값을 따라간다.
- **Rust 이벤트 기록(or-01, cycle 67–70).** 레버 `a`의 HardOff와 `b`의 HardOn이 같은 cycle에 블록에 들어오고,
  가루는 HardOff → HardOn을 받아 15로 돌아온다. 그런데 가루가 리피터로 보내는 가장자리 이벤트는 `SoftOn`이
  먼저, `SoftOff`가 나중에 도착한다(꺼짐 파동이 한 단계 늦게 퍼진다). Rust 리피터는 입력 가장자리를 지연만큼
  뒤에 도착 순서대로 복제하므로(`RepeaterOn{1}`, `RepeaterOff{1}` → cycle 69에 켬, 끔) 꺼진 채 끝난다. 끝에서
  입력을 다시 읽는 단계가 토치에만 있고(`has_stale_torch`) 리피터에는 없었다.

**Lean S1 비교(측정).** `merged-rejects.jsonl`을 `lake exe tick-check`로 돌렸다. fresh 72 run과 전이 198 run은
`exact`, 18개 배치의 `1→2` run 18개가 모두 `final-differs`(`det t=3 repeater; sync t=3 repeater`)다. Lean은 칸
순서 run과 동기 run 모두 tick 1에 리피터가 켜진 상태로 정착하고(블록이 두 레버 중 하나로 늘 전원을 받으므로
가루·리피터 입력이 내려가지 않는다), Rust는 tick 3부터 리피터를 끈다. P5가 지금까지 `final-differs`를 낸 적은
없었다. P1(작은 상자)과 P2(4×4×3 표본)의 전이 run에 이 모양이 왜 없었는지는 확인하지 않았다.

**분류: (b) Rust 시뮬레이터 버그.**

- (a)가 아니다. Lean S0으로 Rust 끝 상태는 리피터 칸에서 `cellSettled`를 어긴다(입력 가루 15, 출력 꺼짐).
  Lean S1의 리피터는 발화할 때 입력을 다시 읽는다(`gateTarget`). 바닐라 소스 요약(`Physics.lean` 머리말)의
  리피터 예약 tick도 꺼질 때 입력을 다시 읽어, 입력이 켜져 있으면 끄지 않는다. Minecraft에서는 사람이 레버 두
  개를 같은 game tick에 바꿀 수 없고, 회로가 같은 tick에 바꿔도 블록 갱신은 차례로 처리된다. 어느 순서든
  리피터의 예약 tick이 돌 때는 블록이 다시(또는 계속) 전원을 받으므로 출력은 켜진 채다. 이 판단은 소스
  요약에 근거한 것이고 인게임·NBT 대조는 하지 않았다(**미검증**, Lean↔Minecraft 행은 여전히 미착수).
- (c)가 아니다. 이 배치들은 `GateAcyclic`이고 정착 상태가 유일하다(`g1_merged`의 결론). Rust 끝 상태는 그
  유일한 정착 상태가 아니라 정착 상태가 아닌 상태다. 경로 의존 정착이 아니다.

**조치(Rust 수정).** `Simulator::run_inner`가 큐가 빈 뒤의 정규화 단계에서 토치처럼 리피터도 검사한다.
잠기지 않은 리피터 중 입력(뒤 칸: 가루면 레벨 > 0이고 가루 연결이 리피터를 향함, 블록이면 전원, 토치·레버면
켜짐, 리피터면 켜지고 이 칸을 향함)과 출력이 다른 것(`stale_repeaters`)에 현재 입력 레벨을 입력 가장자리
이벤트로 넣는다(`enqueue_repeater_reevaluations`, 리피터 자신의 지연이 적용된다). 정착 보고 전에 Rust 리피터가
S0의 리피터 규칙을 만족하게 하는 최소 수정이다.

- 회귀 테스트: `world::simulator::test::repeater_settles_after_out_of_order_input_edges`(or-01, 수정 전 실패),
  `tests/lean_tick_differential.rs`의 `p5_merged_dust_rejects_write_tick_fixtures`(14개 배치의 모든 전이 run에서
  리피터가 "레버 하나 이상 켜짐"과 같아야 함, 수정 전 or-01 `1→2`에서 실패, fixture
  `target/lean-tick/p5-merged-dust-1x4x3.jsonl`).
- 수정 뒤 tick-check(14개 배치): fresh 56 `exact`, 전이 154 `exact`, 14 `same-final`(`det t=3 repeater; sync
  t=3 repeater`). 정착 상태는 Lean과 같다. **남은 차이(측정, 미해결):** Rust 출력은 tick 3–6에 꺼졌다가 켜지는
  가짜 펄스를 낸다. Lean(과 위 소스 요약의 Minecraft)은 출력이 계속 켜져 있다. P5의 기존 범주 "리피터 펄스
  복제"와 같은 종류다. 검증기는 전이 뒤 정착 상태만 보므로 판정에는 영향이 없다. 그러나 이 펄스에 민감한
  하류(래치 등)가 붙으면 Rust와 Minecraft의 판정이 갈릴 수 있다. 리피터가 꺼지는 예약 시점에 입력을 다시
  읽게 하면(바닐라와 같음) 없어질 것으로 보이나 하지 않았다(4절).
- 다른 측정은 그대로다(2026-12-05). P5 전체(`cargo test --release --test lean_tick_differential` + `lake exe
  tick-check ../target/lean-tick`)의 모든 판정 수가 [`lean_g1_run_observation.md`](lean_g1_run_observation.md)
  표와 같고 finding 0. `lean_differential`(P1–P4) 9개, `lean_certificates`, `lean_seq_differential`,
  `lean_rule_drift`, ALU/디스플레이 통합 테스트 통과. `cargo test --release --lib`은 523 통과, 1 실패
  (`world_to_logic_extracts_d_latch_nbt_as_sequential_node`, 그래프 사이클). 이 실패는 수정 전 시뮬레이터로도
  같아 이 변경과 무관하다.
- 병합 모드 측정을 다시 하면(3.1절 표) 시뮬레이터가 버린 CNF∖V는 모든 상자에서 0이고 `S∖V = 0`,
  `min S = min V`는 그대로다.

**G1에 미치는 영향.** Lean 정리는 바뀌지 않는다. `g1_merged`는 S0/S1에 대한 정리이고 이 배치들에서 성립한다
(Lean S1이 실제로 정착했다). 버그는 Rust 검증기 쪽의 완전성 손실(옳은 배치를 버림)로 나타났다. 같은 종류의
버그가 틀린 배치를 받아들이는 쪽(건전성)으로 나타날 수 있었는지는 확인하지 않았다. 측정의 `S∖V = 0`은 V와 S가
같은 시뮬레이터로 판정되므로 이 버그에 대해 독립적인 근거가 아니다. 독립 근거는 P5(Lean S1 재생)와
`cert-check`(정착 상태만)다. G1이 보장하는 범위는 "모든 입력에서 정착 상태가 유일하고 모든 S1 run이 거기에
수렴함"이다. 전이 도중의 출력(가짜 펄스 유무)은 G1 밖이고, S2 도착 시각(`arrives`)이 다루는 범위다.

## 4. 남은 일

- `Reach15`의 거리 상한: 가루 줄이 15칸을 넘을 수 있는 큰 상자에서는 Φ 해가 감쇠한 가루를 켜진 것으로
  볼 수 있다. 해마다 `reachCheck`로 확인하거나 `bus_strength_rows`처럼 Φ에 넣어야 한다.
- 어휘·죽은 선·꺼진 토치 제한의 Lean 전사. 넣으면 `physical_merged`가 "Rust 병합 Φ 전체"에 대한 해 보존이 된다.
- `grouped_feed_coverage`의 병합 가루 절(이웃 블록 위·아래 가루를 함께 보는 형태)과 `case_rank_levels > 0`
  병합 형태는 다루지 않았다.
- `refine`이 unfounded 칸이 없을 때만 모델을 받는다는 Rust 성질은 증명하지 않았다(측정만).
- Rust 리피터의 입력 가장자리 복제(펄스 복제)는 같은 cycle 안 가장자리가 인과 순서와 다르게 도착하면 가짜
  펄스를 낸다(3.2절). 정착 상태는 이제 맞지만 전이 도중 파형은 Lean S1·바닐라와 다르다. 꺼짐 예약 시점의 입력
  재확인이 후보다.

## 5. 재현

```bash
cd formal && ~/.elan/bin/lake build
# 작은 상자 전부(10 s 안팎)
REPR_LOSS_DIR=target/merged-small REPR_BOXES="1x3x2:1,1x4x2:1,2x2x2:1,1x4x2:2,2x2x2:2" REPR_MERGED_SAMPLE=1000000 \
  cargo test --release --lib representation_loss_merged_lean -- --ignored --nocapture
# 2-입력 큰 상자, 핀 배치 전부, 고정 CNF 검사는 핀마다 min+2 이하 전부와 표본 20
REPR_LOSS_DIR=target/merged-big2 REPR_BOXES="1x6x2:2,1x4x3:2,2x3x2:2" REPR_NETLISTS="or,nor,and,nand" \
  REPR_MERGED_SAMPLE=20 cargo test --release --lib representation_loss_merged_lean -- --ignored --nocapture
# 1-입력 큰 상자
REPR_LOSS_DIR=target/merged-big1 REPR_BOXES="1x4x3:1,2x3x2:1" REPR_MERGED_SAMPLE=20 \
  cargo test --release --lib representation_loss_merged_lean -- --ignored --nocapture
# 3.2절: 시뮬레이터가 버린 CNF 배치(수정 뒤에는 0개), P5 fixture와 Lean 재생
REPR_LOSS_DIR=target/merged-rejects cargo test --release --lib representation_loss_merged_rejects -- --ignored --nocapture
cargo test --release --lib repeater_settles_after_out_of_order_input_edges
cargo test --release --test lean_tick_differential p5_merged_dust
cd formal && ~/.elan/bin/lake exe tick-check ../target/lean-tick
```

출력: `merged.json`(상자·넷리스트별 합계, CNF∖V 단계, V∖S 분류), `merged-examples.md`(특징 없는 손실, 죽은 선 없는
`post:` 손실, 시뮬레이터가 버린 CNF 배치의 그림). `representation_loss_merged_rejects`는 `merged-rejects.md`·`merged-rejects.jsonl`을
쓴다(수정 전 코드에서 돌려야 18개가 나온다).
