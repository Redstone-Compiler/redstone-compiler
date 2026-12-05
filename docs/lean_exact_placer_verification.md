# Exact placer의 Lean 형식 검증 트랙

Exact local placer(SAT 기반 셀 배치기)의 feasibility를 Lean 4로 형식화한다.
이 문서는 트랙의 설계이며, M0·M1에서 실제로 증명한 것과 아직 증명하지 않은
것을 구분해 기록한다. Lean 프로젝트는 [`formal/`](../formal)에 있다.

기준: master `d7b0e68`(PR #69 머지 직후), Lean `v4.36.0`, Mathlib 없음.

## 요약

| 목표 | 진술 | M0 상태 |
|---|---|---|
| G1 출력 soundness | Φ(또는 인증서)를 만족하는 배치는 시뮬레이션에서 진리표를 구현한다 | 진술과 분해만 정의. **증명 안 함** |
| G2 가지치기 completeness | 가지치기 절이 유효한 해를 자르지 않는다 | L1, L2, C04, C12, region cut을 Φ 전기 조각 위에서 증명. 이후 후보 C01–C48 판정과 eager 순서 ⇒ Founded |
| G3 증명된 가지치기로 가속 | 증명된 절만 모델에 넣고 측정 | 경로만 정의. **측정 안 함, 성능 주장 없음** |

M0에서 얻은 결과:

1. **L2·C04는 merged-dust 모드에서 해를 보존하지 않는다.** 문서화된 L2는 `3e9a4cc`
   모델에서 Z3로 검사했다. 그 뒤 들어온 `merged_dust()`(`case_rank_levels > 0` 또는
   `lazy_dust_merge`, whole-decoder Exact가 사용)에서는 가루 sink의 역방향 함의가
   없다. 토치 두 개가 한 가루를 OR로 구동하는 정상 배치가 L2를 어긴다. Lean
   반례: `L2_not_preserving_mergedDust`. 이 모드에서도 가루↔가루 연결은 양방향
   Feeds 덕분에 L2가 성립한다(`L2_dust_symm`).
2. **region cut(loop formula)은 모든 집합 S와 모든 founded 해에서 성립한다**
   (`regionCut_of_founded`). `learn_region`의 평행이동 복사본도 S가 임의이므로
   포함된다. 예전 절(외부 입력만 인정)은 토치 하나짜리 정상 인버터를 배제한다
   (`oldRegionCut_not_preserving`). `docs/whole_decoder_exact.md`의 "가지치기에서
   발견한 오류"를 Lean에서 재현한 것이다.
3. eager rank/stage 순서와 coverage는 블록→가루 관계를 블록에서 시작하는 전원
   그래프(순차 인스턴스의 `LazyIndex`)에서 founded를 함의한다(`eager_founded`, 측도
   `Stage·(rank_levels+1)+Rank`). 강전원 원천에서 시작하는 그래프(조합 인스턴스의
   `LazyIndex`, `power_certificate.rs`)에서는 거짓이다(`eager_strong_counterexample`).
   rank나 stage가 꺼지면 어느 그래프에서도 거짓이다. 4.3절.
4. 작은 정착 상태(settled-state) 물리 의미론 v0를 실행 가능하게 정의했다.
   lever→토치→가루 인버터를 커널에서 평가해 두 입력 모두 정착 상태임을 증명했고,
   틀린 상태 두 개는 거부된다. 물리판 C12·C32도 증명했다.

M1에서 얻은 결과:

1. **모드 표를 플래그 조합 전체에 대해 계산했다**(4.1절, `Modes.lean`). 규칙 "건전성"의
   where 필터와 분기를 옮긴 `SoundFlags.mode`의 닫힌 꼴을 64개 조합 전부에서 증명했다.
   `compact_signal_labels`·`share_pair_tests`는 모드를 바꾸지 않는다.
2. **`graph_mask_power` 모드에서는 L1·C12가 규칙만으로 함의되지 않는다**
   (`graphMask_L1_fails`, `graphMask_C12_fails`). solid sink가 grounding되지 않기 때문이다.
   L1·C12·L2·C04가 어느 모드에서 성립하는지는 필요충분조건(`*_implied_iff`)으로 판정했다.
3. **인코딩 lemma를 가설을 명시하고 증명했다**(`Encoding.lean`). Label 코드가
   faithful·zero이고 Sig가 one-hot이면 `LabelsMatch ⇔` 모든 행의 전원 동치,
   `SignalSubset ⇔` 검사 행의 경우별 forward, raw의 `RawClass`면 `Labelled`다. 이를 묶어
   rsdsl 규칙의 각 분기와 `SoundnessOn checked mode`가 일대일임을 보였다
   (`rule_iff_soundnessOn`). `refine_torch_functions`의 native 토치 절은 모든 행의
   `TorchRule`과 동치다(`torchRule_iff_grouped`).
4. Rust 쪽에서는 `signal_labels` 코드가 Lean의 코드 가설을 만족하는지 테스트로 확인하고
   (`compact_codes_satisfy_the_lean_code_hypotheses`), Lean이 옮긴 rsdsl 규칙·정의가
   바뀌면 `tests/lean_rule_drift.rs`가 실패한다.
5. 명세 문서 [exact_placer_constraint_formula.md](exact_placer_constraint_formula.md)를
   현재 모델(`Φₘ`, 플래그별 분기, native 절 분류)로 갱신했다.

모든 정리는 `sorry` 없이 Lean의 표준 공리(`propext`, `Quot.sound`,
`Classical.choice`)만 쓴다. `native_decide`도 쓰지 않는다. `formal/RedstoneFormal/Audit.lean`이
`#guard_msgs`로 각 정리의 공리 목록을 고정하므로 `lake build`가 실패하면 드리프트다.

증명하지 않은 것: G1 정리, rsdsl 모델과 Lean Φ의 일치(손으로 옮김, 드리프트는
해시로 감지), 인코딩 lemma의 가설이 Rust 구현에서 성립함(테스트로만 확인), native 절
(`power_certificate`, `bus_power`, `sweep_power`, `bus_origins`, graph 마스크 등)이 해를
자르지 않음, Lean 물리 의미론과 Minecraft·Rust 시뮬레이터의 일치,
C01–C48 중 범위 밖 후보([exact_placer_derived_lemmas.md](exact_placer_derived_lemmas.md)의
"Lean 판정" 표), case rank coverage·`lazy_dust_merge`·`graph_mask_power` 아래의 순서 결과.
Rust 시뮬레이터와의 일치는 차등 테스트 P1로 작은 상자에서 **측정**만
했다([`lean_differential_p1.md`](lean_differential_p1.md), 6절).

장기 방향(물리 의미론 → 도메인 이론 → solver 모델의 층 분리, 증명 의무 표, 첫 Domain 정리)은
[formal_layers_plan.md](formal_layers_plan.md)에 있다.

## 1. 현재 보장과 목표

현재 받아들이는 배치는 다음 조건을 만족한다
([exact_placer_constraint_formula.md](exact_placer_constraint_formula.md)).

```text
Accepted(E) ⇔ Ψₙ(I,E) ∧ Verifier(decode(E))
Ψₙ ≔ Φₘ ∧ Nₖ(설정이 켠 native 절) ∧ (거절한 배치를 막는 절) ∧ Λₙ(acyclic.rs 루프 절)
```

- **soundness**는 사후 검사로 확보된다. `verify.rs`와
  `examples/support/decoder_verify.rs`가 NBT를 다시 읽어 전수 입력과 모든 전이를
  시뮬레이터로 검사한다. 신뢰 대상은 Rust 시뮬레이터, decode, NBT 입출력이다.
- **completeness**는 보장이 없다. Φ에 덧붙인 가지치기 절(대칭 제거, 루프 절,
  구조적 하한, 후보 C01–C48)이 유효한 해를 자를 수 있다. 실제로 region cut에서
  그런 버그가 있었다.

트랙의 목표를 정리 형태로 쓰면 다음과 같다.

```text
G1  ∀I E.  Φ_m(I,E) ∧ Adm(decode E) ∧ Reach15(E) ∧ Comb(I)
            ⇒ ∀q. Sim(decode E, in(q)) 가 정착하고 ∀o. out(o) = on(class(o), q)
G2  ∀L.  (∀E. Φ_m(I,E) ⇒ L(I,E))      -- 상대적 해 보존: Models(Φ∧L) = Models(Φ)
    ∀L.  (∀E. Valid(E) ⇒ L(I,E))      -- 물리적 해 보존(Valid는 물리 의미론 기준)
G3  G2를 증명한 절만 rsdsl에 넣고, 고정 벤치마크로 측정해 채택
```

`Φ_m`은 설정 플래그 `m`(아래 `Mode`)에 따라 달라지는 모델이다. 모든 정리는 자신이
필요로 하는 모드 항목을 가설로 명시한다.

## 2. 형식화할 의미론 범위

### 2.1 블록과 전원

Exact placer가 내보내는 블록만 다룬다: `Air`, `Solid`, `Dust`, `Torch(a)`,
`Repeater(d)`, `Switch(a)`. 좌표계는 `src/world/position.rs`와 같다(`z`가 위, 북은 `+y`).
`Repeater(d)`는 rsdsl과 같이 `d` 쪽에서 읽고 `d̄` 쪽으로 낸다. 아래 규칙은 바닐라
Java Edition 동작을 요약한 **명세**이며 인게임 대조는 하지 않았다.

| 관계 | 규칙 (`Physics.lean`) |
|---|---|
| 강전원 블록 | 아래 칸의 켜진 토치, 이 블록을 향한 켜진 리피터, 이 블록에 붙은 켜진 레버 (`strongPowered`) |
| 약전원 블록 | 위에 놓인 켜진 가루, 이 블록을 가리키는 켜진 가루 (`dustPowered`) |
| 블록의 전원 | 강 ∨ 약. 토치와 리피터는 둘 다 읽는다 (`blockPowered`) |
| 가루 레벨 | 켜진 토치(받침 쪽 제외)·레버·리피터 출력·강전원 블록이 이웃이면 15, 아니면 연결된 가루 이웃의 최대 레벨 − 1 (`dustTarget`). 약전원은 가루로 가지 않는다 |
| 가루 연결 | 평지의 dust/torch/switch, 축이 맞는 리피터 끝, 막히지 않은 계단 위·아래 (`conn`). 연결이 없으면 십자, 하나면 직선 (`points`) |
| 토치 | 켜짐 ⇔ 받침 블록에 전원 없음 |
| 리피터 | 켜짐 ⇔ 뒤 칸이 전원을 줌. 뒤의 가루는 모양과 무관하게 읽는다 |
| 레버 | 켜짐 ⇔ 입력. 붙은 블록만 강전원, 다른 이웃 블록에는 전원을 주지 않는다 |

### 2.2 tick 모델: 세 층

| 층 | 대상 | 상태 |
|---|---|---|
| S0 정착 상태 | 어떤 부품도 바뀌지 않는 상태. `Settled w st input` | v0 구현 |
| S1 tick 전이 | redstone tick 단위. 토치 1rt, 리피터 지연 d rt, 가루·블록 0rt. 같은 tick 안의 갱신 순서는 비결정적 관계로 두어 **모든 순서**에서 성립하는 정리만 쓴다 | 설계만 |
| S2 관측 | 검증기 의미: 입력 a의 정착 상태에서 입력을 b로 바꾸고 조용해질 때까지 진행한 뒤 출력을 읽는다. burnout 없음. `timing`이면 도착 시각 ≤ `output_delay` | 설계만 |

S0만으로는 G1이 되지 않는다. 정착 상태가 존재해도 시뮬레이션이 다른 정착 상태나
진동으로 갈 수 있기 때문이다. 조합 회로에서는 다음 두 정리로 S0와 S2를 잇는다.

- **유일성:** 토치·리피터의 stage 순서가 비순환이고 해가 founded이면, 입력마다
  정착 상태가 유일하다.
- **수렴:** S1의 임의 갱신 순서에서 유한 tick(대략 `stageMax`와 리피터 지연의 합)
  안에 그 상태에 도달한다.

순차 회로는 state cut의 의미(저장 상태를 입력으로 보는 경우 분할)를 따로 정의한다.

### 2.3 명시적 제외

준연결(quasi-connectivity)과 피스톤, 레드스톤 블록, 비교기, 관측기, 리피터 잠금
(모델의 NoLock이 금지), 토치 burnout(Rust는 근사), 점(dot) 모양 가루, BUD,
청크 로딩. 외부에서 강전원을 받는 경계 블록(Rust의 self hard-power source,
PR #69 문제 1)은 아직 v0 입력에 없다. 입력은 레버뿐이다.

### 2.4 Φ의 Boolean 전원과 신호 감쇠

Φ는 켜짐을 Boolean으로만 다룬다. 가루의 15칸 감쇠는 `bus_strength_rows > 0`일 때
선택한 행에서만 제한한다(`bus_power.rs`). 기본 `rank_levels`는 24(`construct.rs`,
`compact.rs`)라서 rank 상한도 15칸을 보장하지 않는다. 따라서 G1은 가설
`Reach15(E)`(모든 켜진 가루가 15 이하 거리의 직접 원천을 가짐)를 갖거나,
인증서 검사에서 레벨을 다시 계산해야 한다. 지금은 사후 시뮬레이션이 이를 잡는다.

### 2.5 Rust 시뮬레이터와 알려진 차이

차등 테스트가 필요한 이유이자, 비교할 "허용 조각"을 정하는 근거다.

- Rust는 레버가 붙지 않은 옆 블록에도 약전원(`on_count`)을 준다. 토치는 이를 무시하고
  리피터는 읽는다. 바닐라에서는 그 블록이 꺼져 있다. 모델은 rule
  "스위치 옆 블록의 약전원은 토치는 무시하고 리피터는 받음 → 그런 배치 금지"로
  차이가 관측되는 배치를 막는다.
- 가루 모양. 처음에는 "Rust 가루는 저장된 `state`로 방향을 정한다"고 적었는데,
  이는 틀렸다.
  - 시뮬레이터는 `from_*` 생성자에서 `initialize_redstone_states`로 모양을 이웃에서
    다시 계산한다. 저장된 `state`는 시뮬레이션에 쓰이지 않는다.
  - 저장 모양이 의미를 갖는 곳은 Minecraft로 내보내는 NBT다.
  - P1에서 NBT 왕복 뒤 모양 27,242칸이 Lean `points`와 같았다.
- `from_settled_*`는 모든 토치를 켠 채 시작한다. 정착 상태가 하나뿐인 두 토치 고리도
  이 시작에서는 동기 진동한다(P1, 11건).
- P1에서 Rust 버그 하나를 찾았다. 레버를 켠 채 fresh 시작하면 토치 갱신을 놓치고,
  이는 방향에 따라 다르다(26건). 고치지 않았다.
- Rust의 시간 단위는 이벤트 cycle이며 game tick이 아니다. burnout은
  `TORCH_BURNOUT_*` 상수로 근사한다.
- PR #69 문제 8·9는 정착 값이 아니라 **전이 중 이벤트 전달**의 버그였다. 따라서
  S0 비교만으로는 같은 종류의 버그를 잡지 못한다(6절 P3).

## 3. Trusted base

| 구성 요소 | 지금 | 계획 후 |
|---|---|---|
| Lean 커널 + 표준 공리 | — | 신뢰. `Audit.lean`이 공리 목록 고정 |
| Lean 물리 의미론 ↔ Minecraft | — | 신뢰(명세). Rust와 차등 테스트, 분쟁 시 인게임 확인 |
| Lean Φ ↔ `exact_placer.rsdsl` | — | 손으로 옮김(신뢰). M1부터 규칙 해시 드리프트 검사. M5의 export로 축소 |
| rsdsl grounder·CNF·native emitter | soundness·completeness 모두 신뢰 | soundness에는 불필요(인증서). completeness 주장에는 계속 신뢰 |
| SAT solver(CaDiCaL)의 SAT 답 | 사후 검사로 불신 | 인증서 검사로 불신 |
| SAT solver의 UNSAT 답 | 신뢰("이 상자로는 불가능") | CaDiCaL FRAT(`frat.rs`)를 LRAT로 변환하면 검사 가능. Lean core에 건전성이 증명된 LRAT 검사기가 있다(`Std.Tactic.BVDecide.LRAT.check_sound`) |
| decode, NBT 쓰기·읽기 | 신뢰(왕복 검사) | 인증서를 NBT 재읽기 결과에 대해 검사하면 decode는 빠진다 |
| Rust 시뮬레이터 | soundness의 유일한 근거 | G1 이후 교차 검증 수단 |

## 4. 정리 진술

### 4.1 Φ 전기 조각과 모드 (`Phi.lean`, `Modes.lean`, `Encoding.lean`)

기하는 추상화한다. `feeds : Feed Cell → Prop`는 임의 술어이므로, 이 위의 정리는
모든 상자 크기와 모든 블록 배정에 대해 성립한다. 기하 사실이 필요하면 가설로 받는다.

```text
Feed      ≔ (src, dst, source ∈ {dust,torch,repeater,solid,switch}, sink ∈ {dust,repeater,solid})
open(e)   ≔ sink ≠ solid ∧ Cut(src,dst)
V(q,e)    ≔ if source=solid ∧ sink=dust then Strong(q,src) else Powered(q,src)
Soundness_m ≔ ∀e q. feeds e ∧ ¬open e ⇒
                (m.forward(source,sink) ⇒ (V(q,e) ⇒ Powered(q,dst)))
              ∧ (m.reverse(source,sink) ⇒ (Powered(q,dst) ⇒ V(q,e)))
TorchRule  ≔ ∀t q. torch t ⇒ (Powered(q,t) ⇔ ¬Powered(q,support t))
Labelled   ≔ ∀q c. Powered(q,c) ⇔ on(sig c, q)
```

`Mode`는 rsdsl 규칙 "건전성"이 어떤 함의를 grounding하는지 나타낸다.
`Modes.lean`의 `SoundFlags.mode`는 규칙의 `where` 필터와 `if` 사슬을 그대로 옮겨
여섯 플래그(`graph_mask_power`=gmp, `merged_dust()`=md, `bus_label_equality`=ble,
`raw_truth_bits`=raw, `compact_signal_labels`=csl, `share_pair_tests`=spt)의 모든
조합에서 모드를 계산한다. 닫힌 꼴은 다음과 같다. 64개 조합 전부를 증명했다(`SoundFlags.mode_spec`).

```text
In(f,j)      ≔ ¬gmp ∨ j=repeater ∨ (j=dust ∧ (¬md ∨ (ble ∧ f=dust)))      -- where 필터
forward(f,j) ⇔ In(f,j)
reverse(f,j) ⇔ In(f,j) ∧ (j=repeater ∨ (j=dust ∧ ¬md) ∨ (ble ∧ ¬raw ∧ f=dust ∧ j=dust))
```

csl·spt는 모드에 나오지 않는다(`SoundFlags.mode_encoding_independent`). 둘은 같은
함의를 다른 변수로 쓰는 인코딩 선택이다. 아래 표는 (source, sink)별 함의다.
"모두"는 다섯 source 전부다. block→dust의 V는 `Strong`이다.

| 플래그 | Lean 모드 (일치 정리) | forward | reverse | 실행 |
|---|---|---|---|---|
| ¬gmp, ¬md | `Mode.formula` (`formula_mode`, `mode_of_unmerged`) | 모두 | sink ≠ solid | 기본. 명세 문서의 기본 m |
| ¬gmp, md, ¬ble | `Mode.mergedDust` (`merged_mode`) | 모두 | sink = repeater | `case_rank_levels > 0` 또는 `lazy_dust_merge` |
| ¬gmp, md, ble, raw | `Mode.mergedDust` (`mode_raw_bus`) | 모두 | sink = repeater | raw이면 bus 분기를 건너뛴다 |
| ¬gmp, md, ble, ¬raw | `Mode.busLabel` (`busLabel_mode`) | 모두 | repeater, dust→dust | bus label |
| gmp, md, ¬ble | `Mode.graphMask` (`graphMask_mode`) | sink = repeater | sink = repeater | `graph_mask_power` |
| gmp, md, ble, ¬raw | `Mode.graphMaskBus` (`graphMaskBus_mode`) | repeater, dust→dust | 같음 | gmp + bus label |
| gmp, ¬md | (이름 없음, `mode_spec`) | sink ≠ solid | sink ≠ solid | Rust가 거부(gmp ⇒ `lazy_dust_merge`) |
| gmp, md, ble, raw | (이름 없음, `mode_spec`) | repeater, dust→dust | sink = repeater | Rust가 거부(gmp ⇒ `graph_scope` ⇒ ¬raw) |

포함 관계: `graphMask ≤ graphMaskBus ≤ busLabel ≤ formula`, `mergedDust ≤ busLabel`
(`Mode.le`, `Electrical.soundness_mono`). 강한 모드의 Soundness가 약한 모드의 것을 함의한다.

기존 정리가 각 모드에서 성립하는지는 다음 특성화로 판정한다. 모두 "모든 기하(임의
`feeds`)에서 `Soundness m`만으로 함의되는가"에 대한 필요충분조건이다.

- `L1Kind_implied_iff`, `C12Kind_implied_iff`: source 종류 f의 L1·C12 ⇔ `m.forward f solid`
- `L2Kind_implied_iff`, `C04Kind_implied_iff`: sink ≠ solid이고 block→dust가 아닌 (f, j)의 L2·C04 ⇔ forward ∧ reverse

| 모드 | L1·C12 | L2·C04, sink = repeater | L2·C04, 가루 아닌 f → dust | L2·C04, dust→dust |
|---|---|---|---|---|
| `formula` | 성립 (`formula_table`) | 성립 | 성립 | 성립 |
| `mergedDust` | 성립 (`mergedDust_table`) | 성립 | **불성립** (`L2_not_preserving_mergedDust`, `mergedDust_C04_torch_dust_fails`) | 모드만으로는 불성립 (`mergedDust_L2_dust_dust_needs_geometry`). 양방향 Feeds 기하로 L2 성립 (`L2_dust_symm`) |
| `busLabel` | 성립 (`busLabel_table`) | 성립 | **불성립** (`busLabel_L2_torch_dust_fails`) | 성립 (`busLabel_L2_dust_dust`) |
| `graphMask` | **불성립** (`graphMask_L1_fails`, `graphMask_C12_fails`) | 성립 (`graphMask_table`) | 불성립(forward 없음) | 불성립(forward 없음) |
| `graphMaskBus` | **불성립** (`graphMaskBus_table`) | 성립 | 불성립(forward 없음) | 성립 |

"불성립"은 규칙 "건전성"만으로는 함의되지 않는다는 뜻이다. 반례는 추상 `Electrical`
(`twoCell`, `twoIntoOne`)이며 실제 상자 안의 배치가 아니다. merged-dust의 torch→dust
반례만 물리적으로도 정상인 배치(토치 두 개가 한 가루를 OR로 구동)다. `graph_mask_power`
실행에서 L1·C12가 실제 해를 자르는지는 native 마스크 절(`graph_regions.rs`
`prove_sources`)에 달려 있다. 코드 주석은 그 절이 빠진 순방향 조건을 대신한다고 하지만
**증명하지 않았다**. 따라서 이 모드에서 L1·C12를 가지치기로 쓰면 안 된다.

검사하는 행. `CheckCase`(`stage_input_cases`의 행 가정)와 `omitted_electrical`(raw·
`output_care`에서 관측하지 않는 행)이 일부 행을 빼면 규칙은 남은 행에서만 제약한다.
`Electrical.SoundnessOn E rows m`이 이 진술이고 제한한 `Electrical`의 `Soundness`와
같다(`Electrical.soundnessOn_iff_restrict`). 그래서 위 정리는 모두 검사한 행에서만
성립하고, 다른 행에 대해서는 아무것도 말하지 않는다(예: `C12_on`, `torchRuleOn_iff_restrict`).

**인코딩 lemma** (`Encoding.lean`). 각 분기가 위 표의 경우별 함의와 같다는 것을
가설을 명시하고 증명했다. 모델 쪽 기호는 `Encoded`(Electrical + `carries` + `checked`)다.

| lemma | 진술 | 가설 |
|---|---|---|
| (a) `Encoded.labelsMatch_iff` | `LabelsMatch[s,t] ⇔ ∀k. Powered[k,s] ⇔ Powered[k,t]` | `ClassPowered`(Powered가 Sig에서 옴), `OneHot`(Sig가 one-hot), `CodeFaithful`(코드 같음 ⇔ 함수 같음), `CodeZero`(0 코드 ⇔ 꺼진 함수) |
| `Encoded.perBit_iff_labelsMatch` | spt가 꺼진 label 분기(비트별 절) ⇔ `LabelsMatch` | 없음 |
| `Encoded.labelComplement_iff` | 토치 label 규칙 `Label[c,b] ⇔ ¬Label[d,b]` ⇔ 경우별 반대 | `ClassPowered`, `OneHot`, `CodeComplement`, `CodeFull`, 비트·행이 하나 이상 |
| (b) `Encoded.signalSubset_iff` | `SignalSubset[s,t]` ⇔ 검사한 행의 경우별 forward | feed가 block→dust가 아님(분기의 `not strong`) |
| `soundnessOn_of_rule` | 모든 플래그에서 grounding된 규칙 ⇒ `SoundnessOn checked fl.mode` | class 모드(¬raw)에서만 `ClassEncoding`, 가루 source가 신호를 실음 |
| `rule_of_soundnessOn` | 역방향 | ¬raw이고 ble ∨ csl이면 모든 행이 검사됨, 클래스 함수가 서로 다름, class 모드에서 dust→dust 도착 칸이 신호를 실음 |
| `rule_iff_soundnessOn` | 위 둘의 동치. 각 모드의 Soundness가 rsdsl 경로와 일대일 | 위 가설의 합 |
| `torchRuleOn_of_clauses` | `grouped_torch_truth`가 아니면 토치 규칙 ⇒ `TorchRuleOn checked` | label 변형에서 `CodeComplement`, `CodeFull` |
| `torchRule_iff_grouped` | native `refine_torch_functions` 절 ⇔ 모든 행의 `TorchRule` | 토치는 켜지는 신호를 실음, 받침이 신호를 실음 |
| (c) `labelled_of_rawClass`, `labelledOn_of_rawClass` | 모든 칸에 `RawClass[c, sig c]`이면 `Labelled` | 없음 |
| `rawClass_of_labelledOn`, `rawClass_oneHot` | 역방향, 클래스 함수가 다르면 RawClass는 one-hot | 공기가 아닌 칸, 함수 단사 |
| `L1_rawClass`, `L2_rawClass` | raw 모드에서 RawClass를 가진 두 칸 사이의 L1·L2(검사 행) | 해당 모드 함의 |
| `raw_not_labelled` | raw에서 중간 파형(¬a)은 어휘 `{0, a}`로 `Labelled`가 될 수 없다 | — |

코드 가설의 Rust 쪽 근거는 테스트다(증명 아님). `dsl.rs`
`compact_codes_satisfy_the_lean_code_hypotheses`가 `signal_labels`로 2입력(4행, 마스크 15)의
어휘 2¹⁶개 전부와 3입력(8행, 마스크 255) 어휘 2000개 표본에서 `CodeFaithful`·`CodeZero`·
`CodeFull`·`CodeComplement`를 확인한다. rsdsl grounding이 `RuleGrounded`와 같다는 것은
손으로 옮긴 것이다(신뢰). `tests/lean_rule_drift.rs`가 옮긴 규칙·정의의 해시를 확인해
규칙이 바뀌면 실패한다(5절).

### 4.2 해 보존 (G2) — 증명한 것

```text
preserving_of_implied:   (∀x. Φ x ⇒ L x) ⇒ (λx. Φ x ∧ L x) = Φ
not_preserving_of_witness: Φ x ∧ ¬L x ⇒ (λx. Φ x ∧ L x) ≠ Φ
```

해에는 보조 변수까지 포함된다(`derived_lemmas` 문서의 기준과 같다).

| Lean 이름 | 진술 | 필요한 가설 |
|---|---|---|
| `L1`, `L1_power` | solid sink: `a ≼ b` | `m.forward(f, solid)` |
| `L2`, `L2_power`, `L2_formula` | EqEdge 양끝 함수 동치 | forward·reverse. `Mode.formula`에서는 무조건 |
| `L2_dust_symm` | merged 모드의 가루↔가루 동치 | 양방향 Feeds(rsdsl "가루 ↔ 옆 가루"), 양방향 비Cut |
| `L2_not_preserving_mergedDust` | merged 모드에서 L2 추가는 해를 자름 | 반례: 토치 둘이 한 가루를 OR |
| `C04` | 한 칸으로 들어오는 두 EqEdge의 원천 함수 동치 | 두 간선 모두 forward·reverse |
| `C12`, `C12_preserving` | 켜진 토치의 받침으로 들어가는 켜진 원천 없음 | `m.forward(f, solid)`, TorchRule |
| `regionCut_of_founded`, `regionCut_preserving` | 모든 S, 모든 행에서 region cut 성립 | `Founded` |
| `founded_of_measure` | coverage + 순서 측도 ⇒ Founded | 측도가 선택된 간선에서 엄격히 증가 |
| `oldRegionCut_not_preserving` | 예전 절은 해를 자름 | 반례: 토치 하나 |

후보 C01–C48(`Candidates.lean`, 순서 결과는 `Order.lean`). 후보별 판정과 필요한 모드
항목은 [exact_placer_derived_lemmas.md](exact_placer_derived_lemmas.md)의 "Lean 판정" 표에 있다.
`ElecPhi m` ≔ `Soundness_m ∧ TorchRule ∧ StrongExplained`, `EagerPhi`는 그 위에 순서·coverage를 더한 것(4.3절).

| Lean 이름 | 진술 | 필요한 가설 |
|---|---|---|
| `C01`, `C02`, `C32` 등 `Cxx_preserving` | 증명한 후보 C01–C03, C05–C11, C13, C14, C17–C22, C32의 `Φ ⇒ L` | 후보별 모드 항목. C17·C19·C20·C22는 `RankOn`, C18·C21은 `StageOn` |
| `C23`, `C24`, `C26` | 단계 경로 하한, 지연 하한(timing) | `StageOn`, `TimingRules` |
| `C03`·`C04`·`C06`·`C07`·`C08_not_preserving_mergedDust` | merged 모드에서 추가하면 해를 자름 | 반례 `MCell`(토치 둘이 한 가루를 OR) |
| `C13_cut_not_preserving`, `C14_or_links_not_preserving` | ¬Cut 없는 C13, OR 링크의 C14는 해를 자름 | 반례 `CutCell`, `RingCell` |
| `C47_not_preserving`, `C48_not_preserving` | 역방향 항목이 formula 이하인 모든 모드에서 해를 자름 | 반례 `LatchCell`, `WeakCell` |
| `eager_founded`, `eager_regionCut`, `eager_regionCut_preserving` | eager 해는 relay graph(Given 근 포함)에서 Founded, 모든 region cut 성립 | `EagerPhi`, `RankOn`, `StageOn`, rv(·,dust), rv(·,repeater), fw(·,solid) |
| `eager_founded_of_given` | Given 근 없이 Founded | 켜진 Given 셀이 lazy 그래프에서 Supported |
| `founded_iff_regionCut` | 모든 S의 region cut ⇔ Founded | 없음 |
| `founded_of_certificate`, `certificate_regionCut` | power certificate 절 ⇒ Founded(임의 그래프, strong graph 포함) | `CertClauses` |
| `eager_strong_counterexample`, `eager_strong_regionCut_not_preserving` | strong graph에서는 eager ⇏ Founded | 반례 `LoopCell`(formula, rank·stage 켬) |
| `eager_not_founded_without_rank`, `eager_not_founded_without_stage` | rank가 꺼지거나(merged 포함) stage가 꺼지면 eager ⇏ Founded | 반례 `PairCell` |

### 4.3 region cut과 Founded (`RegionCut.lean`)

```text
Supported(c) ::= driver(c) ∧ Powered(c)          -- 토치·스위치
              |  stateSource(e) ∧ dst e = c      -- 활성 state cut
              |  active(e) ∧ Powered(src e) ∧ Supported(src e) ∧ dst e = c
Founded     ≔ ∀c. Powered(c) ⇒ Supported(c)
RegionCut(S) ≔ (∃c∈S. Powered c) ⇒ (∃c∈S. driver c ∧ Powered c)
                                  ∨ (∃e. dst e ∈ S ∧ stateSource e)
                                  ∨ (∃e. dst e ∈ S ∧ src e ∉ S ∧ active e ∧ Powered(src e))
```

`acyclic.rs::region_cut`의 절과 같은 모양이다. `active`는 `edge.literals(enc)`이며
강전원 블록→가루 간선은 원천이 driver다(`power_edges`). Founded는 의도한 의미이지
Minecraft 전체가 아니다. 리피터 고리는 원천 없이 켜진 채 유지될 수 있지만 모델은
상태를 명시적 state cut으로만 표현하므로 그런 배치를 일부러 배제한다. 그래서 이
completeness는 founded 배치에 대한 상대적 진술이다.

#### 순서와 Coverage ⇒ Founded (`Order.lean`)

`Order.lean`은 rsdsl의 정당화 규칙을 옮긴다. 변수는 `Justification`(Contrib, Rank,
Stage, Given, Unpowered)이고 rsdsl처럼 비Given 대상에만 걸린다.

```text
OrderRules:  Contrib(e) ⇒ Feeds(e)
             sink=repeater ∧ StageOn ∧ ¬Cut         ⇒ Stage[s] < Stage[t]
             sink≠repeater ∧ RankOn                 ⇒ Rank[s]  < Rank[t]
             sink≠repeater ∧ StageOn ∧ ¬(DS ∧ Cut)  ⇒ Stage[s] ≤ Stage[t]
             sink≠solid                              ⇒ ¬Unpowered[s]
TorchStage:  StageOn ∧ ¬Given[t] ⇒ Stage[support t] < Stage[t]
Coverage:    선 셀(가루·리피터)은 ¬Unpowered이면 Contrib이 있다
             켜진 블록은 켜진 원천의 Contrib이 있다(case rank 없는 형태)
RankOn ≔ rank_levels > 0 ∧ ¬merged_dust(),  StageOn ≔ stage_levels > 0
```

`EagerPhi m cfg`는 `Soundness_m ∧ TorchRule ∧ StrongExplained ∧ OrderRules ∧ TorchStage
∧ Bounded ∧ Coverage ∧ UnpoweredOff ∧ KindsCover`다. 마지막 둘은 "Unpowered 셀은 꺼짐",
"켜진 셀은 블록·선·토치·스위치 중 하나"라는 기하 사실이며 가설이다.

`acyclic.rs::power_edges(.., distinguish_strong = cuts.is_empty())`는 두 그래프를 만든다.

- **relay graph**(`relayGraph`, state cut이 있는 순차 인스턴스): 관계 하나가 간선 하나다.
  블록→가루 간선은 블록에서 시작한다. driver는 토치·스위치, 열린 cut을 건너는 관계는
  state source다.
- **strong graph**(`strongGraph`, cut이 없는 조합 인스턴스, `power_certificate.rs`):
  블록→가루 관계는 블록의 강전원 driver마다 간선 하나(driver → 가루)가 된다.
  strong graph에서 founded이면 relay graph에서도 founded다(`founded_relay_of_strong`).

결과:

1. `eager_founded`: `RankOn`, `StageOn`, rv(·,dust), rv(·,repeater), fw(·,solid)이면 eager
   해는 relay graph에 Given 셀을 근으로 더한 그래프에서 Founded다. 측도는
   `orderMeasure = Stage·(rank_levels+1) + Rank`이며 비리피터 Contrib은 Rank 엄격·Stage
   비감소, 리피터 Contrib은 Stage 엄격이므로 선택된 간선에서 엄격히 증가한다.
   켜진 블록은 Coverage가, 켜진 선 셀은 Contrib과 역방향 soundness가 켜진 원천을 준다.
   Cut을 건너면 state source다. Given 셀이 lazy 그래프에서도 Supported라는 가설을
   주면 근 없이 `LazyIndex` 그래프 자체에서 Founded다(`eager_founded_of_given`).
   Given 셀은 `LazyIndex`의 driver가 아니므로 이 가설은 동결 조각의 성질로 남는다.
2. `eager_strong_counterexample`: strong graph에서는 같은 진술이 거짓이다. 블록이 약전원
   가루로만 Coverage를 얻고, 블록 옆 가루가 블록에서 Contrib을 받고, 그 가루가 블록을
   강전원으로 켜는 리피터를 먹인다. eager 규칙은 모두 성립하지만 `{가루, 리피터}`에는
   driver도 바깥에서 들어오는 켜진 간선도 없다. `mod.rs`와 `working_set.rs`는 SAT 모델마다
   `refine`을 부르므로 조합 인스턴스에서는 이런 eager 해를 region cut이 제거한다.
   제거되는 해는 strong graph 기준 unfounded 해뿐이다(`regionCut_of_founded`).
3. `eager_not_founded_without_rank`, `eager_not_founded_without_stage`: `rank_levels = 0`
   (lazy 기본값) 또는 merged dust에서는 Rank 부등식이 없어 서로를 정당화하는 가루 두 개가,
   `stage_levels = 0`이면 가루와 리피터 쌍이 eager 규칙을 모두 만족하면서 unfounded다.
   이때 비순환성은 lazy 절이 맡는다. `founded_iff_regionCut`은 모든 S의 region cut이
   Founded와 정확히 같음을 보인다. `refine`이 unfounded 켜진 셀이 없을 때만 모델을
   받아들인다는 것은 Rust 쪽 동작이며 Lean에서 증명하지 않았다.
4. `founded_of_certificate`: `power_certificate.rs`의 2n 정점(모은 복사본, 물리 복사본)과
   공유 rank 절(`CertClauses`)은 임의의 전원 그래프에서 Founded를 준다. 이중 그래프에서
   `founded_of_measure`를 쓰고 Supported를 물리 셀로 사영한다. strong graph에 쓰면 인증된
   해는 조합 `LazyIndex`의 region cut을 모두 만족한다(`certificate_regionCut`).

형식화하지 않은 것: case rank coverage(`case_rank_levels > 0`, 경우별 블록 rank),
`graph_mask_power`의 순서 변형. `lazy_dust_merge`(non-grouped 경우별 가루 절, rank 없음)는
[lean_merged_dust_mode.md](lean_merged_dust_mode.md)에서 다룬다(`g1_merged`, `physical_merged`). case rank 모드에도 strong graph 반례와
같은 간극이 있을 것으로 보이지만 증명하지 않았다.

### 4.4 soundness (G1) — 진술과 분해

조합 회로의 S1 의미론, S-b, S-c는 의미론적 가설 `Staged` 아래에서 증명했다(M4):
`docs/lean_g1_combinational.md`. S-a와 Φ ⇒ `Staged`(timing 모드)도 증명했다(M4b):
`docs/lean_g1_sa.md`. 기본 모드(`Contrib`만 순서)에서는 Φ ⇒ `Staged`가 거짓이다(리피터 고리 반례).
기본 모드에서는 구조 가설 `GateAcyclic`(모든 `Feeds`·토치 받침에 단계 함수가 있음) 아래 G1을 증명했고
(`g1_default`), timing이 잃는 해가 정확히 게이트 고리 해임을 보였다(`timing_iff_gateAcyclic`). 고리는 실제
Exact에서 배치되고 출력에 안 보이면 시뮬레이터도 통과한다. 플래그 `gate_cycle_check`(조합 넷리스트, 기본값 켬)가 검사한다:
[lean_g1_default_mode.md](lean_g1_default_mode.md).

```text
S-a 고정점:  Φ_m(I,E) ∧ Adm ∧ Reach15 ⇒ ∀q. Settled(decode E, in(q), st_q)
             (st_q는 Powered(q,·)에서 만든 lit/level)
S-b 유일성:  stage 비순환 ∧ Founded ⇒ 입력마다 Settled 상태 유일
S-c 수렴:    S1의 모든 갱신 순서에서 유한 tick 안에 그 상태 도달
G1 = S-a ∧ S-b ∧ S-c ∧ (출력 관측 Obs가 물리 출력과 일치)
```

S-a의 기하 일치 lemma(rsdsl `Feeds` ⇔ `drivesDust`·`blockPowered`·`repeaterInput` 등)는
`Support`만으로 성립했다(`GeoAgree.lean`). 남은 가설은 `docs/lean_g1_sa.md` 6절.

순차 회로(래치·플립플롭)는 저장 상태를 입력으로 보는 state cut으로 나눠, 저장값마다 조합 G1을
재사용하고 set/reset/hold를 모든 run에 대해 증명했다: [`lean_g1_sequential.md`](lean_g1_sequential.md).

### 4.5 가속 (G3)으로 가는 경로

1. Lean에서 `Φ_m ⇒ L`을 증명한다(모드 가설 포함).
2. rsdsl에 플래그 뒤로 L을 추가한다. 기본값은 끈다.
3. `tools/pruning_lab` 벤치마크로 CNF 크기·ground 시간·solve 시간·conflicts·timeout을
   측정한다. 이미 UNSAT인 문제만으로 판단하지 않는다.
4. 측정으로 이득이 확인된 경우만 기본값을 바꾼다.

L1/L2를 중복 추가했을 때 RS latch에서 오히려 느려진 기록이 있다
([exact_placer_derived_lemmas.md](exact_placer_derived_lemmas.md)). 증명은 안전성만
주고 속도는 주지 않는다. 증명된 성질을 이용해 기존 절을 **대체**하는 C35 같은
변환이 더 유망하다. 대체는 양방향 동치 증명이 필요하다.

첫 G3 측정(C12, C17, C18을 플래그 뒤에 구현, 현황표·안전성 점검·A/B):
[exact_proven_pruning_speed.md](exact_proven_pruning_speed.md).

## 5. Rust와의 연결 방식 비교

| | A. 인증서 검사 | B. rsdsl → Lean export | C. 추출(Lean 코드 실행) |
|---|---|---|---|
| 방식 | Rust가 결과 배치(와 상태)를 내보내고 Lean으로 증명된 검사기가 판정 | rsdsl 규칙 스키마를 Lean 정의로 생성하고 그 위에서 증명 | 배치기 일부를 Lean으로 쓰고 C로 컴파일해 Rust에서 호출 |
| G1 | 인스턴스별로 직접 보장. grounder·solver·decode 불신 가능 | 스키마 정리로 보장하나 grounder·CNF를 신뢰 | 실행 코드 자체가 증명됨 |
| G2·G3 | 해당 없음(해 하나만 봄) | 실제 모델 텍스트에 대한 해 보존 증명 | 가능하나 SAT 인코딩 전체 재작성 필요 |
| 신뢰 대상 | 검사기 명세(물리 의미론), Lean | exporter, grounder, CNF | Lean 컴파일러, FFI |
| 비용 | 작음. 검사기는 오프라인 실행 가능 | 중간. rsdsl 파서는 이미 있음 | 큼. CaDiCaL 경로와 성능 핵심부 재작성 |
| 드리프트 | 의미론만 맞추면 모델 변경에 강함 | export를 CI에서 재생성해 비교 | 코드가 곧 명세 |

**선택: G1은 A, G2·G3는 B, C는 하지 않는다.** M0의 손으로 옮긴 Φ는 B의
부트스트랩이다.

- A는 모델·grounder·solver가 아무리 바뀌어도 "이 출력은 맞다"를 증명으로 준다.
  지금의 사후 시뮬레이션을 대체하거나 보강할 수 있고 trusted base를 가장 많이 줄인다.
- B는 "이 가지치기 절은 실제 모델에서 해를 자르지 않는다"를 다룰 수 있는 유일한
  선택지다. A는 해 하나만 보므로 completeness를 말할 수 없다. rsdsl은 이미 파서와
  AST가 있고 `choice`·`def`·`rule`·`any/all`이 유한 영역 1차 논리라 Lean의 얕은
  임베딩으로 옮기기 쉽다. 설정 플래그의 `if`는 `Mode`처럼 Bool 매개변수가 된다.
- C는 Lean 런타임을 Rust 빌드에 들이고 SAT 경로를 다시 써야 하는데, 얻는 것은 A가
  더 싸게 준다. CNF 인코딩의 정합성도 여전히 따로 증명해야 한다.

A의 구체 형태: `lake exe redstone-check cert.json`. 인증서는 NBT를 다시 읽은 블록
목록, 입력·출력 위치, 경우별 상태(토치·리피터 켜짐, 가루 레벨)다. 검사기는
`settledOn`, Founded(Lean이 계산), 출력 일치를 확인하고, 정리
`check cert = true → Settled ∧ Founded ∧ 출력 일치`를 갖는다. S-b·S-c를 증명하기
전까지는 "정착 상태가 존재하고 그것이 진리표와 같다"까지만 보장한다.

B의 구체 형태: `rsdsl` crate에 `export-lean` 하위 명령. 생성 파일을 저장소에 두고,
CI가 재생성 결과와 비교한다. 손으로 쓴 `Phi.lean`은 "생성된 모델 ⇒ Φ 전기 조각"
정리로 바뀐다. 그 전 단계로 M1은 해시 드리프트 검사를 넣었다. `Phi.lean`의
`transcribedRsdsl`이 Lean이 옮긴 rsdsl 항목(규칙 "건전성", 토치 규칙, 그 규칙이 읽는
`Powered`·`RawClass`·`Carries`·`Label`·`LabelsMatch`·`SignalSubset`·`CheckCase`·`Cut`·
`Strong`·`merged_dust`)의 FNV-1a 64 해시를 기록한다. 해시는 `//` 주석을 지우고 공백을
하나로 줄인 본문에서 계산하므로 토큰이 바뀔 때만 달라진다. `tests/lean_rule_drift.rs`
(`cargo test --release --test lean_rule_drift`)가 모델에서 항목을 다시 뽑아 비교하고,
다르면 새 해시 줄을 출력하며 실패한다. Lean 쪽과 4.1절 표를 다시 확인한 뒤 그 줄을
붙여 넣는다.

## 6. 차등 테스트 계획: Lean 의미론 ↔ Rust 시뮬레이터

목적: 작은 허용 세계에서 두 의미론이 정착 값(그리고 나중에 전이)에서 일치하는지
확인한다. 일치는 Lean 명세의 신뢰도를, 불일치는 어느 한쪽의 버그를 뜻한다.

**공통 fixture 형식** (`target/lean-diff/*.json`):

```json
{"dim":[5,1,2],
 "blocks":[{"pos":[0,0,1],"kind":"switch","attach":"east"},
           {"pos":[1,0,1],"kind":"solid"},
           {"pos":[2,0,1],"kind":"torch","attach":"west"},
           {"pos":[3,0,1],"kind":"dust"}],
 "cases":[{"inputs":{"0,0,1":true},
           "rust":{"lit":["0,0,1"],"level":{"3,0,1":0}}}]}
```

**판정 절차**

1. Rust: `Simulator::from_settled_with_limits_and_trace`로 시작해 입력을 걸고
   조용해질 때까지 진행한 뒤 모든 칸의 켜짐·레벨을 기록한다. 진동·burnout이면 그
   사실을 기록한다.
2. Lean: Rust 상태에 `settledOn`을 평가한다. 거짓이면 불일치.
3. Lean: 부품 수가 작으면(토치·리피터 ≤ 16) 모든 Bool 배정을 열거하고 가루 레벨을
   고정점 반복으로 계산해 **모든** 정착 상태를 구한다. 둘 이상이면 모호(래치 등)로
   분류하고 Rust가 고른 상태가 그중 하나인지만 본다.
4. Rust: NBT 쓰기→읽기 후 가루 `state`가 Lean의 `conn`/`points`와 같은지 본다.

**세계 생성기**

- P1 전수: 3×1×2, 2×2×2, 3×2×2 상자의 모든 허용 세계(Domain·Support·SwitchGap·
  NoLock 만족)를 대칭 동치류로 줄여 열거한다. 블록 쌍 상호작용을 빠짐없이 덮는다.
- P2 무작위: 4×4×3에서 허용 세계를 샘플링한다(seed 기록).
- P3 실제 출력: Exact placer 결과(인버터, NOR, full adder, latch, 디코더 조각)와
  `test/` NBT. 순차 회로는 3단계의 모호 분류로 다룬다.
- P4 회귀: PR #69 "물리 경로에서 발견한 문제" 1·8·9의 세계. 8·9는 전이 버그이므로
  S1 의미론을 만든 뒤 전이 비교로 확장한다.

**불일치 분류**: Rust 버그 / Lean 명세 버그 / 허용 조각 밖 / 시간 의존(진동, 지연
경쟁). 확정된 불일치는 양쪽 테스트에 fixture로 남긴다. Lean 명세 분쟁은 인게임에서
확인한다.

**실행**: `cargo test --release --test lean_differential`이 fixture를 쓰고
`formal/`에서 `lake exe diff-check ../target/lean-diff`가 판정한다. 둘 다 release·오프라인이다.
보고에는 세계 수, 분류별 불일치 수, 덮은 상호작용 종류를 적는다. 성능은 목표가
아니다.

**P1 결과**([`lean_differential_p1.md`](lean_differential_p1.md))

- 실제 fixture 형식은 위 예시를 확장한 JSON lines다(`target/lean-diff/p1-<상자>.jsonl`).
- 상자는 3×1×2, 2×2×2, 3×1×3, 4×1×2다. 3×2×2는 하지 않았다.
- 허용 세계 170,514개를 동치류 70,821개로 줄였다. 비대칭 이미지 20개를 더해 Rust
  기록 881,361건을 판정했다.
- 판정 결과는 다음과 같다.
  - `agree` 874,226건
  - `both-unstable` 5,642건
  - 불일치 1,493건
    - Rust 버그 26건: fresh 시작의 방향 의존 토치 갱신 누락
    - 시간 의존 1,467건: all-off 클럭 1,367, burnout 89, 전부 켜진 시작의 동기 진동 11
    - Lean 명세 버그 0건
    - 허용 조각 밖 0건
- 정착 상태가 둘 이상인 (세계, 입력)은 없다.
- 확정된 불일치는 Rust `divergence_*` 테스트와 Lean `DiffFixtures.lean`에 양쪽
  fixture로 남겼다.
- 결과는 Lean v0와 Rust의 일치다. Minecraft와의 일치는 확인하지 않았다.

**P2–P4 결과**([`lean_differential_p2_p4.md`](lean_differential_p2_p4.md))

- P1의 Rust 버그(fresh 시작 토치 갱신 누락)를 `run_inner`에서 고쳤다. P1 재실행에서
  Rust 버그 0건, 비대칭 이미지 0개다.
- P2: 4×4×3 무작위 10,000개 세계, 기록 153,586건이다. 불일치 767건은 모두 시간
  의존이다.
- P3: 저장소 NBT 67개 중 60개를 판정했다(조각 밖 3, 레버 수 범위 밖 4). 기록
  2,665건 중 시간 의존 35, 판정 불가 1이다.
- P4: PR #69 문제 1·8·9를 레버 세계 3개로 넣었고 27건 모두 일치한다.
  - 수정을 되돌린 변이에서 S0 판정은 문제 9만 잡았다(디코더 전이 16건). 1과 8은
    잡지 못했다.
- 네 단계 모두 Rust 버그와 Lean 명세 버그는 0건이다.

**P5 결과**([`lean_g1_run_observation.md`](lean_g1_run_observation.md) 4절)

- tick 단위 비교. Lean 쪽은 `runFast`(= `runDet`, 증명된 run)이고 `lake exe tick-check`가
  P1(4개 상자 전부)·P2 세계의 Rust cycle trace와 매 tick 비교한다. 955,643 run 중
  불일치는 Rust의 동기 cycle, 리피터 펄스 복제, burnout, Rust만의 진동(P2 45건, 그중 32건은
  동기 갱신으로도 설명되지 않고 확인한 1건은 Rust 가루 글리치)이다. 정착 상태가 다른 run과
  Lean만 정착하지 못한 run은 0건이다. Rust 리피터 지연 d는 d+2 cycle로 맞췄다.

## 7. 로드맵

| 단계 | 산출물 | 완료 기준 |
|---|---|---|
| M0 (완료, PR #71) | Lean 프로젝트, Φ 전기 조각, L1/L2/C04/C12/region cut, 물리 v0 | `lake build` 통과, 공리 감사 |
| M1 (완료, PR #74) | Φ 명세 갱신(PR #69의 raw truth bits, bus power, `power_certificate`, checkpoint), Mode 표 완성, 인코딩 lemma, 규칙 해시 드리프트 검사 | 각 모드의 Soundness가 rsdsl 경로와 일대일: `rule_iff_soundnessOn`(인코딩 가설 아래). native 절은 분류만 했다 |
| M2 (완료, P1 PR #72, P2–P4 PR #78) | 차등 테스트 P1–P4, P1의 Rust 버그 수정 | 불일치 0 또는 분류·수정 완료: 남은 불일치는 모두 시간 의존(P3 판정 불가 1) |
| M3 (완료, [lean_certificate_checker.md](lean_certificate_checker.md)) | 인증서 검사기(A): `check_sound`, `lake exe cert-check` | 인증서 39개 중 38 통과, 1 조각 밖(천장 레버), 실패 0. 정착 상태 존재까지이고 S-b·S-c는 M4 |
| M4 (S1·S-b·S-c, `docs/lean_g1_combinational.md`; S-a·Φ ⇒ `Staged`, `docs/lean_g1_sa.md`; run 존재·S2·P5, [lean_g1_run_observation.md](lean_g1_run_observation.md)) | S-b 유일성, S1 의미론, S-c 수렴, S-a, Φ ⇒ `Staged`, run 존재, S2 관측(조합 회로) | G1을 조합 회로에 대해 증명. `g1_combinational`: `Support`·`PhiSA`·`Reach15`·timing 단계 아래 증명함(기본 모드는 반례). run 존재·S2 관측과 P5 tick 차등 테스트는 M4c. 기본 모드는 `GateAcyclic` 아래 `g1_default`([lean_g1_default_mode.md](lean_g1_default_mode.md)) |
| M4d (완료, [lean_g1_sequential.md](lean_g1_sequential.md)) | state cut, 저장값마다 S-b·S-c, 순차 명세(고정점), set/reset/hold의 S2 | Exact SR 래치 fixture에서 `follows_spec`, Rust·`tick-check` 10개 전이 일치. D 래치·DFF는 명세만 |
| M5 (후보 판정 C01–C48 완료, PR #73; G3 첫 측정 [exact_proven_pruning_speed.md](exact_proven_pruning_speed.md)) | rsdsl export(B), C01–C32 스키마 증명, G3 후보 측정 | 생성 모델 위의 해 보존 증명 |
| M6 | 물리적 completeness(표현 lemma)를 조각별로 | `∀L. Valid L ⇒ ∃E. Rep(E,L) ∧ Φ(E)`의 부분 증명 |

## 8. 빌드와 재현

elan은 `~/.elan`에 설치했고 셸 PATH는 바꾸지 않았다. 툴체인은
`formal/lean-toolchain`이 고정한다.

```sh
cd formal
~/.elan/bin/lake build
```

차등 테스트 P1은 fixture를 먼저 만든 뒤 판정한다. `lake build`가 `diff-check`도 빌드한다.

```sh
cargo test --release --test lean_differential
cd formal && ~/.elan/bin/lake exe diff-check ../target/lean-diff
```

새 머신에서는 [elan](https://github.com/leanprover/elan) 설치 후 같은 명령을 쓴다.
외부 의존성(Mathlib 등)이 없어 툴체인 하나만 내려받는다. 빌드는 수 초다.

## 9. 파일 지도

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/Phi.lean` | Source/Sink/Feed, Mode, Electrical, Soundness, TorchRule, Labelled |
| `formal/RedstoneFormal/Preservation.lean` | 해 보존과 반례의 일반 정리 |
| `formal/RedstoneFormal/Lemmas.lean` | L1, L2(모드별), C04, C12, merged-dust 반례 |
| `formal/RedstoneFormal/RegionCut.lean` | Supported/Founded, region cut 보존, 측도⇒Founded, 예전 절 반례 |
| `formal/RedstoneFormal/Physics.lean` | 정착 상태 의미론 v0, 물리판 C12·C32 |
| `formal/RedstoneFormal/Examples.lean` | 인버터 fixture의 커널 평가 |
| `formal/RedstoneFormal/DiffFixtures.lean` | 차등 테스트 P1의 불일치 세계(정착·유일성·Rust 상태 거부) |
| `formal/RedstoneFormal/Order.lean` | 순서·Coverage(`EagerPhi`), relay/strong graph, eager ⇒ Founded, power certificate ⇒ Founded, 반례 |
| `formal/RedstoneFormal/Candidates.lean` | 후보 C01–C48 판정: 증명, merged·변형 반례, C47·C48 반례 |
| `formal/RedstoneFormal/Modes.lean` | SoundFlags → Mode, 모드 표, 모드별 L1/L2/C04/C12 특성화, 검사 행 제한(`SoundnessOn`) |
| `formal/RedstoneFormal/Encoding.lean` | 인코딩 lemma: LabelsMatch, SignalSubset, 규칙 분기 ⇔ SoundnessOn, 토치 규칙, RawClass |
| `formal/RedstoneFormal/Audit.lean` | 공리 목록 고정 |
| `formal/DiffCheck.lean` | `lake exe diff-check`: `target/lean-diff/*.jsonl` 판정 |
| `formal/RedstoneFormal/Certificate.lean`, `formal/CertCheck.lean`, `tests/lean_certificates.rs` | M3 인증서 검사기와 soundness, `lake exe cert-check`, 인증서 writer ([lean_certificate_checker.md](lean_certificate_checker.md)) |
| `tests/lean_differential.rs` | P1 세계 열거, Rust 정착·전이·NBT 기록, 불일치 고정 |
| `tests/lean_rule_drift.rs` | Lean이 옮긴 rsdsl 규칙·정의의 해시 드리프트 검사 |
