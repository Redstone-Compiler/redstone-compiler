# 기준 문제 `Spec`과 각 표현(IR)의 관계

프로젝트가 보고하는 숫자는 모두 어떤 배치 집합 위의 최솟값이다. 지금까지 "최적"은 말없이 "Φ(솔버 모델) 위의 최적"을
뜻했다. 그런데 Φ는 물리 배치를 잃는다(`representation_loss.md`). 그래서 문서마다 암묵의 기준이 달랐고, 감사에서 틀린
"닫힘" 주장이 나왔다. 이 문서는 기준 집합 `Spec`을 Lean에 명시하고(`formal/RedstoneFormal/Spec.lean`), 각 IR이 그
집합과 어떤 관계인지 정리한다.

- 집합이 `Spec`을 **포함**하면(⊇, 완화) 그 위의 최솟값은 `Spec`의 **하한**이다.
- 집합이 `Spec`에 **포함**되면(⊆, 제한) 그 원소는 `Spec`의 증인이고, 최솟값은 `Spec`의 **상한**이다.

기계 판독용 표: [`spec_relations.json`](spec_relations.json). SAT은 한 번도 돌리지 않았다. JSON의 관계는 저마다 고유한
`id`가 있고(엄격성 줄은 `phi-default~spec.strict`처럼 따로), `hyps`는 `formal/site/claims.json`의 관계·가정 id뿐이다
(`A-gate-acyclic`, `A-reach15`, `A-compiled-checker`, `A-enum-complete` 등). `/status/` 페이지가 그 고리에서 강도를 계산한다.

**`Spec`의 의미론은 Lean S0이다. Rust 시뮬레이터가 아니다.** S0과 시뮬레이터는 SwitchGap 허용 세계에서 같다(차분 시험
P1–P5, 측정, `lean_differential_p1.md`). 시뮬레이터는 레버 옆 블록의 약전원을 잘못 다루고(`lean_exact_placer_verification.md`
2.5절), 생성기는 그런 세계를 만들지 않는다. 그래서 그 조각 밖의 `Spec` 원소(3절의 `xorAuto14`, `xnor15`, `and3_12`)는
물리적 의미가 Lean S0 ≡ 마인크래프트에만 기댄다.

상태 기호: **증명**(Lean 정리, `Audit.lean`이 공리 고정), **측정**(실행 결과, 컴파일된 검사기 실행 포함),
**논증**(손 논증 또는 Rust 열거기의 완전성), **가정**(믿고 쓰는 것), **거짓**(반례가 있음).

## 1. `Spec`의 정의

진리표 인스턴스 `I = ttInst box n masks`(상자, 입력 수, 출력마다 진리표 마스크)와 핀 규칙 `P`에 대해
`Spec P I w`는 다음을 모두 뜻한다(`structure Spec`).

| 필드 | 내용 | 재사용한 개념 |
|---|---|---|
| `inBox` | 상자 밖은 공기 | `Box.contains` |
| `support` | S0 받침 규칙: 토치·레버는 붙은 칸이, 가루·리피터는 아래 칸이 블록 | `Geo.Support` |
| `acyclic` | 조합 회로: 어떤 단계 함수로 `GateAcyclic`(토치·리피터 구조 고리 없음). 모든 입력에서 `Staged`가 따라 나오고, 정착 상태가 유일하며 수렴한다(G1) | `GateAcyclic` |
| `leverPin` | 모든 레버가 `P.lever` 칸에 있다 | 핀 규칙 |
| `io` | 레버는 정확히 `n`개(`LeverList`, 중복 없음), 레버마다 입력 비트 하나를 읽고(`LeverBits`) 서로 다른 레버는 서로 다른 비트를 읽는다(`LeverInj`). 출력마다 가루·리피터·토치 칸(`OutCell`)이 있고 그 칸은 `P.out`을 만족한다. 모든 입력 경우에 정착 상태가 있고, **모든** 정착 상태가 진리표 값을 보인다(`ImplementsAll`) | `Search.Realizes`의 입출력 절 |

`SpecOpt P I c`: 블록 `c`개인 원소가 있고 더 적은 원소는 없다. 비용은 상자 안 비공기 칸 수(`blocks`)다.

**핀 규칙은 매개변수이고, 의도된 선택이다.** 기본은 `phiPins`다: 레버는 상자의 수평 경계(`PhiMirror.boundary`,
Rust `default_input_sites`), 출력은 상자 안 어디든. 이것은 Φ의 자유 핀 규칙과 **핀 위치만** 같다. Φ는 그 밖에도
rsdsl 금지 규칙(스위치 옆 금지 `NoSwitchSide`, `NoLock`, 리피터 상자 규칙)을 더 요구하므로 `Spec phiPins`보다 좁다.
그래도 Φ 해는 `Spec phiPins` 원소가 된다(2절). 다른 읽기도 정의했다.

- `facePins`: 레버와 출력 모두 상자의 여섯 면 위. "핀은 경계에"를 글자 그대로 읽은 것이다. Φ는 출력을 안쪽에도
  두므로 Φ ⊆ `Spec facePins`는 성립하지 않을 수 있다.
- `anyPins`: 핀 조건 없음. 물리적으로 가장 넓은 읽기다.

`Spec.mono`: 핀 규칙이 느슨할수록 원소가 많다. **이 문서의 모든 하한은 `anyPins`에서 증명**했으므로(정리가
`Spec.realizes`를 거친다) 모든 핀 규칙에서 성립한다. 상한은 핀 규칙마다 따로 확인한다.

정의에서 일부러 뺀 것: 반복기 고리 래치 같은 순차 동작(`acyclic`가 막는다), 순서가 있는 출력 읽기(모든 정착 상태가
같은 값을 보여야 한다). `LeverInj`는 진리표가 모든 입력에 의존하면 `ls.length = n`과 함께 자동으로 따라 나오지만(논증),
투영 정리(`hlin`)가 직접 쓰므로 필드로 두었다.

## 2. 관계표

| IR | `Spec`과의 관계 | 상태 | 정리 / 반례 | 추가 가정 |
|---|---|---|---|---|
| `Search.Realizes` (S0 탐색 명세) | `Spec P` ⊆ `Realizes` | **증명** | `Spec.realizes` | 없음 |
| Φ 기본 모드 (`PhiAdm Mode.formula`) | Φ ⊆ `Spec phiPins` | 고리 **증명**, 계산한 강도 **가정** | `spec_of_phi`, `spec_of_phiAdm` | G1 가정: `given` 없음, `Reach15`(`A-reach15`, 가정), `PhiAcyclic`(배치기 `gate_cycle_check` 또는 시간 규칙, `A-gate-acyclic`, 측정). 15칸 이하에서 `Reach15`는 Φ에서 나온다(`spec_of_phiAdmL`, 순위 켬, `A-reach15-le15`) |
| Φ 기본 모드, 엄격성 | Φ ⊊ `Spec phiPins` | 고리 **증명** | `nand_default_phi_strict`: 8칸 NAND는 `Spec` 원소이고 어떤 기본 Φ 해의 디코딩도 아니다 | ⊆ 부분은 위 줄의 가설을 물려받는다 |
| Φ 병합 모드 (`PhiAdm Mode.mergedDust`) | Φ ⊆ `Spec phiPins` | 고리 **증명**, 계산한 강도 **가정** | `spec_of_phiAdm` (`ModeOK` 공통) | 기본 모드와 같음(`A-gate-acyclic`, `A-reach15`). 15칸 이하에서 `Reach15`는 lazy 루프 절에서 나온다(`spec_of_phiAdmL`, `A-reach15-le15`) |
| Φ 병합 모드, 엄격성 | Φ ⊊ `Spec`(추정) | **측정** | `representation_loss.md`: 어휘 밖 클래스, 상수 1, 죽은 선 손실은 병합 모드에도 남는다 | Lean 반례 없음 |
| Φ 자유 핀 vs `anyPins` | Φ ⊆ `Spec phiPins` ⊊ `Spec anyPins` | **증명** | `mux17_spec_any` + `mux17_not_spec`, `haM18_spec_any` + `haM18_not_spec` | 없음 |
| 증인 (3절) | ∈ `Spec` | **증명** | `SpecWitness.lean` | 없음 (Lean S0 사실. `xorAuto14`, `xnor15`, `and3_12`의 물리적 의미는 1절 끝 참고) |
| 정적 하한 `blockBoundSupp` (`SupportBound`) | ⊇ `Spec` (하한) | **증명** | `spec_static_bound` (= `bound_sound ∘ Spec.realizes`) | `1 ≤ n`(인스턴스 조건). 3입력 값은 Rust 값이면 `A-static-3input`(가정) |
| `BlockBound.blockBound` | ⊇ `Spec` (하한) | **증명** | `blockBound ≤ blockBoundSupp`, 같은 경로 | `1 ≤ n` |
| `TorchBound` (토치 수 하한) | ⊇ `Spec` | **논증** | 가정(`Staged`, `ImplementsAll`, `TorchList`)이 `Realizes` 필드에서 나온다. 블록 하한이 아니라 다시 적지 않았다 | — |
| 탐색 트리 S0–S4, `checkFast` (`NoLayoutWithin`) | 반박이 `Spec`으로 옮겨 간다 | **증명** | `spec_none_of_noLayout`, `spec_lower_of_noLayout`. 트리 자체의 실행은 커널 `decide`(증명) 또는 컴파일된 검사기(측정) | 없음 |
| 탐색 트리 S5, `checkFastS5` (`NoExactLayoutWithin`, `DustExact`) | Φ 기본 수준. `Spec`으로 옮겨 가지 **않는다** | **거짓**(`Spec` 하한으로서) | `DustExact`는 진짜 제한이다: 8칸 NAND는 `Spec` 원소이고 `DustExact`가 아니다(`nand8_not_exact`). NAND 2x4x3 예산 8의 S5 반박은 맞지만 `Spec`에는 8칸 원소가 있다 | — |
| LRAT 인증서 (CNF) | Φ 수준 | **가정** | `BudgetFaithful`(CNF ↔ Φ) 가정 위에서만 Φ 하한. 다시 증명하지 않았다 | `BudgetFaithful` |
| 클래스 네트워크, 기본 모드 (`ClassNet`, `WireRanked` 정확한 구동원) | `Spec`을 포함하지 **않는다** | **거짓** | 8칸 NAND(`nand8_spec`)는 기본 클래스 하한 9(`GeoCert.Examples.nand2_default_b9_bound`, 기본 Φ 인스턴스에 묶는 `Matches` 가설이 있다; `geo_bound`도 9)보다 작다. 기본 모드 `WireRanked`의 정확한 구동원 조건을 병합 가루 OR가 어긴다 | — |
| 클래스 네트워크, 병합 모드, **전체 어휘** (`ClassNetM`, `vocab = True`) | ⊇ `Spec` (30칸 미만) | **증명** | `spec_merged_interference_bound`: `Spec` 원소는 `min L 30`칸 이상. `DustUniform`은 30칸 미만에서 자동(`dustUniform_of_small`), `WireRanked`·`Reach15` 불필요 | 값 `L`은 Rust 열거(전체 어휘)에서 온다: 끝점마다 `A-enum-complete`, `A-evaluator-classnet`(논증) |
| 클래스 네트워크, 병합 모드, 넷리스트 어휘 (`geo_bound` 기본값) | Φ 병합 수준. `Spec` 하한이 **아니다** | **논증** | Φ의 클래스 변수가 넷리스트 어휘(`encode::vocabulary`)에 묶여 있어서다. `Spec` 원소는 어떤 클래스든 쓴다. 전체 어휘로 열거하면 값이 떨어진다: XOR2 14 → 12(측정, 4절) | — |
| `GeoTight*`, `GeoCert*` (기본 모드 생존 집합·인증서 하한) | Φ 기본 수준, `Spec` 하한으로서 **거짓** | **거짓** | 기본 모드 `ClassNet`에 기댄다. 같은 반례: `nand2_default_b9_bound`(`GeoCert`, `Matches` 가설)는 9를 주지만 `nand8_spec`은 8칸이다. JSON 관계 `classnet-default~spec`이 이 줄과 위 줄을 함께 적는다 | — |
| `DustUniform` (투영 가정) | 진짜 제한(30칸 이상) | **증명**(30칸 미만에서 자동) / **논증**(30칸 이상에서 깨짐: 16칸 이상 가루선 끝) | `dustUniform_of_small`, `thirty_of_level_one`, `dust_chain` | — |

핵심 증명의 짧은 설명.

- `spec_of_phi`: `realizes_of_phi`의 증명을 따라가며 두 사실을 더한다. 레버는 Φ 규칙 "입력 핀"으로 수평 경계 위에 있고
  (`h.site`), Φ 규칙 "입력마다 스위치는 정확히 하나"로 레버마다 다른 비트를 읽는다(`2^k`에서 비트를 비교해 `LeverInj`).
- `dust_chain`: 정착 상태에서 준위 `15 - j > 0`인 가루는 준위가 하나씩 오르는 서로 다른 가루 `j + 1`개의 사슬 머리다.
  구동되지 않는 가루의 준위는 이웃 준위 − 1의 최댓값이기 때문이다. 준위 1의 가루는 가루 15칸과 그 아래 블록 15칸을
  부른다(`thirty_of_level_one`). 그러므로 30칸 미만이면 가루에서 가루로 가는 관계의 양 끝은 늘 같이 켜지고 꺼진다.
- `spec_merged_interference_bound`: 이 `DustUniform`과 `Spec`의 필드로 `MergedNet.merged_interference_bound_sound`의
  모든 가정을 채운다. 투영된 문제는 `2^n` 경우, 병합, 전체 어휘, 출력 `outMasks I`, 서로 다른 단일 비트 입력 `n`개다
  (`SpecProblem`).

## 3. 증인

`SpecWitness.lean`의 `specWitOk`는 `TreeLibrary.witOk`에 비트 사상 `σ`를 주고 세 가지를 더 검사한다: 서로 다른 레버는
서로 다른 비트, 레버는 `P.lever` 칸, 출력은 `P.out` 칸. `specWitOk_sound`가 통과를 `Spec P I w`와 블록 수로 바꾼다.
모두 커널 `decide`(파일 전체 약 105 s)다.

| 증인 | 인스턴스, 상자 | `Spec phiPins` | `Spec facePins` | `Spec anyPins` | Φ |
|---|---|---|---|---|---|
| `nand8` | NAND2, 2x4x3 | **8** (`nand8_spec`) | 8 | 8 | 병합 Φ 해(`nand8_phiWit_merged`), 기본 Φ 해 아님(`nand8_not_default_phi`) |
| `inverter132` | NOT, 1x3x2 | 3 | — | 3 | 두 모드 Φ 해 |
| `xorAuto14` | XOR2, 2x6x4 | **14** (`xorAuto14_spec`) | 14 | 14 | 자유 핀 Φ 검사 실패: rsdsl 스위치 옆 금지(`survivor_switchSide_fails`, 증명) |
| `xor14` (`TightM.Witness`, `mx_merged_phi`와 같은 배치) | XOR2, 2x6x4 | 14 | — | 14 | **자유 핀 병합 Φ 해**(`xor14_phiAdm_merged`, 증명) |
| `xnor15` | XNOR2, 2x6x4 | 15 | — | 15 | 자유 핀 Φ 검사 실패: 스위치 옆 금지(`survivor_switchSide_fails`) |
| `and3_12` | AND3, 3x6x4 | 12 | — | 12 | 자유 핀 Φ 검사 실패: 스위치 옆 금지(`survivor_switchSide_fails`) |
| `muxD18b` | MUX, 3x6x4 | **18** | — | 18 | 기본 Φ 해(`muxD18b_phiAdm`), 병합 Φ 해(`muxD18b_phiAdm_merged`) |
| `mux17` | MUX, 3x6x4 | **아님**: 레버 `(1,3,1)`이 안쪽(`mux17_not_spec`) | 아님 | **17** (`mux17_spec_any`) | 자유 핀 Φ 해 아님 |
| `haM18` | 반가산기, 3x6x4 | **아님**: 레버 `(1,1,2)`가 안쪽(`haM18_not_spec`) | 아님 | **18** (`haM18_spec_any`) | 자유 핀 Φ 해 아님 |

`—`는 확인하지 않음. `xorAuto14`, `xnor15`, `and3_12`는 스위치 옆 금지를 어기는 배치, 곧 레버 옆 블록의 약전원이 걸린
SwitchGap 밖 세계다. Lean S0에서는 `Spec` 원소이지만(증명) 시뮬레이터 차분 시험이 덮지 않으므로 물리적 의미는
Lean S0 ≡ 마인크래프트에만 기댄다(1절). XOR2의 14는 `xor14`로도 선다. `mux17`과 `haM18`은 물리 배치지만 Φ의 자유 핀 규칙과 `Spec phiPins` 밖이다. 그래서
`survivor_witness.md`가 "병합 MUX 17로 닫힘"이라고 적은 것은 `anyPins` 기준에서만 상한이다. 자유 핀 병합 Φ의 상한이 아니다.

## 4. 구간

하한은 `Spec` 수준 정리만, 상한은 `Spec` 원소로 증명된 증인만 쓴다. 괄호 안은 근거다.

| 인스턴스 | 상자 | `Spec phiPins` (Lean만) | `Spec`, 논증 포함 | Φ 기본 | Φ 병합 |
|---|---|---|---|---|---|
| NOT | 1x3x2 | **= 3** (`inverter132_specOpt`, 증명) | = 3 | = 3 (증명, `inverter132_phiOpt`) | = 3 (증명) |
| NOR2 | 1x4x2, 2x5x3 | = 4 (라이브러리 S3 트리 → `spec_none_of_noLayout`, Φ 증인 → `spec_of_phiAdm`; 컴파일된 opt-check, 측정) | = 4 | = 4 | = 4 |
| OR2 | 2x4x3 | = 4 (같은 경로, 측정) | = 4 | = 4 | = 4 |
| AND2 | 2x4x3 | = 9 (같은 경로, 측정) | = 9 | = 9 | = 9 |
| NAND2 | 2x4x3 | **= 8** (`nand8_specOpt`, 증명: 정적 8 + `nand8`) | = 8 | = 9 (하한: S5 인증서 `nand9_phiOpt_default`, 측정; 상한 증명) | = 8 (증명, `nand8_phiOpt_merged`) |
| XOR2 | 2x6x4 | [9, 14] (정적 9 증명, `xorAuto14` 증명) | [12, 14] (전체 어휘 병합 열거 12: 측정 + 논증) | [9 증명 / 17 논증, 20 측정] (20 닫힘은 CaDiCaL 가정) | [9 증명 / 14 논증, **14 증명**(`xor14_phiAdm_merged`)] |
| XNOR2 | 2x6x4 | [11, 15] (정적 11, `xnor15`) | [13, 15] (전체 어휘 병합 열거 13: 측정 + 논증) | 기록 없음 (하한 15 논증) | [11 증명 / 15 논증, Lean 증인 없음(`xnor15`은 Φ 검사 실패)] |
| MUX | 3x6x4 | [10, 18] (정적 10 = fuel 2, `muxD18b`) | [10, 18]; `anyPins` 상한 17 | [10 증명 / 18 논증, 18 증명] | [10 증명 / 17 논증, **18 증명**(`muxD18b_phiAdm_merged`)] |
| 반가산기 | 3x6x4 | [11, —] (정적 11; Lean 증인 없음) | [11, 37] (상한: 기본 Φ 37칸 배치(측정)가 Φ ⊆ `Spec`으로 원소. 37 > 15라 `spec_of_phiAdm`은 `Reach15`(`A-reach15`, 가정)와 `PhiAcyclic`(`A-gate-acyclic`, 측정)에 기댄다: 계산한 강도 **가정**); `anyPins` 상한 18 증명 | [11 증명 / 18 논증, 37 측정] | [11 증명 / ≥ 15 논증, 40 측정] |
| AND3 | 3x6x4 | [—, 12] (3입력 정적 값은 커널 계산 안 함) | [12, 12] (정적 12는 Rust 3입력 값, `A-static-3input` 가정) | 하한 13 논증 | [12 논증, Lean 증인 없음(`and3_12`은 Φ 검사 실패)] |
| maj3 | — | 모름 | 모름 | 하한 22 (SAT 가정) | 하한 18 |

읽는 법.

- **NAND2 2x4x3은 물리적으로 8에서 닫혔다(증명).** 하한은 `nand8_entry`의 `bound` 잎(`blockBoundSupp = 8`)이고
  `Spec` 하한으로 옮겨 간다. 상한은 `Spec phiPins` 원소 `nand8`이다. 상자 2x4x3에서 `x`는 0과 1뿐이라 모든 칸이
  수평 경계에 있으므로 핀 규칙이 아무것도 제한하지 않는다(`facePins`도 통과). 기본 Φ 최적 9는 `Spec` 최적이 아니다.
- **XOR2 2x6x4는 `Spec`에서 닫히지 않았다.** 14칸 증인은 `Spec` 원소다(증명). Lean만으로 된 하한은 정적 9다.
  병합 클래스 네트워크 하한을 `Spec`으로 옮기는 정리는 있다(`spec_merged_interference_bound`, 증명). 그러나 그 정리가
  요구하는 것은 **전체 어휘**의 열거이고, 전체 어휘로 돌린 `geo_bound`는 14가 아니라 **12**를 낸다(측정, 35,012,485 방문,
  108 s, 끝까지 돎). 넷리스트 어휘의 14는 Φ 병합 하한이다. 그러므로 `Spec` XOR2는 [12, 14]이고(12는 열거 완전성 논증),
  기본 Φ의 20과는 6칸 차이다.
- **Φ 쪽 감사 결과.** 생존 집합 증인은 S0 배치이면서 eager 병합 Φ를 만족한다는 것까지만 증명되어 있었다
  (`Wit.Certified.mergedPhi`). 자유 핀 Φ 인스턴스(`PhiAdm`)는 rsdsl 금지 규칙, 상자 규칙, 핀 규칙을 더 요구한다.
  - `xorAuto14`, `xnor15`, `and3_12`는 스위치 옆 금지를 어긴다(`survivor_switchSide_fails`). 그러므로
    `survivor_witness.md`의 "병합 XNOR2 15, 병합 AND3 12로 닫힘"은 Φ 기준으로 Lean 상한이 없다. 두 배치는 `Spec` 원소다.
  - 병합 XOR2 14는 손 증인 `xor14`가 자유 핀 병합 Φ 해라서(`xor14_phiAdm_merged`, 증명) 상한이 선다.
  - 병합 MUX는 `mux17`이 안쪽 레버라 Φ 상한이 아니다. Lean 상한은 `muxD18b`의 18(`muxD18b_phiAdm_merged`)이다.
- **S0–S4 라이브러리 항목이 있는 인스턴스(NOR2 두 상자, OR2, AND2)는 `Spec`에서도 닫힌다.** 항목의 S3 트리는
  `NoLayoutWithin`을 반박하므로(`checkS3_sound`) `spec_none_of_noLayout`이 하한이 되고, 항목의 Φ 증인(`phiWitOk`)은
  `PhiAdm`이라 `spec_of_phiAdm`으로 `Spec phiPins` 원소다. 둘 다 컴파일된 `opt-check` 실행(`A-compiled-checker`)이라
  **측정**이다. 이 조합을 한 정리로 묶지는 않았다(정리 두 개를 잇는 것뿐). maj3는 상자 기록이 없어 라이브러리 항목,
  정적 값, 증인이 모두 없다.
- MUX와 반가산기의 `anyPins` 상한(17, 18)은 안쪽 레버를 쓴다. `phiPins` 상한은 MUX 18(`muxD18b`)이고 반가산기는
  Lean 증인이 없다.

## 5. 측정 기록

전체 어휘 병합 `geo_bound`(`exact/geo_bound.rs`의 무시된 테스트 `geo_bound_full_vocab`, 옵션 `merged_rep_src` +
`support` + `interference` + `torch_support`, `vocab = 0 ..= full`):

```bash
GEO_ONLY=nand2,xor2 GEO_MAX_VISITS=40000000 \
  cargo test --release --lib geo_bound_full_vocab -- --ignored --nocapture
```

| 인스턴스 | 어휘 (넷리스트 어휘) | 옵션 없음 | 받침 + 간섭 + 토치 받침 | 방문 / 시간 | 비고 |
|---|---|---|---|---|---|
| NAND2 | 16 (7) | 8 | **8** | 53,182 / 0.08 s | 끝까지 돎. 넷리스트 어휘 값과 같다 |
| XOR2 | 16 (13) | 11 | **12** | 35,012,485 / 107.9 s | 끝까지 돎. 넷리스트 어휘 병합 값 14보다 2 작다 |
| XNOR2 | 16 (13) | 13 | **13** | 40,004,269 / 79.5 s | 방문 한도에서 멈췄으나 예산 12까지 끝까지 비었고 예산 13에서 네트워크를 찾았다(반복 심화이므로 최솟값 13). 넷리스트 어휘 값 15보다 2 작다 |

XOR2 전체 어휘의 12칸 네트워크: `T(0x1) T(0x2) T(0x4) S(0x6,0x0) S(0xb,0x0) S(0xd,0x0) S(0xe,0xe) D(0x6) D(0xb) D(0xd)`.
`T(0x1)`(NOR, `~a & ~b`)는 XOR NOR 넷리스트 어휘에 없는 클래스다. 이 네트워크를 실현하는 물리 배치가 있는지는 모른다
(매장기는 돌리지 않았다). 3입력(MUX, AND3)은 어휘가 256개라 돌리지 않았다.
반가산기(2입력, 출력 둘)도 넷리스트 어휘에서 이미 방문 한도에 걸렸으므로 돌리지 않았다.

## 6. 목표를 Φ 최적에서 `Spec` 최적으로 옮기면

- **숫자가 바뀐다.** NAND2 2x4x3은 9가 아니라 8, XOR2 2x6x4는 20이 아니라 14 이하다. Φ 기본 모드의 최적은 `Spec`
  최적의 상한일 뿐이다(`specOpt_le_phiOpt`).
- **하한 도구의 쓸모가 갈린다.** 정적 하한, S0–S4 탐색 트리, 병합 `ClassNetM` 투영(전체 어휘, 30칸 미만)은 그대로
  `Spec` 하한이다. 기본 모드 `ClassNet`, `GeoTight*`/`GeoCert*`, S5 트리(`DustExact`), LRAT(`BudgetFaithful`)는 Φ 하한이고
  `Spec`에는 쓸 수 없다. 넷리스트 어휘 열거는 전체 어휘로 다시 돌려야 한다(값이 떨어진다).
- **상한 쪽은 넓어진다.** Φ 해는 모두 `Spec` 원소이므로(증명) 기존 Φ 증인은 그대로 쓴다. 병합 가루 OR, 어휘 밖 클래스를
  쓰는 배치도 증인이 된다. 핀 규칙은 따로 정해야 한다: `phiPins`(지금 기본)를 버리고 `anyPins`로 가면 MUX 17, 반가산기
  18처럼 안쪽 레버 배치가 들어온다.
- **배치기 쪽.** Exact placer가 Φ를 최적화하는 한 그 최적은 `Spec` 상한이다. `Spec` 최적을 직접 내려면 병합 가루 모드와
  어휘 제한 해제(또는 증인 매장기)를 써야 한다. 감사에서 지적된 "닫힘" 주장은 앞으로 이 문서의 열 이름(`Spec`, Φ 기본,
  Φ 병합)과 핀 규칙을 함께 적어야 한다.

## 7. 파일

- `formal/RedstoneFormal/Spec.lean`: 정의, `Spec.realizes`, 하한 전달, Φ ⊆ `Spec`.
- `formal/RedstoneFormal/SpecWitness.lean`: `specWitOk`, 증인.
- `formal/RedstoneFormal/SpecNetwork.lean`: `dustUniform_of_small`, `spec_merged_interference_bound`.
- `formal/RedstoneFormal/SpecIntervals.lean`: 인스턴스별 구간, NAND의 `Spec`/Φ 비교.
- `src/transform/place_and_route/local_placer/exact/geo_bound.rs`: `geo_bound_full_vocab` (측정).
- `docs/spec_relations.json`: 위 표의 기계 판독판.
