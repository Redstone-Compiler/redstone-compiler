# 기준 문제 `Spec`과 각 표현(IR)의 관계

> 과거 실험의 환경변수 명령은 [설정 변환 도구](../tools/spec_search/README.md#실험-설정)로 JSON으로 옮긴 뒤 실행한다.
> 최신 프로필과 하한은 [Spec 탐색](spec_search.md)에서 확인할 수 있다.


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
| 두 입력의 XOR 출력 | 모든 핀 규칙에서 하한 10, 자리올림도 있으면 12 | **증명** | `xorFloor_sound`, `Spec.realizes` | 없음 |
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
| `mux14` (애니타임 드라이버 LNS, `anytime_driver.md` 3.2) | MUX, 3x6x4 | **14** (`mux14_spec`; 13칸 검사는 거짓 `mux14_specWit_13`) | — | 14 (`mux_spec_any_interval14`) | **자유 핀 병합 Φ 해**(`mux14_phiAdm_merged`, 증명). 기본 Φ 해 아님: 병합 가루 OR이고 그 신호(0xfa, 0xcf, 0x05, 0x30)가 넷리스트 어휘 밖 |
| `mux17` | MUX, 3x6x4 | **아님**: 레버 `(1,3,1)`이 안쪽(`mux17_not_spec`) | 아님 | **17** (`mux17_spec_any`) | 자유 핀 Φ 해 아님 |
| `ha15` (spec_search) | 반가산기, 3x6x4 | **15** (`ha15_spec`) | — | **15** (`ha_spec_any_interval15`) | — |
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
| XOR2 | 2x6x4 | [10, 14] (`xor2_spec_interval`, 커널) | [12, 14] (전체 어휘 병합 증명서 12: Lean 사슬 증명 + 컴파일된 검사기 VERIFIED, 8절) | [10 증명 / 12 `Spec` 증명서, 20 측정]; 17과 20 닫힘(CaDiCaL 가정)은 넷리스트 어휘 상대 | [10 증명 / 12 `Spec` 증명서, **14 증명**(`xor14_phiAdm_merged`)]; 하한 14는 넷리스트 어휘 상대 |
| XNOR2 | 2x6x4 | [11, 15] (정적 11, `xnor15`) | [13, 15] (전체 어휘 병합 열거 13: 측정 + 논증) | 기록 없음 (하한 15는 넷리스트 어휘 상대 논증) | [11 증명 / 15 넷리스트 어휘 상대 논증, Lean 증인 없음(`xnor15`은 Φ 검사 실패)] |
| MUX | 3x6x4 | [10, **14**] (정적 10 = fuel 2, `mux14`; `mux_spec_interval14`) | [12, 14] (fuel 3, 컴파일된 `anytime-check`, `anyPins`도 동일) | [10 증명 / 18 넷리스트 어휘 상대, 18 증명] | [10 증명, **14 증명**(`mux14_phiAdm_merged`)]; geo 17은 넷리스트 어휘 상대이고 Φ 하한으로는 **거짓** |
| 반가산기 | 3x6x4 | [12, 15] (`ha_spec_interval15`) | [12, 15] (`anyPins`도 `ha_spec_any_interval15`) | [12 증명 / 18 넷리스트 어휘 상대, 37 측정] | [12 증명 / ≥ 15 넷리스트 어휘 상대, 40 측정] |
| AND3 | 3x6x4 | [—, 12] (3입력 정적 값은 커널 계산 안 함) | [12, 12] (정적 12는 Rust 3입력 값, `A-static-3input` 가정) | 하한 13 넷리스트 어휘 상대 논증 | [12 (정적 12 가정 = 넷리스트 어휘 geo), Lean 증인 없음(`and3_12`은 Φ 검사 실패)] |
| maj3 | — | 모름 | 모름 | 하한 22 (SAT 가정, 넷리스트 어휘 상대) | 하한 18 (넷리스트 어휘 상대) |

**XOR와 자리올림의 하한.** `SearchXorBound.lean`은 입력이 둘이고 출력 중에 XOR(마스크 6)가 있으면
상자와 핀 규칙에 관계없이 블록 10개가 필요함을 증명한다. 자리올림(마스크 8)까지 있으면 12개다.
최소 횃불 집합은 각각 {1, 2, 4}와 {1, 2, 4, 8}이다. XOR 출력은 횃불이 될 수 없으므로 가루나 리피터를 쓴다.
입력이 모두 0이면 그 출력과 두 레버가 꺼지고, 마스크 2와 4의 횃불을 끄려면 서로 다른 두 받침에 전력이 필요하다.
다른 배선이 없으면 각 받침 바로 아래에 켜진 횃불이 있어야 한다. 최소 집합에서 그때 켜지는 마스크는 1뿐이므로
같은 신호의 횃불을 하나 더 두거나 배선을 늘려야 한다. `xorFloor_sound`는 이 한 칸을 세며, 기존 `blockBoundSupp`
값 9와 11은 그대로다. `Search.Anytime.staticFloor`는 두 하한 중 큰 값을 고른다. 별도 대용량 인증서가 필요 없다.

**두 입력을 구분하는 출력.** 두 입력에서 01과 10의 출력이 하나라도 다르면 `Spec` 하한은 5다.
4칸으로는 레버 두 개와 출력 한 개가 받침 하나를 공유한다. 두 경우 모두 켜진 레버가 받침을 강하게 구동하므로
가루는 켜지고 횃불은 꺼진다. 리피터는 그 받침 위에 서면 뒤쪽에 입력을 받을 칸이 없다.
`pairFloor_sound`는 레버가 서로 다른 입력을 읽는다는 `Spec` 조건을 쓴다. `Realizes`는 같은 비트를
중복해 읽을 수 있으므로 `checkSpecMinPar`는 트리 검사를 통과한 뒤 뿌리에만 이 하한을 적용한다.
마스크 3, 5, 10, 12의 하한을 커널이 확인한다(`unary_spec_roots`).

**MUX 측정.** 3×6×4 상자, 입력 3개, 출력 마스크 202에서 열린 잎에 `fix`를 한 번 적용한 같은 트리를
`anytime-check`로 검사했다. fuel 2에서 하한 10(396 ms), fuel 3에서 하한 12(3,381 ms)였고,
두 경우 모두 경계 핀 증인 14를 확인했다(각각 70 ms, 71 ms). 모든 핀 규칙에 적용되는 하한은
`checkSpecMinPar_sound`에서 나온다. 12는 컴파일된 Lean 실행에 의존한다(`A-compiled-checker`).
`Domain/BlockSearch.lean`의 `expand_eq_cached`와 `expandWF_eq_cached`가 같은 부모 집합의 OR 폐쇄를
후보마다 다시 계산하지 않아도 됨을 증명한다. 커널이 직접 계산한 구간은 여전히 [10, 14]다.

다음 명령으로 MUX 하한만 재현할 수 있다. 14칸 증인은 별도로 `mux14_spec`에서 증명한다.

```sh
cd formal
~/.elan/bin/lake build anytime-check
printf '%s\n' '{"format":"anytime-search-tree/1","box":[3,6,4],"inputs":3,"outputs":[202],"fuel":3,"nodes":[{"leaf":"open"},{"fix":0}],"lemmas":[],"root":1}' | .lake/build/bin/anytime-check /dev/stdin
```

읽는 법.

- **넷리스트 어휘 상대 하한(2026-12-12 추가).** geo 하한(`phi_interference_bound_default`/`_merged`, `GeoCert*`)은 가설
  `hvoc`(모든 칸의 신호가 어휘 안)를, Rust·클래스 CNF의 SAT 하한은 `VocabCore`를 쓴다. 어휘는 넷리스트 신호다. Lean 자유 핀
  Φ(`PhiAdm`)에는 어휘 제한이 없으므로 이 값들은 "넷리스트 어휘로 제한한 Φ"의 하한이고 Φ 하한이 아니다(가정
  `A-netlist-vocab`, `formal/site/claims.json`). 병합 MUX에서 실제로 깨진다: 14칸 `mux14`는 자유 핀 병합 Φ 해(`mux14_phiAdm_merged`,
  커널)인데 geo는 17이다. 그래서 표의 "논증" 하한 가운데 geo·SAT 값은 모두 "넷리스트 어휘 상대"로 적었다. 기본 MUX 18,
  기본 XOR2 20, 병합 XOR2 14, 반가산기 18 같은 "닫힘"도 그 의미의 닫힘이다. 어휘 없는 Φ 하한은 `Spec` 하한(Φ ⊆ `Spec`)과
  S5/S6 트리(`nand9_phiOpt_default`)뿐이다.

- **NAND2 2x4x3은 물리적으로 8에서 닫혔다(증명).** 하한은 `nand8_entry`의 `bound` 잎(`blockBoundSupp = 8`)이고
  `Spec` 하한으로 옮겨 간다. 상한은 `Spec phiPins` 원소 `nand8`이다. 상자 2x4x3에서 `x`는 0과 1뿐이라 모든 칸이
  수평 경계에 있으므로 핀 규칙이 아무것도 제한하지 않는다(`facePins`도 통과). 기본 Φ 최적 9는 `Spec` 최적이 아니다.
- **XOR2 2x6x4는 `Spec`에서 닫히지 않았다.** 14칸 증인은 `Spec` 원소다(증명). 커널에서 증명한 하한은 10이다.
  병합 클래스 네트워크 하한을 `Spec`으로 옮기는 정리는 있다(`spec_merged_interference_bound`, 증명). 그러나 그 정리가
  요구하는 것은 **전체 어휘**의 열거이고, 전체 어휘로 돌린 `geo_bound`는 14가 아니라 **12**를 낸다(측정, 35,012,485 방문,
  108 s, 끝까지 돎). 넷리스트 어휘의 14는 넷리스트 어휘로 제한한 Φ 병합의 하한이다(어휘 없는 Φ 하한은 아니다: 위). 그러므로 `Spec` XOR2는 [12, 14]이고(12는 처음에 열거 완전성 논증이었고, 8절에서 증명서로 바뀌었다),
  기본 Φ의 20과는 6칸 차이다.
- **Φ 쪽 감사 결과.** 생존 집합 증인은 S0 배치이면서 eager 병합 Φ를 만족한다는 것까지만 증명되어 있었다
  (`Wit.Certified.mergedPhi`). 자유 핀 Φ 인스턴스(`PhiAdm`)는 rsdsl 금지 규칙, 상자 규칙, 핀 규칙을 더 요구한다.
  - `xorAuto14`, `xnor15`, `and3_12`는 스위치 옆 금지를 어긴다(`survivor_switchSide_fails`). 그러므로
    `survivor_witness.md`의 "병합 XNOR2 15, 병합 AND3 12로 닫힘"은 Φ 기준으로 Lean 상한이 없다. 두 배치는 `Spec` 원소다.
  - 병합 XOR2 14는 손 증인 `xor14`가 자유 핀 병합 Φ 해라서(`xor14_phiAdm_merged`, 증명) 상한이 선다.
  - 병합 MUX는 `mux17`이 안쪽 레버라 Φ 상한이 아니다. Lean 상한은 `muxD18b`의 18(`muxD18b_phiAdm_merged`)이었고,
    지금은 애니타임 드라이버가 찾은 `mux14`의 **14**다(`mux14_phiAdm_merged`, 커널). 이것은 geo의 17보다 작으므로 병합 MUX
    "≥ 17"과 기본 MUX "= 18 닫힘"은 넷리스트 어휘 상대 주장이다.
- **S0–S4 라이브러리 항목이 있는 인스턴스(NOR2 두 상자, OR2, AND2)는 `Spec`에서도 닫힌다.** 항목의 S3 트리는
  `NoLayoutWithin`을 반박하므로(`checkS3_sound`) `spec_none_of_noLayout`이 하한이 되고, 항목의 Φ 증인(`phiWitOk`)은
  `PhiAdm`이라 `spec_of_phiAdm`으로 `Spec phiPins` 원소다. 둘 다 컴파일된 `opt-check` 실행(`A-compiled-checker`)이라
  **측정**이다. 이 조합을 한 정리로 묶지는 않았다(정리 두 개를 잇는 것뿐). maj3는 상자 기록이 없어 라이브러리 항목,
  정적 값, 증인이 모두 없다.
- 반가산기 `ha15`는 레버 두 개가 모두 경계에 있어 두 핀 규칙에서 상한 15를 준다. MUX는 `phiPins` 상한 14(`mux14`)가
  안쪽 레버 `mux17`의 17보다 작아서 `anyPins` 상한도 14다(`mux_spec_any_interval14`).

## 5. 측정 기록

전체 어휘 병합 `geo_bound`(`spec_search/geo_bound.rs`의 무시된 테스트 `geo_bound_full_vocab`, 옵션 `merged_rep_src` +
`support` + `interference` + `torch_support`, `vocab = 0 ..= full`):

```bash
GEO_ONLY=nand2,xor2 GEO_MAX_VISITS=40000000 \
  cargo test --release --no-default-features --lib geo_bound_full_vocab -- --ignored --nocapture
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
  쓰는 배치도 증인이 된다. 핀 규칙은 따로 정해야 한다: `phiPins`(지금 기본)를 버리고 `anyPins`로 가면 반가산기
  18처럼 안쪽 레버 배치가 들어온다(MUX는 `phiPins` 14가 이미 안쪽 레버 17보다 작다).
- **배치기 쪽.** Exact placer가 Φ를 최적화하는 한 그 최적은 `Spec` 상한이다. `Spec` 최적을 직접 내려면 병합 가루 모드와
  어휘 제한 해제(또는 증인 매장기)를 써야 한다. 감사에서 지적된 "닫힘" 주장은 앞으로 이 문서의 열 이름(`Spec`, Φ 기본,
  Φ 병합)과 핀 규칙을 함께 적어야 한다.

## 8. 전체 어휘 병합 클래스 네트워크 증명서: `Spec` XOR2 ≥ 12 (`SpecCert.lean`)

2026-12-12 추가(트랙 Spec-XOR). 4절의 XOR2 `Spec` 하한 12는 Rust 열거기 `geo_bound_full_vocab`의 값이었고, 열거가
빠짐없다는 것(`A-enum-complete`)과 평가기가 Lean의 `ClassNetM`과 맞는다는 것(`A-evaluator-classnet`)은 논증이었다.
이 절은 그 값을 Lean 검사기가 확인하는 증명서로 바꾼다. SAT은 쓰지 않았다. Lean
`formal/RedstoneFormal/{Domain/GeoCertFit,Domain/GeoCertIv,SpecCert}.lean`, 실행 파일 `lake exe geo-cert2-check`(확장),
Rust 방출기 `spec_search/geo_cert.rs`의 `geo_cert2_emit`(새 환경 변수). `sorry`·`native_decide` 없음, 공리 가드는 `Audit.lean` 끝
"Track Spec-XOR" 절(19개, 표준 공리만).

### 8.1 G-cert2 형식은 그대로 쓸 수 없다 (측정)

`GeoCert2`의 검사기는 어휘를 인스턴스의 목록(`Inst.vocab`)으로 받으므로 전체 어휘(0 … 15)를 넣는 것은 문제없다. 막히는 곳은
둘이다.

- **기여 절은 병합 모드에서도 건전하다.** `GeoCert2`는 병합 모드에서 `cs = false`로 두었다(`ContribStrong`이 `WireRanked`를
  요구한다는 주석). 그런데 `MergedNet.proj_contribStrong_m`이 `WireRanked` 없이 병합 사영의 `ContribStrong`을 이미 증명한다.
  그래서 `Spec` 사슬에서는 `cs = true`를 쓴다.
- **그래도 완화 값은 11이다.** 전체 어휘, 병합, 기여 절과 순위 블록 절을 켠 G-cert2 탐색은 b = 12에서 실패 노드 집합
  43개를 남긴다(탐색 91 s, RSS 3.6 GB, 측정). 열거기의 12는 받침 과부하(`overload`)와 토치 받침 간섭(`clash`) 항에서
  오는데, G-cert2 잎은 `레버 + 노드 수`만 센다. 예: `D6 S(11,11) S(13,13) T1 S(14,0) D14 T2 T4`(8노드, 값 10).

### 8.2 새 의무: 가루 받침 맞춤 (`GeoCertFit.lean`)

받침 계획(`Supp.SupportPlan`)은 가루 `D d`가 선 블록 노드 `S s h`가 `h ⊆ d ⊆ s`라고 말한다(`SuppFit`). `GeoCert`의
`dust_support`는 `d ⊆ s`만 쓴다. `fitA`는 있는 가루 원자마다 무순위 절 하나(`fitNodes I d`: `m ⊆ d ⊆ s`, `m ⊆ s`인 블록 원자)를
더한다. 유효성 검사 `validF = validX ∨ (fit ∧ 어긴 맞춤 절)`.

| 정리 | 내용 | 상태 |
|---|---|---|
| `dustFit_of_plan` | 받침 계획이 있으면 `DustFit`(모든 가루 노드에 맞는 블록 노드) | **증명** |
| `fitA_sound`, `vsound_validF` | `DustFit`과 `ContribStrong`(`cs`일 때) 아래 `validF`는 건전(`VSound`) | **증명** |
| `checkFit_sound` | `check2_sound`의 맞춤 판 | **증명** |
| `checkCertFitFast_eq`, `checkCertFit_false` | 빠른 검사기와 같음, `fit = false`이면 `checkCert2`와 같음 | **증명** |

맞춤 절을 더하면 b = 12의 실패 집합이 43개에서 13개로 준다(탐색 98 s, 측정).

### 8.3 간섭 잎 (`GeoCertIv.lean`)

남은 13개는 과부하나 토치 받침 간섭이 1–2 있어야 닫힌다. 새 잎 `Tree3.iv tw cls`는 경로에서 정해진 원자만으로
`overload + clash`의 하한을 센다.

- 있는 가루마다 `fitNodes`가 모두 정해져 있다(참 또는 거짓). 그 가루의 받침은 참인 후보 중 하나다.
- 증인 `(t, s, h, k)`: `T t`와 `S s h`가 있고, 경우 `k`가 `h`에 있고(강전원), `k`를 `h` 안에서 맡을 레버가 없고, `k`를 맡을 수
  있는 다른 토치 클래스는 모두 없고, 리피터 원자는 모두 없다. 그러면 `S s h`의 경우 `k`의 강전원은 `T t`의 아래 토치뿐이라
  `IsUnder t`다. 보수 클래스 블록 원자(`complNodes`)도 모두 정해져 있고, 토치 받침은 참인 후보 중 하나다.
- `ivVal` = 모든 후보 선택에 대한 `(|가루| − |서로 다른 가루 블록|) + |토치 받침이기도 한 서로 다른 가루 블록|`의 최솟값.
- 잎이 닫히는 조건: `b ≤ 레버 + |참 노드| + |cls| + ivVal`(`cls`는 G-cert2처럼 서로소 유효 노드 절).

| 정리 | 내용 | 상태 |
|---|---|---|
| `ivVal_le` | `ClassNetM`, 받침 계획, 토치 계획, `norm`이 노드에서 항등(사영에서 참, `norm_nodesOf`)이면 `ivVal ≤ overload + clash` | **증명** |
| `count_demand_le_one`, `zip_unique` | 가루 노드는 수요 단위 하나, 그 짝은 받침 목록에서 하나 | **증명** |
| `checkV3_sound_aux` | `Tree3` 검사의 건전성(`b ≤ B`, `레버 + 노드 + E ≤ B`, `ivVal ≤ E`) | **증명** |
| `checkIv_sound_m` | `ClassNetM` + `ContribStrong` + 받침·토치 계획 → `b ≤ 레버 + 노드 + overload + clash` 이하인 모든 `B` | **증명** |
| `checkCertIvFast_eq` | 실행 파일의 검사기 = `checkCertIv` | **증명** |

증명의 중심은 셈이다. 실제 받침 계획이 고른 블록 목록 `ys`는 `choices`의 원소이고(`mem_choices`), 가루 단위는 수요 목록에서
한 번씩만 나오므로(`count_demand_le_one`) 받침 목록의 서로 다른 값은 `|dedup ys| + (나머지 단위 수)` 이하다
(`Nodup.length_le_of_subset`). 토치 받침과 겹치는 가루 블록은 리피터 단위가 없으니(`RepOn` 거짓) `clashNodes`의 원소다.

### 8.4 `Spec`까지의 사슬 (`SpecCert.lean`)

| 고리 | 정리 | 상태 |
|---|---|---|
| 클래스 네트워크는 입력을 집합으로만 읽는다 | `classNetM_inputs` | **증명** |
| 레버 클래스는 서로 다른 단일 비트 마스크라 인스턴스 입력과 집합으로 같다 | `mem_inMask_iff` | **증명** |
| `Spec` 원소 + 30칸 미만 → `DustUniform` → 병합 사영(`ContribStrong`, 받침·토치 계획, `레버 + 비용 + overload + clash ≤ 블록`) → 증명서 | `spec_certIv_bound` | **증명** |
| XOR2 인스턴스 `xor2FullInst`(N = 4, 입력 `[10, 12]`, 출력 `[6]`, 병합, 어휘 0 … 15)가 `SpecInst`를 만족 | `xor2FullInst_spec` (커널 `decide`) | **증명** |
| XOR2 `Spec` 원소(모든 핀 규칙)는 `b ≤ 30`인 증명서마다 `b`칸 이상 | `xor2_spec_certIv_bound`, `xor2_spec_certIvFast_bound`, `xor2_spec_none_of_certIv` | **증명** |
| `xor2-merged-full-b12.txt`를 `checkCertIvFast`가 받아들임 | `lake exe geo-cert2-check` | **측정**(`A-compiled-checker`) |

**가정 전부.** `spec_certIv_bound`의 가정은 다섯 개다. XOR2에서 각각 이렇게 풀린다.

| 가정 | 뜻 | XOR2에서 |
|---|---|---|
| `h : Spec P I w` | 배치가 `Spec` 원소(임의의 핀 규칙 `P`) | 정리의 전제 그대로 |
| `hnz : ∀ m ∈ outMasks I, m ≠ 0` | 출력 마스크가 0이 아님 | `xor2_spec_certIv_bound` 안에서 커널 `decide` (출력 마스크 6) |
| `hJ : SpecInst I J` | 증명서 인스턴스 `J`가 `I`의 N, 병합, 출력, 입력 마스크와 같고 어휘가 전체 | `xor2FullInst_spec` (커널 `decide`/`rfl`) |
| `hb30 : b ≤ 30` | `dustUniform_of_small`이 쓰는 30칸 미만 | `b = 12` |
| `hc : checkCertIv J true fit b [] t = true` | 증명서를 검사기가 받음(`cs = true`, 규칙 없음) | 컴파일된 `geo-cert2-check`의 실행(`A-compiled-checker`), 빠른 검사기와의 같음은 `checkCertIvFast_eq`로 증명 |

`WireRanked`, `Reach15`, Φ, Rust 열거기 완전성은 쓰지 않는다. **상자는 증명서에 들어가지 않는다**: `Inst`에는 N, 입력, 출력, 모드,
어휘만 있고 `SpecInst`도 상자를 읽지 않으므로, 같은 증명서가 `ttInst B 2 [6]`의 모든 상자 `B`에서 같은 하한을 준다(`Spec`이
상자를 쓰는 것은 배치가 상자 안에 있다는 것뿐이다). XOR2 정리들은 2x6x4로 진술했다.

**머리 묶기(코드로 확인).** 실행 파일은 fit/iv 증명서가 VERIFIED이고 머리가 `xor2_spec_certIvFast_bound`의 가정과 정확히 맞을
때만 `SPEC xor2 2x6x4 ≥ b (xor2_spec_certIvFast_bound)`를 찍는다: 인스턴스가 `Spec.xor2FullInst`와 같음(`Inst`의 `DecidableEq`),
`contrib = true`, 규칙 없음, `bound ≤ 30`. 맞지 않으면 읽은 인스턴스 전체를 찍고 `Spec` 정리가 걸리지 않는다고 말한다
(`formal/GeoCert2Check.lean`). 남은 신뢰는 머리·트리 파서다.

### 8.5 측정

CPU 잠금 안, 릴리스.

| 단계 | 값 |
|---|---|
| G-cert2(기여 + 순위 블록), b12 | 실패 집합 43, 값 10, 91 s |
| + 맞춤 절 | 실패 집합 13, 98 s |
| + 간섭 잎, b12 | **닫힘**: 분기 14,931,306, 잎 14,931,307, 간섭 잎 35, 탐색 95.6 s, RSS 3.0 GB |
| 증명서 `xor2-merged-full-b12.txt` | 29,862,613 노드, 449,114,731 B, SHA-256 `ea8780c3fe795aef35776d0787a6a1be238c6ddcfc56a01c2ddc02e463f7c11e` |
| 검사 `geo-cert2-check` | **VERIFIED**: 읽기 15.3 s, 검사 572.5 s(한 스레드), 전체 589 s, RSS 4.5 GB |
| 머리 묶기 추가 후 재검사 | VERIFIED(읽기 15.5 s, 검사 568.3 s, 전체 585 s, RSS 4.5 GB), 이어서 `SPEC xor2 2x6x4 ≥ 12 (xor2_spec_certIvFast_bound)` |
| 변이(감사, 2026-12-12) | 머리 `bound` 12 → 13: REJECTED 177 ms. 출력 `[6]` → `[9]`: REJECTED 552 s. 독립 감사가 같은 SHA-256으로 증명서를 비트 단위로 재현 |

트리가 크므로 커널 `decide`는 할 수 없다(G-cert A 등급 151노드까지가 커널 범위였다). 증명서는 크기 때문에 커밋하지 않는다(`target/`
아래, 재현 명령으로 다시 만든다).

### 8.6 13 이상으로 (b13)

**측정.** 같은 완화(맞춤 절 + 간섭 잎, 전체 어휘, 병합)로 b = 13을 돌리면 닫히지 않는다: 실패 노드 집합 183개(8노드 1, 9노드 16,
10노드 166), 탐색 492 s, 전체 1,096 s, RSS 14.6 GB. 183개 모두 토치 `T(1) T(2) T(4)`를 담고, 181개가 출력 `D(6)`을 담는다.
가장 작은 것은 8.1절의 실패 집합 `D6 S(11,11) S(13,13) T1 S(14,0) D14 T2 T4`(값 `2 + 8 + 2 = 12`)다. 열거기 자체도 12칸
네트워크(5절)를 가지므로 이 완화들(클래스 네트워크, 받침, 기여, 맞춤, overload, clash)만으로는 13이 나올 수 없다(**논증**: 열거기의 12칸 네트워크가 이 완화들을 모두 만족한다는 것은 열거기 평가기에 기대며, Lean에서 확인하지 않았다).

**`Spec`에서 쓸 수 있는 것과 없는 것(논증).**

- G3–G5b의 조임 정리(`Tight.xor2_survivor_bound`, `TightM.xor2_survivor_bound_h`, `Tight4.*`, `Tight5R.*`, `Tight5.*`,
  `TightBB.*`)는 S0 가설(`Support`, 고른 정착 상태, `LeverList`, 레버 클래스, `nodesOf ⊆ L`)만 받는다. 선택 함수 `sel`이
  임의라서 `Spec`의 사영에도 그대로 걸린다. Φ(`EagerPhi`, `Reach15`)가 들어가는 것은 `phi_*` 판뿐이다. 그러나 이 정리들의
  노드 목록은 넷리스트 어휘의 15–16노드 XOR 생존 집합이고, b13 실패 집합(토치 `T1 T2 T4`, 블록 `S(14,0)`, `S(14,14)` 같은
  넷리스트 밖 클래스)과 겹치지 않는다. 쓰려면 183개(대칭과 리피터 변형을 묶어도 수십 개)마다 새 조임 논증이 필요하다.
- `GeoCert2.xorRules_hold`는 규칙의 의미를 `phiSel`과 기본 모드 사영으로 증명하므로 `Spec`에 쓸 수 없다. 규칙 잎(`Tree2.sv`)을
  `Spec`에서 쓰려면 `RuleHolds`를 `Spec` 사영(`MergedNet` 사영, 임의 `sel`)으로 다시 증명해야 한다. 위 조임 정리는 그 재료가 된다.
- 기본 `ClassNet`의 `WireRanked` 기반 정리(정확한 구동자, 순위 블록 절의 기본 판)는 `Spec`에서 거짓이다(8칸 NAND,
  `classnet-default~spec`).

**막는 것.** 13 이상에는 이 완화에 없는 물리가 필요하다. 후보: (1) 실패 집합 무리마다 조임/여유 칸 논증(G3–G5b 방식,
S0만, 수작업 Lean), (2) 토치 `T1 T2 T4` 세 개가 `S(11,11)`, `S(13,13)`, `S(14,·)` 아래에 서야 하는 기하(아래 토치 칸의 충돌)를
일반 잎으로 만드는 것. 어느 쪽도 이 트랙에서 하지 않았다.

### 8.7 재현

```bash
GEO_CERT2_IV=1 GEO_CERT2_FIT=1 GEO_CERT2_FULL=1 GEO_CERT2_MERGED=1 GEO_CERT2_BOUND=12 GEO_CERT2_OUT=target/geo-cert-spec \
  cargo test --release --no-default-features --lib geo_cert2_emit -- --ignored --nocapture
cd formal && ~/.elan/bin/lake build geo-cert2-check && ~/.elan/bin/lake exe geo-cert2-check ../target/geo-cert-spec
```

`GEO_CERT2_FAILS=1`은 실패 노드 집합만 센다. `GEO_CERT2_FULL=1`은 어휘를 0 … 2^N − 1로, `GEO_CERT2_FIT=1`은 맞춤 절을,
`GEO_CERT2_IV=1`은 간섭 잎을 켠다(맞춤 절 필요). 병합·전체 어휘에서는 기여 절이 기본으로 켜진다(`GEO_CERT2_CONTRIB=0`으로 끔).

## 7. 파일

- `formal/RedstoneFormal/Spec.lean`: 정의, `Spec.realizes`, 하한 전달, Φ ⊆ `Spec`.
- `formal/RedstoneFormal/SearchXorBound.lean`, `SpecPairFloor.lean`, `SpecAnytime.lean`에서 두 입력 하한과 뿌리 검사를 증명한다.
- `formal/RedstoneFormal/SpecWitness.lean`: `specWitOk`, 증인.
- `formal/RedstoneFormal/SpecNetwork.lean`: `dustUniform_of_small`, `spec_merged_interference_bound`.
- `formal/RedstoneFormal/SpecIntervals.lean`: 인스턴스별 구간, NAND의 `Spec`/Φ 비교.
- `formal/RedstoneFormal/SpecCert.lean`: `spec_certIv_bound`, XOR2 증명서 사슬(8절).
- `formal/RedstoneFormal/Domain/GeoCertFit.lean`, `Domain/GeoCertIv.lean`: 맞춤 절, 간섭 잎, 건전성(8절).
- `src/transform/place_and_route/local_placer/spec_search/geo_cert.rs`: `geo_cert2_emit` (증명서 방출, 8.7절).
- `src/transform/place_and_route/local_placer/spec_search/geo_bound.rs`: `geo_bound_full_vocab` (측정).
- `docs/spec_relations.json`: 위 표의 기계 판독판.
