# IR 위계: `World`를 중심축으로 한 표현들

프로젝트는 배치를 여러 표현(IR)으로 다룬다. 지금까지 IR 사이의 다리는 그때그때 놓였고, 어떤 하한 도구는 Φ(배치기
모델)에서만 다리가 있어 그 숫자가 실제 최적에 대해 아무것도 말하지 않았다. 이 문서는 모든 IR을 `World`
(`Spec P I`, `docs/spec_relations.md`) 기준의 세 층에 놓고, 각 IR과 `World` 사이의 다리를 Lean 명제로 적는다.

- Lean: `formal/RedstoneFormal/IR/` (`Basic.lean`에 어휘, IR마다 파일 하나, `Registry.lean`에 목록).
- 기계 판독: `lake exe site-export`가 `site-data/ir.json`을 `formal.json` 옆에 쓴다(`--ir PATH`로 바꿀 수 있다).
  상태는 Lean 환경에서 계산한다(2절).
- 범위: 조합 회로만. 순차 회로(래치, 플립플롭, `StateCut`)는 `Spec` 밖이고 이 위계에 없다.

## 1. 층과 규칙

| 층 | IR | 쓰임 | 다리의 모양 (`IR/Basic.lean`) |
|---|---|---|---|
| 위 (더 세밀) | Φ kind 배정, CNF 값매김, 증인 셀 목록 | 상한, 배치 찾기 | `Sound`(아래로): 해가 같은 블록 수의 `Spec` 원소로 디코딩된다. 위로: `Complete`/`OptComplete` |
| `World` | `Spec`(중심), `Realizes`, `ExactLayout` | 기준, 반박 | `Contains`/`ContainsUpTo`: 모든 `Spec` 원소가 집합에 있다(또는 더 크지 않은 원소와 짝지어진다). 그러면 집합의 반박이 `Spec`의 반박이다 |
| 아래 (더 거침) | 클래스 네트워크, 개수 요약 | 하한 | `Projects`/`Transfers`/`TransfersUpTo`: 모든 `Spec` 원소가 블록 수 이하 비용으로 IR에 들어간다. 그러면 IR의 하한이 `Spec` 하한이다 |

탐색 트리는 IR이 아니라 `World` 집합의 증명 형식이다: S0–S4 트리는 `Realizes`를, S5 트리는 `ExactLayout`을 반박한다.

규칙.

1. IR마다 무엇인지, 어느 층인지, `World`와의 다리를 적는다. 층과 다리 모양은 맞아야 한다(`site-export`가 검사).
2. 다리는 `World`를 거친다. 옆 다리(IR에서 IR로)는 다리가 아니다. 증명된 옆 연결은 `laterals`에 따로 두고, 그것으로
   숫자를 보고하지 않는다.
3. 최종 숫자는 `Spec`에서만 보고한다.
4. 다리가 없는 실험용 IR은 `experimental`로 표시한다.

위 층의 하한이 `Spec` 하한이 되려면 `OptComplete`가 필요하다(`OptComplete.lower`). Φ 하한 대부분이 `Spec`에
쓰이지 못하는 이유가 이것이다.

## 2. 상태를 어떻게 계산하나

- **증명**: 정리 `thm`의 `∀`/`→`를 벗긴 결론이 다리 명제 상수 그 자체다(`whnfR`까지). 가설 속에 명제가 나오기만
  하거나 부정이면 거부한다.
- **거짓**: 정리 `neg`의 결론이 `¬ 명제 …`이다.
- **열림**: 둘 다 없다.
- 두 정리 모두 `Audit.lean` 가드가 있어야 한다. 나머지 `Prop` 가설(인스턴스 제외)은 남은 가설이다. 머리 상수가
  `hypDecls`에 있거나, 가설 이름이 `conditional`(claims 카탈로그 가정 id와 함께)에 있어야 한다. 아니면 내보내기가
  실패한다. `conditional`이 비지 않은 다리는 **조건부**다: 상태는 그대로 증명/거짓이고 `conditional` 필드가 붙는다.
- 실패하면 `formal.json`을 포함해 아무 파일도 쓰지 않는다.

## 3. IR과 다리

Φ의 역방향 다리는 **배치기의 집합** `PhiSolver`(자유 핀 `PhiSol` + `Observe`, 주어진 칸 없음)에 대해 적는다.
`PhiAdm`은 여기에 G1 증명 가설 `Reach15`, `PhiAcyclic`을 더한 집합이다. `PhiAdm` 판 정리도 남겨 두고 `variants`로 표시한다.

| 다리 id | IR (층) | 방향 | 명제 | 상태 | 정리 | 가설 / 조건 |
|---|---|---|---|---|---|---|
| `phi.sound` | Φ (위) | Φ → World | `PhiSound` (`PhiAdm`) | **증명** | `phi_sound` (= `spec_of_phiAdm`) | `ModeOK`; `PhiAdm` 안의 `Reach15`, `PhiAcyclic` (`A-reach15`, `A-gate-acyclic`). 15칸 이하는 `spec_of_phiAdmL` (`ReachConfig` 필요, `A-reach15-le15`) |
| `phi.default.complete` | Φ 기본 | World → Φ | `PhiSolverDefaultComplete` | **거짓** | `phiSolver_default_complete_false` (`PhiAdm` 판: `phi_default_complete_false`) | 없음 (커널) |
| `phi.default.optcomplete` | Φ 기본 | World → Φ (비용) | `PhiSolverDefaultOptComplete` | **거짓, 조건부** | `phiSolver_default_optComplete_false` (`PhiAdm` 판: `phi_default_optComplete_false`) | `hchk` → `A-compiled-checker` |
| `phi.merged.optcomplete` | Φ 병합 | World → Φ (비용) | `PhiSolverMergedOptComplete` | **열림** | — | — |
| `phi.anypins.complete` | Φ 두 모드 | World(`anyPins`) → Φ | `PhiSolverAnyPinsComplete` | **거짓** | `phiSolver_anyPins_complete_false` (17칸 MUX, 안쪽 레버) | 없음 |
| `cnf.optcomplete` | CNF (위) | World → CNF (비용) | `CnfDumpOptComplete` (덤프마다) | **열림** (어느 덤프도 정해지지 않음) | 충분함만: `spec_none_of_cnf_dump` | 인스턴스는 덤프에서 읽는다(`dumpInstance`) |
| `witness.sound` | 증인 (위) | 증인 → World | `WitnessSound` | **증명** | `witness_sound` (= `specWitOk_sound`) | `Periodic I` (명제 안) |
| `realizes.contains` | `Realizes` (World) | `Realizes ⊇ Spec` | `RealizesContains` | **증명** | `realizes_contains`; S0–S4 트리는 `searchTree_transfer`, `checkS3_spec`, `checkFast_spec` | 트리 실행: 커널 또는 `A-compiled-checker` |
| `exact-layout.contains` | `ExactLayout` (World) | `ExactLayout ⊇ Spec` | `ExactLayoutContains` | **거짓** | `exactLayout_contains_false` (8칸 NAND는 `DustExact` 아님) | 없음 |
| `exact-layout.containsUpTo` | `ExactLayout` | 비용까지 포함 | `ExactLayoutContainsUpTo` | **거짓, 조건부** | `exactLayout_containsUpTo_false` (같은 사실: `s5Tree_transfer_false`) | `hchk` → `A-compiled-checker` |
| `static-bound.projects` | 정적 하한 (아래) | World → 개수 | `StaticBoundProjects` | **증명** | `staticBound_projects` (= `spec_static_bound`) | `1 ≤ n` (명제 안) |
| `classnet-merged.full` | `ClassNetM` 전체 어휘 (아래) | World → 네트워크 | `ClassNetMFullTransfers` | **증명** | `classNetM_full_transfers` (= `spec_merged_interference_bound`) | 출력 ≠ 0, `L ≤ 30` (명제 안); 넣는 값은 `A-enum-complete`, `A-evaluator-classnet` |
| `classnet-default.nand2-netlist` | `ClassNet` (아래) | World → 네트워크 | `ClassNetDefaultNand2Transfers` (NAND2 2x4x3, 어휘 `[0,10,12,5,3,8,7]`, 입력 `[10,12]`) | **거짓** | `classNetDefault_nand2_false` (클래스 하한 9, `Spec` 8칸) | 없음 |
| `classnet-default.full` | `ClassNet` 전체 어휘 | World → 네트워크 | `ClassNetDefaultFullTransfers` | **열림** | — | — |

합계: 다리 14개, 증명 5, 거짓 6(그중 조건부 2), 열림 3. 거짓 6개 가운데 5개가 같은 반례 8칸 NAND
(`nand8_spec`)를 쓰고, 1개가 17칸 MUX를 쓴다. 반례 하나는 일반 원리를 깨뜨릴 뿐, 그 원리가 다른 인스턴스에서
어떻게 되는지는 말하지 않는다.

### 실험용 IR (다리 없음)

| id | 무엇 | 왜 다리가 없나 |
|---|---|---|
| `classnet-merged-netlist` | 넷리스트 어휘 `ClassNetM` | 어휘(Rust `encode::vocabulary`)가 Lean에 없다. 그 값(XOR2 14, XNOR2 15, `GeoCert2` 병합)은 `Spec` 하한으로 증명되지 않았다 |
| `phi-on` | `CaseRelax.PhiOn` (경우 부분집합 완화) | Φ의 완화다. Φ에만 이어진다(`lower_bound_of_phiOn`) |
| `frontier` | `Domain.Frontier` 띠 요약 | T4 시제품. Φ의 완화(`phi_relaxed`) |
| `survivor-wit` | `SurvivorWitness.Wit` | 증인 IR(`specWitOk`)을 거쳐 `Spec`에 닿는다 |
| `geo-cert` | `GeoCert`/`GeoCert2` 인증서 트리 | 클래스 네트워크 하한의 증명 형식. 기본 `ClassNet`과 넷리스트 `ClassNetM`의 상태를 물려받는다 |

`TorchBound`(토치 수 하한, S0에서 증명)는 개수 요약이지만 블록 하한이 아니라 등록하지 않았다.

### 옆 연결 (`laterals`, 중심축 밖)

`cnf → PhiInst` (`cnf_refutes_phiInst`, `no_phiInst_of_lrat`), `phi → realizes` (`realizes_of_phiAdm`),
`phi(기본) → exact-layout` (`phi_default_exact`), `phi(기본) → classnet-default`
(`phi_class_network_bound_default`, `phi_interference_bound_default`), `phi(기본) → geo-cert`
(`GeoCert.phi_cert_bound_default`, `GeoCert2.phi_cert_bound_default'`), `phi(병합) → classnet-merged-netlist`
(`phi_class_network_bound_merged`, `phi_interference_bound_merged`, `phi_cert2_bound_merged`),
`phi-on → phi` (`lower_bound_of_phiOn`), `frontier → phi` (`phi_relaxed`). 모두 증명이고 감사되었다. Φ 수준의 하한을
주지만 `Spec`의 숫자가 아니다.

## 4. 빈 곳과 영향받는 숫자

반례는 일반 전달 원리가 거짓임을 보일 뿐이다. 아래 "증명되지 않았다"는 그 값이 `Spec` 하한이 아니라는 뜻이 아니다.

| 빈 곳 | 상태 | 영향 |
|---|---|---|
| World → Φ 기본 (`phi.default.*`) | 거짓 (NAND2 2x4x3; 비용판은 컴파일된 실행에 조건부) | "기본 Φ 최적은 `Spec` 최적"이라는 일반 원리는 거짓이다. 기본 Φ 값(NAND2 9, XOR2 2x6x4 20)은 `Spec` 하한으로 증명되지 않았다. NAND2의 `Spec` 최적은 8이다 |
| World → CNF (`cnf.optcomplete`) | 열림, 기본 모드에서 거짓으로 예상 | LRAT 인증서는 덤프의 Φ(`PhiInst`)에 대한 반박이다. L0(XOR2 기본 예산 19)은 그마저 117개 잎이 인증되지 않았다. `Spec` 반박으로 증명되지 않았다 |
| `ExactLayout` (S5 트리) | 거짓 (포함은 커널, 비용판은 조건부) | S5 반박(`nand9_phiOpt_default`)은 `Spec` 반박으로 증명되지 않았고, 일반 전달은 NAND2에서 거짓이다 |
| 기본 `ClassNet` (넷리스트 어휘) | 거짓 (NAND2 2x4x3) | "넷리스트 어휘의 기본 클래스 하한은 `Spec` 하한"이라는 일반 원리는 거짓이다. `GeoTight*`, `GeoCert*`, `geo_bound` 기본 값(XOR2 기본 ≥ 16 등)은 `Spec` 하한으로 증명되지 않았다 |
| 기본 `ClassNet` (전체 어휘) | 열림 | 위 하한을 살릴 수 있는 길. 그래도 `WireRanked` 문제가 남는다 |
| `ClassNetM` 넷리스트 어휘 | 실험용, 다리 없음 | 병합 XOR2 14, XNOR2 15는 Φ 병합 하한이다. 전체 어휘 값(12, 13)은 `classnet-merged.full`로 `Spec` 하한이 된다(값은 측정 + 열거 완전성 논증) |
| World → Φ 병합 (`phi.merged.optcomplete`) | 열림 | 병합 Φ 최적이 `Spec` 최적과 같은지 모른다. 표현 손실은 측정만 있다(`representation_loss.md`) |
| `anyPins` → Φ | 거짓 (17칸 MUX) | MUX 17, 반가산기 18은 `anyPins` 상한일 뿐 Φ 상한이 아니다 |

`Spec`에 쓸 수 있는 하한은 정적 하한, S0–S4 트리, 전체 어휘 `ClassNetM`(30칸 미만)뿐이다. 상한은 Φ 해(`phi.sound`)와
증인(`witness.sound`) 모두 쓸 수 있다.

## 5. 새 IR을 더하려면

1. `IR/<이름>.lean`에 집합과 다리 명제(`Sound`/`Contains`/`ContainsUpTo`/`Projects`/`Transfers` 등)를 이름 붙은 닫힌
   `Prop`으로 적는다. 매개변수 가족이면 `parametric`에 무엇에 대한 상태인지 적는다.
2. 기존 정리로 증명하거나, 반례로 부정을 증명하거나, 열린 `Prop`으로 둔다. 실행 결과에 기대는 가설은 이름을
   붙이고 `conditional`에 가정 id와 함께 적는다.
3. `Audit.lean`에 가드를 더하고 `IR/Registry.lean`에 항목을 더한다. 이름은 이중 백틱이라 틀리면 빌드가 실패한다.
