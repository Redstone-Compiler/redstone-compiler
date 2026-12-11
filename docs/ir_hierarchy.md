# IR 위계: `World`를 중심축으로 한 표현들

프로젝트는 배치를 여러 표현(IR)으로 다룬다. 지금까지 IR 사이의 다리는 그때그때 놓였고, 어떤 하한 도구는 Φ(배치기
모델)에서만 다리가 있어 그 숫자가 실제 최적에 대해 아무것도 말하지 않았다. 이 문서는 모든 IR을 `World`
(`Spec P I`, `docs/spec_relations.md`) 기준의 세 층에 놓고, 각 IR과 `World` 사이의 다리 하나를 Lean 정리로 적는다.

- Lean: `formal/RedstoneFormal/IR/` (`Basic.lean`에 어휘, IR마다 파일 하나, `Registry.lean`에 목록).
- 기계 판독: `lake exe site-export`가 `site-data/ir.json`을 `formal.json` 옆에 쓴다(`--ir PATH`로 바꿀 수 있다).
  상태는 Lean 환경에서 계산한다.

## 1. 층과 규칙

| 층 | IR | 쓰임 | 다리의 모양 (`IR/Basic.lean`) |
|---|---|---|---|
| 위 (더 세밀) | Φ kind 배정, CNF 값매김 | 상한, 배치 찾기 | `Sound`: 해가 같은 블록 수의 `Spec` 원소로 디코딩된다. 반대 방향은 `Complete`/`OptComplete` |
| `World` | `Spec`(중심), `Realizes`, 증인, 탐색 트리, `ExactLayout` | 기준, 반박 | `Contains`: 집합이 모든 `Spec` 원소를 담는다. 그러면 집합의 반박이 `Spec`의 반박이다 |
| 아래 (더 거침) | 클래스 네트워크, 개수 요약 | 하한 | `Projects`/`Transfers`: 모든 `Spec` 원소가 블록 수 이하 비용으로 IR에 들어간다. 그러면 IR의 하한이 `Spec` 하한이다 |

규칙.

1. IR마다 무엇인지, 어느 층인지, `World`로 가는 다리 정리 하나를 적는다. 위 층은 아래로(디코딩), 아래 층은
   `World`에서(투영) 잇는다.
2. 다리는 `World`를 거친다. 옆 다리(IR에서 IR로)는 없다.
3. 최종 숫자는 `Spec`에서만 보고한다.
4. 다리가 없는 실험용 IR은 그렇다고 표시한다.

위 층의 하한이 `Spec` 하한이 되려면 `OptComplete`가 필요하다(`OptComplete.lower`). Φ 하한 대부분이 `Spec`에
쓰이지 못하는 이유가 이것이다.

## 2. IR과 다리

상태: **증명**(정리가 있고 `Audit.lean`이 공리를 고정), **거짓**(부정이 증명됨), **열림**(둘 다 없음).
`site-export`가 같은 규칙으로 계산한다: 정리가 환경에 있고, Audit 가드가 있고, 그 명제가 다리의 `Prop`을 언급해야 한다.

| 다리 id | IR (층) | 방향 | 명제 | 상태 | 정리 | 가설 |
|---|---|---|---|---|---|---|
| `phi.sound` | Φ (위) | Φ → World | `PhiSound` | **증명** | `phi_sound` (= `spec_of_phiAdm`) | `ModeOK`; `PhiAdm` 안의 `Reach15`, `PhiAcyclic` (`A-reach15`, `A-gate-acyclic`). 15칸 이하는 `spec_of_phiAdmL` |
| `phi.default.complete` | Φ 기본 | World → Φ | `PhiDefaultComplete` | **거짓** | `phi_default_complete_false` (8칸 NAND) | 없음 (커널) |
| `phi.default.optcomplete` | Φ 기본 | World → Φ (비용) | `PhiDefaultOptComplete` | **거짓** | `phi_default_optComplete_false` | `A-compiled-checker` (`nand9_phiOpt_default`) |
| `phi.merged.optcomplete` | Φ 병합 | World → Φ (비용) | `PhiMergedOptComplete` | **열림** | — | — |
| `phi.anypins.complete` | Φ 두 모드 | World(`anyPins`) → Φ | `PhiAnyPinsComplete` | **거짓** | `phi_anyPins_complete_false` (17칸 MUX, 안쪽 레버) | 없음 |
| `cnf.optcomplete` | CNF (위) | World → CNF (비용) | `CnfOptComplete` | **열림** | 충분함만: `spec_none_of_cnf` | — |
| `cnf.phi` | CNF | CNF → Φ, 중심축 밖 | `CnfRefutes` | **증명** | `cnf_refutes_phiInst` (= `no_phiInst_of_lrat`) | cnf-check, `Inst.wf`, `mirrorOk`, LRAT |
| `realizes.contains` | `Realizes` (World) | `Realizes ⊇ Spec` | `RealizesContains` | **증명** | `realizes_contains` (= `Spec.realizes`) | 없음 |
| `witness.sound` | 증인 (World) | 증인 → World | `WitnessSound` | **증명** | `witness_sound` (= `specWitOk_sound`) | `Periodic I` |
| `search-tree.transfer` | S0–S4 트리 (World) | 반박 → `Spec` 반박 | `SearchTreeTransfer` | **증명** | `searchTree_transfer`, `checkS3_spec`, `checkFast_spec` | 트리 실행: 커널 또는 `A-compiled-checker` |
| `exact-layout.contains` | `ExactLayout` (World) | `ExactLayout ⊇ Spec` | `ExactLayoutContains` | **거짓** | `exactLayout_contains_false` (8칸 NAND는 `DustExact` 아님) | 없음 |
| `s5-tree.transfer` | S5 트리 (World) | 반박 → `Spec` 반박 | `S5TreeTransfer` | **거짓** | `s5Tree_transfer_false` | `A-compiled-checker` |
| `static-bound.projects` | 정적 하한 (아래) | World → 개수 | `StaticBoundProjects` | **증명** | `staticBound_projects` (= `spec_static_bound`) | `1 ≤ n` |
| `classnet-merged.full` | `ClassNetM` 전체 어휘 (아래) | World → 네트워크 | `ClassNetMFullTransfers` | **증명** | `classNetM_full_transfers` (= `spec_merged_interference_bound`) | 출력 ≠ 0, `L ≤ 30`; 넣는 값은 `A-enum-complete`, `A-evaluator-classnet` |
| `classnet-merged.netlist` | `ClassNetM` 넷리스트 어휘 | World → 네트워크 | `ClassNetMTransfers vocab` | **열림** | — | 어휘가 Lean에 없다(Rust `encode::vocabulary`) |
| `classnet-default.netlist` | `ClassNet` 넷리스트 어휘 | World → 네트워크 | `ClassNetDefaultTransfers vocab` | **거짓** | `classNet_default_transfers_false` (NAND 클래스 하한 9, `Spec` 8칸) | 어휘 ⊆ `[0,10,12,5,3,8,7]` |
| `classnet-default.full` | `ClassNet` 전체 어휘 | World → 네트워크 | `ClassNetDefaultFullTransfers` | **열림** | — | — |

합계: 증명 7(중심축 밖 `cnf.phi` 포함), 거짓 6, 열림 4.

메모.

- `Spec` 자체는 중심이라 다리가 없다. 핀 규칙 사이는 `Spec.mono`.
- `classnet-default.netlist`의 반례는 입력 순서가 정해진 문제(`defaultProblem`, 입력 `[10, 12]`)다. `geo_bound`와
  `GeoCert`가 쓰는 바로 그 문제다.
- `classnet-merged.netlist`는 어휘가 비면 뻔히 거짓이 되므로 넷리스트 어휘에 대해서만 뜻이 있다. 그 어휘는 Rust에만 있다.
- CNF 모델에서 `World`로 내려가는 디코더는 Lean에 없다. SAT 모델은 증인 검사(`witness.sound`)를 거쳐야 `Spec` 상한이 된다.

## 3. 빈 곳과 영향받는 숫자

| 빈 곳 | 상태 | 영향 |
|---|---|---|
| World → Φ 기본 (`phi.default.*`) | 거짓 | 기본 Φ의 최적과 하한은 모델 안의 숫자다. NAND2 2x4x3 기본 Φ 9(`Spec` 8), XOR2 2x6x4 기본 Φ 20(`Spec` ≤ 14) |
| World → CNF (`cnf.optcomplete`) | 열림, 기본 모드에서 거짓으로 예상 | LRAT 인증서(L0, XOR2 기본 20)는 Φ 하한일 뿐이다 |
| `ExactLayout`, S5 트리 | 거짓 | `nand9_phiOpt_default`는 `Spec` 하한이 아니다 |
| 기본 `ClassNet` (넷리스트 어휘) | 거짓 | `GeoTight*`, `GeoCert*`, `geo_bound` 기본 값(XOR2 기본 ≥ 16 등)은 `Spec` 하한이 아니다 |
| 기본 `ClassNet` (전체 어휘) | 열림 | 위 하한을 살릴 수 있는 길. 그래도 `WireRanked` 문제가 남는다 |
| `ClassNetM` 넷리스트 어휘 | 열림 | 병합 XOR2 14, XNOR2 15는 Φ 병합 하한이다. 전체 어휘 값(12, 13)만 `Spec` 하한이다 |
| World → Φ 병합 (`phi.merged.optcomplete`) | 열림 | 병합 Φ 최적이 `Spec` 최적과 같은지 모른다. 표현 손실은 측정만 있다(`representation_loss.md`) |
| `anyPins` → Φ | 거짓 | MUX 17, 반가산기 18은 `anyPins` 상한일 뿐 Φ 상한이 아니다 |

`Spec`에 쓸 수 있는 하한은 정적 하한, S0–S4 트리, 전체 어휘 `ClassNetM`(30칸 미만)뿐이다. 상한은 Φ 해와 증인 모두 쓸 수 있다.

## 4. 새 IR을 더하려면

1. `IR/<이름>.lean`에 집합과 다리 명제(`Sound`/`Contains`/`Projects`/`Transfers` 중 하나)를 이름 붙은 `Prop`으로 적는다.
2. 기존 정리로 증명하거나, 반례로 부정을 증명하거나, 열린 `Prop`으로 둔다.
3. `Audit.lean`에 가드를 더하고 `IR/Registry.lean`의 `irs`/`bridges`에 항목을 더한다. 이름은 이중 백틱이라 틀리면
   빌드가 실패한다. `site-export`는 가드 없는 정리, 없는 가정 id를 거부한다.
