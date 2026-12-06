# 탐색 드라이버 S2: 할당량 잎, 보조정리 인증서, 병렬 탐색

`docs/fast_optimal_roadmap.md` 3.4절 트랙 S의 세 번째 단계다. S0(`docs/search_proof_trees.md`)의 검사기와
S1(`docs/exact_core_aeneas.md`)의 `exact-core` 전파 위에, SAT 없이 증명 트리를 내는 **탐색 드라이버**를 만들었다.
드라이버는 검증하지 않는다. 내놓은 인증서를 Lean 검사기 `checkS2`(`checkS2_sound`)가 판정한다.

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/SearchQuota.lean` | `block_parts`(`block_bound_sound`의 무리를 세기 전 단계로 꺼냄), `quota_alt`, 할당량 잎 `quotaOk`와 `quota_sound` |
| `formal/RedstoneFormal/SearchCheckS2.lean` | 트리 `T2`, 보조정리 목록 검사 `runLemmas`, 검사기 `checkS2`, `checkS2_sound`, 커널 예제 |
| `formal/SearchTreeCheck.lean` | `format: "s2-search-tree/1"`이면 `checkS2`로 검사 |
| `src/.../exact/fast_opt_s2.rs` | 시험 전용 드라이버(분기 순서, 전파, 잎, 보조정리, rayon 병렬), 측정 시험 |

## 1. 새 잎: 할당량(quota)

S0/S1의 `bound` 잎(`blockBoundSupp`)은 인스턴스만 보는 수라서 부분 배정과 상관이 없다. 뿌리에서만 쓸모가 있다.
할당량 잎은 부분 배정을 본다.

`block_bound_sound`의 증명은 실현 배치마다 서로 다른 비공기 칸의 무리를 찾는다. 레버 `n`개, 토치 `d`개
(`coversAt n fs d`, `d ≤ 토치 수`), 서로 다른 고체 `max 1 d`개, 그리고 `d`개 함수로 선 없이 출력을 만들 수 없으면 선(가루·리피터) 하나.
이 단계를 세기 전에 꺼낸 것이 `block_parts`(staged 판 `block_parts_staged`)다. 증명은 `block_bound_sound`를 그대로 옮기고
마지막 세기만 뺐다(기존 정리는 손대지 않았다). `N = minGatesUpTo n fs 0 fuel ≤ d`이므로 무리의 크기는 둘 중 하나를 만족한다(`quota_alt`).

- (가) 토치 ≥ `N`, 고체 ≥ `max 1 N`, 선 ≥ `wireQuota`(= `blockBound`의 선 항),
- (나) 토치 ≥ `N + 1`, 고체 ≥ `N + 1`.

부분 배정에서 공기를 허용하지 않는 칸의 집합을 `F`라 하자. 무리 `K`(레버·토치·고체·선, 종류 마스크가 서로 겹치지 않음)의 칸 가운데
`F` 안에 있는 것은 `F ∩ (K를 허용하는 칸)`보다 많을 수 없다. 나머지는 `F` 밖의 서로 다른 칸이다. 그래서

```text
blocks w ≥ |F| + Σ_K (q_K − |F ∩ allow K|)        (quotaVal_le_blocks, 자연수 뺄셈)
```

`quotaOk`는 (가)와 (나) 둘 다 이 값이 예산을 넘을 때 받아들인다(`quota_sound : quotaOk I b fuel d → b < blocks w`).
뿌리(`F = ∅`)에서는 `blockBound`와 같고(지지 블록 +1이 없어서 `blockBoundSupp`보다 약할 수 있다. NAND), 깊은 곳에서는
무리를 받을 수 없는 강제 칸을 모두 더한다.

## 2. 보조정리 인증서 (`s2-search-tree/1`)

S1 형식은 노드를 DAG로 공유할 수 있지만 검사기가 공유된 하위 트리를 부모마다 다시 검사한다. S2 인증서는

```json
{"format": "s2-search-tree/1", "box": [2,5,3], "inputs": 2, "outputs": [1], "budget": 3,
 "nodes": [ ... 자식 먼저 ... ],
 "lemmas": [ {"dom": [셀 마스크 30개], "root": k}, ... ],
 "root": r}
```

이다. 보조정리 `j`는 "셀 마스크 목록 `dom`을 확장하는 예산 안의 실현 배치는 없다"이고, 그 트리는 앞선 보조정리 `i < j`를
`{"ref": i}`로 인용할 수 있다. `ref i`는 현재 배정이 칸마다 `dom_i`의 부분집합일 때(`subL`) 닫힌다. 각 보조정리는 한 번만 검사한다.

`T2`의 노드: `leaf t`(S1 트리, 즉 S0/S1의 모든 잎과 `dead`), `quota fuel`, `fix t`, `split p m yes no`, `ref i`.
JSON 노드는 S1과 같고 `{"leaf": "quota", "fuel": 6}`, `{"ref": i}`가 더해졌다.

```lean
theorem checkS2_sound {I b lemmas root} (h : checkS2 I b lemmas root = true) : NoLayoutWithin I b
```

증명은 `checkT_sound`(트리 귀납, `ref`는 `ExtA.sub`로 보조정리의 `Refuted`에 넘김)와 `runLemmas_sound`(목록 귀납,
`Array.push`한 접두부의 모든 원소가 `Refuted`)다. `Audit.lean`의 "Track S2" 절이 `block_parts_staged`, `quota_alt`,
`quotaVal_le_blocks`, `quota_sound`, `checkT_sound`, `checkS2_sound`를 `[propext, Classical.choice, Quot.sound]`로,
커널 예제 `inverter132_quota`(할당량 잎 하나로 인버터 예산 2), `inverter111_lemma`(보조정리 하나와 `ref`)를 `[propext, Quot.sound]`로 고정한다.
`sorry`·`native_decide` 없음.

## 3. 드라이버 (`fast_opt_s2.rs`)

- **전파**: 노드마다 `exact_core::propagate`(Aeneas로 Lean 쌍둥이와 같음을 증명)를 돌리고, 바뀌었으면 `fix` 노드, 죽으면 `dead` 잎.
- **잎 순서**: `budget` → `quota` → `levers` → `noOut` → `noTorch`. `bound`는 뿌리에서만(부분 배정과 무관하므로).
  잎 집합은 셋이다. `Count`(S1과 같은 셈 잎만), `Quota`(셈 + 할당량), `Full`(셈 + 할당량 + 뿌리 `bound`).
- **분기 순서**(`Order`): `First`(S0/S1, 첫 미정 칸), `MinDom`(종류 묶음이 가장 적은 칸), `Lookahead`(칸마다 묶음별 자식을
  전파·잎 시험해 열린 자식이 가장 적은 칸, 동률이면 묶음 수. 닫히는 묶음을 먼저 나눈다). 묶음은 S0와 같다(공기 | 스위치 | 토치 | 블록 | 가루 | 리피터).
- **보조정리**: 노드 수가 `lemma_min` 이상인 하위 트리는 (전파 후 배정, 트리)로 보조정리가 되고 부모는 `ref`를 쓴다.
  같은 전파 후 배정이 다시 나오면 해시표에서 찾아 `ref` 하나로 닫는다.
- **병렬**: 순차 위쪽 단계가 깊이 `task_depth`에서 트리를 잘라 작업(배정)을 모으고, rayon이 작업을 따로 푼다(작업마다 노드·보조정리·해시표).
  합칠 때 작업의 노드와 보조정리 번호를 밀고(작업 보조정리 → 위쪽 보조정리 → 뿌리 순), 위쪽의 작업 자리표를 작업 뿌리로 바꾼다.
- **실패 구분**: 노드 상한(`Cap`)과, 어떤 잎도 닫지 못하는 **완전 배정**(`Open`)을 구분한다. `Open`이면 지금 잎 규칙으로는 인증서가 없다(4절).

```bash
cargo test --release --lib local_placer::exact::fast_opt_s2 -- --nocapture --test-threads 1
#   S2_CAP(노드 상한, 기본 5백만), S2_THREADS(기본 4), S2_XOR_BUDGETS(기본 8,9), S2_BIG=1(OR/AND/NAND 셈 탐색)
cd formal && ~/.elan/bin/lake build search-check && .lake/build/bin/search-check ../target/search-trees/s2-*.json
```

시험 `fast_opt_s2_a_tier`는 인증서를 쓰고 `formal/.lake/build/bin/search-check`가 있으면 바로 검사해 벽시계 시간을 잰다.

## 4. 측정

16코어 Mac, 2026-12-06, rayon 4스레드(병렬 열만), 예산은 모두 최적 − 1. "증명까지"는 드라이버(탐색 + JSON 쓰기) +
`search-check` 프로세스 벽시계(시작·파싱·검사 포함)다. SAT 경로(`apply_fast_optimal`, `docs/fast_optimal_a_tier.md`)는 ≤ 0.43 s.

### 4.1 A 등급

| 인스턴스 | 예산 | 잎 집합 | 노드 | 탐색 | 쓰기 | 검사(Lean 안) | 검사 프로세스 벽시계 | 결과 |
|---|---|---|---|---|---|---|---|---|
| 인버터 1x3x2 | 2 | Full | 1 (`bound`) | 4 µs | 0.2 ms | 0 ms | 19 ms | VERIFIED |
| 인버터 1x3x2 | 2 | Quota | 2 (`fix`, `quota`) | < 0.1 ms | 0.1 ms | 0 ms | 19 ms | VERIFIED |
| NOR2 1x4x2 | 3 | Full / Quota | 1 / 2 | < 0.1 ms | 0.1 ms | 1 ms | 19 ms | VERIFIED |
| NOR2 2x5x3 | 3 | Full / Quota | 1 / 2 | < 0.1 ms | 0.1 ms | 0 ms | 19 ms | VERIFIED |
| OR2 2x4x3 | 3 | Full / Quota | 1 / 2 | < 0.1 ms | 0.1 ms | 0 ms | 19 ms | VERIFIED |
| AND2 2x4x3 | 8 | Full / Quota | 1 / 2 | 0.06 ms | 0.1 ms | 6 / 4 ms | 24 / 23 ms | VERIFIED |
| NAND2 2x4x3 | 7 | Full | 1 (`bound`) | 0.02 ms | 0.1 ms | 1 ms | 20 ms | VERIFIED |
| NAND2 2x4x3 | 7 | Quota | — | 73 ms | — | — | — | `Open` |

- 여섯 인스턴스 모두 **SAT 없이 25 ms 안에** 증명이 끝난다(SAT 경로 0.43 s의 약 1/17). 시간의 거의 전부는 검사 프로세스 시작이다.
  첫 실행은 실행 파일을 처음 읽느라 0.85 s였다(그 뒤로 19 ms).
- 할당량 잎만으로도 NAND를 뺀 다섯이 뿌리에서 닫힌다(뿌리 할당량 = `blockBound` = 최적). NAND는 최적 8이 지지 블록 정리
  (`blockBoundSupp`, 의미 논증) 덕분이라 셈만으로는 7을 반박할 수 없다. 드라이버는 73 ms 만에 셈 잎이 닫지 못하는 완전 배정을 찾고 멈춘다.

### 4.2 셈 잎만(`Count`): 드라이버 자체의 비교

뿌리 하한 없이 S1과 같은 잎만 쓰면 분기 순서, 보조정리, 병렬의 효과만 보인다.

| 인스턴스 | 설정 | 노드 | 보조정리 | 탐색 | 검사(Lean 안) | 검사 벽시계 |
|---|---|---|---|---|---|---|
| 인버터 1x3x2 | First (= S1) | 573 | 0 | 0.06 ms | 2 ms | 21 ms |
| 인버터 1x3x2 | Lookahead | 512 | 0 | 0.1 ms | 2 ms | 20 ms |
| NOR2 1x4x2 | First (= S1) | 3,706 | 0 | 0.3 ms | 15 ms | 35 ms |
| NOR2 1x4x2 | MinDom | 3,178 | 0 | 0.3 ms | 10 ms | 30 ms |
| NOR2 1x4x2 | Lookahead | 3,024 | 0 | 0.6 ms | 10 ms | 30 ms |
| NOR2 2x5x3 | First (= S1) | 745,128 | 0 | 0.12 s | 11,164 ms | 11.5 s |
| NOR2 2x5x3 | MinDom | 702,338 | 0 | 0.11 s | 9,944 ms | 10.3 s |
| NOR2 2x5x3 | Lookahead | 568,388 | 0 | 0.81 s | 8,330 ms | 8.6 s |
| NOR2 2x5x3 | Lookahead + 보조정리(≥16) | 625,172 | 56,784 | 0.84 s | 8,285 ms | 8.7 s |
| NOR2 2x5x3 | Lookahead + 보조정리 + 4스레드 | 624,850 | 56,462 | 0.48 s | 8,298 ms | 8.7 s |

- `First`는 S1 방출기와 노드 수가 정확히 같다(745,128). 미리보기 순서가 트리를 24% 줄이고 검사를 11.2 → 8.3 s로 줄였다.
- **보조정리는 한 번도 재사용되지 않았다**(`ref` 수 = 보조정리 수). 우연이 아니다. 분할은 항상 빠짐없는 이진 분할이라
  한 트리의 서로 조상이 아닌 두 노드의 배정은 서로소다. 그래서 같은 배정도, 한쪽이 다른 쪽에 포함되는 배정도
  한 트리 안에서는 다시 나오지 않는다. 보조정리 공유가 값을 하려면 **대칭**(거울상이 이미 반박한 배정에 포함됨)이나
  **다른 문제**(예산 `b`의 보조정리는 `b' ≤ b`에서도 참)를 거쳐야 한다. 보조정리 기계는 그 자리로 남겨 두었다.
- 병렬은 탐색을 0.84 → 0.48 s로 줄였지만 시간은 검사가 지배한다(검사기는 단일 스레드).

### 4.3 XOR2 2x6x4 (B 등급)

`blockBoundSupp`(XOR) = 9(`N = 3`, 선 1). 예산 8은 `bound` 잎 하나로 VERIFIED(검사 6 ms). 예산 9, 15, 16..19는 모두
`Open`이었다(0.14–0.17 s). 노드 상한 때문이 아니다.

`fast_opt_s2_xor_counting_witness`가 이유를 보인다. 고체 3개, 그 위의 바닥 레버 2개와 가루 1개, 서쪽 벽 토치 3개로 된 완전 배정
(비공기 9칸)은 전파를 그대로 통과하고 예산 9에서 어떤 잎도 닫지 못한다. 지금 잎 규칙은 모두 **종류를 세기만** 하고(`bound`는 인스턴스 수,
`quota`·`budget`·`levers`·`noOut`·`noTorch`는 셈, `fix`/`dead`는 받침), 이 배정을 포함하는 가지는 결코 닫히지 않는다.
따라서 이 잎 규칙들로는 XOR2 2x6x4의 예산 9 이상(목표 15..19 포함)에 대한 인증서가 **존재하지 않는다**.
드라이버를 아무리 빠르게 해도 소용없고, 의미를 보는 잎이 필요하다(6절).

## 5. 증명된 것과 아닌 것

증명됨(Lean, `sorry`·`native_decide` 없음):

- `checkS2_sound`: S2 인증서가 통과하면 `NoLayoutWithin I b`(S0 물리 기준 `Realizes`, `docs/search_proof_trees.md` 1절).
- 할당량 잎 `quota_sound`, 그 바탕 `block_parts_staged`, `quota_alt`, `quotaVal_le_blocks`.
- 보조정리 인용(`ref`)의 건전성(`ExtA.sub`, `runLemmas_sound`).

증명하지 않음 / 신뢰 기반:

- 드라이버 전체(분기 순서, 잎 선택, 병렬 합치기). 틀리면 검사기가 거부할 뿐이다.
- Rust의 할당량 값과 Lean `quotaOk`가 같다는 것(완전성 쪽). 시험으로만 묶였다(A 등급과 셈 트리 모두 VERIFIED).
  `BoundAgrees`(Rust `block_bound_supp` = Lean)도 형제 트랙에서 진행 중이다.
- JSON → `T2` 변환(`SearchTreeCheck.lean`의 `parseNode2`, `parseProblem2`).
- 최적성 주장의 다른 반쪽(예산 `b+1` 배치가 `Realizes`)은 S0 문서 4절과 같이 아직 일부만 자동화되어 있다.

하지 않은 것:

- **거울 대칭 규칙.** x 거울은 `Mirror.settled_mirror_iff`와 `OptCertificate.mirrorWorld`가 있지만, `ref`에 거울을 붙이려면
  `Realizes I w → Realizes I (mirrorWorld w)`(특히 `Staged`, `LeverList`, `LeverBits`, `OutCell`의 거울 불변)와
  셀 목록의 거울 색인 대응을 증명해야 한다. 4.2의 관찰대로 공유는 대칭에서만 생기므로 다음 단계의 첫 후보다.
  y/xy 거울(PR #109 `Domain/MirrorY.lean`)은 시작 시점에 병합되지 않아 쓰지 않았다.
- 검사기 쪽 속도(배열 `Dom`, 작업 목록 전파). 셈 트리에서는 검사가 시간을 지배한다.

## 6. 다음 단계

1. **의미 잎.** XOR가 막힌 곳은 셈이 아니라 기능이다. 후보:
   (a) 완전 배정 잎: 배정이 칸마다 한 종류면 세계가 정해진다. `TickExec.runFast`로 정착 상태 하나를 구하고, `Staged`이면 정착 상태가
   유일하다는 G1 결과(`settled_unique`)로 출력이 틀린 입력 하나를 증거로 반박한다. 완전 배정의 수가 많으므로 (b)와 함께 써야 한다.
   (b) G2 국소 간섭 정리(형제 트랙 `Domain/GeoLocal*.lean`)를 부분 배정의 잎 규칙으로 옮기기.
2. **x 거울 `mref`**(5절)로 트리 절반 공유.
3. **예산 사이 공유.** 예산 `b`에서 반박한 보조정리는 `b' ≤ b`에서도 참이다. 증명은 `Refuted`의 예산 단조성 한 줄이고,
   여러 예산을 한 인증서에서 다루면 재사용이 생긴다.
