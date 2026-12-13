# 탐색 드라이버 S2: 할당량 잎, 보조정리 인증서, 병렬 탐색

> 과거 실험의 환경변수 명령은 [설정 변환 도구](../tools/spec_search/README.md#실험-설정)로 JSON으로 옮긴 뒤 실행한다.
> 최신 프로필과 하한은 [Spec 탐색](spec_search.md)에서 확인할 수 있다.


`docs/fast_optimal_roadmap.md` 3.4절 트랙 S의 세 번째 단계다. S0(`docs/search_proof_trees.md`)의 검사기와
S1(`docs/exact_core_aeneas.md`)의 `exact-core` 전파 위에, SAT 없이 증명 트리를 내는 **탐색 드라이버**를 만들었다.
드라이버는 검증하지 않는다. 내놓은 인증서를 Lean 검사기 `checkS2`(`checkS2_sound`)가 판정한다.

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/SearchQuota.lean` | `block_parts`(`block_bound_sound`의 무리를 세기 전 단계로 꺼냄), `quota_alt`, 할당량 잎 `quotaOk`와 `quota_sound` |
| `formal/RedstoneFormal/SearchCheckS2.lean` | 트리 `T2`, 보조정리 목록 검사 `runLemmas`, 검사기 `checkS2`, `checkS2_sound`, 커널 예제 |
| `formal/SearchTreeCheck.lean` | `format: "s2-search-tree/1"`이면 `checkS2`로 검사 |
| `src/.../spec_search/fast_opt_s2.rs` | 시험 전용 드라이버(분기 순서, 전파, 잎, 보조정리, rayon 병렬), 측정 시험 |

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
cargo test --release --no-default-features --lib local_placer::spec_search::fast_opt_s2 -- --nocapture --test-threads 1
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

## 7. 트랙 S3: 의미 잎, 정착 없음 반박, x 거울 `mref`

6절의 1(a)와 2를 구현했다. 인증서 형식은 `s3-search-tree/1`이고 검사기는 `checkS3`(`checkS3_sound`)다.
S2 트리는 그대로 `checkS2`로 검사된다(형식 문자열로 분기). 모든 정리는 `sorry`/`native_decide` 없이 닫혔다.

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/SearchCheckS3.lean` | 결정된 세계 `detWorld`, 시뮬레이터, `worldRefuted`, `noSettled`, `semOk`, 트리 `T3`, `checkS3`, 커널 예제 |
| `formal/RedstoneFormal/SearchMirror.lean` | 상자 x 거울(`OptCert.mirrorWorld`)에 대한 `Staged`·정착·`Realizes`·블록 수 불변, `mirrorList`, `ExtA.mirror` |
| `formal/SearchTreeCheck.lean` | `"sem"` 잎(선택적 `"states"` 힌트)과 `{"mref": i}` 구문 분석, `s3-search-tree/1` 분기 |
| `src/.../spec_search/s3_sem.rs` | Lean 물리의 Rust 쌍둥이(시뮬레이션, 반박, 힌트 JSON, `no_settled`) |
| `src/.../spec_search/fast_opt_s2.rs` | `Leaves::Sem`, `Leaves::QuotaSem`, `Node::Sem`, `Node::MRef`, `Config.mirror`, 시험 `fast_opt_s3_*` |

### 7.1 의미 잎 (`sem`)

부분 배정 `d`가 **결정되었다**(`detOk`)는 것은 칸마다 한 종류만 허용하거나, 공기를 허용하면서 이미 강제된 비공기 칸 수가
예산 이상이라는 뜻이다. 후자의 칸은 `blocks < b`(엄격) 때문에 공기일 수밖에 없다(`det_world`). 그러면 세계가 하나로
정해지고(`detWorld`), `worldRefuted`가 그 세계를 물리로 반박한다.

- 스위치 수가 `n`이 아니면 반박(`switches_length`: `Realizes`의 `LeverList`가 상자 안 스위치 전부).
- 아니면 모든 비트 사상 σ: 스위치 → `[0,n)`(`tuples`)마다 다음 중 하나가 성립해야 한다.
  (a) 어떤 출력 함수 f에 대해, 출력 종류 칸(가루·횃불·중계기) 하나하나가 어떤 입력 x에서 f x와 다른 값을 보이는 **정착 상태**를 가진다.
  `ImplementsAll`은 *모든* 정착 상태가 f x를 보이라고 하므로 정착 상태 하나로 충분하다. 유일성이나 `Staged`가 필요 없다.
  (b) 어떤 입력 x에서 **정착 상태가 아예 없다**(`noSettled`). 이것은 `Realizes`의 "∀x ∃ 정착 상태"와 모순된다.
- 정착 상태 후보는 레버 벡터(2^n개)마다 한 번 계산해 모든 σ가 공유한다(`levRes`). 후보는 인증서의 힌트
  (`[켜진 게이트 비트마스크, [가루 세기...]]`)이거나, 힌트가 틀리면 Lean 시뮬레이터(`simulate`)의 결과다.
  어느 쪽이든 `settledOn`으로 다시 확인하므로 힌트는 신뢰 기반이 아니다.

`noSettled`(`noSettled_sound`): 가루 상태는 게이트 출력이 정하면 유일하다(`dust_unique`). 그러므로 게이트 칸(횃불·중계기·스위치)의
켜짐을 모두 열거하고, 가루를 0에서 이완해 가루가 정착했는지 확인한 뒤 게이트 중 하나라도 불안정하면 그 배정은 정착 상태가 아니다.
모든 배정이 그러면 정착 상태가 없다. 커널 예제 `clock124_noSettled`(1x2x4 횃불 시계)가 있다.

### 7.2 x 거울 참조 (`mref`)

`realizes_mirror : Realizes I w → Realizes I (mirrorWorld I.box.sx w)`와 `blocks_mirror`(블록 수 불변)를 증명했다.
`Staged`는 `Mirror.settled_mirror_iff`와 평행이동(`settled_comp_iff`)의 합성으로 옮겼고, 레버·출력 칸·`LeverBits`는
칸 치환으로 옮긴다. `mirrorList`는 칸 순서를 뒤집고 종류 마스크의 동서 비트(벽 횃불·벽 스위치·중계기의 동/서)를 바꾼다.
`ExtA.mirror`로 `mref i`는 "이 배정의 거울이 보조정리 `i`의 부분 배정"이라는 뜻이 되고, 건전성은 `ref`와 같은 논법이다.
드라이버는 memo(거울이 정확히 같은 배정)와 조상 경로의 반박된 `yes` 형제 보조정리에 대해 거울 포함을 확인한다.
병렬 작업 안에서는 끈다.

### 7.3 검사기 속도

처음 NAND 트리(아래) 검사는 1,725 s였다. 다음 세 가지로 28 s(이후 `noSettled` 추가 후 34 s)가 되었다.

1. 레버 벡터별 시뮬레이션 공유(σ마다가 아니라).
2. 인증서 상태 힌트(시뮬레이션 대신 `settledOn` 한 번): 869 s.
3. 컴파일된 코드의 재계산 제거: `detWorld`를 eta 전개하면 종류 배열을 칸마다 다시 만든다 → `let ks := kindsArr ..; arrWorld ks`.
   할당량 잎의 `minGatesUpTo`를 잎마다 다시 계산하던 것을 `checkS3` 시작에서 한 번(`quotaPre`, `quotaFast_eq : rfl`).

### 7.4 측정 (Apple M 계열, release, 공유 CPU 잠금 아래)

A 등급(`fast_opt_s3_a_tier`, `Sem`와 `QuotaSem` 두 방식): 12개 모두 VERIFIED.
`Sem`은 모두 뿌리 `bound` 한 노드로 닫힌다(퇴행 없음). `QuotaSem`은 inverter, NOR2 ×2, OR2, AND2를 뿌리 할당량으로 닫는다.

NAND2 2x4x3 예산 7, `QuotaSem`(정적 블록 하계 없이): 블록 하계와 독립인 **의미 증명**이다.

| 항목 | 값 |
|---|---|
| 노드 / 보조정리 / `mref` | 2,014,982 / 73,029 / 489 |
| 잎 | sem 204,072, quota 451,364, levers 72,591, budget 49,540, no_torch 7,524, no_out 3,808 |
| 탐색 / 쓰기 | 1.29 s / 0.14 s (4 스레드) |
| Lean 검사 | VERIFIED, 구문 분석 1.27 s + 검사 34.5 s |

거울을 끄면(`S3_MIRROR=0`) 2,069,907 노드, 보조정리 74,678, 검사 28.9 s(VERIFIED)다. `mref`는 노드를 2.7%만 줄인다.
병렬 작업 안에서는 꺼져 있고, 거울 짝이 조상 형제 보조정리에 들어가는 경우만 잡기 때문이다. 검사 시간 차이는 측정 시 부하 차이 범위다.

XOR2 2x6x4 (`Sem`, lookahead, 4 스레드, 노드 상한 5백만): 예산 9, 12, 15, 16, 17, 18, 19 모두 **Cap**(각 4.2–5.0 s).
예산 9를 한 스레드, 상한 1억으로 돌려도 **Cap**(242 s, 의미 잎 호출 약 1,670만 번, 그중 시간 50 s).
중요한 관찰: S2에서 예산 9를 막던 **Open 잎**(정착 상태가 없는 횃불 시계 세계)은 `noSettled`가 반박했고,
이후 모든 실행에서 반박되지 않은 결정 세계는 **0개**였다. 즉 S3의 잎은 기능적으로 충분하지만, 잎이 결정된 세계에서만
작동하므로 트리가 1억 노드를 넘는다. XOR의 남은 문제는 잎의 힘이 아니라 **잎에 닿기 전 가지치기**다.

### 7.5 증명된 것과 아닌 것

증명함(Lean, 감사 `Audit.lean` "Track S3"):

- `det_world`, `worldRefuted_sound`, `noSettled_sound`, `semOk_sound`: 결정된 배정의 의미 반박이 `Realizes`를 배제한다.
- `realizes_mirror`, `blocks_mirror`, `staged_box`, `ExtA.mirror`: x 거울 불변.
- `checkT3_sound`, `checkS3_sound`: S3 인증서 통과 ⇒ `NoLayoutWithin I b`.
- 커널 예제 `copy132_sem`, `copy132_lemma`, `inverter211_mref`, `clock124_noSettled`.

증명하지 않음 / 신뢰 기반 / 하지 않음:

- Rust 쌍둥이(`s3_sem.rs`)와 Lean의 일치(완전성 쪽). NAND 트리의 204,072 의미 잎 전부에서 Lean이 동의했다.
  `noSettled` 쪽은 VERIFIED 트리에 등장한 사례가 없고 커널 예제와 XOR 탐색(Rust 측)에서만 쓰였다.
- **부분 의미 잎**(과제 2): "어떤 레버에서도 닿지 않는 출력", "입력이 상수로 강제된 횃불" 같은 규칙은 미결정 칸의 영향을
  막는 국소성 정리(`Domain/Locality.lean`의 읽기 반경, G2의 `GeoLocal*`)를 부분 배정의 잎으로 옮겨야 한다. 하지 않았다.
  구현된 부분성은 "예산이 남은 칸을 공기로 강제"(`detOk`)뿐이다.
- y/xy 거울(PR #109)과 병렬 작업 안의 `mref`.

### 7.6 다음 단계

1. 부분 배정 잎: 출력 칸에서 읽기 반경 안의 칸이 모두 결정되면 그 부분만으로 정착값을 계산하는 국소 잎
   (`Domain/Locality.lean`의 비간섭 정리 사용). XOR 트리가 큰 이유는 결정 세계까지 내려가야 하기 때문이다.
2. 레버별 도달 가능성 잎: 스위치에서 출력까지 연결 가능한 칸이 없으면 반박(공기로 강제된 칸만으로 차단 증명).
3. 예산 사이 보조정리 공유(6절 3).

## 8. 트랙 S4: 닫힌 성분 잎과 도달 잎(부분 배정 잎)

7.6절의 1, 2를 **부분 배정** 잎으로 구현했다. 인증서 형식은 `s4-search-tree/1`, 검사기는 `checkS4`(`checkS4_sound`)다.
S2/S3 트리는 형식 문자열에 따라 기존 검사기로 검사된다. 모든 정리는 `sorry`/`native_decide` 없이 닫혔고
(`lake build` 통과), 감사 `Audit.lean` "Track S4"의 축은 `[propext, Classical.choice, Quot.sound]`
(`closed_compl`은 `[propext]`, 커널 예제는 `[propext, Quot.sound]`)이다.

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/SearchCheckS4.lean` | 닫힌 집합·제한·병합의 국소성, 의존 비트 하계, `compOk`, 퍼텐셜 `potOk`/`reachOk`, 트리 `T4`, `checkS4`, 커널 예제 |
| `formal/SearchTreeCheck.lean` | `"comp"`(`cells`, 선택적 `states`)와 `"reach"` 잎 구문 분석, `s4-search-tree/1` 분기 |
| `src/.../spec_search/s4_comp.rs` | 시험 전용 Rust 쌍둥이: 성분, 닫힘, `comp_leaf`, `reach_pot`/`reach_leaf`, 경계(frontier) |
| `src/.../spec_search/fast_opt_s2.rs` | `Leaves::Comp`/`QuotaComp`, `Order::Grow`, `Node::Comp`/`Node::Reach`, 시험 `fast_opt_s4_xor`, `fast_opt_s4_a_tier` |

### 8.1 국소성: 닫힌 집합 (증명함)

칸 사이의 **연결**은 면으로 맞닿은 두 비공기 칸, 그리고 가루–가루 대각 계단(`diagOf`: 수평 한 칸 + 위/아래 한 칸)이다.
칸 집합 k가 세계 w에서 **닫혔다**(`Closed w k`)는 것은 k 안의 비공기 칸에서 나가는 모든 연결이 k 안에 머문다는 뜻이다.

- `cellSettled_restrict` (증명함): k 안의 칸 p에서 `cellSettled w st i p ↔ cellSettled (restrictB w k) st i p`.
  게이트 구동, 가루 이웃·목표, 중계기 입력, 고체의 강/약 전원을 하나씩 옮긴 보조정리(`conn_rb` … `repIn_rb`)를 쓴다.
- `closed_compl` (증명함): 닫힌 집합의 여집합도 닫혔다(연결은 대칭, `mem_diagOf_symm`).
- `cellSettled_mergeB_in/out`, `indep_of_closed` (증명함): k 안과 밖의 정착 상태를 이어 붙인 `mergeB`는 정착 상태다.
  따라서 k 안의 출력 o가 f를 구현하면, k 안의 스위치 값이 같은 두 입력 x, y에서 f x = f y.
- `depCount_le` (증명함): f가 실제로 의존하는 비트 수(`depCount`)는 k 안의 레버 수 이하다.
  `LeverBits`가 각 비트를 레버 하나에 싣으므로, 의존 비트마다 k 안에 그 비트를 싣는 레버가 있어야 한다.

이 정리들은 `Realizes`의 정착 존재·`ImplementsAll`·`LeverList`·`LeverBits`만 쓴다. `Staged`, 유일성, Φ 가정은 쓰지 않는다.

### 8.2 닫힌 성분 잎 (`comp`)

인증서가 칸 비트마스크 `km`을 준다. `compOk`는 다음을 확인한다.

1. `closedOk`: `km`의 칸은 모두 결정됐고 공기가 아니다. 면 이웃은 `km` 안이거나 공기로 강제됐다. 가루 칸의 대각 이웃은
   `km` 안이거나 가루가 될 수 없다. 이러면 **모든 확장**에서 `km`이 닫혔다(`closedOk_closed`, 증명함).
2. m = `km` 안의 스위치 수라 할 때 다음 중 하나.
   - **cut**: 어떤 출력 f에 대해 `depCount f > m`이고 `depCount f > n − m`. f를 내는 출력 칸은 `km` 안이거나 밖(여집합도 닫힘)이고,
     어느 쪽이든 `depCount_le`와 모순이다. 남은 칸이 무엇이든 성립하는 **부분 배정 잎**이다.
   - **sim**: `n ≤ m`이고 모든 출력이 어떤 비트에 의존하며, `km`으로 제한한 세계 `kWorld`를 S3의 `worldRefuted`가 반박한다.
     출력 칸은 모두 `km` 안에 있어야 하고(밖이면 레버가 없으니 상수), 레버도 모두 안에 있으므로, 제한한 세계가 원래 세계와
     같은 정착 상태를 가진다(`kWorld_eq` + `cellSettled_restrict`). `worldRefuted_sound_of`는 `Staged` 없이 정착 존재와
     `FiniteWorld`/`LeverList`만으로 S3의 반박을 다시 증명한 것이다.

`compOk_sound` (증명함): `compOk … = true`이고 `d`의 확장 `w`가 I를 실현하면 모순. 예산을 쓰지 않는다.
커널 예제: `lever122_cut`(1x2x2 XOR, 레버 두 개가 서로 떨어진 두 성분), `copy132_comp`, `lever122_lemma`.

Rust 쪽은 결정된 비공기 칸의 연결 성분을 구해(`components`) 닫힌 것만 본다. sim 판정에는 `s3_sem`의 반박을 쓰고
정착 상태 힌트를 `states`로 낸다(힌트는 Lean이 `settledOn`으로 다시 확인하므로 신뢰 기반이 아님, S3와 같다).

### 8.3 도달 잎 (`reach`)

출력 칸 o에서 연결을 따라 닿는 칸의 집합 `reachB w o`는 닫혔다(`reach_closed`, 증명함). 따라서 o가 의존하는 비트마다
레버가 그 안에 있어야 한다. 이 잎은 "예산 안에서 출력에 닿을 수 있는 스위치 후보 칸 수 < depCount"를 반박한다.

- 퍼텐셜 D: 출력 가능 칸에서 `D ≤ cost`, 허용된 연결 q→r마다 `D r ≤ D q + cost r`(`cost` = 공기를 허용하면 1, 아니면 0).
  `potOk`가 이를 칸마다 확인한다. D는 신뢰하지 않는 Bellman–Ford(`reachPot`)로 계산하고 `potOk`로 검사한다.
- `reach_levels`, `reach_blocks` (증명함): o에서 닿는 칸 q마다 1..D q의 각 수준에 공기 허용(아직 강제되지 않은) 비공기 칸이
  하나씩 있으므로 `forcedCount + D q ≤ blocks`. 레버도 이 부등식을 따라야 한다.
- `reachOk_sound` (증명함): `nearSwitches`(`forcedCount + D p ≤ b`인 스위치 허용 칸 수) < 어떤 출력의 `depCount`이면 반박.

### 8.4 분기 순서 `Grow`

결정된 비공기 칸의 경계(면 이웃, 가루의 대각 이웃)이거나 비공기로 강제된 칸만 lookahead 후보로 삼는다.
경계가 없으면 첫 스위치 허용 칸에서 SWITCH 대 나머지로 나눈다. 의도는 성분을 빨리 닫아 `comp` 잎에 닿게 하는 것이다.
`S4_ORDER=look`이면 S3의 전체 lookahead를 쓴다.

### 8.5 측정 (Apple M 계열, release, 공유 CPU 잠금 아래)

A 등급(`fast_opt_s4_a_tier`, `Comp`와 `QuotaComp`, `Grow`, 4 스레드): 12개 모두 Lean VERIFIED(측정함). `Comp`는 모두 뿌리 `bound`
한 노드로 닫힌다(퇴행 없음). inverter/NOR2/OR2/AND2의 `QuotaComp`는 2노드다.

NAND2 2x4x3 예산 7, `QuotaComp`(정적 블록 하계 없이, 측정함):

| 순서 | 노드 / 보조정리 | 주요 잎 | 탐색 | Lean 검사(구문 분석 + 검사) |
|---|---|---|---|---|
| S3 `QuotaSem`, lookahead (7.4절) | 2,014,982 / 73,029 | sem 204,072 | 1.29 s | VERIFIED, 1.3 + 34.5 s |
| S4 `QuotaComp`, `Grow` | 3,884,721 / 103,185 | quota 774,971, comp cut 56,226, comp sim 90,355, sem 45,326, reach 278 | 3.10 s | VERIFIED, 2.1 + 203.9 s |
| S4 `QuotaComp`, lookahead | 1,715,793 / 61,424 | quota 393,376, comp cut 14,028, comp sim 138,839, sem 1,540, reach 6,967 | 1.91 s | VERIFIED, 1.0 + 258.7 s |

lookahead에서 노드는 S3보다 15% 줄지만 Lean 검사는 7배 느리다. `comp` sim 잎은 성분마다 `kWorld`를 만들고
`worldRefuted`를 처음부터 돌리며, 닫힘 확인이 칸 × 6 방향 × 마스크 비교라서 S3의 힌트 경로보다 비싸다(측정 + 추정).
`Grow`는 NAND에서 lookahead보다 나쁘다.


XOR2 2x6x4 (`Comp`, `Grow`):

노드 상한 5백만, 4 스레드, 인증서 검사 없음(측정함). 모든 예산이 **Cap**.

| 예산 | `Grow` 시간 | `Grow` comp cut / sim / reach | lookahead 시간 | lookahead comp cut / sim / reach |
|---|---|---|---|---|
| 9 | 3.20 s | 24,519 / 104,833 / 886 | 5.85 s | 59,423 / 593,170 / 17,151 |
| 12 | 3.23 s | 2 / 92,577 / 0 | 5.68 s | 22,050 / 958,510 / 27,993 |
| 15 | 2.92 s | 3 / 160,920 / 0 | 6.72 s | 4,759 / 1,584,841 / 3,279 |
| 16 | 2.83 s | 2 / 182,876 / 0 | 6.78 s | 4,715 / 1,612,012 / 3,277 |
| 17 | 2.76 s | 2 / 214,890 / 0 | 6.73 s | 42,550 / 1,421,282 / 3,266 |
| 18 | 2.71 s | 3 / 238,500 / 0 | 7.09 s | 6,097 / 1,583,713 / 7,113 |
| 19 | 2.76 s | 3 / 256,673 / 0 | 6.75 s | 42,559 / 1,421,427 / 3,266 |

(결과 JSON의 `mode` 이름은 순서와 관계없이 `comp-grow-par`로 찍힌다. lookahead 행은 `S4_ORDER=look` 실행이다.)
큰 예산에서는 cut이 거의 발화하지 않는다. 예산이 크면 성분이 닫히기 전에 두 레버를 같은 성분에 넣을 여유가 있기 때문이다(논증).


예산 9, 8 스레드, 상한 2억: **Cap**(63.3 s). 그때까지의 잎(측정함): split 63,974,388, fix 66,330,282, 보조정리 참조 5,720,371,
budget 21,441,117, quota 34,845,967, sem 3,356,074, **comp cut 951,246, comp sim 3,353,831**, reach 23,815.
즉 새 잎은 실제로 발화하지만(cut만 약 95만 번) 트리를 닫을 만큼 줄이지 못한다. reach는 거의 발화하지 않는다:
2x6x4 상자에서는 출력 가능 칸이 거의 모든 칸이어서 퍼텐셜이 작다(관찰).

### 8.6 증명된 것과 아닌 것

증명함(Lean, 감사 "Track S4"): 8.1의 국소성 정리, `worldRefuted_sound_of`, `closedOk_closed`, `compOk_sound`, `reach_closed`,
`reach_levels`, `reach_blocks`, `reachOk_sound`, `checkT4_sound`, `runLemmas4_sound`, `checkS4_sound`
(S4 인증서 통과 ⇒ `NoLayoutWithin I b`), 커널 예제 `lever122_cut`, `copy132_comp`, `lever122_lemma`.

증명하지 않음 / 하지 않음:

- Rust 쌍둥이(`s4_comp.rs`)와 Lean의 일치(완전성). 측정한 VERIFIED 트리에서 Lean이 Rust의 모든 comp/reach 잎에 동의했다(측정함).
- **G 트랙 하계를 잎으로 쓰기**(과제 3): 쓰지 않았다. 클래스 네트워크 하계는 Φ에 상대적이고(`phi_class_network_bound_default`는
  Φ 해에 대한 정리), 네트워크 열거(`geo_bound.rs`, `class_bound.rs`)는 Lean에서 증명된 것이 아니라 논증된 것이다.
  `NoLayoutWithin`(물리 세계 전체)을 결론으로 하는 이 검사기에 넣으면 건전성이 깨진다(논증).
- "횃불 입력이 상수로 강제됨" 규칙: 닫힌 성분 안에 레버가 없으면 그 성분의 출력은 상수라는 형태로 cut 규칙(`m = 0`)에
  포함된다. 성분이 닫히기 전의 횃불 상수성은 구현하지 않았다.

### 8.7 다음 단계와 막힌 곳

1. XOR 예산 9가 2억 노드에서도 닫히지 않는다(측정함). 잎 호출 비율로 보면 남은 대부분은 budget/quota 잎이 닫는
   깊은 가지다. 성분이 닫히기 전에 판정하는 잎이 필요하다. 후보는 "성분 경계의 미결정 칸이 모두 공기로 바뀌어도
   cut이 성립"하는 단조 판정(경계 칸 수만큼 예산을 쓰는 형태)이다.
2. 도달 잎의 퍼텐셜을 강제된 스위치에서도 출발시켜, 출력과 스위치 사이 거리의 합을 예산과 비교한다.
3. 예산 사이 보조정리 공유(6절 3).

## 9. 트랙 S5: 정확한(default-Φ 제한) 배치에 대한 탐색 증명 트리

S0–S4 검사기의 결론은 `NoLayoutWithin I b`(모든 **물리** 배치)다. 기본 Φ의 최적은 더 좁은 클래스의 최적이다.
기본 모드 Φ 해는 해독하면 `Realizes`이면서 `DustExact`(정착 상태마다, 켜진 가루로 들어오는 모든 관계가 전달)인
배치다(`LibPhi.phi_default_exact`, PR #126). 물리 8블록 NAND는 `DustExact`가 아니므로(`nand8_not_default_phi`)
물리 트리로는 기본 Φ NAND 최적 9를 인증할 수 없고, XOR2 2x6x4는 예산 14 이상에서 물리 트리가 원리적으로 닫히지 않는다
(14블록 물리 증인, PR #119). 그래서 S3/S4의 XOR 예산 15–19 실행이 상한에 걸린 것은 구성상 당연했다.

S5는 **정확한 배치**만 반박한다. 인증서 형식은 `s5-search-tree/1`, 검사기는 `checkS5`(`checkS5_sound`)다.
모든 정리는 `sorry`/`native_decide` 없이 닫혔다(`lake build` 통과, 감사 `Audit.lean` "Track S5").

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/SearchCheckS5.lean` | `ExactLayout`, 위반 `violAt`, 잎 `xsemOk`/`xcompOk`/`xdrvOk`, 트리 `T5`, `checkS5`, `checkS5_sound`, `phiOpt_default_of_checkS5`, 커널 예제 |
| `formal/SearchTreeCheck.lean` | `s5-search-tree/1` 분기, `"xsem"`/`"xcomp"`/`"xdrv"` 잎 구문 분석 |
| `src/.../spec_search/s3_sem.rs` | `feeds_dust`, `delivers`, `exact_viol`, `exact_refute`, `exact_hint_json` (Lean `feeds`/`physDelivers`/`violAt`의 쌍둥이) |
| `src/.../spec_search/s4_comp.rs` | `xcomp_leaf` |
| `src/.../spec_search/s5_exact.rs` | 구동 잎 `xdrv`, `all_rel` |
| `src/.../spec_search/fast_opt_s2.rs` | `Leaves::Exact`/`QuotaExact`, `Node::XSem`/`XComp`/`XDrv`, 시험 `fast_opt_s5_a_tier`, `fast_opt_s5_xor`, `fast_opt_s5_or132` |

### 9.1 명세 (증명함)

```lean
def ExactLayout (I : Instance) (w : World) : Prop := Realizes I w ∧ LibPhi.DustExact w
theorem noExact_iff : NoExactLayoutWithin I b ↔ ¬ ∃ w, ExactLayout I w ∧ blocks w I.box.cells ≤ b
theorem exactLayout_of_phi (h : PhiAdm Mode.formula cfg fl bx n masks κ) :
    ExactLayout (ttInst bx n masks) (decode κ) ∧ blocks (decode κ) bx.cells = phiBlocks bx κ
theorem checkS5_sound (h : checkS5 I b lemmas root = true) : NoExactLayoutWithin I b
theorem phiOpt_default_of_checkS5 (fl) (h : checkS5 (ttInst bx n masks) b lemmas root = true)
    (hw : phiWitOk Mode.formula cfg bx n masks (b + 1) cells = true) :
    PhiOpt Mode.formula cfg fl bx n masks (b + 1)
```

`NoExactLayoutWithin`과 `DustExact`는 L2b의 정의를 그대로 쓴다. 다른 기본 Φ 제한(경계 레버 칸, 클래스당 레버 하나,
두 rsdsl 금지, 리피터 상자 규칙, 순위 순서)은 클래스에 넣지 않았다. 결론은 Φ 해보다 넓은 클래스에 대한 반박이므로
더 강하고, Φ 최적에는 `exactLayout_of_phi`로 내려간다. 넣지 않은 이유: 2x4x3, 2x6x4 상자는 x 폭이 2라서 모든 칸이
수평 경계이고(경계 레버 제한이 아무것도 자르지 않음), "클래스당 레버 하나"는 아래 `allRel`로 `Realizes`에서 유도된다(논증 아님, 증명함:
`bits_distinct`). 따라서 이 클래스가 기본 Φ 해 집합과 같다는 주장은 하지 않는다. 정확한 배치이지만 Φ 해가 아닌 배치가 있으면
트리가 닫히지 않을 뿐(완전성 문제) 건전성에는 영향이 없다.

### 9.2 잎 (모두 증명함)

- **`xsem`**: 결정된 세계(`detOk`)에서, 인증서가 준 레버 벡터 번호와 상태 힌트가 `settledOn`으로 정착이 확인되고
  `violB`(켜진 가루와 전달하지 않는 공급원 `feeds w s t f .dust`)가 성립한다. `DustExact`는 **모든** 입력과 모든 정착 상태에
  대한 명제이므로 입력이 `enc x`일 필요도, 상태가 유일할 필요도 없다(`xStateOk_sound`, `xsemOk_sound`).
- **`xcomp`**: S4의 닫힌 성분(`closedOk`) `km`으로 제한한 세계에서 같은 확인. 제한 세계의 정착 상태를 나머지 칸의 정착 상태
  (`Realizes`의 `enc 0`)와 `mergeB`로 붙이면 원래 세계의 정착 상태가 되고(`cellSettled_mergeB_in/out`), 위반은 성분 안의 칸과
  그 면 이웃만 읽으므로 그대로 옮겨진다(`feeds_dust_rb`, `viol_transfer`, `xcompOk_sound`). 레버가 전부 성분 안에 있을 필요가 없다
  (S4 sim과 다름).
- **`xdrv` (구동 잎, 부분 배정 잎)**: 성분이 닫히기 전에 발화한다. 레버 후보 칸 `l`(마스크가 스위치만 허용), `l` 옆 결정된 가루에서
  시작하는 걷기(walk)들. 걷기의 연속한 두 칸은 모든 확장에서 가루–가루 `feeds`이다(평면 이웃, 또는 아래 칸 위가 고체일 수 없는 계단:
  `linkOk`). `l`이 읽는 비트만 켠 입력 `2^k`의 정착 상태에서 `l`은 켜져 있고 첫 가루는 15(`lit_of_lever`), `DustExact`가 걷기의
  칸을 차례로 켠다(`chain_lit`, `walk_lit`). 첫 걷기의 마지막 칸 c에서 끝:
  - `lever q`: c 옆의 다른 레버 후보 q. 전달해야 하므로 켜져 있어야 한다. 모든 입력 비트가 어떤 출력에 영향을 주면(`allRel`)
    서로 다른 레버는 서로 다른 비트를 읽는다(`lever_cover` + 비둘기집 `bits_distinct`). 그러므로 q는 꺼져 있다. 모순.
  - `top q`: c 옆(위가 아닌)의 결정된 횃불 q. 전달하려면 켜져 있어야 하지만, 받침 블록 위에 걷기의 가루가 있어 약전원된다.
  - `lev q`: 같은 횃불인데 받침 블록에 `l`이 붙어 있다(강전원).
  (`xdrvOk_sound`). 커널 예제 `or132_xdrv`, `or132_lemma`(1x3x2의 가루 병합 OR).

기존 잎(`bound`류, `quota`, `sem`, `comp`, `reach`)은 모든 `Realizes` 배치를 반박하므로 그대로 건전하다. `mref`는 뺐다:
`DustExact`의 거울 불변을 증명하지 않았기 때문이다(S3에서 `mref`의 효과는 노드 2.7%).

### 9.3 측정 (Apple M 계열, release, 공유 CPU 잠금 아래, 측정함)

`fast_opt_s5_a_tier`, `fast_opt_s5_xor`, `fast_opt_s5_or132`, 정적 블록 하계 포함(`Exact`) 또는 제외(`QuotaExact`), `mirror` 끔.

**A 등급, 기본 Φ 최적 − 1** (`Exact`, lookahead): 모두 2노드(fix + quota)로 닫힘, 정확 잎 발화 0.

| 사례 | 예산 | 노드 | Lean |
|---|---|---|---|
| inverter | 2 | 2 | VERIFIED |
| nor2-1x4x2 | 3 | 2 | VERIFIED |
| nor2-2x5x3 | 3 | 2 | VERIFIED |
| or2-2x4x3 | 3 | 2 | VERIFIED |
| and2-2x4x3 | 8 | 2 | VERIFIED |
| or2-1x3x2 | 3 (4는 Open: 4블록 정확 OR 존재) | 2 | VERIFIED |

**NAND2 2x4x3, 예산 8 (기본 Φ 최적 9를 닫는 예산)**:

| 설정 | 결과 | 노드 / 보조정리 | 시간 | 정확 잎 (xsem / xcomp / xdrv) |
|---|---|---|---|---|
| lookahead, 상한 5천만, 8 스레드 | Cap | – | 21 s | – |
| lookahead, 상한 6억, 12 스레드 | **닫힘** (Rust) | 75,664,051 / 1,981,698, 깊이 31, 작업 1,235 | 탐색 70.5 s, 쓰기 5.5 s | 196 / 816 / 40,205 |
| `Grow`, 같은 상한 | 닫힘 (Rust) | 130,317,486 | 100.8 s | – |

닫힌 lookahead 트리의 잎: split 31.3M, fix 11.0M, ref 1.98M, budget 4.50M, quota 14.03M, sem 667k, comp cut 617k,
comp sim 8.84M, reach 551k, levers 1.96M, no_out 31,862, no_torch 105,827. 인증서 JSON이 3.56 GB여서 Lean JSON 검사기로는
검사하지 않았다(파싱 불가 규모, 빠른 이진 검사기 PR #124 미병합). 따라서 **기본 Φ NAND 9는 Rust에서 측정으로 닫혔고,
Lean 인증은 아직 없다**. 정확 잎의 Lean 일치는 아래 예산 7 인증서에서 확인했다.

**NAND2 2x4x3, 예산 7, `QuotaExact`(정적 블록 하계 없이), lookahead, 4 스레드 — Lean에서 검사한 정확 잎 인증서**:
1,766,390 노드 / 62,941 보조정리, 깊이 29, 작업 444, 탐색 1.85 s, 쓰기 0.13 s, Lean **VERIFIED**(구문 분석 1.0 s + 검사 268.7 s).
잎: xdrv 836, xsem 0, xcomp 0, quota 403,958, comp sim 143,176, comp cut 14,177, sem 1,320, reach 7,132, budget 44,772.
즉 Lean `xdrvOk`는 836개 실제 잎에서 Rust `xdrv`와 일치했다(측정함). `xsem`/`xcomp`가 들어간 인증서는 Lean으로 검사한 것이
없다(그런 잎이 나오는 NAND 예산 8 트리는 3.56 GB). 그 둘의 Rust–Lean 일치는 단위 시험 수준(`s5_nand8_not_exact`)뿐이다.

**XOR2 2x6x4** (`Exact`, lookahead, 상한 5백만, 4 스레드, 인증서 없음): 예산 12, 15, 16, 17, 18, 19 **모두 Cap** (4.4–5.3 s).

| 예산 | split | comp sim | levers | budget | quota | xdrv | xsem / xcomp |
|---|---|---|---|---|---|---|---|
| 12 | 2,256,672 | 957,476 | 366,589 | 127,734 | 664,539 | 1,917 | 0 / 0 |
| 15 | 2,252,971 | 1,391,384 | 660,178 | 2,123 | 77,122 | 2,344 | 0 / 0 |
| 16 | 2,278,688 | 1,603,793 | 567,135 | 0 | 3,922 | 2,362 | 0 / 0 |
| 17 | 2,253,757 | 1,417,284 | 697,194 | 0 | 8 | 2,353 | 0 / 0 |
| 18 | 2,278,474 | 1,606,925 | 567,659 | 0 | 0 | 2,362 | 0 / 0 |
| 19 | 2,253,750 | 1,416,822 | 697,606 | 0 | 0 | 2,352 | 0 / 0 |

같은 상한에서 NAND 예산 8도 Cap(3.3 s, xdrv 2,209, xsem 15, xcomp 75)이다.

### 9.4 XOR가 열린 이유와 G 트랙 결합의 타당성

**노드가 가는 곳 (측정함).** 예산 16 이상에서는 `budget`과 `quota` 잎이 0이다. 블록 수는 탐색을 전혀 자르지 않고, 트리는
"5백만 노드 안에서 어떤 부분 배정도 예산에 가깝지 않은" 영역을 돈다. 닫히는 잎은 거의 전부 `comp` sim(성분 하나가 레버 벡터에서
틀린 출력을 내는 것)과 `levers`(레버 개수/위치)다. 정확 잎은 노드의 0.05% 정도(xdrv)이고 xsem/xcomp는 0이다. 즉 S5가 바꾼
것은 클래스(반박 대상)이지 탐색 모양이 아니다. NAND 예산 8이 7,500만 노드에서 닫힌 것도 같은 이유로, 정확 잎이 아니라 기존
의미 잎이 거의 모든 일을 했다(정확 잎 41k / 75.7M). 정확 잎의 몫은 "물리 8블록 NAND 같은 비정확 증인이 살아남는 몇 가지
가지를 닫는 것"이고, 그것이 없으면 트리가 원리적으로 닫히지 않는다(물리 최적 8). 반면 예산 19의 XOR는 정확 클래스 안에서도
14–19 블록의 부분 회로가 매우 많아, 예산 잎이 발화할 깊이까지 내려가지 못한다(논증 + 위 측정).

**G 트랙(클래스 네트워크) 하계와 결합할 수 있는가.**

- 건전성: 클래스 네트워크 하계는 Lean에서 `phi_class_network_bound_default`(GeoPhiBridge, D10)로 **기본 Φ 해**에 대해
  증명되어 있다(증명함). S5 트리의 결론 `NoExactLayoutWithin`은 Φ 해보다 넓은 `ExactLayout` 클래스에 대한 것이다. 네트워크 하계를
  잎으로 쓰려면 `ExactLayout`(또는 Φ 해로 제한한 클래스)에 대해 `GeoProjection`의 가정 `GateAcyclic`, `DustUniform`, `WireRanked`가
  성립해야 하는데, 이는 Φ 해에서만 증명되어 있다. 따라서 S5 잎으로 바로 쓰는 것은 **건전하지 않다(증명 없음)**. 건전하게 하려면
  클래스를 Φ 해(`PhiAdm`)의 해독으로 좁히거나 `ExactLayout ⇒` 세 가정을 증명해야 한다(하지 않음).
- 계산: 네트워크 열거(`geo_bound.rs`, `class_bound.rs`)는 Rust이고, "열거가 모든 네트워크를 덮는다"는 **논증일 뿐 Lean 정리가 아니다**.
  루트 하계는 XOR2 2x6x4에서 15이고(측정함, `docs/geometric_network_bound.md`), 19까지 올린 것은 SAT 클래스 CNF(N3)였다.
  과제 규칙(SAT 금지)상 그 부분은 쓸 수 없다. 15는 예산 15–19를 닫지 못하므로, 루트에서 결합해도 이 측정 범위의 XOR는 닫히지
  않는다(논증). 부분 배정마다 네트워크 하계를 다시 계산해 잎으로 쓰는 것이 다음 후보지만, 위 두 공백(클래스 불일치, 열거 완전성)을
  먼저 Lean으로 메워야 한다.

**결론.** XOR2 2x6x4의 기본 Φ 최적 20은 S5만으로는 열린 채로 남았다(예산 15–19 모두 Cap). N4의 SAT 기반 닫힘
(`docs/fast_optimal_xor_closed.md`)을 SAT 없이 재현하려면 정확 클래스의 강한 하계(G 트랙의 `ExactLayout` 버전)가 필요하다.

### 9.5 증명된 것과 아닌 것

- 증명함: 9.1–9.2의 모든 정리, `checkT5_sound`, `runLemmas5_sound`, `checkS5_sound`, `phiOpt_default_of_checkS5`.
- 측정함: Rust 쌍둥이와 Lean의 일치 — `xdrv`는 NAND 예산 7 VERIFIED 인증서의 836개 잎에서 동의. `xsem`/`xcomp`는 Lean으로 검사한 인증서에 나온 적이 없다(9.3).
  Rust 단위 시험 `s5_or132_drive`(Lean `or132_xdrv`와 같은 배정), `s5_nand8_not_exact`(Lean `nand8_not_exact`와 같은 세계).
- 하지 않음: `DustExact`의 거울 불변(그래서 `mref` 없음), 빠른 검사기(PR #124, 미병합)의 배열 쌍둥이(과제 5: 건너뜀).
## 8. 빠른 검사기 `checkFast` (`search-check-fast`)

S3 인증서 검사를 1초 목표 안으로 넣는 작업이다. 같은 인증서(`s3-search-tree/1`, `s2-search-tree/1`)를 받고, 같은 노드 의미로
검사하며, **직접 건전성**을 증명했다: `checkFast_sound : checkFast I b lemmas root threads par = true → NoLayoutWithin I b`
(증명함, `sorry`/`native_decide` 없음, 감사 `Audit.lean` "Fast S3 checker"). `SearchCheckS3.lean`, `SearchCheckS2.lean`,
`fast_opt_s2.rs`, `s3_sem.rs`는 건드리지 않았다(가져다 쓰기만 함).

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/SearchCheckFast.lean` | 병렬 `parAll`, 배열 전파 쌍둥이, 셈 잎·의미 잎 쌍둥이, `chk`, `checkFast`, 건전성 |
| `formal/RedstoneFormal/SearchTreeFormat.lean` | JSON과 이진 형식 읽기(신뢰 기반, `search-check`의 읽기와 같은 지위) |
| `formal/SearchFastCheck.lean` | `lake exe search-check-fast [-t 스레드] [-p 깊이] 파일...`(`.s3b`는 이진, 그 밖은 JSON) |
| `formal/SearchProfile.lean` | `lake exe search-profile`: S3 검사기의 노드 종류별 시간(측정 도구, 신뢰 기반 아님) |
| `src/.../spec_search/s3_bin.rs` | JSON → 이진 변환기 `s3-search-tree-bin/1`, 시험 `s3_bin_convert_and_check`(무시됨) |

### 8.1 시간이 어디로 갔나 (측정함)

`search-profile`로 NAND2 2x4x3 예산 7 트리(2,014,982 노드, 보조정리 73,029)를 S3 검사기 그대로 걸었다(walk 28.1 s).

| 부분 | 호출 | 시간 |
|---|---|---|
| `fix`(전파, 리스트 위) | 363,178 | 13.1 s |
| 할당량 잎 | 451,364 | 6.7 s |
| 의미 잎(`detOk` 1.6 + `kindsArr` 1.3 + `levRes` 2.5 + σ 1.9) | 204,072 | 7.3 s |
| 분할·잎·ref·mref | — | 0.45 s |
| JSON 구문 분석 + 트리 구성 | — | 0.77 + 0.58 s |

원인은 세 가지였다(측정과 `sample` 프로파일로 확인함).

1. **리스트**: 배정이 `List Nat`이라 `a[j]!`와 `set`이 O(칸 수)다. 전파는 칸마다 이웃을 열 번쯤 읽는다.
2. **GMP**: 컴파일된 `Nat.pow`와 `<<<`는 작은 값도 GMP(`mpz`)를 거쳐 `malloc`/`free`를 부른다. `needWall d = 2^(4+d) ||| 2^(13+d)`가
   전파의 매 칸에서, `decided`/`maskKind`가 칸마다 17번, `maskFn`이 출력 함수 호출마다 거듭제곱을 계산했다. 시스템 `malloc`은
   스레드 사이에서 직렬화되어 병렬화도 막았다.
3. **공유 객체의 참조 횟수**: `Task`가 잡은 객체는 다중 스레드 표시가 되어 참조 횟수 연산이 원자적이 된다. 세계 함수
   `arrWorld I.box ks`가 호출마다 공유된 `I.box`의 참조 횟수를 올리고 내려, 스레드를 늘리면 CPU 시간만 늘었다
   (스레드를 늘려도 벽시계는 줄지 않고 user 시간만 늘었다, 측정함).

### 8.2 무엇을 바꿨나 (모두 증명된 등식 또는 정의상 같음)

- **병렬 보조정리.** `checkS3`는 보조정리를 순서대로, 앞선 것들만 보며 검사한다. `checkFast`는 보조정리 `i`를 전체 표와 함께
  한계 `lim = i`로 검사하고(`ref j`/`mref j`는 `j < lim`일 때만), 연속 구간으로 나눈 `Task`들에서 돌린다(`parAll`).
  건전성은 `i`에 대한 강한 귀납(`lemmas_refuted`). `Task.get (Task.spawn f) = f ()`가 `rfl`이므로 병렬 코드가 증명에 비용을
  더하지 않는다. 뿌리 트리는 깊이 `par`까지 `no` 쪽을 `Task`로 돈다.
- **배열 전파**: `propagateA`와 그 하위 함수는 `SearchCore.lean` 전파의 `Array` 쌍둥이다. `propagateA_eq`(증명함): 결과가
  `a.toList`에 대한 리스트 전파와 같다. 제자리 갱신.
- **GMP 제거**: `needWallF`(표, `needWallF_eq`는 `decide`), `pows`(2의 거듭제곱 표, `pows_eq`는 `decide`)로 `decidedF`,
  `maskKindF = if decidedF m then kindOf m.log2 else air`(`maskKindF_eq`, `Nat.log2_two_pow`). `maskFn`은 작은 `n`에 리터럴
  나머지(읽기 쪽, 신뢰 기반).
- **셈 잎**: `Box.cells = (range size).map posOf`(`cells_eq`, 증명함)로 `toDom`을 거친 칸 세기를 배열 세기로 바꿨다
  (`forcedA_eq`, `overlapA_eq`, `quotaA_eq`, `detOkA_eq`, `kindsA_eq`).
- **의미 잎**: `worldRefutedF`는 칸 목록과 `2^n`을 인자로 받는다(`cells = I.box.cells`, `N = 2^I.n`일 때 `worldRefuted`와
  같음, `worldRefutedF_eq`). `arrWorldF`/`arrStateF`는 좌표를 `Int.ofNat`과 한 번 맞춰 칸 번호를 얻는다(`idxF_spec`,
  `arrWorldF_eq`, `arrStateF_eq`, `candidateF_eq`). 물리(`settledOn`, `cellSettled` 등)는 원래 정의 그대로다.
- **스레드별 사본**: 보조정리마다 `cpI I i`(`sx + i - i` 꼴, 컴파일러가 원래 객체로 되돌리지 못함)와 그 칸 목록을 새로 만든다.
  `cpI_eq`, `cpQ_eq`(증명함). `@&`(빌림) 표시로 `chk`의 매개변수 참조 횟수 연산을 없앴다(컴파일러 지시, 증명과 무관).
- **이진 형식** `s3-search-tree-bin/1`: LEB128 varint, 좌표는 zigzag(`s3_bin.rs` 머리 주석에 문법). NAND 트리 86 MB → 18.7 MB.
  읽기는 할당 없는 한 번의 루프(`vget`/`vnext`, 꼬리 재귀). 끝 위치가 파일 크기와 정확히 같아야 받는다.
  Rust 변환기와 파이썬 쌍둥이의 출력이 바이트 단위로 같음을 확인했다(측정함).

### 8.3 측정 (Apple M 계열 16코어, release; 다른 세션 부하 load avg 13–20 아래라 벽시계는 흔들림)

NAND2 2x4x3 예산 7, `QuotaSem` 트리. 모두 VERIFIED.

| 검사기 | 입력 | 스레드 | 읽기 | 검사 | 벽시계 |
|---|---|---|---|---|---|
| `search-check`(S3) | JSON | 1 | 1.70 s | 31.9 s | 33.8 s |
| `search-check-fast` | JSON | 1 | 1.77 s | 5.10 s | 6.94 s |
| `search-check-fast` | JSON | 12 | 1.45 s | 0.62 s | 2.12 s |
| `search-check-fast` | 이진 | 1 | 0.17 s | 4.2 s | 4.4 s |
| `search-check-fast` | 이진 | 8 | 0.17 s | 0.72–1.15 s | 0.94–1.40 s |
| `search-check-fast` | 이진 | 12 | 0.17 s | 0.63–0.93 s | 0.84–1.16 s |
| `search-check-fast` | 이진 | 16 | 0.18 s | 0.75–0.83 s | 0.99–1.06 s |

- 같은 트리에서 단일 스레드 검사 31.9 s → 4.2 s(약 7.6배), 벽시계 33.8 s → 1 s 안팎(부하가 적을 때 0.84 s).
- 1초 목표: 이진 입력, 스레드 8–16에서 **탐색 1.29 s(문서 7.4) + 검사 약 1 s**. 검사 단독은 부하에 따라 1 s 아래·위를 오간다.
- 변환(JSON → 이진, Rust) 0.71 s. 드라이버가 이진을 직접 쓰면 없어지는 비용이다(`fast_opt_s2.rs`는 이 작업에서 손대지 않음).
- A 등급 12개 트리(`fast_opt_s3_a_tier`의 `s2-search-tree/1` 출력, 모두 1–2 노드): 두 검사기 모두 VERIFIED, 0–10 ms.
- 변형 시험(측정함, 두 검사기가 모두 같은 판정): 예산 7 → 8 REJECTED(최적이 8), 첫 `ref` 번호 +1 REJECTED, 출력을 XOR로 바꿈
  REJECTED, 첫 분할 마스크에서 가루 비트를 뒤집음 VERIFIED(여전히 맞는 증명).

남은 단일 스레드 시간(이진, 4.2 s)의 분포(`sample`): 의미 잎의 `levRes`(일반 물리 `settledOn`) 39%, 전파 30%, σ 13%, 할당량 5%,
나머지 트리 순회·좁히기 13%.

### 8.4 증명된 것과 아닌 것

증명함: `checkFast_sound`와 그것이 쓰는 등식들(`propagateA_eq`, `cells_eq`, `quotaA_eq`, `detOkA_eq`, `kindsA_eq`,
`maskKindF_eq`, `semA_eq`, `arrWorldF_eq`, `arrStateF_eq`, `candidateF_eq`, `worldRefutedF_eq`), `parAll_sound`, `chk_sound`,
`lemmas_refuted`.

신뢰 기반: JSON/이진 → `T3` 읽기(`SearchTreeFormat.lean`)와 출력 마스크 → 함수(`maskFn`), 그리고 Lean 런타임의 `Task`
구현(`Task.spawn`/`Task.get`이 순차 의미를 지킨다는 것; `search-check`도 같은 컴파일러·런타임을 신뢰한다).

하지 않음: `checkFast = true ↔ checkS3 = true`의 동치(필요 없음; 직접 건전성). 커널 예제(`decide +kernel`)는 `Array.all`의
정초 재귀에서 멈춰 넣지 않았다. S0/S1 형식(`prop`, `noOut` 등 S1 노드는 `leaf`로 들어오지만 `s1` 형식 파일 자체는 받지 않음).

### 8.5 다음 단계

1. 물리의 배열 쌍둥이: `settledOn`/`cellSettled`/`dustTarget`을 이웃 표 위에서 계산하고 `arrWorldF` 위의 원래 정의와 같음을 증명
   (남은 시간의 39%).
2. 전파의 이웃 표(`neighbor`의 나눗셈 제거, 30%).
3. 드라이버(`fast_opt_s2.rs`)가 `s3-search-tree-bin/1`을 직접 쓰기(변환 0.71 s 제거).

## 10. 트랙 S6: 빠른 S5 검사기와 기본 Φ NAND2 2x4x3 = 9 (SAT 없음)

9.3절에서 NAND 예산 8 트리는 Rust에서 닫혔지만 JSON 3.56 GB라 Lean으로 검사하지 못했다. S6은 (1) S5 트리를 위한 빠른
검사기, (2) 드라이버가 바로 쓰는 전위(pre-order) 이진 형식, (3) 그 둘로 예산 8 트리의 Lean 검사를 더했다. SAT는 어디에도
쓰지 않았다(탐색은 `fast_opt_s2.rs`, 검사는 컴파일된 Lean 검사기, 증인은 커널 `decide`).

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/SearchCheckFastS5.lean` | 배열 쌍둥이 잎, 바이트 해석기 `chkB`, `checkFastS5`, `checkFastS5_sound`, `phiOpt_default_of_checkFastS5(_bin)`, 9블록 증인, `nand9_phiOpt_default` |
| `formal/RedstoneFormal/SearchTreeFormat.lean` | `parseBinS5`: `.s5b` 머리(상자, 입력 수, 출력 마스크, 예산, 오프셋)만 읽음 |
| `formal/SearchFastCheck.lean` | `search-check-fast`가 `.s5b`를 `checkFastS5`로 보냄 |
| `src/.../spec_search/s5_bin.rs` | `s5-search-tree-bin/1` 쓰기(문법은 머리 주석) |
| `src/.../spec_search/fast_opt_s2.rs` | 힌트를 문자열 대신 자료(`Hint`)로 보관, `S6_LOOK_SEM`, 시험 `fast_opt_s6_small`, `fast_opt_s6_nand`(무시됨) |
| `src/.../spec_search/s3_sem.rs` | `hints_bin`, `exact_hint_bin`(JSON 판은 이것으로 만듦) |

### 10.1 검사기: 트리를 만들지 않는다 (증명함)

`chkB`는 바이트 배열을 그 자리에서 해석한다. 위치 `p`에서 태그와 필드를 `vget`/`vnext`로 읽고, `fix`(8) 뒤에는 자식이,
`split`(11: 칸 번호, 마스크, 건너뛸 바이트 수) 뒤에는 `yes` 자식이 오며 `no` 자식은 그만큼 뒤에서 시작한다. `ref`(9)는
`i < lim`일 때만 받는다. 보조정리는 바이트 위치 표로 주어지고, 각 보조정리는 칸 마스크 `size`개 뒤에 트리가 온다.

```lean
theorem chkB_sound (hE : EnvOk E I b) (hreal : Realizes I w) (hx : DustExact w) (hb : blocks w I.box.cells ≤ b) :
    ∀ fuel par p a, chkB E fuel par p a = true → ExtA I.box a.toList w → a.size = I.box.size → False
theorem checkFastS5_sound (h : checkFastS5 I b bs offs root threads par = true) : NoExactLayoutWithin I b
theorem phiOpt_default_of_checkFastS5 (fl) (h : checkFastS5 (ttInst bx n masks) b bs offs root t p = true)
    (hw : phiWitOk Mode.formula cfg bx n masks (b + 1) cells = true) : PhiOpt Mode.formula cfg fl bx n masks (b + 1)
```

건전성은 **임의의 바이트 배열과 임의의 오프셋 표**에 대해 성립한다. 증명은 바이트가 무엇을 말하는지 묻지 않고, 받아들인
노드마다 그 이유(잎 정리, 분할의 두 쪽, 앞선 보조정리)만 쓴다. 그래서 트리 읽기는 신뢰 기반이 아니다. 신뢰 기반에 남는 것은
머리에서 읽는 인스턴스와 예산(`parseBinS5`, exe가 출력함), 그리고 S3 빠른 검사기와 같은 컴파일러·런타임(`Task`)이다.
JSON → `T3` 읽기(`search-check-fast`의 S3 경로)보다 신뢰 기반이 작다. 순환하는 오프셋은 깊이 연료(`treeFuel = 4096`)가
떨어지면 거부된다. 병렬화는 8절과 같다(보조정리 `parAll`, 뿌리 분할 `par` 단계까지 `Task`).

잎은 S3–S5 함수의 배열 쌍둥이다(모두 등식으로 증명함).

| 잎(태그) | 쌍둥이 | 등식 |
|---|---|---|
| budget 2, levers 3, noOut 4, noTorch 6 | `countA`(`forcedA`, `allowA`) | `countA_eq`, `allowA_eq` (`checkL`로 내림) |
| dead 5, bound 0 | `propagateA`, `checkL` 그대로 | `propagateA_eq` |
| quota 1 | `quotaA` | `quotaA_eq` |
| sem 12 | `semA` | `semA_eq` |
| comp 13 | `compA`(`closedOkF`, `swCountF`, `kindsKF`, 출력 의존 수 미리 계산, `worldRefutedF`) | `compA_eq` = `compOk … (arrDom …)` |
| reach 14 | `reachOk`를 `arrDom` 위에서 그대로 | (같은 함수) |
| xsem 15 | `xsemA`(`detOkA`, `xStateOkF`) | `xsemA_eq` |
| xcomp 16 | `xcompA` | `xcompA_eq` |
| xdrv 17 | `xdrvOk`를 `arrDom` 위에서 그대로(칸은 상자 번호 → `posOf`) | (같은 함수) |

reach(55만)와 xdrv(4만)는 이미 `arrDom`으로 상수 시간 조회를 하므로 따로 쌍둥이를 만들지 않았다(측정상 병목 아님).

`maskFn_eq`/`binInst_eq`(증명함): exe가 머리로 만드는 인스턴스 `⟨bx, n, masks.map (maskFn n)⟩`는 `ttInst bx n masks`와 같다.
그래서 `phiOpt_default_of_checkFastS5_bin`의 가정은 exe가 실제로 돌린 계산 그대로다.

### 10.2 이진 형식 `s5-search-tree-bin/1`

```text
file   := "S5TB" 1 sx sy sz n #outs out* budget #lemmas lemOff* rootOff body
body   := (mask^size tree)* tree
tree   := 0 fuel | 1 fuel | 2 | 3 | 4 | 5 | 6 out x y | 8 tree | 9 i | 11 cell mask skip tree tree
        | 12 hints | 13 cells hints | 14 | 15 j hint | 16 cells j hint
        | 17 lever #walks (#c c*)* end at
hint   := litMask #levels level*        hints := #h hint*
```

모든 수는 LEB128, 칸은 상자 번호. 드라이버의 노드 배열은 자식이 부모보다 앞서므로 한 번의 선형 통과로 부분 트리 바이트 크기를
계산하고(`sizes`), 스택으로 전위 순서를 쓴다. JSON을 거치지 않는다. 힌트는 이제 문자열이 아니라 자료로 보관한다(JSON 작성기도
그것으로 쓴다).

### 10.3 측정 (Apple M 계열 16코어, release, 공유 CPU 잠금 아래, 측정함)

**작은 트리** (`fast_opt_s6_small`, 모두 VERIFIED): A 등급(인버터, NOR 두 개, OR, AND; 모두 2노드, 17바이트), OR2 1x3x2 예산 3,
NAND2 2x4x3 예산 7(`Exact`, `QuotaExact` 둘 다): 1,766,390 노드 / 62,941 보조정리, **10.5 MB, 검사 0.48–0.49 s(12 스레드)**.
같은 트리를 9.3절의 JSON 검사기로는 구문 분석 1.0 s + 검사 268.7 s였다(약 550배).

**NAND2 2x4x3 예산 8** (기본 Φ 최적 9를 닫는 예산, `Exact`, lookahead, 12 스레드 탐색):

| 설정 | 노드 | 보조정리 | `.s5b` | 탐색 | 쓰기 | Lean 검사(12 스레드) | 최대 RSS(검사) |
|---|---|---|---|---|---|---|---|
| `lemma_min` 64 (9.3과 같은 트리) | 75,664,051 | 1,981,698 | 484 MB | 64.3 s | 2.0 s | **VERIFIED 30.4 s** | 3.10 GB |
| `lemma_min` 16 | 79,052,836 | 5,370,483 | 621 MB | 66.2 s | – | VERIFIED 38.2 s | – |
| `lemma_min` 256 | 74,298,132 | 615,779 | 426 MB | 67.3 s | – | VERIFIED 31.9 s | – |
| `lemma_min` 256 + `S6_LOOK_SEM=1` | **69,326,549** | 568,270 | **404 MB** | 79.2 s | 1.8 s | **VERIFIED 31.6 s** (벽시계 32.5 s, user 292 s) | 1.16 GB |

(JSON이었다면 3.56 GB. 탐색 프로세스 최대 RSS 7.4 GB.)

**트리 줄이기에서 배운 것 (측정함).**

- **보조정리 공유는 하나도 적중하지 않는다.** 모든 설정에서 `refs` = 보조정리 수, 분할 수 31,341,544가 `lemma_min`과 무관했다.
  즉 각 보조정리는 자기가 만들어진 자리에서 한 번만 인용된다(2절 "보조정리가 한 트리 안에서 되풀이되지 않는다"와 같은 현상).
  보조정리는 병렬 검사의 단위일 뿐이고, 작을수록 칸 마스크(24개) 비용만 늘어난다. 그래서 `lemma_min` 256이 64보다 작고(426 vs 484 MB)
  검사 시간은 비슷했다(31.9 vs 30.4 s). 16은 크기·시간 모두 나빴다.
- **의미 잎까지 보는 lookahead** (`S6_LOOK_SEM=1`: 분할 후보의 자식이 닫히는지 볼 때 sem/comp sim/xsem/xcomp까지 시도):
  노드 −6.7%(분할 31.3M → 28.8M, budget 4.50M → 2.61M, sem 0.67M → 1.78M), 탐색 +18%. 기본값은 바꾸지 않았다(환경 변수).
- 거울 `mref`는 `DustExact`의 거울 불변이 증명되지 않아 쓰지 못했다(9.2). 할당량 잎은 이미 들어 있다(`Exact`는 9.3과 같다).

변형 시험(측정함, `lemma_min` 64 파일): 머리 예산 8 → 9 **REJECTED**(1.0 s), 출력 마스크 NAND → OR **REJECTED**(0.9 s),
끝에서 40바이트 앞 한 비트 뒤집기 **REJECTED**, 가운데 한 비트(0x04) 뒤집기 VERIFIED(뒤집힌 바이트가 결과를 바꾸지 않는 자리:
건전성은 어느 바이트열에 대해서나 성립하므로 이 판정도 참인 증명이다).

### 10.4 기본 Φ NAND2 2x4x3 = 9

- **증인 (증명함, 커널)**: `nand9Cells`는 라이브러리 AND(`and_243`)에서 출력 토치를 빼고 그 토치가 뒤집던 고체 `(1,3,1)` 위에
  가루를 얹은 9블록 NAND다. `¬a` 토치는 고체 아래에서, `¬b` 토치는 리피터를 거쳐 같은 고체를 강전원하므로 가루 병합 없이 OR가 된다.
  `nand9_phiWit_default : phiWitOk Mode.formula cfgDefault nand8Box 2 [7] 9 nand9Cells = true` (`decide +kernel`, 2초 미만).
- **하계 (Lean 검사, SAT 없음)**: `search-check-fast`가 `s6-nand2-2x4x3-b8.s5b`를 VERIFIED(위 표). 이것은 컴파일된
  `checkFastS5 ⟨nand8Box, 2, [7].map (maskFn 2)⟩ 8 bs offs root 11 6 = true`의 실행이다.
- **결합 (증명함)**: `nand9_phiOpt_default (h : checkFastS5 ⟨nand8Box, 2, [7].map (maskFn 2)⟩ 8 bs offs root t p = true) (fl) :
  PhiOpt Mode.formula cfgDefault fl nand8Box 2 [7] 9`.

따라서 **기본 Φ NAND2 2x4x3의 최적 9는 SAT 없이 Lean으로 검사되었다**. 지위는 8절 S3 빠른 검사기와 같다: 커널 정리는
"검사기가 참을 내면 최적"이고, 그 가정은 컴파일된 검사기 실행(VERIFIED)이 채운다. 커널 안에서 4억 바이트를 평가하지는 않았다.

### 10.5 증명된 것과 아닌 것

| 주장 | 등급 |
|---|---|
| `checkFastS5_sound`, `chkB_sound`, `leafB_sound`, `lemmasB_refuted`, 쌍둥이 등식들, `binInst_eq`, `phiOpt_default_of_checkFastS5(_bin)`, `nand9_phiWit_default`, `nand9_phiOpt_default` | 증명함(`sorry`/`native_decide` 없음, `Audit.lean` "Track S6") |
| `.s5b` 예산 8 NAND 인증서가 받아들여짐 | 측정함(컴파일된 검사기 실행, VERIFIED) |
| 신뢰 기반 | `.s5b` 머리 읽기(`parseBinS5`), Lean 컴파일러·런타임(`Task.spawn`/`Task.get`의 순차 의미) |
| Φ(`PhiSol`)가 rsdsl Φ를 충실히 옮겼다 | 가정(`docs/certified_optimum_library.md` 9.6, 바뀌지 않음) |
| `DustExact` 클래스가 기본 Φ 해 집합과 같다 | 주장하지 않음(9.1; 건전성과 무관) |

### 10.6 라이브러리 항목으로 넣지 않은 이유 (논증)

L2 라이브러리(`tools/fast_opt_l2/library`, 저장소에 넣음)는 항목당 트리를 JSON으로 담고 `opt-check`가 `checkS3` 계열로
검사한다. 이 인증서는 404–484 MB(gzip 전에도 저장소에 넣기에 너무 큼)이고 `opt-check`는 `s5` 트리를 모르며, 키 형식은 물리
트리 항목을 위한 것이다. 넣으려면 (1) 인증서를 저장소 밖(재생성)으로 두고 해시만 기록하는 항목 종류, (2) `opt-check`에
`checkFastS5` 경로를 더해야 한다. 이 트랙에서는 하지 않았다. 재생성은 다음으로 한다(탐색 약 65–80 s, 검사 약 30 s).

```sh
S6_KEEP=1 S3_LEMMA_MIN=256 S6_LOOK_SEM=1 cargo test --release --lib fast_opt_s6_nand -- --ignored --nocapture
formal/.lake/build/bin/search-check-fast -t 12 target/search-trees/s6-nand2-2x4x3-b8.s5b
```

이 실행(`lemma_min` 256 + `S6_LOOK_SEM=1`)의 파일은 404,240,108 바이트, SHA-256 `751b4f46c0c487d3…dc3615`이다. 재생성한 파일이
바이트 단위로 같은지는 확인하지 않았다(검사는 어느 파일이든 다시 돌리면 된다).

### 10.7 다음 단계

1. 실제 공유: 정확 일치 대신 포함(`subL`) 기반 조회. 정확 일치 적중이 0이므로 줄일 여지는 여기에 있다.
2. `DustExact`의 x 거울 불변을 증명해 S5에서도 `mref`를 되살리기.
3. 라이브러리의 "외부 인증서" 항목 종류(10.6).
