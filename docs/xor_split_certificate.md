# 빠른 최적성 트랙 L0: XOR2 2x6x4 분할 증명의 LRAT 인증서

2026-12-06. `docs/fast_optimal_roadmap.md` 2절의 L0이다. N3(`docs/fast_optimal_class_cnf.md`)와
N4(`docs/fast_optimal_xor_closed.md`)는 기본 Φ XOR2 2x6x4의 최적을 20으로 닫았다. 그러나 예산 19의
반박을 이루는 UNSAT 답 약 7.5천 개는 모두 CaDiCaL을 믿었다. 이번에는 그 답을 하나하나 LRAT 인증서로
내보내고, Lean 배포판의 검증된 검사기(`Std.Tactic.BVDecide.LRAT.check`, `lake exe lrat-check`)로 검사했다.
조각을 합치는 논리는 Lean 정리로 적었다.

**결과는 부분적이다.** 잎 7,518개 가운데 7,401개가 `VERIFIED`, 117개는 인증하지 않았다. 그래서
**예산 19의 반박은 아직 Lean으로 끝까지 검사되지 않았다.** 상위 세션의 요청으로 13:53에 실행을 멈췄다.
이미 알려진 결과를 SAT로 다시 풀어 인증하는 일은 1초 목표에 기여하지 않기 때문이다.

용어는 `docs/certified_optimum_library.md`와 같다. **증명됨**은 Lean 커널이 검사했고 `Audit.lean`이
공리를 고정한 것이다. **검사됨**은 `lake exe lrat-check`가 `VERIFIED`를 낸 것이다. **가정**은 명시적으로
믿는 것이다. **측정**은 실행에서 본 값이다.

## 요약

| 항목 | 결과 | 등급 |
|---|---|---|
| ① 덮기: 네트워크 CNF ∧ 최소 큐브 7,288개의 차단 절이 UNSAT | `VERIFIED`(45,729절, LRAT 32 MB, 검사 1.1 s) | 검사됨 |
| ② 위치 분할: (y, z) 24그룹이 후보 240개를 서로소로 덮음 | `decide +kernel` | 증명됨 |
| ③ 잎 7,518개(큐브 7,278 + 큐브 10 × 그룹 24) | **7,401개 `VERIFIED`, 실패 0, 117개 미인증** | 검사됨(부분) |
| ④ 결합 `budget_refuted_of_split`, `optimal_of_split` | 빌드됨, `sorry`·`native_decide` 없음, Audit 가드 15개 | 증명됨 |
| 미인증 117개 | 무거운 큐브(N3에서 120 s 미결 44개 중 나누지 않은 34개)의 24개, 위치 그룹 작업 93개(큐브 141의 2, 145의 19, 146·163·192의 각 24) | 인증 안 함 |
| 걸린 시간 | solve 85,223 s + 변환 6,661 s + Lean 검사 8,479 s(CPU 합), 벽시계 약 3시간 20분(10:32–13:53, 16스레드, 배치 사이 10분 공백) | 측정 |
| 크기(합계, 모두 삭제) | FRAT 898 GB, LRAT 280 GB, CNF 25 GB. 최대 잎: FRAT 21.3 GB, LRAT 9.9 GB, 검사 227 s | 측정 |
| 남은 117개 추정 | CPU 약 55,000 s(N3/N4 시간 × 추적 배율 1.6), 무거운 작업 7개 동시로 약 2–2.5시간 | 추정 |

**그래서 지금 말할 수 있는 것.** 덮기와 분할, 결합 논리는 Lean이 검사했다. 나누지 않은 큐브 7,278개 중 7,254개는 잎 인증이
끝났다(무거운 34개 중 10개 포함). 나눈 큐브 10개 중 5개(10, 11, 47, 95, 96)는 24그룹이 모두 인증됐다.
남은 29개 큐브(무거운 24개, 나눈 큐브 141·145·146·163·192)는 여전히 CaDiCaL을 믿는다.
`budget_refuted_of_split`의 가설 `LeavesChecked`가 이 29개 큐브에서 채워지지 않았으므로, 기본 Φ XOR2 = 20은
**Lean 인증 최적이 아니다.** 근거는 N4와 같은 "측정 + 논증 + 가정"이다.

## 1. 증명의 구조

"상자 2x6x4, 자유 핀, 기본 Φ에서 XOR2를 19블록 이하로 배치할 수 없다"는 네 조각으로 이루어진다.

| 조각 | 내용 | 근거 |
|---|---|---|
| ① 덮기 | 클래스 네트워크 CNF(예산 19) ∧ 큐브마다 `∨_{x∈M} ¬N_x`가 UNSAT. 비용 19 이하인 네트워크는 모두 최소 큐브 7,288개 중 하나에 들어간다 | LRAT 1개 **검사됨**. CNF 모양에서 "모든 모델이 어떤 큐브에 든다"로 가는 단계는 **증명됨**(`cube_of_cover`) |
| ② 위치 분할 | 입력 `a`의 기본 스위치 후보 240개(48칸 × 부착 5)를 (y, z)로 묶은 24그룹(각 10개)이 후보를 서로소로 덮는다 | `decide +kernel`로 **증명됨**(`yz_groups_cover`, `yz_groups_disjoint`, `yz_groups_sub`). Lean의 후보 목록은 `encode::default_input_sites`를 옮겨 적은 것(전사는 **가정**, Rust 단위 테스트 `l0_site_groups_partition_default_sites`가 같은 수를 확인) |
| ③ 잎 | 큐브 7,278개 각각, 그리고 N4가 나눈 큐브 10개 × 24그룹 240개, 모두 7,518개의 배치 CNF(`max_blocks = 19`, `class_cnf`, 큐브 단위 절, 위치 제한)가 UNSAT | 7,401개 **검사됨**, 117개 미인증(아래 3절) |
| ④ 결합 | ①–③과 아래 가정에서 "19 이하 배치 없음", 20블록 증인과 합치면 "20이 최적" | 정리는 **증명됨**(`budget_refuted_of_split`, `budget_refuted_of_split_mirror`, `optimal_of_split`). ③이 부분이라 이번 인스턴스에는 아직 적용되지 않음 |

### 1.1 Lean (`formal/RedstoneFormal/XorSplit.lean`)

1부(덮기):

- `blockClause c`: 양의 큐브 c의 차단 절. `coverCnf net cubes = net ++ 차단 절들`.
- `coverCnf_eval`: `coverCnf`의 값 = `net`의 값 ∧ 모든 큐브에 거짓 원자가 있음.
- `cube_of_cover`: `LRAT.check p (coverCnf net cubes) = true`이면 `net`의 모든 모델은 어떤 큐브에 든다.
  `LRAT.check_sound`만 쓴다.

2부(결합, 추상):

- `SplitData`: 네트워크 CNF, 큐브 목록, 후보 위치, 그룹, 큐브별 "나눴는가", 잎 CNF.
- `jobs`: 나누지 않은 큐브는 `(c, none)` 하나, 나눈 큐브는 그룹마다 `(c, some g)`. 하니스의 작업 목록과 같은 모양이다.
- `LeavesChecked`: 모든 작업의 잎 CNF에 검사를 통과한 LRAT가 있다.
- 가정 세 개를 정의로 드러냈다.
  - `ProjectionFaithful`: 19 이하 배치는 사영하면 네트워크 CNF의 모델이 된다. N2 4.2절의 사영 **논증**이고,
    추상 부분은 `ClassCnf.lean`이 증명했다.
  - `LeafFaithful`: 19 이하 배치가 사영으로 큐브 c에 들고 스위치가 그룹 g에 있으면 그 잎 CNF의 모델을 준다.
    잎마다의 `BudgetFaithful`이다(rsdsl grounding, 클래스 층, 큐브 단위 절, `split_input_sites`, lazy 절).
  - `SitesFaithful`: 입력 `a`의 스위치는 기본 후보 중 하나에 있다.
- `budget_refuted_of_split`: 덮기 인증서, `Covers sites groups`, `LeavesChecked`, 위 세 가정 ⇒ 모든 해의 비용 > b.
- `LeaderClosed`(가정): 전체 해 집합의 배치마다 거울 lex-leader 쪽에 비용이 같거나 작은 배치가 있다.
  x거울은 S0에서 증명됐지만(`Mirror.settled_mirror_iff`) y·xy 거울과 Φ의 닫힘은 측정뿐이다.
- `budget_refuted_of_split_mirror`, `optimal_of_split`: 거울 가정을 더해 전체 해 집합에서 반박하고,
  비용 ≤ b + 1인 증인이 있으면 그것이 최적(`OptCert.IsOptimal`).

3부(위치 분할, 구체):

- `defaultInputSites W L H`: `encode::default_input_sites`의 전사(순서까지 같음). `yzGroups`: `fast_opt_l0.rs`의
  `site_groups`와 같은 (y, z) 키 순서.
- `xor_sites_length`(240), `xor_groups_length`(24), `xor_sites_once`(각 후보가 정확히 한 그룹에 듦)는
  `decide +kernel`이다. 커널 평가만 쓰고 `native_decide`는 쓰지 않는다. 공리도 없다.
- `yz_groups_cover`(`Covers`), `yz_groups_disjoint`, `yz_groups_sub`는 그 Boolean 사실에서 나온다.

`sorry`, `native_decide`는 없다. `Audit.lean` 끝에 15개의 공리 가드를 덧붙였다. 결합 정리는
`[propext, Classical.choice, Quot.sound]`만 쓴다.

**Lean과 인증서 파일의 연결.** 결합 정리는 `LRAT.check`가 참이라는 것을 가설로 받는다. 그 가설을 채우는 것은
`lake exe lrat-check`의 실행이고, 커널 평가가 아니다. A 등급과 같은 처지다(`certified_optimum_library.md` 1.3절).
7,519개 파일을 Lean 항으로 옮기는 것은 하지 않았다. `SplitData`의 `cubes`·`leaf`가 실제로 쓰인 DIMACS와 같다는 것도
신뢰다(Rust 기록기 + DIMACS 파서).

## 2. 구현 (`exact/fast_opt_l0.rs`, 테스트 전용)

- `fast_opt_l0_cover`: `network_cubes(Minimal)`을 k = 19에서 열거한다(결정적, N3과 같은 7,288개). 목록을
  `target/l0/cubes19.txt`에 쓴다. 그다음 같은 `encode_network`(순위 단계 `k − n = 17`, 단위 절 `¬total[17]`)를
  FRAT 추적·절 기록 solver 하나에 넣고, 큐브마다 차단 절을 더해 푼다. FRAT → LRAT 변환은 `frat.rs`, 검사는 `lean_lrat_check`다.
  큐브 노드 → DIMACS 변수 대응도 `cover19.nodes`에 남긴다.
- `fast_opt_l0_leaves`: 큐브 파일을 읽고 `L0_HARD_FILE`(N4의 미결 10개, `XOR_CUBE_UNKNOWN` 줄)을 집합으로
  맞춰 큐브 번호를 찾는다. 찾은 번호는 10, 11, 47, 95, 96, 141, 145, 146, 163, 192다. 작업은 7,278 + 240 = 7,518개다.
  - 작업마다 `refute_budget(config, 19, …)`(기존 FRAT→LRAT 경로) → `lake exe lrat-check` → `shasum -a 256`(CNF, LRAT)
    → 파일 삭제 → 목록 파일 `target/l0/leaves19.txt`에 한 줄을 덧붙인다.
  - 다시 시작하면 `VERIFIED` 줄이 있는 작업을 건너뛴다.
  - FRAT은 solve 1초에 약 12 MB씩 자란다(측정). 디스크(여유 약 45 GB)를 지키려고 둘을 두었다.
    - "무거운" 작업(N3에서 120 s 안에 안 끝난 44개 큐브 + 위치 그룹 240개)은 동시에 `L0_HEAVY_THREADS`개까지만 돈다.
    - 여유 공간이 `L0_MIN_FREE_GB` 아래이면 새 작업을 시작하지 않는다.
  - `L0_BATCH_SECONDS`가 지나면 새 작업을 받지 않는다. 그래서 CPU 잠금을 배치 사이에 놓을 수 있다.
- `l0_site_groups_partition_default_sites`(기본 실행): Rust 쪽에서 240개, 24그룹, 그룹당 10개, 서로소, 합집합 = 전체를 확인한다.
- `tools/fast_opt_l0/summarize.py`: 목록 파일을 집계한다.

잎 CNF는 `Encoding::build`가 만든다. 거울 lex-leader 절, 증명된 가지치기, 클래스 층, 큐브 단위 절, 위치 제한이
모두 이 CNF에 들어간다. 그래서 N3/N4의 `place` 탐색과 같은 문제다. 다른 점은 solver가 하나라는 것과
FRAT 추적이다.

## 3. 측정

모두 CPU 잠금 안, 16스레드. 다른 세션의 측정이 겹쳐 load average는 4–72였다.

### 3.1 덮기 (`fast_opt_l0_cover`, 10:31)

| 열거 | 큐브 | 변수 | 네트워크 절 | 전체 절 | solve | 변환 | FRAT | CNF | LRAT | LRAT 단계 | 힌트 | Lean 파싱 / 검사 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10.1 s | 7,288 | 4,575 | 38,440 | 45,729 | 3.9 s | 0.42 s | 66 MB | 1.2 MB | 32 MB | 145,124 | 3.86 M | 208 ms / 517 ms |

큐브 수는 N3(7,288)와 같다. N4의 미결 10개도 모두 이 목록에 있다(집합 비교, 번호 10, 11, 47, 95, 96, 141, 145, 146, 163, 192).
N3의 120 s 미결 44개도 모두 들어 있다.

### 3.2 잎 (`fast_opt_l0_leaves`)

먼저 표본 16개(16스레드, 10:30)를 쟀다. 모두 `VERIFIED`였다. solve는 1.9–16.9 s, 변환은 solve의 약 7%,
Lean 검사는 약 6%였다. FRAT은 solve 1초에 약 12 MB씩 자랐고, LRAT는 FRAT의 3–40%였다. 이 표본으로
"쉬운 큐브는 디스크가 문제없고, 무거운 작업은 동시 개수를 묶어야 한다"고 판단했다. 그다음 전체를 배치로 돌렸다.

| 배치 | 시각 | 끝낸 작업 | 비고 |
|---|---|---|---|
| 1 | 10:32–11:19 | 3,061 | 무거운 작업 4개 동시 |
| 2 | 11:29–12:25 | 4,247 | 가벼운 작업 전부 끝남, 무거운 작업 5–6개 동시 |
| 3 | 12:35–13:18 | 50 | 무거운 작업만, 7개 동시 |
| 4 | 13:28–13:53 | 43 | 9개 동시, 중단 |

| 묶음 | VERIFIED | solve 합 | 중앙값 | 변환 합 | Lean 검사 합 | 최대 검사 | FRAT 합 | LRAT 합 | 최대 LRAT |
|---|---|---|---|---|---|---|---|---|---|
| 가벼운 작업(N3에서 120 s 안에 끝난 큐브) | 7,244 / 7,244 | 41,594 s | 3.4 s | 3,354 s | 3,222 s | 35 s | 445 GB | 90 GB | 979 MB |
| 무거운 작업(큐브 34 + 그룹 240) | 157 / 274 | 43,629 s | 250 s | 3,306 s | 5,257 s | 227 s | 453 GB | 190 GB | 9.9 GB |
| 합 | 7,401 / 7,518 | 85,223 s | 3.5 s | 6,661 s | 8,479 s | | 898 GB | 280 GB | |

관찰(측정):

- **실패는 없었다.** `FAILED`, `OPEN`, `ERROR` 줄이 하나도 없다. 모든 잎이 lazy 절 없이 SAT 호출 한 번으로
  반박됐다(`calls=1`, `lazy_clauses=0`). `elim=0` 재시도도 없었다.
- 잎 CNF는 변수 24,231개, 절 179,099–179,103개다(클래스 층과 큐브 단위 절 포함).
  큐브 하나의 인증서 묶음(CNF + LRAT)은 중앙값 약 10 MB다.
- **FRAT 추적은 solve를 느리게 한다.** 큐브 10의 24그룹은 solve 합 6,047 s였다. N4에서는 같은 작업이 3,804 s였다(1.6배).
  가장 무거운 잎(큐브 7, 나누지 않음)은 solve 2,524 s, FRAT 18 GB, LRAT 6.3 GB, 검사 140 s였다.
- Lean 검사는 solve의 약 10%다. 그러나 무거운 잎에서는 12%로 오르고, LRAT 10 GB에 227 s가 걸린다.
- 병목은 디스크다. FRAT은 지우기 전까지 잎마다 수 GB에서 21 GB를 차지한다. 여유 공간은 40–90 GB였다.
  그래서 무거운 작업은 4–9개만 동시에 돌렸다. 가벼운 작업은 약 1시간 반에 끝났다.
- 인증까지 합친 비용(CPU 약 28시간 + 남은 약 15시간)은 N3/N4의 원래 반박(약 33 CPU시간)보다 크다.
  인증서 크기 합(1.2 TB, 대부분 FRAT)은 저장할 수 없는 규모다. 그래서 검사 직후 지우고 해시만 남겼다.

### 3.3 남은 117개

| 큐브 | 작업 | 인증 |
|---|---|---|
| 무거운 큐브 34개 중 155, 183, 200, 266, 269, 291, 311, 322, 332, 334, 393, 396, 447, 476, 532, 638, 725, 794, 833, 844, 1020, 1417, 1640, 1801 | 각 1 | 안 됨(24개) |
| 나눈 큐브 141 | 24 | 22개 됨, 2개 안 됨 |
| 나눈 큐브 145 | 24 | 5개 됨, 19개 안 됨 |
| 나눈 큐브 146, 163, 192 | 각 24 | 안 됨(72개) |

N3에서 이 무거운 큐브 24개는 각각 120–1,800 s 걸렸다. N4의 그룹 작업은 78–918 s였다. 추적 배율 1.6을 곱하면
CPU 약 55,000 s로 추정한다. 무거운 작업 7개 동시로 약 2–2.5시간이다(**추정**). 하니스는 목록 파일에서
이어서 돌 수 있다(5절 명령을 다시 실행).

## 4. Trusted base

| 구성 요소 | 상태 |
|---|---|
| Lean 커널 + 표준 공리 | 신뢰. `Audit.lean`이 `XorSplit` 정리 15개의 공리 목록을 고정 |
| `LRAT.check`의 건전성 | **증명됨**(Lean 배포판 `check_sound`) |
| 컴파일된 `lrat-check` 실행, DIMACS 파서, LRAT 텍스트 파서 | 신뢰(A 등급과 같음) |
| 덮기 CNF = `coverCnf net cubes`, 잎 CNF = 하니스가 쓴 파일 | 신뢰(Rust 기록기) |
| 덮기 → "모든 네트워크 모델이 큐브에 든다" | **증명됨**(`cube_of_cover`) |
| 위치 분할 | **증명됨**(`decide +kernel`). Lean 목록이 Rust 함수와 같다는 전사는 신뢰 |
| 조각 결합 | **증명됨**(`budget_refuted_of_split*`, `optimal_of_split`) |
| 클래스 사영(`ProjectionFaithful`) | **가정**(N2 4.2 논증, 추상 부분은 `ClassCnf.lean` 증명) |
| 잎 인코딩(`LeafFaithful` = 잎별 `BudgetFaithful`) | **가정** |
| 스위치가 기본 후보에 있음(`SitesFaithful`) | **가정**(인코딩 규약) |
| 거울 y·xy(`LeaderClosed`) | **가정**(x 거울만 S0 증명) |
| Φ ↔ 물리 | 이 트랙 밖 |
| CaDiCaL, FRAT→LRAT 변환기, 하니스의 큐브 열거 | **불필요**. 덮기가 큐브 목록 자체를 검사한다 |

117개 잎을 마저 인증하면, N3/N4와 비교해 "CaDiCaL의 UNSAT 7.5천 번"과 "큐브 열거의 완전성"이 신뢰에서 빠진다. 그때 남는 것은 인코딩 가정이다. 지금은 덮기와 7,401개 잎만 빠졌고, 29개 큐브의 UNSAT은 여전히 CaDiCaL을 믿는다.

## 5. 재현

```bash
cargo test --release --lib l0_site_groups_partition_default_sites
cd formal && ~/.elan/bin/lake build && ~/.elan/bin/lake exe site-export && cd ..
bin=$(ls -t target/release/deps/redstone_compiler-* | grep -v '\.d$' | head -1)
$bin transform::place_and_route::local_placer::exact::fast_opt_l0::fast_opt_l0_cover --exact --ignored --nocapture
# N4의 미결 10개(XOR_CUBE_UNKNOWN 줄)와 N3에서 120 s 미결 44개를 target/l0/에 둔다(아래 6절의 목록).
# CPU 잠금 안에서, 다시 실행하면 이어서 돈다:
L0_HARD_FILE=target/l0/hard19_10.txt L0_HEAVY_FILE=target/l0/heavy19_44.txt L0_THREADS=16 \
  L0_HEAVY_THREADS=4 L0_SECONDS=4000 L0_BATCH_SECONDS=2400 \
  $bin transform::place_and_route::local_placer::exact::fast_opt_l0::fast_opt_l0_leaves --exact --ignored --nocapture
python3 tools/fast_opt_l0/summarize.py target/l0/leaves19.txt
```

## 6. 인증서 위치와 해시

인증서 파일은 커밋하지 않았다(합계는 3절). 목록 파일에 작업마다 CNF·LRAT의 SHA-256, 기본 CNF 리터럴 해시
(`base_hash`), 크기, 시간, Lean 출력이 있다. 잎 파일은 검사 직후 지웠다. 다시 만들려면 5절을 돌리면 된다.
CaDiCaL은 결정적이다(시드 1, 옵션 고정). 같은 바이너리라면 같은 LRAT가 나올 것으로 기대하지만, 이것은 확인하지 않았다.

| 파일 | 내용 | SHA-256 |
|---|---|---|
| `target/l0/cubes19.txt` | 최소 큐브 7,288개(번호 + 노드 목록) | `c03ec70f1a7f471da21addbe0e95183a504143efc75aa8d853b86a9308510238` |
| `target/l0/cover19.cnf` | 덮기 CNF(남겨 둠, 1.2 MB) | `98b963b7b797e43353277700a4edd3919cbd4f9a6cb3f24b385800494b347d90` |
| `target/l0/cover19.lrat` | 덮기 LRAT(남겨 둠, 32 MB) | `1c22f39dd3e87cc473b12844163c8e9d9c629adabbde020bf7a7d7e6d2222f97` |
| `target/l0/leaves19.txt` | 잎 목록 7,401줄(작업마다 CNF·LRAT 해시) | `83e75034145da3d24e5e6db4f9725bf26e7953ec6d825688e567856ad7e8d12d` |
| `target/l0/hard19_10.txt` | N4의 나눈 큐브 10개 | `a58302b71fe133ee09a3466c1098258fc3d89b87afdf1eb66beea3b91b64d1b0` |
| `target/l0/heavy19_44.txt` | N3의 120 s 미결 44개 | `bcc359068aa7c110c60ee7d0ca530a0d00808327db471bba1469d8c73ee58287` |

파일은 작업 트리 `.claude/worktrees/fastopt-l0-split-cert-69ebe1/target/l0/`에 있다. 덮기 CNF/LRAT를 뺀 나머지는
세션 공유 노트 폴더 `l0-manifest/`에도 복사했다. 저장소에는 넣지 않았다.

## 7. 판정과 다음

- **인증은 된다.** 형식(덮기 + 분할 + 잎)과 경로(FRAT→LRAT→Lean)는 실패 없이 돌았다. 남은 것은 계산량뿐이다.
- **값은 1초 목표와 무관하다.** 이미 닫힌 최적을 다시 풀어 인증하는 데 원래 반박보다 많은 CPU를 쓴다.
  최적 증명을 빠르게 하지 않는다. 그래서 트랙을 여기서 멈췄다.
- 다시 한다면 디스크가 먼저다. CaDiCaL의 이진 FRAT, 또는 solve 중에 LRAT로 바로 옮기는 스트리밍 변환이 있어야
  무거운 잎을 16개 동시에 돌릴 수 있다(**미검증**).
- 라이브러리(L1)에 넣으려면 인증서를 해시로만 남기는 L3 규약이 필요하다. 이번 목록 파일이 그 형식의 첫 예다.
