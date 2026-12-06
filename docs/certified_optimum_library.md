# 검사 가능한 최적성 인증서와 인증된 최적 라이브러리 (fast-opt 트랙 T5)

목표는 Exact placer가 받은 입력의 최적을 1초 안에 내는 것이다. 이 트랙은 두 방향으로 접근한다.

1. **최적성 주장을 검사할 수 있게 한다.** 지금까지 "최적"은 CaDiCaL이 "비용 ≤ opt−1은 UNSAT"이라고
   답한 것을 그대로 믿었다(`formal_layers_plan.md` 3.1절의 "solver 정확성 complete"가 미착수였다).
   이제 그 UNSAT 답을 LRAT 증명으로 내보낸다. 판정은 Lean 배포판에 들어 있는 검증된 LRAT 검사기가 다시 한다.
2. **탐색을 오프라인으로 옮긴다.** 정규화한 키(넷리스트·상자·핀·Φ 모드)로 최적 배치와 인증서를 저장한다.
   실행 시에는 키를 찾고, 배치를 디코딩하고, 물리 검증을 하고, 인증서를 검사한다. 못 찾으면 탐색으로 돌아간다.

용어: **증명됨**은 Lean 커널이 검사했고 `Audit.lean`이 공리를 고정한 것이다. **가정**은 명시적으로
믿는 것이다. **측정**은 실험으로 본 것이다. **미검증**은 근거가 없는 것이다.

## 요약

| 항목 | 결과 | 등급 |
|---|---|---|
| A 등급 6개(인버터 1x3x2, NOR 1x4x2·2x5x3, OR·AND·NAND 2x4x3)의 "max_blocks = opt−1 UNSAT" | LRAT로 변환해 Lean `LRAT.check`가 전부 `VERIFIED` | 측정(검사 통과) |
| 병합 Φ(`lazy_dust_merge`)의 AND 9·NAND 8 | 같은 경로로 `VERIFIED` | 측정 |
| LRAT 검사기의 건전성 | `Std.Tactic.BVDecide.LRAT.check_sound` | 증명됨(Lean 배포판) |
| 인증서 → "Φ 배치는 b블록 이하가 없다" | `OptCert.no_layout_within_budget`, `optimal_of_certificate` | 증명됨. 단 CNF ↔ Φ 대응은 가정(`BudgetFaithful`) |
| 정규화(입력 이름 바꾸기, 상자 안 x 거울)가 **물리** 최적을 보존 | `OptCert.phys_budget_relabel`, `phys_budget_mirror`, 합성 `keySym` | 증명됨 |
| 정규화가 **Φ** 최적을 보존 | 라이브러리 조회 때마다 질의 자신의 Φ로 다시 풀어 확인 | 가정 + 사례별 측정 |
| 라이브러리 조회 시간(Lean 재검사 없음, A 등급 + 이름 바뀐 질의 + 거울 핀) | 1.5–8.3 ms, 전부 hit | 측정 |
| 라이브러리 조회 시간(Lean LRAT + cert-check 재검사 포함) | 작은 인스턴스 0.03–0.12 s, AND/NAND 약 2 s | 측정 |
| construct/compact가 보내는 창 호출 | 거의 전부 고정 칸·주어진 신호가 있어 키 밖(아래 5절) | 측정 |
| **L2:** 탐색 트리 항목(SAT 없음) → 물리 최적 | `Search.Lib.treeEntry3_sound`, `ttQuery3_sound`(이름 바꾼 질의) | 증명됨 |
| **L2b:** 트리 항목 + Φ 증인 검사 → Φ 최적(기본·병합, `Reach15` 가설 없이 예산 ≤ 15) | `Search.LibPhi.phiOptL_of_treeEntry`, `phiQueryOk3_sound`, 아래 방향 `realizes_of_phiAdm` | 증명됨(9절). `PhiSol`이 rsdsl Φ의 충실한 전사라는 것은 가정 |
| **L2b:** 라이브러리 18개 항목이 모두 `Φ-optimal` | OR 3x5x3 두 항목은 내부 레버 증인을 경계 레버 증인으로 교체 | 측정(`opt-check`) |
| **L2b:** 기본 Φ NAND 8블록 배치는 기본 Φ 해가 아니다 | `nand8_not_default_phi` | 증명됨 |
| **L2:** 라이브러리 18개 항목(A 등급 5개 × 기본·병합 Φ + 병합 NAND, 더 큰 상자 7개) | `opt-check` 전부 `VERIFIED`, Lean 안 검사 0–18 ms | 측정 |
| **L2:** 조회(hit) + Lean `opt-check` | 20–65 ms, Lean만의 경로(키 + 색인 + `opt-check`) 19–55 ms | 측정 |

## 1. UNSAT 인증서

### 1.1 경로

`exact/certify.rs`의 `ExactLocalPlacer::refute_budget(config, budget, dir, stem, limit)`:

1. `max_blocks = budget`으로 `Encoding::build`를 한다(탐색과 같은 rsdsl 모델·grounding).
2. CaDiCaL 하나에 FRAT 추적(`SatSolver::trace_frat`, `frat=1`, 선행 절 id 포함)과 절 기록
   (`SatSolver::record_clauses`, 새로 추가)을 켠다. 기본 CNF를 넣고 푼다.
3. SAT가 나오면 탐색과 같은 lazy 절(`acyclic::refine`, `gate_cycles::refine`)을 더하고 다시 푼다.
   더할 절이 없는 SAT이면 반박이 아니다(`None`).
4. UNSAT이면 기록한 절 전부(기본 + lazy)를 DIMACS로 쓴다. FRAT은 `frat::frat_to_lrat`가 LRAT로 바꾼다.
   - FRAT의 `o` 줄은 **우리 CNF**의 절에 리터럴 집합으로 대응시킨다. 검사기가 받는 CNF는 solver가
     아니라 Rust가 넣은 절이다. 대응하지 않는 `o`가 있으면 변환은 실패한다.
   - id는 검사기 규약에 맞춘다. 입력 절 i는 i+1, 남긴 유도 절은 n+1부터 차례로 붙인다.
   - 빈 절에서 거꾸로 따라가 필요한 유도 절만 남긴다(트리밍). 삭제 줄은 쓰지 않는다.
   - RAT 단계(음수 힌트)는 거부한다. CaDiCaL은 이 모델에서 RAT를 내지 않았다.
5. `lake exe lrat-check FILE.cnf FILE.lrat`(`formal/LratCheck.lean`)이 판정한다.

변환이 틀리면 검사기가 거부할 뿐이다. 받아들이면 그 CNF는 만족 불가능하다. 그래서 변환기는
trusted base에 들어가지 않는다.

**발견한 문제(측정).** 병합 Φ의 AND처럼 lazy 절을 더하며 여러 번 푸는 경우, CaDiCaL은 변수 제거(BVE)
뒤 복원한 절을 리터럴이 줄어든 채 `o`(원래 절)로 다시 알린다. 예: 입력 절 `[4, 5, 2065]`가
`o [5, 2065]`로 나온다. 이런 절은 유도 근거가 없어 LRAT로 옮길 수 없다. `refute_budget`은 이 실패를
만나면 `elim=0`으로 다시 푼다(`BudgetRefutation::no_elim`). 같은 절을 리터럴 그대로 다시 알리는
경우는 원래 입력 절 id를 인용한다. 입력 절은 지우지 않으므로 건전하다.

### 1.2 Lean 쪽

검사기는 새로 쓰지 않았다. Lean 4 툴체인(v4.36.0)의 `Std.Tactic.BVDecide.LRAT.check`를 쓴다.
`bv_decide`가 쓰는 검사기이고, 건전성 정리 `LRAT.check_sound : check proof cnf → cnf.Unsat`은
배포판 안에서 커널이 검사한 정리다.

`formal/RedstoneFormal/OptCertificate.lean` 1부:

- `cnf_unsat_of_check`: 검사 통과 → CNF에 모델이 없다(`check_sound` 그대로).
- `BudgetFaithful S cost b cnf`: "S의 배치 중 비용 ≤ b인 것은 모두 CNF의 모델을 준다". **가정**이다.
- `no_layout_within_budget`: `BudgetFaithful`과 검사 통과 → S의 모든 배치는 비용 > b.
- `optimal_of_certificate`: 여기에 비용 ≤ b+1인 배치 하나를 더하면 그 배치가 최적(`IsOptimal`).

`lake exe lrat-check`는 DIMACS를 `CNF Nat`으로 읽고(변수 v → 원자 v−1, 검사기의 LRAT 절 변환과 같은
규약), `LRAT.loadLRATProof`로 증명을 읽어 `LRAT.check`를 돌린다. 출력은 `VERIFIED`/`FAILED`이고 종료
코드는 0/1이다. 손으로 만든 음성 대조도 확인했다. 틀린 힌트와 만족 가능한 CNF는 둘 다 `FAILED`였다.

### 1.3 Trusted base

| 구성 요소 | 상태 |
|---|---|
| Lean 커널 + 표준 공리 | 신뢰. `Audit.lean`이 `OptCertificate` 정리 13개의 공리 목록을 고정 |
| `LRAT.check`의 건전성 | 증명됨(Lean 배포판 `check_sound`) |
| 컴파일된 검사기 실행 | 신뢰. 정리는 정의에 대한 것이고, `lake exe`는 Lean 컴파일러가 그 정의를 충실히 실행한다고 믿는다(`cert-check`와 같은 처지). 커널 평가(`decide`)로는 AND의 16만 단계를 돌릴 수 없다 |
| `LratCheck.lean`의 DIMACS 파서, 배포판 LRAT 텍스트 파서 | 신뢰 |
| Rust가 쓴 DIMACS = solver에 넣은 절 | 신뢰. `SatSolver`의 `add_stream`/`add_clause` 두 곳에서 기록한다(극성 치환이 없을 때만) |
| **CNF ↔ Φ 대응** (`BudgetFaithful`) | **가정, 증명 안 됨.** rsdsl grounding(`dsl.rs`), CNF 변환(`cnf.rs`), 블록 수 상한(`max_blocks`)의 카디널리티 인코딩, native 절, lazy 절(`acyclic`, `gate_cycles`)이 Φ의 해를 자르지 않는다는 것 |
| Φ ↔ 물리 | 이 트랙 밖. `formal_layers_plan.md` 3.3절의 조건 (1)–(3)이 그대로 남는다 |
| CaDiCaL, FRAT→LRAT 변환기 | **불필요.** 결과만 검사한다 |

즉 3.3절의 조건 (4) "SAT solver의 UNSAT 답을 믿는다"가 "Rust가 쓴 CNF가 Φ를 충실히 옮겼다고 믿는다"로
바뀐다. solver 버그(잘못된 UNSAT)는 이제 잡힌다. 인코딩 버그는 잡히지 않는다.

### 1.4 측정: A 등급

하니스: `exact/fast_opt_library.rs`의 `fast_opt_library_certify`(`#[ignore]`). 먼저 workers=8
`optimize`로 opt를 얻고, `refute_budget(opt−1)`을 solver 하나로 돈다. 잠금 안, 2026-12-06 01:31–01:33,
load average 11–16(다른 트랙 측정이 겹침). 상자는 기본 자유 핀이다.

| 인스턴스 | opt | 변수 | 입력 절 | lazy 절 | 반박 solve | 변환 | FRAT | LRAT | LRAT 단계 | 힌트 | Lean 파싱 | Lean 검사 | Lean wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NOT 1x3x2 | 3 | 674 | 4,199 | 0 | 1.9 ms | 1.7 ms | 196 KB | 3.3 KB | 42 | 615 | 1 ms | 1 ms | 5 ms |
| NOR 1x4x2 | 4 | 1,476 | 7,900 | 0 | 5.9 ms | 3.6 ms | 432 KB | 33 KB | 312 | 6,330 | 3 ms | 0 ms | 8 ms |
| NOR 2x5x3 | 4 | 8,210 | 59,306 | 0 | 173 ms | 47 ms | 5.7 MB | 1.9 MB | 2,475 | 327 k | 32 ms | 32 ms | 69 ms |
| OR 2x4x3 | 4 | 6,360 | 44,956 | 0 | 120 ms | 31 ms | 4.0 MB | 1.3 MB | 1,812 | 231 k | 24 ms | 22 ms | 50 ms |
| AND 2x4x3 | 9 | 6,455 | 45,136 | 0 | 8.45 s | 1.07 s | 144 MB | 88 MB | 166,836 | 12.4 M | 481 ms | 1,537 ms | 2.04 s |
| NAND 2x4x3 | 9 | 6,455 | 45,136 | 0 | 8.23 s | 1.01 s | 148 MB | 86 MB | 163,727 | 12.2 M | 466 ms | 1,425 ms | 1.91 s |
| AND 2x4x3 병합 | 9 | 8,207 | 35,452 | 1,792 | 19.6 s (41회, elim=0) | 2.7 s | 367 MB | 174 MB | 189,656 | 27.7 M | 938 ms | 3,026 ms | 4.0 s |
| NAND 2x4x3 병합 | 8 | 7,430 | 35,420 | 0 | 7.48 s | 0.94 s | 136 MB | 81 MB | 149,241 | 11.7 M | 441 ms | 1,316 ms | 1.78 s |

관찰(측정):

- 기본 Φ의 A 등급은 lazy 절 없이 기본 CNF 하나로 반박된다. 그래서 인증서의 CNF는 rsdsl 모델을
  다시 인코딩하면 그대로 나온다.
- 트리밍 후 남는 단계는 FRAT 유도 절의 33–56%다. 인용된 입력 절은 AND에서 45,136개 중 20,255개다.
- Lean 검사는 solve보다 4–5배 빠르다. AND·NAND는 검사만으로 1.4–1.5 s여서 1초 목표에는 못 미친다.
- 반박 solve는 solver 하나에 FRAT 기록까지 하므로 workers=8 탐색(AND 3.4 s, NAND 5.0 s)보다 느리다.
  라이브러리에서는 오프라인 비용이다.

## 2. 정규화한 키

`exact/library.rs`의 `canonical_key(placer, config)`:

- **적용 조건.** config에서 workers, seed, time_limit, optimize, solution_progress, model_params,
  input_sites, output_sites, 라이브러리 필드를 기본값으로 되돌린 Debug 문자열이 `ExactPlacerConfig::new(dim)`과
  같아야 한다. 그리고 넷리스트가 조합 회로여야 한다(`state` 비어 있음). 그 밖의 설정(고정 칸, 주어진 신호,
  rank_levels, dominance 같은 튜닝 플래그)이 하나라도 다르면 키가 없다. 그런 호출은 탐색으로 간다.
- **Φ 모드.** `model_params`의 Debug 문자열과 `exact_placer.rsdsl` 원문의 해시. 모델이 바뀌면 모든 키가 바뀐다.
- **함수·넷리스트.** 입력 6개 이하는 모든 입력 순열 σ를 시도한다. σ마다 다음을 계산한다.
  - 각 넷의 구조 해시. 입력은 정규 번호, NOR/OR은 자식 해시를 정렬해 섞는다.
  - 모든 넷 해시의 정렬한 다중집합. 공유와 중복이 구분된다.
  - 출력별 (구조 해시, 진리표). 출력 이름은 버리고 이 쌍으로 정렬한다.

  진리표만 보지 않는 이유가 있다. Φ는 넷리스트의 어휘(중간 함수)에 의존하므로 같은 함수라도
  넷리스트가 다르면 최적이 다를 수 있다.
- **핀.** 자유 핀이면 `free`이고 거울을 쓰지 않는다. 자유 핀 상자는 거울 대칭이다. 고정 핀이면 σ로 바꾼
  입력 번호와 출력 순서로 사이트를 적는다. 상자 안 x 거울(`x ↦ W−1−x`, 동·서 교환)을 적용한 것과
  적용하지 않은 것 중 작은 문자열을 고른다.
- 키는 이 성분을 이은 문자열이다. 모든 (σ, 거울) 가운데 사전순 최소를 고르고 그 σ와 거울 여부를 함께
  돌려준다.

단위 테스트(`fast_opt_library.rs`, 기본 실행):

- `library_key_normalises_input_names`: `~(a|b)`와 `~(y|x)`가 같은 키다. `a&~b`, `b&~a`, `q&~p`도 같은
  키다. AND와 OR, 다른 상자, 병합 Φ는 다른 키다. `rank_levels`를 바꾸면 키가 없다.
- `library_key_normalises_mirrored_pins`: 고정 핀과 그 거울상이 같은 키를 갖고, 거울 여부는 반대다.
- `library_inverter_round_trip`: 아래 4절 참조.

y 거울과 xy 회전은 정규화하지 않는다. Lean 물리에는 x 거울과 평행이동의 불변성만 증명되어 있다
(`Domain/Dominance.lean`). y 거울은 같은 방법으로 증명할 수 있어 보이지만 하지 않았다(미검증).
회전은 상자 치수를 바꾸므로 키 공간을 거의 절반으로 줄일 수 있다. 하지만 리피터·토치 방향 규칙의
회전 불변성이 Lean에 없다.

## 3. Lean: 정규화가 최적을 보존한다

`OptCertificate.lean` 2부(추상):

- `SymEquiv S T cost`: 두 인스턴스의 배치 사이를 양방향으로 잇는 사상 쌍. 각 사상은 해를 해로 보내고
  비용을 보존한다. `refl`, `symm`, `trans`(정규화 합성)가 있다.
- `SymEquiv.budget_iff`: 모든 k에 대해 "비용 ≤ k인 해가 있다"가 두 인스턴스에서 같다. 그래서 최적값이 같다.
- `SymEquiv.optimal_transport`, `bound_transport`: 최적해와 하한이 옮겨 간다.
- `lookup_sound`: 정규 인스턴스 K에 대해 저장된 배치 w(비용 ≤ b+1, K의 해)와 검사를 통과한 b의 반박이
  있다고 하자. CNF는 K에 충실하다고 가정한다. 그러면 S ≅ K인 질의 S에서 `e.bwd w`가 최적이다.

3부(물리 상자 인스턴스, S0 의미론):

- `PhysInstance`: 상자 `W×L×H`, 입력 경우별 레버 값 `enc`, 출력 읽기 `obs`, 함수 `f`.
  `Sol I w` = 상자 밖이 공기이고 `ImplementsAll w enc obs f`. Φ, 어휘, Boolean 가루는 쓰지 않는다.
- `boxCost c W L H w`: 상자 칸마다 가중치 `c`를 더한 값. `MirrorBlind c`(방향 무시)이면 거울 불변이다.
  비공기 블록 수 `nonAir`가 그 예다(`nonAir_mirrorBlind`).
- `boxCost_mirror`: 거울은 비용을 보존한다. `rsum_reflect`(역순 합)로 증명했다. 표준 라이브러리만 써서
  Mathlib 없이 손으로 했다.
- `implementsAll_mirrorBox`: 상자 거울 = `Mirror.mw`(x ↦ −x) ∘ `translate`(−(W−1), 0, 0)(`mirrorWorld_eq`).
  그래서 기존 `Mirror.implementsAll_mirror`와 `implementsAll_translate`를 합성해 얻는다.
- `sol_mirror`, `mirrorSym`: 상자 거울은 `SymEquiv`다(역사상도 거울, `mirrorInst_mirrorInst`).
- `relabelSym`: 입력 경우를 π로 바꾸는 것(오른쪽 역 σ)도 `SymEquiv`다. 세계는 그대로다(`implementsAll_relabel`).
- `phys_budget_mirror`, `phys_budget_relabel`, `keySym`(바꾸기 후 거울): **물리 최적은 키 정규화에 불변**이다.

`sorry`와 `native_decide`는 없다. 표준 공리만 쓴다(`Audit.lean` 끝의 13개 가드).

증명하지 않은 것:

- Φ가 이 사상들에 닫혀 있다는 것. `lookup_sound`는 Φ의 해 집합 사이의 `SymEquiv`를 가설로 받는다.
  T3(`docs/exact_dominance.md`)가 작은 상자에서 x 거울 닫힘을 측정했다. 1x4x3 NOR의 거울상 2개는
  예외였다(Rust 전이 검사가 거울 대칭이 아니다). 라이브러리는 이 가정을 조회마다 부분적으로 확인한다.
  옮긴 배치를 **질의 자신의 Φ**로 모든 칸을 고정해 다시 푼다. 실패하면 탐색으로 돌아간다. 이것으로
  "옮긴 배치가 질의의 Φ 해다"(fwd_mem)는 사례마다 확인된다. "질의 Φ에 더 싼 해가 없다"(bwd_mem 쪽)는
  여전히 가정이다.
- 출력 읽기 `obs`가 출력 칸 하나의 값이라는 구체화. `PhysInstance`는 `obs`를 임의 함수로 둔다.
  거울은 `stComp st (mbox W)`로 옮긴다.

## 4. 라이브러리

### 4.1 형식

디렉터리 하나다. `index.json`(형식 `redstone-compiler.exact-library.v1`)과 항목마다 `<hash>.lrat`,
`<hash>.lazy`가 있다. 항목 필드는 다음과 같다.

- `key`, `cost`
- `cells`: 정규 좌표의 비공기 칸과 종류
- `switches`: 레버마다 정규 입력 번호. 고정 칸의 레버만으로는 어느 입력인지 정할 수 없어서 따로 둔다.
- `certificate`: `budget`, `base_hash`(빌더 인스턴스의 기본 CNF 리터럴 스트림 FNV-1a), `lazy`, `lrat`
- `builder`: 반박이 실제로 다룬 인스턴스. 넷리스트, 상자, 핀, model_params

CNF는 저장하지 않는다. 검사할 때 빌더 인스턴스를 **현재 코드로 다시 인코딩**하고 `base_hash`와 비교한다.
그 뒤 저장한 lazy 절을 덧붙인다. 그래서 인증서가 지금의 Φ 인코딩과 묶인다. 모델이나 grounding이 바뀌면
해시가 달라 검사가 실패하고, 조회는 탐색으로 돌아간다.

빌드: `library::add_entry(placer, config, dir, limit)`는 `optimize` 탐색, `refute_budget(cost−1)`,
항목 추가 순서로 한다.

### 4.2 조회 경로 (`ExactTuning::library`, 기본 끔)

`optimize = true`이고 `tuning.library = Some(dir)`이면 `place`가 가장 먼저 `library::lookup`을 부른다.

1. 키를 계산한다. 키가 없으면 탐색한다.
2. 프로세스 캐시의 색인에서 찾는다. 없으면 miss로 탐색한다.
3. 저장 칸을 질의 좌표로 옮긴다(거울이면 x 반전). 레버는 정규 입력 번호 → σ⁻¹ → 질의 입력 이름의
   `input_sites`로 넣는다. 나머지 칸은 공기까지 전부 `fixed_cells`로 고정한다.
4. 질의 자신의 설정으로 `place`(workers=1, optimize 끔)를 한다. 평소 디코딩, lazy 절, 시뮬레이터
   검증(`verify_candidate`)을 모두 거친다. 실패하거나 블록 수가 다르면 탐색한다.
5. `tuning.library_lean = Some(formal/)`이면 두 가지를 더 한다. 하나라도 실패하면 탐색한다.
   - 빌더 CNF를 다시 인코딩하고 lazy 절을 붙여 `lrat-check`를 돌린다.
   - 디코딩한 세계의 모든 입력 행을 `cert-check` 인증서(JSON)로 써서 Lean `settledOn`으로 판정한다.
6. `stats.optimal = true`, `cost = lower_bound = 항목 비용`, `stats.library_hit = Some(key)`로 돌려준다.

이렇게 하면 hit가 돌려주는 배치는 질의 인스턴스에 대해 평소 경로로 검증된 배치다. 라이브러리가
더하는 것은 "최적" 주장뿐이고, 그 근거는 인증서와 위 가정이다.

### 4.3 측정: 조회 시간

하니스: `fast_opt_library_build`(A 등급 6개, `PINNED=1`이면 고정 핀 NOR 2x5x3 하나 추가)와
`fast_opt_library_lookup`(`LEAN=1`). 조회는 workers=1, 색인 캐시를 한 번 데운 뒤 잰다. 고정 핀 NOR는 자유
최적의 핀 자리를 고정한 것이고, 그 거울상(`nor2_pinned_mirror`)은 라이브러리에 따로 넣지 않았다.
잠금 안, 2026-12-06 02:11, load 5–10.

| 질의 | 기준 탐색(workers=8, 1.4절) | hit, Lean 없음 | 그중 키 | 그중 고정 재풀이 | hit, Lean 재검사 | 그중 `lrat-check` | 그중 `cert-check` |
|---|---|---|---|---|---|---|---|
| NOT 1x3x2 | 6.9 ms | 1.49 ms | 0.36 ms | 1.13 ms | 26.9 ms | 7.2 ms | 18.2 ms |
| NOR 1x4x2 | 11.9 ms | 2.97 ms | 0.71 ms | 2.26 ms | 33.1 ms | 11.7 ms | 18.2 ms |
| NOR 2x5x3 | 110 ms | 7.66 ms | 0.70 ms | 6.95 ms | 121 ms | 93.6 ms | 19.2 ms |
| OR 2x4x3 | 106 ms | 6.41 ms | 0.71 ms | 5.71 ms | 93.1 ms | 67.9 ms | 18.4 ms |
| AND 2x4x3 | 3.37 s | 6.61 ms | 0.71 ms | 5.90 ms | 2.01 s | 1.98 s | 19.4 ms |
| NAND 2x4x3 | 4.97 s | 6.71 ms | 0.70 ms | 6.00 ms | 1.96 s | 1.93 s | 19.7 ms |
| `~(q\|p)` 2x5x3 (이름 바뀐 NOR) | — | 7.63 ms | | | 119 ms | | |
| `y&x` 2x4x3 | — | 6.62 ms | | | 2.00 s | | |
| `~(s&r)` 2x4x3 | — | 6.71 ms | | | 1.96 s | | |
| NOR 2x5x3 고정 핀 | — | 8.33 ms | 1.41 ms | 6.92 ms | 57.5 ms | 30.7 ms | 18.2 ms |
| 같은 핀의 거울상 | — | 8.34 ms | 1.40 ms | 6.94 ms | 57.9 ms | 31.1 ms | 18.2 ms |

모든 질의가 hit였다. `stats.optimal = true`이고 비용은 기준 탐색의 최적과 같았다. 이름을 바꾼 질의와
거울 핀 질의도 같은 항목을 썼다. 거울 질의의 고정 재풀이가 통과했다는 것은 옮긴 배치가 그 질의의 Φ
해라는 뜻이다(측정).

- **Lean 없는 hit는 모든 A 등급에서 1–9 ms**다. 1초 목표의 100분의 1 이하다. 대부분은 칸을 고정한
  재풀이(인코딩 + 단위 전파 + 시뮬레이터)에 든다.
- **Lean 재검사를 넣으면** 작은 인스턴스는 0.03–0.12 s다. AND/NAND는 LRAT 88 MB 때문에 약 2 s다.
  `lrat-check` 시간에는 빌더 CNF 재인코딩(약 6 ms)과 파일 쓰기가 들어 있다.
- `cert-check`는 세계 크기와 무관하게 약 18 ms다. 대부분 프로세스 시작 비용이다.

Lean 재검사를 빌드 시점에만 하는 운용(실행 시 Lean 없음)에서 추가로 믿는 것은 "라이브러리 파일이 검사
뒤 바뀌지 않았다"이다. 재인코딩 해시 비교는 실행 시에도 할 수 있다(`Entry::write_cnf`). 하지만 지금
Lean 없는 경로는 그것도 건너뛴다.

## 5. 키 공간과 오프라인 비용 추정

`EXACT_LIBRARY_CENSUS=<파일>`을 켜면 `place` 호출마다 한 줄을 남긴다. 줄에는 라이브러리 키 대상인지
(`plain`/`window`), 전체 인스턴스 해시, 크기가 들어간다. 전체 인스턴스 해시는 workers·seed·제한을 뺀
config 전체와 넷리스트로 만든다. 정확 일치 캐시가 쓸 키다.

| 실행 | `place` 호출 | plain | window | 서로 다른 인스턴스 | 고정 칸 있음 | 주어진 신호 있음 |
|---|---|---|---|---|---|---|
| `compaction_shrinks_a_loose_nor_and_keeps_it_verified` (NOR 2x6x4, workers 4) | 18 | 1 | 17 | 15 | 17 | — |
| 전가산기 construct + compact (`diagnose_full_adder_construct_and_compact`, step 20 s, compact 150 s; 2x18x10 → 2x14x6, 163 → 107 블록) | 150 | 0 | 150 | 150 | 148 | 147 |

측정 2026-12-06 02:04–02:08, 잠금 안, load 7–15.

해석:

- **construct/compact 창은 라이브러리 키 밖이다(측정).** 창 호출은 거의 다 고정 칸(창 밖 배치)과 주어진
  신호를 가진다. 정규 키는 "상자·핀·Φ만 다른 독립 셀"을 가정하므로 이런 호출에는 키가 없다.
- **정확 일치 캐시도 한 실행 안에서는 맞지 않는다.** 전가산기 실행의 150개 호출은 전부 서로 달랐다.
  창의 경계 조건(고정 칸 46개 같은 것)이 매번 다르기 때문이다. 실행 사이에도 같은 창이 반복된다는
  근거는 없다(미측정).
- 창 문제를 라이브러리로 풀려면 키가 "창 안 부분 문제 + 경계 요약"이어야 한다. T4
  (`frontier_dp_optimal.md`)의 `summary_exact`(폭 4 띠가 정확한 경계 요약)가 그 키의 의미론이다.
  하지만 그 띠의 경우 수가 상태 폭발의 원인이었다. 그래서 창 단위 라이브러리는 이 트랙 범위 밖이다.

**독립 셀 키 공간(추정).** 셀 라이브러리(`test/*.rcell` 33개)를 보면 입력 1개 5개, 2개 15개(래치 6개
포함), 3개 이상 13개다. 상자는 1x3x2부터 48x22x4까지다. Exact로 최적을 증명할 수 있는 것은 입력 2개
이하의 작은 상자뿐이다(XOR 2x6x4도 120 s 안에 못 닫는다, N2 트랙). 그 범위의 자유 핀 키 수는 다음과 같다.

- 넷리스트 클래스: 입력 1개는 NOT·버퍼 2개. 입력 2개는 `prepare_place`가 만드는 넷리스트 기준으로 대략 10개
  (16개 진리표 중 상수·사영을 빼고 입력 순열로 묶은 것. 넷리스트가 진리표보다 세분할 수 있다).
- 상자: W ≤ 3, L ≤ 6, H ≤ 4이면 72개(단, 첫 해가 없는 작은 상자는 Infeasible 항목이 된다).
- Φ 모드: 기본과 병합 2개.

그래서 약 12 × 72 × 2 ≈ 1,700개 키다. 오프라인 비용은 측정한 항목 빌드 시간(탐색 + 반박)이 쉬운 것
0.01–0.4 s, AND/NAND 2x4x3이 12–14 s다(4.3절). 큰 상자일수록 늘어나므로 수 시간 규모로 본다(미측정).
LRAT 저장은 AND급 항목 하나가 80–175 MB라 이 규모에서는 압축이나 이진 LRAT가 필요하다.
고정 핀은 경계 사이트 조합만큼 늘어난다(상자 2x5x3에서 입력 2개, 출력 1개만 해도 수천 가지).
그래서 고정 핀은 쓰이는 핀 배치만 그때그때 채우는 캐시가 맞다.

## 6. 실패와 한계

- **1초 목표.** 오프라인 라이브러리 hit는 1초 안에 들어간다(측정 4.3절). 하지만 조회 때 Lean으로 다시
  검사하면 AND·NAND가 약 2 s다(LRAT 86 MB 파싱 0.47 s, 검사 1.4 s). 검사를 빌드 시점으로 옮기면
  런타임 신뢰에 "라이브러리 파일이 빌드 때 검사한 것과 같다"가 더해진다.
- **증명 크기.** AND/NAND의 LRAT가 80–175 MB다. 압축하지 않았다. 텍스트 LRAT는 숫자가 대부분이어서
  이진 LRAT(배포판 파서가 읽는다)나 gzip으로 몇 배 줄일 수 있을 것이다(미측정).
- **CaDiCaL 복원 절.** 1.1절. `elim=0` 재시도로 우회했다. 병합 AND는 lazy 절 1,792개, 41회 solve가 필요했다.
- **Φ 닫힘은 가정이다.** 3절.
- **창 호출은 키 밖이다.** 5절.
- **XOR 같은 B 등급**은 반박 자체가 120 s 안에 끝나지 않는다(N2 트랙). 라이브러리는 그 반박을 오프라인으로
  옮길 뿐이고 반박을 쉽게 만들지는 않는다.

## 7. 재현

```sh
cd formal && ~/.elan/bin/lake build            # lrat-check, cert-check 포함
cargo test --release --lib local_placer::exact::fast_opt_library   # 단위 테스트 4개
ONLY=not,nor2,nor2_big,or2,and2,nand2 cargo test --release --lib fast_opt_library_certify -- --ignored --nocapture
MERGE=1 ONLY=and2,nand2 cargo test --release --lib fast_opt_library_certify -- --ignored --nocapture
PINNED=1 cargo test --release --lib fast_opt_library_build -- --ignored --nocapture
PINNED=1 LEAN=1 cargo test --release --lib fast_opt_library_lookup -- --ignored --nocapture
EXACT_LIBRARY_CENSUS=target/census.txt cargo test --release --lib <construct/compact 테스트>
```

인증서는 `target/fastopt-cert/`, 라이브러리는 `target/fastopt-library/`에 생긴다. 저장소에는 넣지 않았다.
`EXACT_CERT_OPTIONS=name=value,...`로 반박 solver에 CaDiCaL 옵션을 줄 수 있다.

## 8. 트랙 L2: 탐색 트리 인증서 (SAT 없음)

LRAT 항목은 CNF를 인증하므로 `BudgetFaithful`(CNF ↔ Φ)을 가정해야 하고, AND/NAND는 LRAT가 86 MB라
Lean 검사만 1.4 s다. L2는 두 번째 인증서 종류 **search-tree**를 더한다. 항목 하나는

- 정규 인스턴스: 상자, 입력 수 `n`, 출력마다 진리표 마스크(정규 입력 번호 기준),
- 최적 `c`,
- 증인 배치: 비공기 칸과 Lean `kindIdx` 종류의 목록,
- 예산 `c − 1`의 S2/S3 증명 트리(`docs/search_driver.md`, Rust 탐색 드라이버가 만든다. SAT 아님)

로 되어 있다. 두 반쪽 모두 물리 명세 `Search.Realizes`에 대한 것이어서 CNF도 Φ도 쓰지 않는다.

### 8.1 Lean (`formal/RedstoneFormal/TreeLibrary.lean`)

- `ttInst bx n masks`: 진리표 인스턴스. 출력 `x ↦ mask.testBit (x % 2^n)`(`search-check`의 `maskFn`과 같은 읽기).
  `ttInst_periodic`: 출력이 `x % 2^n`에만 의존한다(`Periodic`).
- `witWorld bx cells`: 증인 세계(목록에 없는 칸과 상자 밖은 공기).
- `witOk I b cells : Bool`: 증인 검사. 실행 가능한 계산만 쓴다.
  - `supportCheck`(비공기 칸) → `Support` → `Attached`, `DustOnSolid`, `RepeaterOnSolid`.
  - 검사기가 스스로 계산한 단계 함수 `stageOf`(feeds와 토치 받침 위의 최장 경로 반복, 신뢰 안 함)로
    `gateAcyclicCheck` → `GateAcyclic` → 모든 입력에 `Staged`(`staged_of_gateAcyclic`).
  - `blocks = b`, 스위치 수 = `n`.
  - 비트 사상 σ를 모두 시도(`tuples`)해서, 어떤 σ에서 출력마다 출력 종류 칸 하나가 모든 경우 `x < 2^n`에
    시뮬레이션 상태(`simulate`, S3와 같은 계산)를 `settledOn`으로 확인하고 `f x`를 보이면 통과.
- `witOk_sound : Periodic I → witOk I b cells = true → Realizes I (witWorld …) ∧ blocks … = b`.
  정착 상태 존재는 `settled_exists`(유한 + staged), "모든 정착 상태가 `f x`를 보인다"는 시뮬레이션 상태 하나와
  `settled_unique`(게이트·가루 일치, `obsAt_eq`)로 얻는다. `x ≥ 2^n`은 레버가 `n`보다 작은 비트만 읽으므로
  (`settled_congr_input`) `x % 2^n`으로 줄인다.
- `IsOpt I c`: `c`블록 실현 배치가 있고 모든 실현 배치가 `c`블록 이상. `isOpt_of`: `NoLayoutWithin I b` +
  `b+1`블록 실현 배치 → `IsOpt I (b+1)`.
- `treeEntryOk2/3`(= `checkS2/3` ∧ `witOk (b+1)`)과 `treeEntry2_sound`, `treeEntry3_sound`: **항목 통과 ⇒
  `IsOpt I (b+1)`이고 증인이 그것을 실현.**
- 키 정규화. 자유 핀 키는 입력 이름만 정규화한다(자유 핀 인스턴스는 상자 x 거울이 자기 자신으로 보낸다.
  `isOpt_mirror_witness`: 증인의 거울상도 최적 증인, `realizes_mirror` + `blocks_mirror`).
  - `relabelInst σ I`: `I`의 비트 `k` 자리에 입력 비트 `σ k`를 읽는다(`permIn`, `pack`, `testBit_permIn`).
  - `realizes_relabel`: 같은 세계가 relabel된 인스턴스를 실현한다(레버 비트를 `σ k`로 바꿈).
  - `PermOk n σ τ`(τ가 σ의 역), `relabel_relabel`, `isOpt_relabel`: 최적이 양방향으로 옮겨 간다.
  - `relabelMask`, `ttInst_relabel`: 진리표 인스턴스의 relabel은 다시 진리표 인스턴스.
  - `ttLookup_sound`, `ttQueryOk3`/`ttQuery3_sound`: "질의 마스크 = 정규 마스크를 σ로 읽은 것"을 계산으로
    확인하면 질의의 최적이 따라온다.
- 커널 예제: `inverter132_entry`(인버터 항목 전체를 `decide +kernel`로: 뿌리 `bound` 잎 + 증인),
  `inverter132_isOpt`, `relabel_andNot`(`a∧¬b`를 바꾸면 `b∧¬a`), `permOk_swap`.

`sorry`·`native_decide` 없음. `Audit.lean` 끝의 "Track L2" 절이 25개 정리의 공리를 고정한다
(`[propext, Classical.choice, Quot.sound]` 이하, 커널 예제는 `[propext, Quot.sound]`).

### 8.2 `lake exe opt-check` (`formal/OptCheck.lean`)

`redstone-compiler.opt-cert.v1` 파일을 판정한다.

- `"kind": "search-tree"`: `box`, `inputs`, `outputs`(마스크), `cost`, `witness`(`[x, y, z, kindIdx]`), `tree`(S2/S3 트리
  객체 그대로). S2 트리는 T3로 읽는다(`checkT3`가 S2 노드를 모두 처리). 판정은 `budget + 1 = cost ∧ treeEntryOk3`.
  `--query M --sigma S --tau T`를 주면 `ttQueryOk3`(이름 바꾼 질의)로 판정한다.
- `"kind": "lrat"`: `cnf`, `lrat` 경로. `lrat-check`와 같은 `LRAT.check`. DIMACS 파서는 `RedstoneFormal/Dimacs.lean`으로
  옮겨 `lrat-check`와 공유한다.

Rust `library::verify_entry`가 두 종류를 모두 검사하는 진입점이다(LRAT는 CNF를 다시 인코딩해 `lrat-check`,
트리는 파일 해시 확인 후 `opt-check`). 음성 대조(측정): 비용을 4로 올린 인버터, 토치 방향을 바꾼 증인,
틀린 질의 마스크(AND에 `4`)는 모두 `REJECTED`.

신뢰 기반: `OptCheck.lean`의 JSON → `Instance`/`T3` 변환(`SearchTreeCheck.lean`의 파서를 복사했다. 그 파일은 S4 소유라
손대지 않았다), 컴파일된 코드.

### 8.3 Rust

- `library::Certificate`: `Lrat { base_hash, lazy, lrat }`(기존) 또는 `SearchTree { file, hash, inputs, tables }`.
  `index.json`의 `certificate.kind`가 없으면 LRAT로 읽는다(기존 라이브러리 호환).
- `library::add_tree_entry(placer, config, dir, cells, levers, tree, regenerate)`: 자유 핀 키만. 탐색·SAT를 부르지 않는다.
  `canonical_tables`가 정규 진리표, `canonical_outputs`가 출력 순서를 준다.
- 조회: 칸을 고정한 재풀이(기존 4.2절 3–4단계, 질의 Φ 확인)를 그대로 하고, 트리 항목이면 돌려줄 배치의 칸이
  저장된 증인과 같은지, 인증서 파일 해시가 색인과 같은지 확인한다. `library_lean`이면 `opt-check`를
  `query_relabel`(질의 마스크, σ, τ)과 함께 돌린다. 트리 항목에는 `cert-check`가 필요 없다(`witOk`가 더 강하다).
- 하니스 `exact/fast_opt_l2.rs`: 증인은 고정 자료(이전 T5 빌드가 낸 배치, NAND는
  `fast_opt_lower_bound_nand8_probe`의 3x2x2 배치를 x·y 교환), 트리는 `fast_opt_s2::search`(`Leaves::Sem`, 미리보기 순서).
  Rust 쌍둥이 `s3_sem::World::refuted`로 증인을 먼저 거른다.

### 8.4 라이브러리 (`tools/fast_opt_l2/library`, 저장소에 넣음)

18개 항목, 19개 파일, 112 KB. 모든 트리는 뿌리의 `bound` 잎 하나다(`blockBoundSupp` = 최적).

| 인스턴스 | 상자 | Φ 모드 | 최적 | 트리 노드 | 탐색 | Lean 안 검사(`opt-check`) | `opt-check` 벽시계 |
|---|---|---|---|---|---|---|---|
| 인버터 | 1x3x2 | 기본, 병합 | 3 | 1 | < 0.01 ms | 0 ms | 18–19 ms |
| NOR2 | 1x4x2 | 기본, 병합 | 4 | 1 | < 0.01 ms | 1 ms | 19 ms |
| NOR2 | 2x5x3 | 기본, 병합 | 4 | 1 | < 0.01 ms | 1 ms | 19 ms |
| OR2 | 2x4x3, 3x5x3 | 기본, 병합 | 4 | 1 | < 0.01 ms | 0–1 ms | 19 ms |
| AND2 | 2x4x3, 3x5x3 | 기본, 병합 | 9 | 1 | 0.03–0.05 ms | 17–18 ms | 36 ms |
| NAND2 | 2x4x3, 2x5x3, 3x4x3, 3x5x3 | 병합 | 8 | 1 | 0.01 ms | 7–8 ms | 25–26 ms |

측정 2026-12-06 18:50, CPU 잠금 안, load average 15–17. 빌드 전체(18개, 키 + 트리 + 파일 쓰기)는 0.03 s.
검사 시간의 대부분은 증인 검사(AND는 게이트 6개 시뮬레이션과 단계 계산)이고, 벽시계의 약 18 ms는 프로세스 시작이다.
첫 실행만 실행 파일을 처음 읽느라 0.87 s였다.

**빠진 것: 기본 Φ의 NAND2(9).** 물리 최적은 8(병합 가루 OR)이라 물리 인증서로는 9를 증명할 수 없다. 이 키는 LRAT
항목으로 남는다(4절). 다른 11개 기본·병합 키와 더 큰 상자 7개는 트리 항목이다.

재생성: `cargo test --release --lib local_placer::exact::fast_opt_l2::fast_opt_l2_build -- --ignored --nocapture`
(각 파일의 `regenerate` 필드). 모델(`exact_placer.rsdsl`)이 바뀌면 키가 바뀐다. `library_l2_committed_is_current`(기본 실행)가
모든 키가 색인에 있고 파일 해시가 맞는지 확인하므로, 그때 실패하면 재생성한다.

### 8.5 측정: 조회 경로 (`fast_opt_l2_lookup`)

workers=1, 색인 캐시를 데운 뒤 한 번. 22개 질의(18개 키 + 이름 바꾼 인버터·NOR·AND·병합 NAND) 모두 hit,
`optimal = true`, 비용 = 항목 비용.

| 질의 | hit, Lean 없음 | 그중 키 | 그중 고정 재풀이 | hit + `opt-check` | 그중 `opt-check` | Lean만(키 + 색인 + `opt-check`) |
|---|---|---|---|---|---|---|
| 인버터 1x3x2 | 1.47 ms | 0.36 ms | 1.09 ms | 19.9 ms | 18.3 ms | 18.9 ms |
| NOR2 1x4x2 | 3.00 ms | 0.69 ms | 2.28 ms | 22.6 ms | 19.4 ms | 20.3 ms |
| NOR2 2x5x3 | 7.86 ms | 0.72 ms | 7.09 ms | 27.9 ms | 19.9 ms | 20.4 ms |
| OR2 2x4x3 | 6.75 ms | 0.72 ms | 5.99 ms | 25.5 ms | 18.8 ms | 19.8 ms |
| AND2 2x4x3 | 6.80 ms | 0.71 ms | 6.06 ms | 60.0 ms | 53.0 ms | 53.7 ms |
| NAND2 2x4x3 병합 | 6.75 ms | 0.71 ms | 6.01 ms | 39.4 ms | 32.4 ms | 32.8 ms |
| NAND2 3x5x3 병합 | 11.1 ms | 0.72 ms | 10.3 ms | 44.2 ms | 32.8 ms | 33.8 ms |
| AND2 3x5x3 | 11.4 ms | 0.71 ms | 10.6 ms | 64.9 ms | 53.6 ms | 54.2 ms |
| `y&x`(이름 바뀐 AND) | 6.87 ms | | | 62.4 ms | 55.2 ms | 55.2 ms |
| `~(s&r)` 병합 | 7.14 ms | | | 40.0 ms | 32.9 ms | 34.1 ms |

(병합 Φ 행과 나머지 상자는 같은 크기였다.) 이 측정의 `opt-check`는 질의 검사(`ttQueryOk3`)가 항목 검사를 한 번 더 했다.
그 뒤 한 번만 하도록 고쳤고, AND 질의 검사는 Lean 안 35 → 17–25 ms, 벽시계 약 50 ms였다(측정, 같은 부하).

- **Lean 검사를 포함한 hit 경로가 모든 항목에서 65 ms 이하**다. LRAT 경로(AND/NAND 약 2 s, 4.3절)보다 30배 이상 빠르다.
- Lean만의 경로는 SAT를 전혀 부르지 않는다. 키 계산, 색인 조회, `opt-check` 한 번이다.
- 전체 hit 경로의 고정 재풀이는 기존 4.2절 절차이고 placer를 부른다(모든 칸이 고정되어 단위 전파로 끝나는 CaDiCaL 호출).
  이것은 최적성 증명이 아니라 "저장 배치가 질의 자신의 Φ 해다"를 확인하는 단계다.

### 8.6 무엇이 증명되고 무엇이 가정인가

| 주장 | 등급 |
|---|---|
| `opt-check` 통과 ⇒ 정규 진리표 인스턴스의 물리 최적(`Realizes`, 자유 핀, 상자 안)이 `cost`이고 증인이 그것을 실현 | 증명됨(`treeEntry3_sound`). 신뢰: JSON 파서, 컴파일러 |
| 이름 바꾼 질의의 물리 최적이 같다 | 증명됨(`ttQuery3_sound`), 조회마다 `--query`로 계산 확인 |
| 돌려준 배치 = Lean이 검사한 증인 | 측정(조회 때 칸 목록 비교, Rust) |
| 돌려준 배치가 질의 Φ의 해 | 측정(조회 때 고정 재풀이). Lean Φ(`PhiSol`)에 대해서는 증명됨(9절 `phiWitOk_sound`) |
| Φ 최적 = 물리 최적, 즉 이 Φ 모드의 해가 모두 `Realizes`라서 Φ에 더 싼 해가 없다 | ~~가정~~ → **증명됨**(트랙 L2b, 9절: `realizes_of_phiAdm`, `phiOptL_of_treeEntry`). 남은 가정은 `PhiSol`의 전사 충실성 |
| 기본 Φ NAND의 9 | 이 경로로는 불가(물리 최적 8, 그 배치는 기본 Φ 해가 아님: `nand8_not_default_phi`). 필요한 것은 `NoExactLayoutWithin`의 트리(9.4절). LRAT 항목 |

LRAT 항목과 비교하면 `BudgetFaithful`(인코딩 충실성) 가정이 사라지고, 대신 "Φ 해 ⊆ 물리 실현" 가정이 남는다.
최적값 자체는 상자·핀·Φ와 무관한 물리 정리다.

### 8.7 남은 것

- 트리가 큰 항목이 아직 없다. NAND를 `QuotaSem`(정적 하한 없이, 2백만 노드, Lean 34 s)으로 넣으면 의미 증명이지만
  1초 안에 검사되지 않는다. B 등급(XOR2 등)은 S3 트리 자체가 아직 없다(`docs/search_driver.md` 7.4).
- 고정 핀 키, 창 키(로드맵의 원래 L2)는 `Search.Instance`가 핀을 표현하지 못해 트리 항목이 될 수 없다.
- 증인은 고정 자료다. SAT 없이 증인을 찾는 탐색(드라이버의 `Open` 결정 세계를 꺼내는 것)은 `fast_opt_s2.rs` 변경이 필요해 하지 않았다.
- `OptCheck.lean`이 `SearchTreeCheck.lean`의 파서를 복사했다. 파서를 라이브러리 모듈로 옮기면(S4 소유 파일) 중복이 없어진다.
- ~~Φ 해 ⇒ `Realizes`의 Lean 다리(8.6절 가정).~~ 트랙 L2b(9절)에서 증명했다.

## 9. 트랙 L2b: 탐색 트리 항목이 Φ 최적도 인증한다 (`formal/RedstoneFormal/TreeLibraryPhi.lean`)

8절의 항목은 **물리** 최적 `IsOpt I c`(`Search.Realizes`)를 증명한다. Exact placer가 최적화하는 것은 Φ다.
8.6절의 "Φ 최적 = 물리 최적"은 가정이었다. 이 절은 그것을 Lean으로 닫는다. Φ는 `Domain/PhiMirror.lean`의
Lean 전사 `PhiSol`이다(SAT를 쓰지 않는다).

### 9.1 진리표 인스턴스의 Φ 인스턴스와 두 인스턴스 개념의 차이

`ttPins bx n masks`: 클래스는 수다. 입력 비트 `k < n`이 클래스 `k`, 출력 `j`가 클래스 `n + j`(`ttOn`).
경우는 `Fin (2 ^ n)`(solver가 grounding하는 진리표 행), 핀은 자유 핀 `freePins`(레버는 상자 수평 경계의
아무 칸·아무 부착 방향, 출력은 상자 안 아무 칸).

두 인스턴스 개념이 다른 곳(방향 포함):

| 차이 | Φ (`ttPins` + `PhiSol`) | `Realizes` | 처리 |
|---|---|---|---|
| 레버 자리 | 수평 경계 칸만(`default_input_sites`) | 상자 안 아무 칸 | Φ가 좁다. 하한 방향에는 무해, 증인은 검사(`boundaryB`). 내부 레버 증인은 Φ 해가 아니다(`interior_lever_not_phi`, 증명됨) |
| 레버 수 | 입력 클래스마다 정확히 하나 | `n`개, 각각 `n`보다 작은 어떤 비트 | Φ가 좁다. 하한 방향에서 `lev k`로 레버 목록을 만든다 |
| 출력 칸 종류 | `PhiSol.output`은 "진리표를 가진 칸"만 요구 | 가루·리피터·토치(`OutCell`) | rsdsl `Observe`는 일반 출력(`driving`/`solid_output` 아님)에 가루·리피터·토치를 요구한다. `PhiSol`에 빠진 이 절을 `PhiObs`로 더했다 |
| `given` 칸 | `PhiSol`은 `J.given`을 제약하지 않음 | 없음 | 자유 인스턴스에는 `given`이 없다(인스턴스 자료). 하한의 가설 `∀ c, ¬ J.given c` |
| 진리표 | `ttOn`(전체 행) | 전체 행 | don't-care 행, `driving`·`solid_output` 출력은 두 쪽 모두 없음 |
| 경우 | `Fin (2 ^ n)` | 모든 `x : Nat` | 출력이 `x % 2 ^ n`에만 의존(`caseOf`, `Periodic`) |

`PhiAdm m cfg fl bx n masks κ`: `PhiSol` + `PhiObs` + `given` 없음 + `Reach15` + `PhiAcyclic`
(`fl.timing ∧ StageOn`이거나 `GateAcyclic`, 즉 `timing` 또는 `gate_cycle_check`). G1이 쓰는 가설 그대로다.
`PhiOpt`: `PhiAdm` 안의 최소 블록 수(`phiBlocks` = `PhiMirror.blocks`, solver의 `optimize` 비용).
`blocks_eq_phiBlocks`: 검색 쪽 `blocks`와 같은 수(증명됨).

### 9.2 아래 방향: Φ 해는 실현 배치다 (증명됨)

- `realizes_of_phi`: `ModeOK m`(기본·병합 모두) + `PhiSol` + `PhiObs` + `given` 없음 + `Reach15` + `GateAcyclic`
  ⇒ `Realizes (ttInst bx n masks) (decode κ)`. 증명: S-a(`settled_of_phi`)가 경우마다 정착 상태를 주고,
  레버 입력은 `x % 2 ^ n` 행의 `Powered`와 같다(`phi_input_congr`). 출력은 S-b(`settled_unique`)로 모든 정착
  상태에서 같은 값을 보이고, 그 값은 Φ의 `Powered`다(`obsAt_decode`, 가루는 `level_pos_iff`).
- `realizes_of_phiAdm`, `noPhi_of_noLayout`: **`NoLayoutWithin I b` ⇒ `b`블록 이하의 Φ 해가 없다.**
- `phi_lower_of_isOpt`: 물리 최적이 모든 Φ 해의 하한.

**`Reach15` 없애기 (증명됨).** `PhiAdmL`은 `PhiAdm`에서 `Reach15`를 뺀 것이다. `phiAdm_of_L`: Φ가 lazy
(`fl.lazy`, 병합 모드는 항상)이거나 기본 모드에 rank가 켜져 있고(`ReachConfig`), 배치가 15블록 이하면
`Reach15`가 따라온다. 켜진 가루는 lazy 루프 절(`reach_of_founded`) 또는 rank 순서(`PhiNet.dust_driver` →
`reach_of_rank`, 경우를 `Nat`으로 바꾸는 `eagerPhi_comap`)로 어떤 걸음 수 안에 구동 가루에 닿고, 최단 경로는
서로 다른 가루 칸을 지나므로(`exact_chain`) 15블록 이하면 14걸음 이하다(`reach14_of_reach`).
`phiOptL_of`, `phiOptL_of_treeEntry`, `phiOptL_of_query`: 예산 15 이하에서 `Reach15` 가설 없는 Φ 최적
`PhiOptL`. 남는 Φ 쪽 가설은 `given` 없음(자유 인스턴스의 사실)과 `PhiAcyclic`(`gate_cycle_check` 또는
`timing`)뿐이다.

### 9.3 위 방향: 저장된 증인이 Φ 해다 (증명됨)

`phiWitOk m cfg bx n masks b cells : Bool`은 비트 사상 σ를 모두 시도해(`tuples`) `phiWitOkσ`를 본다.
`phiWitOkσ`는 `witOk`와 같은 계산(지지, `stageOf` 단계로 `gateAcyclicCheck`, 블록 수, 시뮬레이션 상태의
`settledOn`)에 더해

- 레버마다 클래스 `σ[i] < n`, 경계 칸(`boundaryB`), 클래스마다 레버 하나(`inputs`, `unique`),
- 시뮬레이션 상태의 가루 레벨 ≤ 15(상자 밖은 `simulate_level_out`),
- 리피터 상자 규칙, rsdsl의 두 금지(`noLockCheck`, `noSwitchSideCheck`),
- 모드 `m`의 eager Φ: 물리 전원 `physPw`에 대해 `soundCheck`, `torchCheck`, `coverageCheck`, `orderCheck`,
  `cfg` 범위 안의 rank·stage. 기여 목록 `witContrib`와 rank `witRank`는 검사기가 직접 계산한다(신뢰 안 함, 재검사),
- 레버의 `Powered` = 자기 클래스, 출력마다 가루·리피터·토치 칸이 진리표를 가짐, `reachCheck … 14`

를 본다. `phiAdm_of_checks` / `phiWitOkσ_sound` / `phiWitOk_sound`: 통과하면 증인(`witKappa`, 레버 `L[i]`의
클래스 `σ[i]`)이 **모든 플래그 설정**에서 `PhiAdm`이고 블록 수가 `b`다. 타이밍 규칙은 `GateAcyclic`에서,
lazy 루프 절은 `physical_founded`에서, 병합 가루 절은 `phys_dustCovered`에서 나온다(모두 기존 정리).

`phiOpt_of_treeEntry`(S3), `phiOpt_of_treeEntry2`(S2), `phiOpt_of_query`, `phiEntryOk3_sound`:
**트리 항목 + `phiWitOk` ⇒ `PhiOpt`(모드 m) 그리고 `IsOpt`(물리)**. `phiOptL_*`는 `Reach15` 없는 판.

커널 예제: `inverter132_phiOpt`(기본), `inverter132_phiOpt_merged`, `inverter132_phiOptL`(기본, `Reach15` 없음),
`nand8_phiOpt_merged`, `nand8_phiOptL_merged`(병합 NAND 2x4x3 = 8, 트리와 Φ 증인을 모두 `decide +kernel`).

### 9.4 기본 Φ의 NAND: 물리 8, Φ 9 (증명됨)

기본 모드(`Mode.formula`)는 가루로 들어가는 관계에 역방향 함의를 grounding한다. 켜진 가루로 들어가는 모든
관계가 전달해야 한다. `phi_default_exact`: G1을 거치면 이것은 디코딩한 세계의 성질 **`DustExact`**가 된다
(모든 정착 상태에서, 켜진 가루로 들어가는 모든 관계가 물리적으로 전달 `physDelivers`).

- `nand8_violation`, `nand8_not_exact`: 8블록 NAND(병합 항목의 증인)에서 레버 `a`만 켠 경우, `a` 블록 위 토치는
  꺼졌는데 그 토치가 먹이는 가루는 다른 토치로 켜져 있다(`decide +kernel`).
- **`nand8_not_default_phi`: 그 세계는 어떤 레버 클래스·플래그·설정에서도 기본 Φ 해가 아니다.**
- 그래서 트리 항목은 기본 Φ NAND의 최적 9를 인증할 수 없다. 트리는 `NoLayoutWithin I 8`(모든 물리 배치)을
  증명해야 하는데 그 명제는 거짓이다(8블록 실현 배치가 있다).
- **항목이 직접 인증해야 할 것**: `NoExactLayoutWithin I b`(`Realizes` ∧ `DustExact`인 배치가 `b`블록 이하에 없다).
  `phiOpt_default_of_exact`: 그것과 기본 Φ 증인(`phiWitOk Mode.formula … (b+1)`)이면 기본 Φ 최적(증명됨).
  `noExact_of_noLayout`: 물리 반박은 이것을 함의한다(약한 명제). 이 명제의 트리 검사기는 아직 없다. S3의 의미 잎
  (결정된 세계를 시뮬레이션해 반박)에 "시뮬레이션 상태가 `DustExact`를 어긴다"를 반박 사유로 더한 검사기와
  그 건전성(`DustExact`가 결정된 세계의 정착 상태에서 계산 가능하므로 `settled_unique`로 같은 논리)이 필요하다.
  `SearchCheckS3.lean`을 건드려야 해 이 트랙에서는 하지 않았다. 따라서 기본 Φ NAND 9는 여전히 LRAT 항목이다.

### 9.5 `opt-check`

`opt-check`가 물리 판정(`VERIFIED`) 뒤에 Φ 판정을 붙인다. 모드는 항목의 `key`에서 읽는다(`phi={}`: 기본,
`lazy_dust_merge`: 병합; `--phi default|merged|off`로 덮어씀). 판정은 `budget ≤ 15 ∧ phiWitOk`
(질의가 있으면 질의 마스크로)이고, 통과하면 `Φ-optimal (mode m)`을 쓴다. 근거는 `phiOptL_of_treeEntry` /
`phiQueryOk3_sound`(Rust 기본 `rank_levels = stage_levels = 24`의 `phiModeOf`; 병합은 lazy 루프 절).
아니면 `physical optimum only`와 이유를 쓴다. 줄은 여전히 `VERIFIED`로 시작하므로 Rust `lean_opt_check`는 그대로다.

라이브러리 판정(측정, 2026-12-06):

| 항목 | 모드 | 이전 | 이 트랙 |
|---|---|---|---|
| 인버터 1x3x2, NOR 1x4x2·2x5x3, OR 2x4x3, AND 2x4x3·3x5x3 | 기본, 병합 | 물리 최적 | **Φ-optimal** |
| NAND 2x4x3·2x5x3·3x4x3·3x5x3 | 병합 | 물리 최적 | **Φ-optimal** |
| OR 3x5x3 | 기본, 병합 | 물리 최적 | 증인의 레버 `(1, 2, 1)`이 3칸 폭 상자의 내부라 Φ 해가 아니었다. 증인을 남쪽으로 두 칸 옮긴 `or_353()`으로 바꿔 **Φ-optimal** |

즉 18개 항목 모두 Φ-optimal이다(OR 3x5x3 두 항목은 증인 교체 후). Φ 검사 시간은 항목당 0–8 ms
(컴파일된 `opt-check`, 측정).

### 9.6 무엇이 증명되고 무엇이 가정인가

| 주장 | 등급 |
|---|---|
| `PhiAdm`(Φ 해 + `Observe` 종류 + G1 가설) ⇒ `Realizes`, 같은 블록 수 | 증명됨(`realizes_of_phiAdm`) |
| 예산 ≤ 15, lazy 또는 rank 켜진 기본 모드에서 `Reach15`는 Φ에서 따라온다 | 증명됨(`phiAdm_of_L`) |
| `phiWitOk` 통과 ⇒ 증인이 Φ 해(모든 플래그) | 증명됨(`phiWitOk_sound`) |
| `opt-check`의 `Φ-optimal (mode m)` ⇒ Lean Φ(`PhiSol`+`PhiObs`, `given` 없음, `GateAcyclic` 또는 `timing`) 안의 최적이 `cost` | 증명됨(`phiOptL_of_treeEntry`, `phiQueryOk3_sound`). 신뢰: JSON 파서, `key`의 모드 읽기, 컴파일러 |
| 기본 Φ NAND 8블록 배치는 기본 Φ 해가 아니다 | 증명됨(`nand8_not_default_phi`) |
| `PhiSol` + `PhiObs`가 rsdsl Φ를 충실히 옮겼다 | **가정**(`PhiMirror.lean`의 전사, `docs/exact_placer_constraint_formula.md`). 클래스 어휘(`Sig[c] is Carry(k)`), `require_useful`, `allow_unpowered_wires`, 대칭 규칙 같은 제한은 `PhiSol`에 없다. 이것들은 Φ를 좁히기만 하므로 하한 방향은 그대로이고, 위 방향(증인이 실제 rsdsl Φ 해)은 조회 때 고정 재풀이로 측정한다 |
| Rust가 `gate_cycle_check`(또는 `timing`)를 켠다 | 설정(측정). 끄면 `PhiAcyclic`이 없고 반례가 있다(`ring_founded_not_unique`) |

### 9.7 남은 것

- 기본 Φ NAND 9: `NoExactLayoutWithin`을 판정하는 트리 검사기(S3 의미 잎에 `DustExact` 위반을 더함)와 그 건전성. `SearchCheckS3.lean` 변경이 필요하다.
- `PhiSol`에 없는 rsdsl 제한(클래스 어휘, `require_useful`, `allow_unpowered_wires = false`, 대칭 규칙)의 전사. 들어오면 위 방향 검사(`phiWitOk`)에 같은 절을 더해야 한다.
- 예산 16 이상: `Reach15`가 다시 가설이 된다(`PhiOpt`는 그대로 성립, `PhiOptL`은 `b ≤ 15`).
- 이름 바꾼 질의의 Φ 최적은 질의 마스크로 `phiWitOk`를 다시 돌려 얻는다(Φ의 클래스 치환 보존 정리는 없다).

## 파일

| 파일 | 내용 |
|---|---|
| `src/.../exact/certify.rs` | `refute_budget`, `budget_cnf_hash`, `lean_lrat_check` |
| `src/.../exact/frat.rs` | `frat_to_lrat`, `write_dimacs` (기존 `refutation_originals` 옆) |
| `src/.../exact/solver.rs` | `record_clauses`, `recorded` |
| `src/.../exact/library.rs` | 키, 항목 형식, `add_entry`, `lookup`, `certificate_json`, census |
| `src/.../exact/fast_opt_library.rs` | 단위 테스트와 측정 하니스 |
| `formal/RedstoneFormal/OptCertificate.lean` | 1–3부 정리 |
| `formal/LratCheck.lean` | `lake exe lrat-check` |
| `formal/RedstoneFormal/TreeLibrary.lean` | L2: `witOk_sound`, `treeEntry3_sound`, `realizes_relabel`, `isOpt_relabel`, `ttQuery3_sound` |
| `formal/RedstoneFormal/TreeLibraryPhi.lean` | L2b: `realizes_of_phiAdm`, `phiWitOk_sound`, `phiOpt_of_treeEntry`, `phiOptL_of_treeEntry`, `phi_default_exact`, `nand8_not_default_phi`, `reach14_of_reach` |
| `formal/OptCheck.lean`, `formal/RedstoneFormal/Dimacs.lean` | `lake exe opt-check`, DIMACS 파서(공유) |
| `src/.../exact/fast_opt_l2.rs` | L2 하니스(빌드, 검증, 조회 측정, 단위 테스트 2개) |
| `tools/fast_opt_l2/library/` | 탐색 트리 항목 18개(`index.json`, `*.opt.json`) |
