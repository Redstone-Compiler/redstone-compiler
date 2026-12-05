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
