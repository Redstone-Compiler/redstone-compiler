# Aeneas(Rust → Lean 4) 도입 평가

2026-12-05~06 평가 기록. Aeneas(<https://github.com/AeneasVerif/aeneas>)와 그 앞단
Charon(<https://github.com/AeneasVerif/charon>)으로 이 저장소의 Rust 코드를 Lean 4로 옮기고,
옮긴 코드에 대한 정리를 `formal/`의 정의에 이을 수 있는지 시험했다.

**결론: 부분 채택(adopt, 범위 한정).** 순수한 판정 핵심을 작은 crate로 떼어낸 경우에만
쓴다. 첫 대상인 gate-cycle 판정(`crates/stage-relax`)은 저장소에 넣었고, 별도 Lake 프로젝트
`formal-aeneas/`에서 증명이 `sorry` 없이 빌드된다. 시뮬레이터·grounding·가지치기 절
생성기처럼 `HashMap`·클로저·반복자·외부 crate에 기대는 큰 코드는 지금 그대로는 옮길 수 없고,
옮기려면 다시 써야 하므로 **보류(adopt-later)**한다. 근거는 4절.

용어는 `docs/formal_layers_plan.md`와 같다. **증명됨**은 Lean 커널이 검사했고 공리 목록을
`#guard_msgs`로 고정한 것, **가정**은 정리의 가설로 명시했지만 증명하지 않은 것, **측정**은
테스트로만 본 것, **미검증**은 그 어느 것도 아닌 것이다.

## 1. 조사: Aeneas/Charon이 지원하는 Rust와 Lean 환경

### 1.1 도구 사슬

```text
Rust crate --(Charon, rustc nightly 드라이버)--> .llbc(JSON) --(Aeneas, OCaml)--> Lean 파일
                                                                   └ `import Aeneas` (Lean 라이브러리, Mathlib 필요)
```

- Charon은 rustc의 MIR을 LLBC로 옮긴다. 특정 nightly(`rustc-dev` 포함)에 묶인다.
  이번에 쓴 버전의 핀은 `nightly-2026-11-25`이다.
- Aeneas는 LLBC를 순수 함수로 옮긴다. `&mut` 인자는 값과 "역방향 함수"로 바뀌고,
  실패할 수 있는 연산(인덱스, 산술 overflow, panic)은 `Result` 모나드의 `fail`이 된다.
  루프는 `loop` 결합자 또는(`-loops-to-rec`) `partial_fixpoint` 재귀 함수가 된다.
- 생성된 Lean은 `Aeneas` 라이브러리(`backends/lean`)를 import한다. 이 라이브러리는
  **Mathlib을 require한다**(`require mathlib … @ "v4.36.0"`).

### 1.2 지원 범위(문서와 실험으로 확인한 것)

| 기능 | 상태 | 근거 |
|---|---|---|
| 정수·bool·struct·enum, `Vec`, 슬라이스, 배열, `Option`/`Result` | 지원. 표준 라이브러리 모델이 있다 | `Aeneas/Std/{Alloc,Slice,Array,Core}`, 이번 실험 |
| `&mut` 인자, 지역 `&mut` | 지원(값 + 역방향 함수) | README, 이번 실험(`relax_round(&mut Vec)`) |
| `while` 루프 | 지원. 단 중첩 루프 안의 `return`, 바깥 루프를 겨냥한 `break`/`continue`는 미지원 | README "limitations" |
| 트레이트, 제네릭 | 지원(Lean 타입 클래스). 가변 참조로 제네릭을 인스턴스화하는 것은 미지원 | README, `documentation/aeneas-overview.md` |
| 클로저, `Iterator` 어댑터(`map`/`filter`/`collect`) | 일부. 테스트(`IterAdapters`, `Closures`)는 있지만 쓰는 메서드마다 std 모델이 있어야 한다 | `tests/lean/*`, `documentation/std-models.md` |
| `HashMap`/`HashSet`/`BTreeMap`/`VecDeque` | **모델 없음**. Lean 쪽에 대응 정의가 없어 opaque가 되고, 그 위의 정리는 쓸 수 없다 | `Aeneas/Std` 목록 |
| `unsafe`, 동시성(`Mutex`, `rayon`, atomics) | **미지원** | README "unsafe code and concurrency are not supported" |
| 외부 crate(`petgraph`, `cadical`, `rsdsl`) | 그 crate까지 옮기거나 opaque로 둬야 한다. opaque 함수에는 명세를 손으로 줘야 한다(= 가정) | Charon `--opaque`, `--start-from` |
| 부동소수, 문자열 포맷 | `fmt`은 opaque 모델. 이번 crate의 `#[derive(Debug)]`도 opaque 호출로 옮겨졌다(정리에는 안 쓰임) | 생성 파일 |

Aeneas의 Lean 표준 라이브러리 모델에는 `axiom`이 7개 있다(예: `get_unchecked`의 명세).
그래서 정리마다 `#print axioms`를 고정해 그런 공리를 쓰지 않음을 확인해야 한다(3.4절).

### 1.3 Lean 툴체인 호환성

| | `formal/` | Aeneas `nightly-2026.12.05-7d2dc39` |
|---|---|---|
| Lean | `leanprover/lean4:v4.36.0` | `leanprover/lean4:v4.36.0` |
| 의존성 | 없음 | Mathlib `v4.36.0`(+ batteries, aesop, Qq, plausible, ProofWidgets 등) |
| 모듈 시스템 | 일반 파일 | 생성 파일은 `module`/`public import` |

Lean 버전은 같다. 차이는 Mathlib 의존성이다. `formal/`은 의존성이 없는 것이 장점이고
(빌드가 빠르고 `site-export`·CI가 단순하다), Mathlib을 넣으면 첫 빌드에 Mathlib 캐시
9,117개 파일(약 7.7 GB의 `.lake`)을 내려받아야 한다. 그래서 **`formal/`은 건드리지 않고**
별도 Lake 프로젝트 `formal-aeneas/`가 `aeneas`(git, 커밋 고정)와 `RedstoneFormal`(`../formal`
경로 의존성)을 함께 require한다. 일반 파일이 `module` 파일과 `RedstoneFormal`을 같이 import해도
이름 충돌 없이 빌드됐다.

Aeneas는 nightly로만 배포된다(매일 태그). Lean 버전을 올릴 때 Aeneas 커밋과 Charon 핀,
Rust nightly를 함께 올려야 하고, 생성 파일을 다시 만들어야 한다.

## 2. 후보 평가

판단 기준: Lean 정리가 **실제 Rust 코드**에 대해 성립하면 `formal_layers_plan.md` 3절의 어떤 행이
움직이는가, 그리고 그 코드가 1.2절 부분집합에 얼마나 들어가는가.

| 후보 | 지금의 대응 | 부분집합 적합도 | 필요한 리팩터링 | 판단 |
|---|---|---|---|---|
| `exact/gate_cycles.rs` 판정(→ `DefaultMode.lean` `GateAcyclic`) | Rust가 stage 함수를 돌려줄 수 있고 Lean 검사기가 재검사할 수 있는 형태(부분) | 판정 핵심(Bellman-Ford 완화, 40줄)은 `Vec`·`while`·`&mut`뿐이라 100% 들어간다. 나머지(`petgraph` SCC, `HashSet`, `VecDeque`, SAT 리터럴)는 안 들어간다 | 완화 루프를 의존성 없는 crate로 분리하고, **수락 여부를 그 함수가 결정하도록** 바꾼다(SCC는 절 생성에만) | **이번에 수행**(3절) |
| `exact/proven_pruning.rs` 절 생성기(→ `Lemmas.lean`·`Candidates.lean` C12·C17·C18) | 증명된 절만 Rust에 넣고 일치는 코드 리뷰 | 402줄. `Encoding`(rsdsl `IValue`, `Cnf`), 클로저·반복자 20여 곳, 테스트는 `BTreeSet`. 생성기 본체는 "기하 셀마다 리터럴 몇 개로 절을 만든다"라 로직은 단순하지만 `Encoding` 전체가 입력이다 | `Encoding`에서 필요한 배열만 넘기는 순수 함수(`fn c12_clauses(torch: &[[Lit; 5]], support: &[usize], …) -> Vec<Vec<Lit>>`)로 분리. Lean 쪽에는 "생성된 절 집합 = `Lemmas.lean`의 절 집합" 정리를 새로 써야 한다(현재 Lean은 절을 Φ 위의 함의로 진술하므로 리터럴 ↔ Φ 변수 대응이 또 하나의 가정이 된다) | 다음 후보. 가치는 "절 내용 일치: 코드 리뷰" → "증명됨(리터럴 대응 가정 아래)" |
| `src/world/simulator.rs` 블록별 갱신 규칙(→ `Physics.lean`/`Tick.lean`) | 차등 테스트 P1–P5(측정만) | 4,429줄. `HashMap`/`HashSet`/`VecDeque` 12곳, 반복자·클로저 150여 곳, `Instant`(시간), `World3D`가 `HashMap` 기반. 규칙 함수 하나(예: 토치 `lit = !blockPowered`)도 이웃 조회가 `World` 트레이트 메서드와 `HashMap`을 거친다 | 규칙을 "이웃 블록 배열 → 새 상태"인 순수 함수로 다시 써서 시뮬레이터가 그것을 부르게 해야 한다. 사실상 시뮬레이터 핵심 재작성이고 성능 회귀 위험이 있다. 그 뒤에도 "이웃 배열을 올바로 읽었다"는 부분은 옮기지 못한다 | 보류. 가치는 크다("Lean 물리 ↔ Rust 시뮬레이터: 측정만"을 규칙 단위로 증명). 비용이 가장 크다 |
| 규칙 grounding(`dsl.rs` + `crates/rsdsl`, → `PhiCheck`·"제약 모델 feasibility") | 해시 드리프트 검출(측정만) | `dsl.rs` 2,903줄 + rsdsl(파서·grounder, `HashMap` 62곳). `eyre`, `OnceLock`, 트레이트 객체(`ClauseSink`) | grounder 자체를 Aeneas 부분집합으로 다시 쓰는 것은 비현실적. `lean_exact_placer_verification.md` 5절의 B안(rsdsl → Lean export)이 더 싸다 | 기각(이 경로로는). B안 유지 |

정리하면 관련 코드 중 Aeneas가 **지금 그대로** 받는 것은 gate-cycle 완화 루프 하나다
(관련 Rust 약 7,900줄 중 약 40줄). 나머지는 순수 핵심을 떼어내는 리팩터링이 먼저 필요하고,
떼어낸 부분과 원래 코드 사이의 경계(입력을 올바로 만들었는가)는 여전히 가정으로 남는다.

## 3. 실험: gate-cycle 수락 ⇒ `GateAcyclic`

### 3.1 Rust 쪽 변경

- 새 crate `crates/stage-relax`(의존성 없음, 70줄): `Arc { from, to, strict }`,
  `relax_round(&mut Vec<usize>, &[Arc]) -> bool`, `stages(cells, &[Arc]) -> Option<Vec<usize>>`.
  예전 `gate_cycles::stages_of`의 Bellman-Ford 완화를 반복자 없이 `while`로 옮긴 것이다.
  예전 코드는 SCC로 강한 고리가 없음을 먼저 확인하고 완화가 수렴하지 않으면
  `unreachable!`였다. 새 코드는 `cells + 1`번 안에 수렴하지 않으면 `None`을 돌려준다.
- `gate_cycles::refine`(기본 켜진 `gate_cycle_check`가 SAT 모델마다 부르는 함수)는 이제
  **`stage_relax::stages`가 `Some`을 돌려줄 때만 모델을 받아들인다.** `None`이면 예전처럼
  SCC에서 강한 호를 지나는 고리를 찾아 차단 절을 넣는다. 고리를 못 찾으면 assert로 멈춘다
  (완화가 수렴하지 않았는데 강한 고리가 없다는 것은 완화의 completeness 위반이고,
  그 방향은 증명하지 않았다. 3.5절).
- `gate_cycles::stages`(진단용, `default_mode_ring.rs`)도 같은 함수를 부른다.

이 변경으로 Rust의 "수락" 결정이 정확히 Aeneas가 옮긴 함수의 반환값이 된다. 수락 경로의
soundness가 SCC·`petgraph` 구현에 기대지 않는다.

### 3.2 추출

```bash
formal-aeneas/extract.sh          # crates/stage-relax → formal-aeneas/StageRelax.lean
formal-aeneas/extract.sh --check  # 저장소의 생성 파일이 최신인지 비교
```

내부적으로 `charon cargo --preset=aeneas`와 `aeneas -backend lean -loops-to-rec`를 부른다.
`-loops-to-rec`는 루프를 `partial_fixpoint` 재귀 함수로 만든다(기본값인 `loop` 결합자보다
`step` 전술과 `termination_by`로 증명하기 쉽다). 추출은 Charon 1초, Aeneas 1.5초.
생성 파일은 손대지 않는다.

### 3.3 증명한 것(`formal-aeneas/AeneasBridge/`)

`Respects st a`: `st[a.from] + (a.strict ? 1 : 0) ≤ st[a.to]`.

| 정리 | 진술 | 가설 |
|---|---|---|
| `relax_round_loop_spec` | 한 번의 완화 패스는 길이를 보존하고 값 상한을 `M + |arcs|`로 유지하며, "바뀐 것 없음"을 돌려주면 상태가 그대로이고 그 패스가 본 모든 호를 만족한다 | 호 인덱스가 범위 안, `M + |arcs| ≤ usize::MAX` |
| `stages_loop_spec`, `stages_spec` | `stages cells arcs`는 **실패(panic·overflow·범위 밖 인덱스)도 발산도 하지 않고**, `some st`를 돌려주면 `|st| = cells`이고 모든 호에 대해 `Respects st a` | 호 인덱스 `< cells`, `(cells + 2)·(|arcs| + 1) ≤ usize::MAX` |
| `stages_no_panic` | 같은 가설에서 `stages`는 `fail e`도 `div`도 아니다 | 같음 |
| `gateAcyclic_of_respects` | 호 목록이 세계를 덮고(`ArcsCover`) 모든 호를 만족하는 stage 목록은 `GateAcyclic` 증인이다 | `ArcsCover` |
| **`gateAcyclic_of_stages`** | Rust `stages`가 `ok (some st)`를 돌려주면 `GateAcyclic w (fun p => st[idx p])` | 위 두 가설 + `ArcsCover` |

`gateAcyclic_of_stages`와 `formal/`의 `g1_default`(기본 모드 G1, `DefaultMode.lean`)를 합치면,
Rust가 수락한 기본 모드 eager Φ 해의 세계는 경우마다 정착 상태가 유일하고 진리표를 구현한다.
`g1_default`의 다른 가설(`Support`, `Reach15`, `FiniteWorld`, eager Φ)은 그대로다.

총정확성(total correctness) 명세다. Aeneas의 `⦃ ⦄`는 "실패·발산 없이 끝나고 사후조건을
만족"을 뜻하므로 `stages_spec`은 가설 아래에서 Rust 함수가 panic하지 않는다는 것까지 준다.
`usize` 폭은 Aeneas가 추상적으로 둔다(`Usize.max`, 32/64비트 공통 증명).

### 3.4 가정과 신뢰 대상

- **가정 `ArcsCover`(증명 안 함)**: Rust `gate_cycles::arcs`가 SAT 모델에서 만든 호 목록이
  디코딩된 세계의 모든 `Feeds` 관계와 모든 토치 받침을 셀 인덱스 `idx`로 담는다는 것.
  이것은 rsdsl 모델의 `Feeds` grounding(`Encoding.relations`)과 디코더(`verify::decode`)의
  정합성이다. 3절 의무 표의 "인코딩 정확성"·"제약 모델 feasibility" 행에 속하며 이번 실험은
  옮기지 않았다.
- **가정(산술 상한)**: `(cells + 2)·(|arcs| + 1) ≤ usize::MAX`. 64비트에서 셀 수천·호 수만이면
  10⁹ 미만이라 실제로는 늘 성립하지만, 정리는 그 사실을 증명하지 않고 가설로 받는다.
- **신뢰**: Charon(rustc MIR → LLBC)과 Aeneas(LLBC → Lean)의 번역 정확성, Aeneas std 모델
  (`Vec.index_usize`, `Vec.set`, `from_elem`, `Usize` 산술)의 정확성. 번역기는 형식 검증되지
  않았다. 생성 파일과 Rust 소스의 일치는 `extract.sh --check`로 재생성 비교한다.
- **공리**: `AeneasBridge.lean`이 세 정리의 `#print axioms`를 `[propext, Classical.choice,
  Quot.sound]`로 고정한다. `sorry`, `native_decide`, Aeneas std의 `axiom`은 쓰지 않는다.

### 3.5 증명하지 않은 것

- **완화의 completeness**: 강한 호를 지나는 고리가 없으면 `cells + 1`번 안에 수렴한다.
  이 방향이 없으면 "`gate_cycle_check`가 버리는 배치는 정확히 게이트 고리 배치"라는
  `docs/lean_merged_dust_mode.md`·`representation_loss.md`의 손실 진술은 Rust 코드에 대해
  성립하는지 모른다(지금 Rust는 그 경우 assert로 멈춘다). 경로 길이 논증(고리 없는 그래프의
  가장 긴 강한 호 수 ≤ cells)으로 증명할 수 있지만 이번 범위 밖이다.
- **차단 절의 정확성**: `strict_cycles`(SCC + BFS)가 돌려준 리터럴 집합이 실제로 모델에서
  참인 고리라는 것. 이 절은 해를 지우는 쪽(completeness)에만 영향을 주고, 수락의 soundness와는
  무관하다.
- `ArcsCover`, 그리고 `stages`의 수락이 실제로 `GateAcyclic`의 반대 방향(`GateAcyclic` ⇒ 수락)과
  같은지.

### 3.6 측정

- 생성 Lean 파일 191줄 중 판정 함수는 3개(`relax_round_loop`, `stages_loop`, `stages`).
  나머지는 `derive`된 `Debug`/`Clone`/`PartialEq` 인스턴스다.
- 증명 파일 약 270줄(`Stages.lean` 162줄, `GateAcyclic.lean` 95줄, 공리 가드 15줄). `step`/`step*` 전술이 인덱스·산술 명세를 자동으로 적용했고, 손으로 한 일은
  중첩 `if`의 분기 정리, 루프 불변식(값 상한 `M + i`, 라운드마다 `|arcs|`씩 증가), 종료 측도,
  `getElem!` ↔ `getElem` 변환이었다.
- 완화의 completeness(3.5절)는 측정으로만 본다. 새 단위 테스트
  `gate_cycles::tests::relaxation_agrees_with_cycle_search`가 무작위 그래프 20,000개(셀 1–9개,
  호 0–14개, 강한 호 30%)에서 "완화가 `Some`" ⇔ "SCC 검색이 강한 고리를 못 찾음"을 확인한다
  (수락·거절 각각 1,000개 이상). 불일치 0.
- 기존 전수 조사 `default_mode_gate_cycle_census`(`--ignored`, 75초)를 새 수락 함수로 다시 돌려
  `docs/lean_g1_default_mode.md`의 표와 같은 수를 얻었다(예: buffer 2×3×2 배치 67,393개 중
  게이트 고리 42개, OR 2×4×2 478,104개 중 384개).
- `cargo test --release --lib gate_cycles`, `default_mode_ring`(비무시 4개), `-p stage-relax` 통과.
- 성능 A/B는 재지 않았다. 수락 판정은 SCC(O(셀 + 호)) 대신 완화(O(라운드 × 호), 라운드 ≤ 게이트
  깊이 + 1)이고 SAT 모델마다 한 번 돈다. 필요하면 `benchmark_gate_cycle_check`로 잰다.

## 4. 결정과 근거

**채택(범위 한정)**: 판정 결정을 내리는 작은 순수 함수에 한해 Aeneas를 쓴다. 지금은
`crates/stage-relax` 하나다.

| 기준 | 관찰 |
|---|---|
| 마찰 | 릴리스 바이너리(macOS aarch64)와 rustup nightly로 설치 10분 이내. OCaml·opam·nix 불필요. 증명은 Aeneas 전술(`step*`, `scalar_tac`)이 대부분의 Rust 의미론 세부를 처리했다 |
| 번역 가능 비율 | 관련 코드 약 7,900줄 중 그대로 들어가는 것은 약 40줄(gate-cycle 완화). 시뮬레이터·grounder·절 생성기는 `HashMap`, 클로저·반복자, 외부 crate, 트레이트 객체 때문에 그대로는 불가 |
| 툴체인 | Lean 버전은 `formal/`과 같다(v4.36.0). Mathlib 의존성 때문에 별도 Lake 프로젝트가 필요하고, `.lake`가 약 7.7 GB다 |
| 유지 비용 | Aeneas·Charon은 매일 nightly. 핀(Aeneas 커밋, Charon 커밋, Rust nightly) 세 개를 함께 올려야 하고 생성 파일·증명이 깨질 수 있다. 대상 crate를 작게 유지하면 재증명 비용이 작다 |
| 움직인 의무 | 아래 |

`formal_layers_plan.md` 3절에 미치는 영향:

- **물리적 feasibility(sound)**, 기본 모드: 이전에는 `g1_default`가 `GateAcyclic`을 가설로
  받고, Rust 검사가 그것을 확인한다는 것은 "Rust가 stage를 돌려주면 Lean 검사기로 재검사할 수 있다"
  (부분)였다. 이제 **Rust 수락 함수 자체**에 대해 "수락 ⇒ 모든 호를 만족하는 stage 존재"가
  증명됐고, 남은 간극은 `ArcsCover` 하나로 좁혀졌다. 상태는 여전히 **부분(가설 명시)**이다.
- **해 보존(물리적 보존)**의 "lazy 루프 절·gate-cycle 검사의 손실은 게이트 고리 배치로 한정"은
  Rust 쪽 completeness(3.5절)가 없어 Rust 코드에 대해서는 **미검증**으로 둔다.
- 인코딩 정확성, solver 정확성, 제약 모델 feasibility 행은 **움직이지 않았다**. 이 행들의 핵심인
  grounding과 디코딩은 Aeneas로 옮기기 어려운 코드다(2절).
- 1.2절 대응 표의 `gate_cycles.rs` 행: "부분" → "수락 함수는 Aeneas 번역 위에서 증명됨,
  호 목록 생성은 가정".

**보류(adopt-later)**: 시뮬레이터 규칙과 `proven_pruning.rs`. 막는 것은
(1) `HashMap`·`HashSet`·`VecDeque` std 모델 부재, (2) 클로저·반복자 체인, (3) `Encoding`·`World`
같은 큰 입력 구조, (4) 외부 crate(`petgraph`, `rsdsl`). 다음 단계로 할 만한 것은
`proven_pruning.rs`의 C12 생성기를 배열 입력 순수 함수로 떼어 같은 방식으로 옮기는 것이다.
시뮬레이터는 규칙 순수 함수를 먼저 분리하고 성능을 측정한 뒤에 판단한다.

**기각**: grounding(`dsl.rs`, `rsdsl`)을 Aeneas로 옮기는 것. B안(rsdsl → Lean export)이 같은
간극을 더 싸게 다룬다.

## 5. 설치와 재현

설치한 것(전역 git 설정은 바꾸지 않았다).

| 항목 | 출처 | 위치 |
|---|---|---|
| Aeneas + Charon 바이너리 | GitHub 릴리스 `AeneasVerif/aeneas` `nightly-2026.12.05-7d2dc39`, `aeneas-macos-aarch64.tar.gz`(`gh release download`) | `~/.local/aeneas/nightly-2026.12.05/{aeneas,charon,charon-driver}` (약 770 MB) |
| Charon용 Rust | `rustup toolchain install nightly-2026-11-25 --profile minimal -c rustc-dev,llvm-tools,rust-src` | `~/.rustup/toolchains/nightly-2026-11-25-*` (약 1 GB). 기본 툴체인은 바꾸지 않음. 이 명령이 rustup 자체를 1.29.1 → 1.29.3으로 자동 갱신했다 |
| Aeneas Lean 라이브러리 + Mathlib | `formal-aeneas/lakefile.toml`의 git require(Aeneas `7d2dc39…`), `lake update`가 Mathlib 캐시를 받고 Aeneas 릴리스의 `lean-build-aeneas-*.tar.gz`로 사전 빌드를 받음 | `formal-aeneas/.lake/` (약 7.7 GB, git 무시) |

릴리스 tarball에 `charon`·`charon-driver`가 들어 있고 그 커밋(`e24d723`)이 Aeneas의
`charon-pin`과 같다. Charon은 `cargo miri setup` 실패 경고를 내지만(miri 미설치) 추출에는
영향이 없다.

재현:

```bash
# 1. 도구(한 번)
mkdir -p ~/.local/aeneas/nightly-2026.12.05 && cd ~/.local/aeneas
gh release download nightly-2026.12.05-7d2dc39 -R AeneasVerif/aeneas -p aeneas-macos-aarch64.tar.gz
tar xzf aeneas-macos-aarch64.tar.gz -C nightly-2026.12.05
rustup toolchain install nightly-2026-11-25 --profile minimal -c rustc-dev,llvm-tools,rust-src

# 2. 생성 파일이 Rust와 일치하는지
formal-aeneas/extract.sh --check

# 3. 증명 빌드(첫 실행은 Mathlib 캐시 다운로드)
cd formal-aeneas && ~/.elan/bin/lake build
```

[Aeneas bridge CI](../.github/workflows/aeneas.yml)는 관련 소스 변경 시 두 검사를 병렬로 실행한다.
`extract`는 고정된 Charon과 Aeneas로 두 Rust 크레이트의 Lean 번역을 다시 만들어 비교한다.
`bridge`는 필요한 Mathlib 모듈을 받아 `lake build AeneasBridge`로 증명과 공리 가드를 확인한다.
`spec_search`도 후보의 단계 계산에 같은 `stage_relax::stages`를 쓴다. 물리적 간선 추출은 별도 검증 대상이다.

## 6. 파일

| 파일 | 내용 |
|---|---|
| `crates/stage-relax/src/lib.rs` | 수락을 결정하는 순수 완화 함수(Aeneas 대상) |
| `src/transform/place_and_route/local_placer/exact/gate_cycles.rs` | 수락은 `stage_relax::stages`, 차단 절은 SCC |
| `formal-aeneas/lakefile.toml`, `lean-toolchain` | 별도 Lake 프로젝트(Aeneas + `../formal`) |
| `formal-aeneas/StageRelax.lean` | Aeneas 생성 파일(수정 금지) |
| `formal-aeneas/AeneasBridge/Stages.lean` | 생성 코드의 총정확성 명세 |
| `formal-aeneas/AeneasBridge/GateAcyclic.lean` | `ArcsCover`, `gateAcyclic_of_stages` |
| `formal-aeneas/AeneasBridge.lean` | 공리 가드 |
| `formal-aeneas/extract.sh` | 재생성·드리프트 검사 |
