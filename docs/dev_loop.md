# 개발 루프: Lean 빌드, site-export, exact 테스트의 시간과 권장 명령

2026-12-06 측정. 대상은 여러 에이전트가 병렬 worktree에서 도는 빠른 최적성 작업 루프다.
각 에이전트는 편집 → `formal/`에서 `lake build` → `lake exe site-export` →
`cargo test --release --lib local_placer::exact` → 커밋을 반복한다.
부모는 병합 스크립트에서 같은 세 단계를 다시 돈다.
기계는 16코어 하나를 에이전트 약 5개가 CPU 잠금(flock) 하나로 나눠 쓴다.

요약:

| 단계 | 전 | 후 |
|---|---|---|
| `cargo test --release --lib local_placer::exact` (전체 필터, 147 통과 / 83 무시) | 191 s | 56–57 s |
| 빠른 부분집합 (`tools/dev/quick_check.sh`, 139 통과, 재빌드 없음) | — | 15 s 테스트, Lean 포함 17 s |
| `lake build` (warm / cold, 156 jobs) | 0.15 s / 13.5 s | 같음 |
| `lake exe site-export` (warm) | 1.8 s | 같음 |
| `cargo test --no-run` 재빌드, `exact/` 파일 한 개 수정 | 29–30 s | 3.5 s (`CARGO_INCREMENTAL=1`, 4절) |
| 새 worktree의 cold cargo 빌드 (의존 crate 120개 포함) | 43 s | 같음 |

전체 필터의 벽시계 시간은 테스트 하나가 정했다.
그 테스트를 병렬로 바꾸자 191 s가 57 s로 줄었다.
나머지 시간은 대부분 CPU 잠금을 기다리는 시간이다(6절).

## 1. 테스트별 시간

측정은 nightly 툴체인의 libtest 시간 보고로 했다.

```sh
cargo test --release --lib local_placer::exact -- -Z unstable-options --format json --report-time
```

기본 스레드 수(16)로 잠금을 쥔 채 돌렸다. 다른 에이전트의 잠금 밖 프로세스가 코어 2–3개를 쓰고 있었다(6절).
변경 전 상위 테스트(초):

| 시간 | 테스트 | 종류 |
|---|---|---|
| 190.7 | `fast_opt_dp::tests::frontier_dp_matches_global_checker` | 검사(T4 DP ↔ 전역 검사기, V ⊆ R) |
| 45.9 | `dominance::tests::dominance_keeps_the_optimum_exhaustively` | 검사(전수) |
| 42.7 | `mirror_closure::box_mirrors_keep_phi_closed_exhaustively` | 검사(전수) |
| 40.0 | `fast_opt_n3::class_cnf_keeps_known_optima` | 검사 |
| 24.3 | `proven_pruning::tests::proven_pruning_keeps_every_layout` | 검사(전수) |
| 24.1 | `proven_pruning::tests::proven_pruning_keeps_merged_dust_layouts` | 검사(전수) |
| 21.7 | `tests::exact_placer_builds_a_verified_xor` | 핵심 회귀 |
| 19.0 | `proven_pruning::tests::proven_pruning_keeps_the_optimum` | 검사 |
| 14.4 | `dominance::tests::dominance_keeps_the_proven_optimum` | 검사 |
| 11.3 | `tests::static_timing_matches_the_model` | 검사 |
| 9.0 | `fast_opt_s2::fast_opt_s3_xor` | 검사 |
| 8.2 | `tests::synthesized_full_adders_stay_buildable` | 검사 |

나머지 135개는 합쳐 약 50 s이고 대부분 1 s 미만이다(120개가 1 s 미만).
테스트 시간의 합은 513 s, 프로세스 user 시간은 480 s였다.
합 513 s를 16 스레드로 나누면 약 32 s이므로, 191 s는 거의 전부 첫 테스트 한 개의 직렬 시간이다.

**측정용으로 옮긴 테스트는 없다.** 1 s 넘는 테스트를 모두 읽었고, 모두 단언이 있는 정확성 검사다.
측정·보고·내보내기 테스트는 이미 `#[ignore]`가 붙어 있다(83개).
그래서 `#[ignore]`나 환경 변수 게이트를 새로 붙이지 않았고, 삭제한 테스트도 없다.

### `frontier_dp_matches_global_checker`의 병렬화

이 테스트는 상자 4개 × 함수 2–4개의 모든 세계를 돌며 DP와 전역 검사기를 비교한다.
`--nocapture` 출력으로 본 시간 분포:

| 상자 | 세계 수 | 함수마다 비강제 DP |
|---|---|---|
| 1x3x2, 1입력 | 762 | 6 ms |
| 2x2x2, 1입력 | 14,884 | 0.48 s |
| 1x4x2, 2입력 | 13,350 | 1.2 s |
| 2x2x2, 2입력 | 21,064 | 41 s (함수 4개 → 164 s) |

190 s 중 164 s가 마지막 상자의 비강제 DP 네 번이고, 나머지가 세계 순회다.
테스트를 다음과 같이 바꿨다(`src/transform/place_and_route/local_placer/exact/fast_opt_dp.rs`).

- 한 상자의 함수들을 rayon으로 병렬 실행한다. 비강제 DP 네 번이 동시에 돈다.
- 세계 순회도 rayon으로 병렬화했다. 표본 추출용 RNG는 세계마다 `seed(7, 조합 번호, 세계 번호)`로 따로 만든다.
  그래서 표본은 재현 가능하고 스레드 수와 무관하다.
  단, 표본 집합 자체는 예전 단일 RNG(seed 7) 순서와 다르다. 표본률(물리 5 %, DP 2 %)과 전수 부분(블록 ≤ 6, R 수락 전부)은 그대로다.
- 단언과 비교 대상은 바꾸지 않았다. 출력 줄도 같다(순서만 함수 간에 섞일 수 있다).

세계 순회만 병렬화했을 때는 178 s였다(비강제 DP가 직렬로 남음).
함수까지 병렬화한 뒤 전체 필터는 55.7 s(테스트 실행) / 57.4 s(스크립트 벽시계)다.
이제 임계 경로는 이 테스트의 41 s DP 하나와 `dominance_keeps_the_optimum_exhaustively`(40–46 s)다.

## 2. 테스트를 직렬화하는 전역 잠금이 있는가

없다. `exact/` 아래의 `Mutex`는 워커 간 공유 상태(`mod.rs`의 포트폴리오 상태), 라이브러리 캐시(`library.rs`), 집계용(`representation_loss.rs`, `fast_opt_n3.rs`, `fast_opt_n4.rs`)뿐이다.
`serial_test`나 `--test-threads` 설정도 없다.
libtest는 기본으로 코어 수(16)만큼 테스트를 동시에 돌린다.
대부분의 테스트는 단일 스레드이므로(합 513 s ≈ user 480 s), 병렬도는 이미 충분하다. 벽시계를 정하는 것은 가장 긴 직렬 테스트다.

## 3. Lean `.lake` 빌드

| 측정 | 시간 |
|---|---|
| 새 worktree의 cold `lake build` (156 jobs, Mathlib 없음) | 13.5 s 벽시계, 70 s user |
| warm `lake build` | 0.15 s |
| 첫 `lake exe site-export` (exe 링크 포함) | 8.6 s |
| warm `lake exe site-export` | 1.8 s |
| `.lake` APFS 복제 (`cp -cR`, 563 MB) | 0.1 s |
| 복제 직후 `lake build` | 0.2 s |
| 복제 직후 `lake exe site-export` | 3.4 s |

`formal/`은 외부 의존성이 없어서 cold 빌드도 싸다. 공유로 아낄 수 있는 것은 worktree마다 13.5 s와 563 MB의 디스크다.

공유 방식별 위험:

- **심볼릭 링크로 한 `.lake`를 공유**(지금 병합 스크립트의 방식): 두 worktree가 서로 다른 소스로 같은 `.olean`/`.trace`를 덮어쓴다.
  동시에 두 `lake build`가 돌면 같은 파일을 동시에 쓴다. 한 번에 하나씩이면 Lake가 해시로 재빌드하므로 결과는 맞지만, 원본 worktree의 빌드가 매번 바뀐 소스 쪽으로 뒤집힌다.
- **APFS 복제**(`cp -cR src/.lake formal/.lake`): 블록을 공유하는 copy-on-write 복사다. 쓰기는 각자 새 블록으로 가므로 서로 간섭하지 않는다.
  복제 뒤 Lake는 소스 해시로 바뀐 모듈을 다시 빌드한다. 복제본에 일부러 깨진 정리를 넣으면 `lake build`가 그 모듈에서 실패하는 것을 확인했다.
  시간은 0.1 s이고 추가 디스크는 바뀐 블록뿐이다. **권장 방식이다.**

## 4. cargo 빌드와 `CARGO_TARGET_DIR`

| 측정 | 시간 |
|---|---|
| 새 worktree의 cold `cargo test --release --lib --no-run` (120 crates) | 43 s |
| `exact/` 파일 하나 수정 뒤 재빌드 (비증분) | 29–30 s |
| `CARGO_INCREMENTAL=1` 첫 빌드 (증분 캐시 없음) | 34 s |
| `CARGO_INCREMENTAL=1`, 주석 한 줄 수정 뒤 재빌드 | 2.7 s |
| `CARGO_INCREMENTAL=1`, `exact/mod.rs`에 함수 추가 뒤 재빌드 | 3.5 s |
| 같은 수정, 비증분 재빌드 | 29.1 s |
| 빠른 부분집합 실행(재빌드 없음), 증분 바이너리 / 비증분 바이너리 | 15.2 s / 14.6 s |

재빌드의 대부분은 이 crate 하나(약 10.7만 줄)의 코드 생성이다. 의존 crate는 cold 빌드에서 약 13 s를 차지한다.

**공유 `CARGO_TARGET_DIR`.**
경로 의존 패키지의 `-C metadata` 해시에는 패키지 경로가 들어가므로, worktree마다 `redstone_compiler-<hash>` 산출물이 따로 생긴다(병합용 대상 디렉터리에는 이미 33개가 있다, 각 17 MB).
공유해서 얻는 것은 의존 crate 빌드 약 13 s와 디스크다. 이 crate 자체의 재빌드는 줄지 않는다.
위험:

- cargo는 빌드 디렉터리에 배타 잠금을 건다("Blocking waiting for file lock on build directory"). 같은 디렉터리를 쓰는 빌드는 직렬이 된다.
  CPU 잠금 안에서만 빌드하면 추가 손해는 없지만, 잠금 밖에서 `cargo check` 등을 돌리는 에이전트끼리는 서로 막는다.
  테스트 실행 중에도 이 잠금이 유지되는지는 여기서 측정하지 않았다.
- `CARGO_INCREMENTAL`은 cargo 지문에 들어가지 않는다(켜고 끄기만으로는 재빌드가 없었다). 마지막으로 소스를 바꾼 빌드의 방식이 남으므로, 증분으로 만든 바이너리가 나중의 측정에 그대로 쓰일 수 있다.
- `target/release/` 아래로 올려 두는 실행 파일(`redstone-compiler` 등)은 마지막 빌드가 덮어쓴다. `cargo run`을 쓰는 측정은 공유 디렉터리에서 하지 않는다.
- 한 에이전트의 `cargo clean`이 모두를 지운다.
- 테스트 산출물(`target/search-trees`, `target/l0`, `target/lean-diff` 등)은 `CARGO_MANIFEST_DIR` 또는 현재 디렉터리 기준이므로 공유 대상 디렉터리로 가지 않는다. 이 점은 안전하다.

결론: 에이전트 worktree는 각자 `target/`을 쓰는 지금 방식으로 충분하다(cold 43 s, 이후 30 s 재빌드).
병합 스크립트처럼 임시 worktree를 매번 새로 만드는 경우에만 공유 디렉터리가 이득이다(의존 crate 13 s 절약).

**증분 release 빌드.** `CARGO_INCREMENTAL=1`은 release 프로필(opt-level 3)을 유지한 채 재빌드를 29 s에서 3.5 s로 줄인다.
빠른 부분집합의 실행 시간은 15.2 s 대 14.6 s로 잡음 수준이었다.
코드 생성 단위가 달라지므로, 검사 루프에만 쓰고 속도를 문서에 적는 측정에는 쓰지 않는다.
cargo는 이 설정을 지문에 넣지 않으므로, 측정 전에는 `touch src/lib.rs` 뒤 `CARGO_INCREMENTAL` 없이 다시 빌드한다.
스크립트는 이 값을 강제하지 않고 환경을 그대로 물려받는다.

## 5. 권장 명령

### 에이전트(편집 루프)

```sh
# 빠른 검사: Lean 빌드 + site-export + 빠른 Spec 부분집합(느린 A-tier 검사 제외)
CPU_LOCK="$NOTES/cpu.lock" tools/dev/quick_check.sh
# 커밋 직전 한 번: 전체 필터
CPU_LOCK="$NOTES/cpu.lock" tools/dev/quick_check.sh --full
# 자기 테스트만 볼 때는 필터를 좁힌다
CPU_LOCK="$NOTES/cpu.lock" QUICK_FILTER=fast_opt_s2 tools/dev/quick_check.sh --no-lean -- --nocapture
```

- `CPU_LOCK`을 주면 무거운 단계(lake build, site-export, cargo test)마다 잠금을 잡는다. 바깥에서 이미 잠금을 쥔 채 이 스크립트를 부를 때는 `CPU_LOCK`을 주지 않는다. 같은 파일에 flock을 다시 걸면 교착된다.
- 편집이 잦은 루프에서는 `CARGO_INCREMENTAL=1`을 함께 주면 재빌드가 29 s에서 3.5 s가 된다(4절의 측정 주의 참고).
- 새 worktree는 `LAKE_SEED=<이미 빌드된 formal 디렉터리>`를 주면 `.lake`를 APFS 복제로 시작한다.
- 기본과 `--full` 모두 `--no-default-features`로 `local_placer::spec_search`를 검사한다. SAT 비교가 명시적으로 필요할 때만 `--sat`로 기존 `local_placer::exact`를 선택한다.
- 스크립트는 로컬 픽스처를 되돌리지 않는다. 빠른 모드의 `slow_skips`는 엔진마다 다르며 `--full`에서는 제외하지 않는다.
- 잠금은 CPU를 쓰는 단계에만 쥔다. 대화형 Lean 세션(`lake env lean Scratch.lean`)이나 오래 도는 측정을 잠금 안에 두면 다른 에이전트가 모두 멈춘다.

### 부모(병합)

병합 게이트에서는 전체 필터를 그대로 돈다(이제 약 57 s).
권장 변경은 6절에 있다.

## 6. 잠금 대기와 병합 스크립트에 대한 관찰

측정 중 잠금 대기자는 11–17개였다. 측정용 실행 하나가 잠금을 얻기까지 20–30분이 걸렸다.
대기 순서는 flock의 특성상 FIFO가 아니다.
측정 시점에 잠금 밖에서 하루 넘게 돌던 프로세스가 있었다(Lean `tick-check` 두 개, `lean --run Prof.lean` 하나, 각 CPU 100 %).
잠금 안에서 22분 넘게 CPU 2 %로 머문 `lake env lean Scratch2.lean`도 있었다.
이런 프로세스가 실제 루프 시간을 가장 많이 늘린다.

병합 스크립트에 대한 권장(스크립트 자체는 바꾸지 않았다):

1. `ln -s $R/formal/.lake formal/.lake` 대신 `cp -cR $R/formal/.lake formal/.lake`(APFS 복제, 0.1 s). 병합 중 `$R`의 `.lake`를 PR 소스로 덮어쓰지 않고, 동시 병합이 같은 olean을 쓰는 경쟁도 없앤다. 끝의 `rm formal/.lake`는 worktree 삭제로 대체된다.
2. `lake build`와 `site-export`도 CPU 잠금 안에서 돈다(cold여도 13.5 s, 70 s user).
3. cargo 필터는 그대로 `local_placer::exact` 전체를 돈다. 이 브랜치가 병합되면 191 s → 약 57 s가 된다.
4. `CARGO_TARGET_DIR=$R/target` 공유는 유지해도 된다(병합 worktree가 매번 새 경로라 의존 crate 13 s를 아낀다). 단 같은 디렉터리에 `CARGO_INCREMENTAL=1` 빌드를 섞지 않는다.
5. 실패했을 때 `test_$n.log`에서 실패한 테스트 이름을 보여 주려면 `grep -E "test result|FAILED|panicked|^error"`로 넓힌다.

## 7. 재현

측정 스크립트는 저장소에 넣지 않았다. 위의 `--report-time` 명령, `tools/dev/quick_check.sh`, 그리고 아래로 재현한다.

```sh
cargo test --release --lib frontier_dp_matches_global_checker -- --nocapture -Z unstable-options --report-time
cp -cR <빌드된 worktree>/formal/.lake formal/.lake && (cd formal && lake build)
```
