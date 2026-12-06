# Rust Φ CNF와 Lean 재접지(regrounding)의 대조 (fast-opt 트랙 V-CNF)

여러 최적성 주장(`certified_optimum_library.md`의 LRAT 인증서, XOR2 분할 인증서 등)은
`OptCert.BudgetFaithful` 하나를 가정으로 남긴다. 이 가정은 "b블록 이하 Φ 배치마다 Rust가 접지한
CNF의 모델이 있다"는 뜻이다. 그 CNF는 `exact/dsl.rs`가 `exact_placer.rsdsl`을 rsdsl로
접지(grounding)해서 만든다. 지금까지 이 대응을 지키는 장치는 `tests/lean_rule_drift.rs`의
텍스트 변경 감지뿐이었다.

이 트랙은 그 대응을 **검사할 수 있는 산출물**로 바꾼다. 방법은 이렇다.

1. Rust가 CNF와 함께 의미 표를 덤프한다. 의미 표에는 변수마다 무엇을 뜻하는지(원자,
   Tseitin 접합, 카운터 변수), 전파 전 절과 그 규칙 라벨이 들어 있다.
2. Lean이 규칙을 자기 손으로 다시 접지한다.
3. Lean은 Rust의 전파 전 절이 하나도 빠짐없이 Lean 쪽 근거로 설명되는지 확인한다. 전파 후
   최종 CNF도 확인한다.

이 과정에서 SAT 풀이는 쓰지 않는다.

용어: **증명됨**은 Lean 커널이 검사했고 `Audit.lean`이 공리를 고정한 것이다. **가정**은
명시적으로 믿는 것이다. **측정**은 실험에서 본 것이다. **논증**은 글로 된 논증만 있는 것이다.

## 요약

| 항목 | 결과 | 등급 |
|---|---|---|
| 기본 모드 7개 인스턴스(인버터 1x3x2, NOR 1x4x2·2x5x3, OR·AND·NAND 2x4x3, XOR2 2x6x4)의 인증서 CNF | 전파 전 절 4,199–113,724개 **전부** 수락, 미설명 Rust 라벨 0개, Lean에만 있는 절 0개 | 측정(검사 통과) |
| 덤프한 CNF = 인증서가 반박하는 CNF(`encoding.cnf`) | `cnf_grounding_dump_matches_certificate_cnf` | 측정(테스트) |
| 변이(절 하나의 리터럴 부호 뒤집기) 8개 | 8개 모두 거부 | 측정 |
| rsdsl `F::junction`·`F::not`·`lit_of`·`require`의 Lean 거울이 Boolean 의미를 보존 | `eval_junction`, `eval_neg`, `litVal_litOf`, `require_sound` | 증명됨 |
| 카운터·쌍 단위 AMO 절의 의미 검증기 `cardValid` | `cardValid_sound` | 증명됨 |
| 최종 CNF(단위 전파 후)의 추적 검사기 | `checkTrace_sound`, `expectedFinal_sound` | 증명됨 |
| 위 조각들을 `check`(명령형 루프)를 거쳐 하나의 정리로 묶기 | 아래 4절의 논증 | 논증 |
| Lean 규칙 전사(`CnfRules.lean`) ↔ `Phi.lean`의 `PhiSol`/`EagerPhi` | 미착수(6절) | 가정 |
| 검사 시간 | 인버터 15 ms, A 등급 2x4x3 0.3 s, XOR2 1.6–1.7 s | 측정 |

## 1. 접근 선택: (a) 재접지와 (b) 절 단위 정당화의 혼합

과제가 제시한 선택지는 두 가지였다.

* **(a) Lean 재접지.** Lean이 규칙을 다시 접지해서 같은 CNF를 만든다. 정확하지만 그대로
  하려면 rsdsl의 변수 번호, 보조 변수 할당 순서, 해시 기반 캐시까지 Lean으로 옮겨야 한다.
  번호는 의미가 없는데도 비교가 그 번호에 묶인다.
* **(b) 절 단위 정당화.** Rust 절마다 "이 절은 이 규칙의 이 인스턴스에서 나왔다"는 증거를
  붙인다. 검사기는 증거만 확인하면 된다. 다만 증거가 Lean 쪽 규칙 의미와 연결되지 않으면
  아무것도 보장하지 못한다.

**선택은 "의미 수준 재접지"다.** (a)의 독립성과 (b)의 번호 독립성을 함께 얻는다.

* Lean은 규칙 텍스트를 직접 전사한 `CnfRules.lean`에서 공식을 만든다. 공식은 원자(`Kind[c] is m`,
  `Sig[c] is m`, `Rank[c] ≥ v`, `Stage[c] ≥ v`, `Contrib(e)`, `Same[g,i]`) 위의 `RF`다.
  `Feeds` 튜플 집합, 영역(domain) 가드, 상자 밖 칸의 값도 Lean이 스스로 계산한다.
* 변수 번호는 Rust 덤프의 **의미 표**에서 찾는다. 원자 표는 Lean이 기대하는 원자 집합을
  모두 등록한다. 덤프에 없는 원자, 같은 변수를 두 의미가 주장하는 경우, 다른 원자를 가리키는
  번호는 모두 거부한다.
  Tseitin 접합 번호는 (`and/or`, 정렬된 자식) 키로 찾는다. 찾은 번호는 그 변수의 의미가 정확히
  그 접합인지 확인한 뒤에만 쓴다(`Junctions.ok`). 그래서 해시 표 자체는 신뢰 기반이 아니다.
* rsdsl 정규화(`F::junction`의 평탄화·정렬·중복 제거·상보 쌍 판정, `F::not`의 NNF,
  `require`의 분배와 공유-OR 이름 붙이기, `clause_with`, `at_most`의 쌍 단위·순차 카운터·사다리)는
  `CnfGround.lean`에 함수로 옮겼다.
* Rust 절은 다음 셋 중 하나일 때 수락한다.
  * (가) Lean 재접지가 같은 절(정규화 후)을 만들었다.
  * (나) 덤프된 접합의 정의 절이다.
  * (다) 카운터 절이고, 의미 검증기 `cardValid`가 "그 카운터가 표대로의 뜻이면 `≤ k` 요구 아래
    성립한다"고 확인했다.

  카운터 보조 변수 번호는 Rust 기록(`ctr`)에서 가져온다. 하지만 수락 여부는 번호가 아니라
  모양과 의미로 판정한다.
* 최종 CNF는 rsdsl이 단위 전파로 줄인 것이다. 이 전파는 신뢰하지 않는다. Lean이 전파를 다시
  돌려 **추적**(어떤 리터럴을 어떤 절이 강제했는지)을 만들고, 증명된 작은 검사기가 추적과
  최종 CNF를 확인한다.

이렇게 하면 Rust 변수 번호와 절 순서에는 아무것도 의존하지 않는다. 남는 신뢰는 "Lean 규칙
전사가 Φ를 말한다"는 것 하나로 좁혀진다(6절).

## 2. 산출물

| 파일 | 역할 |
|---|---|
| `src/transform/place_and_route/local_placer/exact/cnf_grounding.rs` | 덤프(`NAME.cnf`, `NAME.vcnf`). `cnf_grounding_dump`(ignored, `ONLY=`로 인스턴스 선택, `target/cnf-grounding/`에 씀)와 `cnf_grounding_dump_matches_certificate_cnf`(일반 테스트) |
| `crates/rsdsl/src/formula.rs`, `program.rs` | 읽기 전용 훅: `junction_definitions`, `counters`, 전파 전 절 보존(`keep_unpropagated`), `clause_labels`, `origin_label`, `is_aux` |
| `exact/dsl.rs` | `#[cfg(test)] grounding_instance` 한 함수(접지 입력 인스턴스 노출) |
| `formal/RedstoneFormal/CnfGround.lean` | rsdsl 인코더의 Lean 거울과 최종 CNF 추적 검사기 |
| `formal/RedstoneFormal/CnfRules.lean` | `exact_placer.rsdsl` 기본 모드 규칙의 Lean 전사(`RF`, `Item`, 규칙 족) |
| `formal/RedstoneFormal/CnfCheckLib.lean` | 덤프 파서, 의미 표, `resolve`, `cardValid`, 규칙 족 재접지, 대조 `check` |
| `formal/RedstoneFormal/CnfSound.lean` | 건전성 정리(3절) |
| `formal/CnfCheck.lean` | `lake exe cnf-check DIR/NAME` |

`.vcnf` 줄 형식은 다음과 같다.

* `grid`, `domain`, `param`, `fact`/`row`: 인스턴스.
* `atom LIT 원자`: 선호 멤버 `Air`·`Empty`는 "차 있음" 변수의 음수 리터럴이다.
* `junc LIT and|or 자식…`
* `ctr k first 리터럴…`
* `label id 텍스트`
* `fixed LIT`
* `pre labelid 리터럴…`: 전파 전 절.

재현 방법은 다음과 같다.

```sh
cargo test --release --lib cnf_grounding -- --include-ignored --nocapture --test-threads 1
cd formal && ~/.elan/bin/lake build cnf-check
for n in not nor2 nor2_big or2 and2 nand2 xor2; do ./.lake/build/bin/cnf-check ../target/cnf-grounding/$n; done
```

## 3. 증명된 정리 (`CnfSound.lean`, 모두 `Audit.lean`에서 `[propext, Classical.choice, Quot.sound]`)

모든 정리는 임의의 할당 `a : Nat → Bool`에 대해 성립한다. 조건은 `a 1 = true`(rsdsl의 상수 참
변수)다. 일부는 `JRespects a J`도 요구한다. 이 조건은 "검사기가 확인한 접합 리터럴마다 `a`가
그 접합의 값을 준다"는 뜻이다.

* `F.flatten_spec`, `F.eval_junction`: `junction isAnd items`는 `items`의 AND/OR와 같은 값이다.
  평탄화, 상수 접기, `mergeSort` 정렬, 인접 중복 제거, 상보 쌍 판정을 모두 거친 뒤에도 그렇다.
* `F.eval_neg`: `neg f`는 `f`를 부정한다(리터럴 0이 없는 공식, `NoZero`).
* `childLits_spec`, `go_lv`, `litVal_litOf`: `litOf`가 고른 리터럴은 공식과 같은 값이다.
  `lit_of`의 자식 수집 규칙(단위 생략, 중복 생략, 상보 쌍이면 0, 자식 1개면 그 자식)을 포함한다.
* `normClause_sound`, `require_sound`: 공식이 참이면 `require`가 내는 모든 절이 참이다.
  분배되는 연언과 공유-OR 이름 붙이기 경로를 포함한다.
* `cardValid_sound`: 카운터 변수가 "앞 `i+1`개 리터럴 중 적어도 `j+1`개가 참"을 뜻하고
  (`CtrRespects`), 참인 리터럴 수가 `≤ k`이면, `cardValid`가 수락한 절은 참이다.
  다루는 모양은 단위, 쌍 단위, 포함, 단조, 초과, 한 칸 전진이다.
* `checkTrace_sound`, `expectedFinal_sound`: 고정 리터럴과 전파 전 절을 모두 만족하는 할당은
  추적의 모든 리터럴을 참으로 만든다. 따라서 `expectedFinal`(줄어든 미충족 절과 단위 절)의
  모든 절도 참이다. `cnf-check`는 최종 CNF가 `expectedFinal`과 같은지 비교한다.

## 4. 조각을 잇는 논증 (논증, 증명 아님)

원자 값매김 `ν`가 모든 `Item`을 만족한다고 하자. **의미 할당** `asg`를 변수 번호 순서로
정의한다.

* 변수 1은 참이다.
* 원자 변수는 `ν`의 값이다(음수 리터럴이면 부정).
* 접합 변수는 자식 리터럴들의 AND/OR다.
* 카운터 변수는 정의대로 센 값이다.

자식과 카운터 입력은 항상 더 작은 번호를 쓴다. `cnf-check`는 이것을 매번 확인하고
`meaning order well founded: true`로 출력한다. 그래서 `asg`는 잘 정의된다.

* `asg`는 정의상 `JRespects`와 `CtrRespects`를 만족한다.
* `resolve`는 상자 밖 원자를 Φ의 규약대로 상수로 바꾼다(밖은 공기, 신호 없음, 기여 없음).
  고정된 변수도 상수로 접는다. 고정 리터럴은 앞선 `Item`의 단위 요구에서만 생기고 `ν`가 그
  `Item`을 만족한다. 그래서 `asg`와 어긋나지 않는다. 따라서 `resolve r`의 값은 `r.eval ν`와 같다.
* 그러면 수락된 전파 전 절은 `asg`에서 모두 참이다.
  * (가)는 `require_sound` 덕분이다. 카드 요구가 상수로 접히면 역시 `require_sound`가 적용된다.
  * (나)는 `asg`의 정의 덕분이다. 접합 정의 절(양방향의 어느 쪽이든)이 참이다.
  * (다)는 `cardValid_sound` 덕분이다.
* 고정 리터럴도 참이다. 그래서 `checkTrace_sound`와 `expectedFinal_sound`에 의해 최종 CNF가
  참이다.

이 논증을 Lean 정리 하나로 만들려면 `check`의 명령형 루프(`HashMap`, `for`)를 함수형 명세로
바꾸고, `resolve`의 정리와 고정 리터럴 불변식을 증명해야 한다. 이 작업은 남아 있다.

## 5. 측정

### 5.1 덤프와 검사

덤프 시간은 `cnf_grounding_dump`가 출력한 것으로, 접지 시간은 뺐다. 검사 시간은 `cnf-check`의
parse + check다. 모두 단일 스레드이고, 다른 세션과 CPU를 나눠 쓰는 환경에서 측정했다.

| 인스턴스 | 상자 | 예산 | 변수 | 절 | 접합 | 카운터 | 덤프 | 검사(파싱+대조) |
|---|---|---|---|---|---|---|---|---|
| not | 1x3x2 | 2 | 674 | 4,199 | 209 | 5 | 5 ms | 15 ms |
| nor2 | 1x4x2 | 3 | 1,476 | 7,900 | 677 | 17 | 7 ms | 38 ms |
| nor2_big | 2x5x3 | 3 | 8,210 | 59,306 | 4,499 | 63 | 40 ms | 0.49 s |
| or2 | 2x4x3 | 3 | 6,360 | 44,956 | 3,453 | 51 | 31 ms | 0.33 s |
| and2 | 2x4x3 | 8 | 6,455 | 45,136 | 3,453 | 51 | 31 ms | 0.31 s |
| nand2 | 2x4x3 | 8 | 6,455 | 45,136 | 3,453 | 51 | 31 ms | 0.35 s |
| xor2 | 2x6x4 | 19 | 15,516 | 113,724 | 8,093 | 99 | 87 ms | 1.6–1.7 s |

이 7개 인스턴스에서는 rsdsl 전파가 아무것도 고정하지 못했다. 그래서 최종 CNF가 전파 전 절과
같다. 추적 검사기는 빈 추적을 받아 그 동일성을 확인했다.

### 5.2 규칙 족별 범위 (XOR2 2x6x4)

모든 Rust 라벨이 `covered`다. "재접지"는 (가), "접합 정의"는 (나)·(다)와 상수 절 `[1]`이다.

| Rust 라벨 | 절 | 재접지 | 접합 정의 |
|---|---|---|---|
| 정당화: 기여 관계, 순위·단계 순서 | 61,060 | 61,060 | 0 |
| 건전성: 원천이 켜지면 받는 쪽도 켜짐 | 13,968 | 8,976 | 4,992 |
| 관계: Feeds | 7,920 | 0 | 7,920 |
| 토치는 받침 블록의 반대, 받침보다 높은 단계 | 5,412 | 5,412 | 0 |
| 스위치 옆 블록의 약전원 … 금지 | 5,016 | 5,016 | 0 |
| 켜진 것은 켜진 원천이 있어야 함 | 3,340 | 468 | 2,872 |
| 대칭 제거(거울 lex-leader, `Same[g,i]`) | 2,088 | 1,131 | 957 |
| 선택: Kind / Sig 는 정확히 하나 | 1,872 / 1,872 | 전부 | 0 |
| 정의: Conn / Powered / Points / Hard / Observe | 1,864 / 1,344 / 816 / 688 / 428 | 0 | 전부 |
| 블록 개수 상한 | 1,492 | 1,492 | 0 |
| 정의: Rank / Stage(순서 부호화 사슬) | 1,104 / 1,104 | 전부 | 0 |
| 입력마다 스위치는 정확히 하나 | 978 | 978 | 0 |
| 나머지 8개 라벨(지지 블록, 신호 규칙, 출력, 상수) | 1,358 | 1,357 | 1 |

모든 인스턴스에서 "lean-only"(Lean이 만들었는데 Rust CNF에 없는 절)는 0개다. 그래서 이 7개
인스턴스에서는 반대 방향, 즉 "Rust CNF가 Lean 재접지의 절을 모두 담는다"도 측정으로 성립한다.

### 5.3 처음 대조에서 드러난 차이 (모두 검사기 쪽 모델링 문제였음)

* **선호 멤버.** rsdsl은 `prefer`된 멤버(`Kind`의 `Air`, `Sig`의 `Empty`)를 따로 변수로 두지 않는다.
  대신 "차 있음" 변수의 음수로 표현한다(`ground.rs`, `NameRef::Occupied`). 덤프는 이 원자를
  음수 리터럴로 쓴다. 그러면 정확히 하나 AMO 절에 양수 리터럴이 나온다(`[2, -3]` 등).
  `cardValid`는 멤버 리터럴의 부호를 가리지 않게 고쳤다.
* **분배 대상.** `require`의 OR는 분배 가능한 연언 중 **첫 번째**를 분배한다. 그 "첫 번째"는
  `any(... for … in Feeds)`의 튜플 순서를 따른다. Lean은 튜플 집합을 스스로 계산하고, 순서만
  덤프의 `Contrib` 원자 순서에서 가져온다. 이 순서는 어느 절을 분배할지만 바꾼다.
  `require_sound`는 어떤 순서에도 성립하므로 신뢰 기반이 아니다.
* **상수 절 `[1]`**은 변수 1의 의미(참)로 수락한다.

## 6. 남은 범위와 신뢰 목록

**덮지 않는 구성.** `configProblems`가 거부하는 설정이다. 병합 가루(`lazy_dust_merge`),
`case_rank_levels`, `timing`, 고정·주어진·soft 칸, carry, `graph_scope`, `symmetry_breaking`,
`canonical_source_ranks`, `require_useful`, `min_torches`/`min_blocks` 하한, `max_repeaters`,
그 밖에 기본값이 아닌 모델 매개변수가 여기에 속한다. 이 설정의 규칙 가지는 `CnfRules.lean`에
전사되어 있지 않다. 그래서 그런 CNF는 검사 시작 전에 `UNSUPPORTED`로 끝난다.

**덮지 않는 절.** 이번 7개 인스턴스에는 없었다. 하지만 다음 경우가 생기면 `UNCOVERED` 또는
`NOT ALL ACCEPTED`로 보고된다.

* `native suffix`: 접지 뒤 `dsl.rs`가 덧붙이는 네이티브 절. 현재 인증서 CNF에는 없다.
* 게으른 컷(lazy cut): 풀이 중에 추가된다. 인증서 CNF 밖이다.

**신뢰 목록.**

1. 가정: `CnfRules.lean`이 Φ를 말한다. 이 파일은 rsdsl 텍스트를 사람이 전사한 것이다.
   `Phi.lean`의 `PhiSol`(+ 어휘 제한)에서 원자 값매김 `ν`를 만들고 각 규칙 족을 만족시킨다는
   증명은 아직 없다. 특히 `Contrib`·`Rank`·`Stage`·`Same` 원자는 증거(witness)를 골라야 한다.
   G1 쪽의 `Rank`/정당화와 대칭 제거의 lex-leader 논증(`mirror_yxy.md` 6–7절)이 그 재료다.
   이것이 `BudgetFaithful`에서 남은 반쪽이다.
2. 논증: 4절의 결합. `check`가 수락하면 의미 할당이 최종 CNF를 만족한다는 것이다.
3. 가정: Lean 컴파일러와 `lake exe`의 실행. 검사기는 커널 평가가 아니라 컴파일된 코드로 돈다.
   이것은 `lrat-check`, `cert-check`와 같은 수준이다.
4. 증명됨: 3절의 조각들.

`tests/lean_rule_drift.rs`의 텍스트 감지는 그대로 둔다. 규칙 텍스트가 바뀌면 이제 그 감지에
더해 `cnf-check`도 `UNCOVERED` 또는 `lean-only`로 실패한다. 따라서 `CnfRules.lean`을 함께
고쳐야 한다.
