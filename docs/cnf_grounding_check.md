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
| 위 조각들을 `check`를 거쳐 하나의 정리로 묶기 | `check_sound`, `no_valuation_of_lrat`(4절) | 증명됨 |
| `PhiSol` 배치(+ 어휘 제한, 예산) → `Feeds`를 읽지 않는 규칙 족 전부 성립 | `decl_hold`, `early_hold`(7절) | 증명됨 |
| 죽은 튜플을 버려도 `Feeds` 규칙 족 유지 | `late_live` | 증명됨 |
| `PhiSol` 배치 → `Feeds` 규칙 족(건전성·정당화·덮개) 성립 | `late_hold`, `lateHold_of_phi`(8.1절, V-CNF3). 7.3절의 가정이 사라졌다 | 증명됨 |
| 끝에서 끝: `cnf-check` 수락 + `Inst.wf` + `LRAT.check` 수락 → 예산 안의 `PhiSol` 배치 없음 | `no_phi_layout_of_lrat(_wf)`(7절), 가정 `Vocab`·`LateHold`. `no_phi_layout_of_lrat_wf'`(8.1절)는 가정 `Vocab`만 남는다 | 증명됨(가정 포함) |
| 거울 lex-leader는 예산 질문을 바꾸지 않음 | `exists_mirrorLex`, `within_iff_mirrorLex`(8.2절). 조건: `cnf-check`가 출력하는 `Inst.mirrorOk` | 증명됨 |
| 끝에서 끝(V-CNF3): 위 세 판정 + `Inst.mirrorOk` → 어휘를 포함한 인스턴스 Φ(`PhiInst`)의 예산 안 배치 없음 | `no_phiInst_of_lrat`(8.3절). 배치 쪽 가정 없음 | 증명됨 |
| 7개 덤프에서 `Inst.mirrorOk` | 모두 `true`(그룹 1–3개, 튜플 4–144개) | 측정 |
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
| `formal/RedstoneFormal/CnfCompose.lean` | 조각의 결합: 의미 할당 `asg`, `resolve_sound`, 규칙 족 루프의 불변식, `check_sound`, LRAT 연결(4절) |
| `formal/RedstoneFormal/CnfPhi.lean` | `PhiSol` 배치의 원자 값매김 `nuOf`, 어휘 제한 `Vocab`, 규칙 족 성립, 끝에서 끝 정리(7절) |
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

## 4. 조각의 결합 (증명됨, `CnfCompose.lean`)

V-CNF2에서 4절의 논증을 Lean 정리로 바꿨다. 모두 `Audit.lean`에서
`[propext, Classical.choice, Quot.sound]`로 고정했다.

**검사기를 함수형으로 다시 썼다(동작은 같음, 측정으로 확인).** `CnfCheckLib.lean`의 명령형
루프를 `foldl`과 작은 함수로 바꿨다.

* 규칙 족 루프는 `St.item`/`St.family`의 `foldl`이다.
* 카드 요구는 `cardFold`와 `tagAtMost`로 나눴다.
* 판정은 `acceptKey`, `finalVerdict`, `labelCounts`가 한다.
* 상자 밖 원자의 규약은 `outsideOf`로 뽑아냈다.

판정 `Report.ok`는 다음 여섯 가지의 논리곱이다. 증명이 필요로 해서 앞의 둘을 새로 넣었다.

* 최종 CNF가 정확히 기대한 것이다(접두 일치 대신 `strict`).
* 의미 표가 잘 정의된다(`meaningOk`: 0번은 없음, 1번은 참, 자식이 더 작음).
* 수락, 고정 리터럴 일치.
* 죽은 튜플이 최종 표에서도 죽음(`deadOk`).
* 최종 CNF에 리터럴 0이 없음.

`needLit`은 리터럴 0을 거부한다.

**정리.**

* `asg T ν`: 변수 번호 순서로 정의한 의미 할당이다.
  * 1번 변수는 참이다(`asg_one`).
  * 원자는 `ν`, 접합은 자식의 AND/OR, 카운터는 센 값이다.
  * 그래서 `JRespects`와 `CtrRespects`를 만족한다(`jRespects`, `ctrRespects`).
* `resolve_sound`: `FixInv`(고정된 변수는 `asg`와 같은 값) 아래에서 `resolve r`는 `r.eval ν`와
  같은 값을 낸다. 상자 밖 원자는 규약 `Outside`대로 상수가 된다. 리터럴 0도 없다.
* `itemClauses_sound`, `families_sound`: 원자 값매김 `ν`가 규칙 항목(`Item.Holds`)을 모두
  만족하면 규칙 족 `foldl`의 불변식 `StInv`가 유지된다. `StInv`는 "모든 태그 절이 참이고(카드
  절은 `count ≤ k`), `FixInv`가 성립한다"는 뜻이다.
* `check_sound`: `check … = .ok r`이고 `r.ok`이면 다음이 성립한다. 상자 밖 규약을 따르고 재접지한
  규칙 족(`allFamilies`, 살아 있는 튜플)을 모두 만족하는 `ν`마다, `asg P.T ν`가 최종 CNF의 모든
  절을 참으로 만든다.
* `no_valuation_of_lrat`: 위에 더해 Lean의 검증된 `LRAT.check`가 `dimacsCnf finalCnf`
  (`lrat-check`가 DIMACS를 읽는 방식: 리터럴 `v` ↦ 원자 `|v|-1`)의 반박을 수락하면, 그런 `ν`는
  없다.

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

1. 가정: `CnfRules.lean`이 rsdsl 텍스트를 옮긴 것이다. 이 전사가 Rust CNF와 맞는다는 것은
   `cnf-check`가 인스턴스마다 측정한다.
2. 증명됨(7절): `Feeds`를 읽지 않는 규칙 족은 `PhiSol` 배치에서 성립한다.
3. 증명됨(8.1절, V-CNF3): `LateHold`. `Feeds`를 읽는 세 규칙 족이 `Mode.formula`의
   `PhiSol` 배치의 값매김에서 성립한다. 이전에는 가정이었다(7.3절).
4. 정의(8.2절): 어휘 제한은 둘로 나뉜다. 거울 lex-leader(`MirrorLex`)는 증명으로 없앴다
   (`exists_mirrorLex`, 조건 `Inst.mirrorOk`는 검사로 확인). 신호 라벨링 부분(`VocabCore`)은
   rsdsl Φ 자체의 제한이므로 정리가 말하는 집합 `PhiInst`의 정의에 넣었다. 따라서 끝에서 끝
   정리는 "이 인스턴스의 Φ(어휘 포함)의 배치 중 예산 안의 것은 없다"는 뜻이다.
5. 가정: Lean 컴파일러와 `lake exe`의 실행. 검사기는 커널 평가가 아니라 컴파일된 코드로 돈다.
   이것은 `lrat-check`, `cert-check`와 같은 수준이다.
6. 증명됨: 3절의 조각들, 4절의 결합.

`tests/lean_rule_drift.rs`의 텍스트 감지는 그대로 둔다. 규칙 텍스트가 바뀌면 이제 그 감지에
더해 `cnf-check`도 `UNCOVERED` 또는 `lean-only`로 실패한다. 따라서 `CnfRules.lean`을 함께
고쳐야 한다.

## 7. `PhiSol` 배치에서 규칙 족으로 (V-CNF2, `CnfPhi.lean`)

### 7.1 끝에서 끝 정리 (증명됨)

```
no_phi_layout_of_lrat_wf
  (h : check d finalCnf numVars = .ok r) (hok : r.ok = true) (hwf : d.inst.wf = true)
  (hl : LRAT.check proof (dimacsCnf finalCnf.toList) = true)
  (hP : PhiSol m d.inst.cfg fl d.inst.pins κ pw J) (hV : Vocab d.inst κ pw J sg)
  (hcost : ∀ b, d.inst.maxBlocks = some b → cost d.inst κ ≤ b)
  (hL : LateHold d.inst (nuOf d.inst κ sg J)) : False
```

이 정리의 모양은 LRAT 라이브러리 인증서(`OptCert.cnf_unsat_of_check`)와 같다. 가정은 셋으로
나뉜다.

* 계산된 판정 셋: `cnf-check`의 `ok`, `Inst.wf`, `lrat-check`.
  * `cnf-check`는 이제 `Inst.wf`(칸이 상자 안이고 서로 다름, 종류·스위치 자리·거울 행이 서로
    다름)도 출력한다. 종료 코드 판정에도 넣었다.
* 배치 쪽 가정 둘: `Vocab`과 `LateHold`. 아래에서 설명한다.
* 나머지는 정리 안에서 만든다.
  * `cfg`는 기본 모드 순서 설정(`merged = false`)이다.
  * `m`과 `fl`은 아무것이나 된다. 쓰이는 `PhiSol` 필드는 `box`, `support`, `repeaterBox`,
    `inputs`/`unique`/`site`, `noLock`, `noSwitchSide`, `eager.torch`, `eager.bounded`,
    `eager.torchStage`뿐이다.

원자 값매김 `nuOf I κ sg J`는 다음과 같다.

* `Kind`: 배치의 종류. 상자 밖은 공기다.
* `Sig`: 라벨 `sg`.
* `Rank`·`Stage`: `J`의 순위·단계를 순서 부호화한 것이다.
* `Contrib`: `J.contrib`.
* `Same[g,i]`: 앞 `i`개 거울 행의 비트가 같음.

이 값매김은 상자 밖 규약 `Outside`를 만족한다(`nuOf_outside`).

### 7.2 증명된 규칙 족

* `decl_hold`: 선택(`Kind`·`Sig`가 정확히 하나)과 `Rank`/`Stage` 사슬. `fits_of_phi`가 `PhiSol`과
  `Vocab`에서 종류가 rsdsl 영역(`kindDomain`)에 드는 것을 보인다.
* `early_hold`: `earlyFamilies`의 13개 족 전부를 다룬다.
  * 지지 블록, 벽 부착.
  * 입력마다 레버 하나: `inputs`·`unique`·`site`와 `switchSite`가 서로 다름.
  * 블록 상한: `cost ≤ b`.
  * 차 있는 칸의 신호, 꺼짐 신호는 블록만, 레버·토치 신호.
  * 리피터 잠김: `noLock`.
  * 레버 옆 약전원: `noSwitchSide`. 상자 밖은 rsdsl의 `none` 칸으로 다룬다.
  * 토치 규칙(`EagerPhi.torch`를 라벨로 옮김)과 단계 `Stage[받침] < Stage[토치]`
    (`torchStage`, 순서 부호화 `eval_stageLt`).
  * 거울 lex-leader(`Same` 사슬).
  * 출력.
* `late_live`: `LateHold`(모든 접지 튜플 위의 `Feeds` 규칙)가 성립하면, 검사기가 남긴 살아 있는
  튜플 위에서도 성립한다. 덮개 규칙의 OR가 줄어들어도 괜찮다. 쓰인 기여는 정당화 규칙 때문에 튜플
  공식을 참으로 만들고, 공식이 참인 튜플은 살아 있기 때문이다(`live_complete`).

`Vocab`(가정)은 CNF가 `PhiSol`에 더 요구하는 것을 모은 것이다.

* 칸마다 인스턴스의 클래스 하나를 붙인 라벨 `sg`. `pw`가 그 라벨의 진리표다.
* 꺼짐 클래스는 블록에만 붙는다.
* 레버는 자기 입력 클래스, 토치는 꺼짐이 아닌 클래스를 갖는다.
* 주어진(`given`) 칸은 없다.
* 각 출력은 허용된 칸·종류에서 자기 클래스로 관측된다.
* 거울 lex-leader.

이것은 "어휘 안의 배치"라는 Exact 탐색 공간의 정의다. Φ 자체의 결과는 아니다.

### 7.3 남은 가정 `LateHold` (V-CNF3에서 증명됨, 8.1절)

`LateHold I ν`는 `lateFamilies I (feedTuples I)`(건전성, 정당화, 켜진 것의 원천)가 `ν`에서
성립한다는 것이다. 증명하려면 두 가지가 필요하다.

1. `feedContribs`의 튜플 공식(가루·계단·약전원·토치·리피터 연결)이 `GeoPhi`의 `Feeds` 관계와
   맞는다는 것.
2. `EagerPhi`의 건전성·정당화·덮개 규칙을 그 튜플로 옮기는 것.

`J.contrib`를 증거로 쓴다. 다만 상자 밖 튜플은 Lean이 접지 전에 버린다. 그래서 그 경우에는
`Contrib`의 상자 안 제한이 맞는지도 보여야 한다. 이번 트랙에서는 하지 않았다.

### 7.4 측정

함수형으로 다시 쓴 검사기를 7개 덤프에 다시 돌렸다(`Inst.wf` 포함). 결과는 다음과 같다.

* 7개 모두 `ALL ACCEPTED`이고 `well formed: true`다.
* 시간은 5.1절과 같다. not은 16 ms, A 등급 2x4x3은 0.32–0.33 s, nor2_big은 0.47 s, xor2는 1.67 s다.
* not 인스턴스의 최종 CNF에서 8개 절의 첫 리터럴 부호를 하나씩 뒤집은 변이 8개는 모두
  거부되었다.

### 7.5 덮지 않은 것

* 병합 가루 모드(`merged = true`)와 `symmetry_breaking` 설정은 `configProblems`가 거부한다.
  그래서 7절 정리도 기본 모드만 말한다.
* `opt-check`와의 연결은 하지 않았다(V-CNF3에서도 하지 않았다. 필요한 것은 8.5절). `opt-check`는 라이브러리 인증서의 `encoding.cnf`를 읽는다.
  이 정리를 쓰려면 같은 CNF의 `.vcnf` 덤프를 함께 저장해야 한다. 덤프한 CNF가 인증서 CNF와
  같다는 것은 측정(`cnf_grounding_dump_matches_certificate_cnf`)이다.
  `dimacsCnf`가 `LratCheck.parseDimacs`와 같은 CNF를 만든다는 것은 글로 된 논증이다.

## 8. 남은 가정 없애기 (V-CNF3, `CnfLate.lean`·`CnfVocab.lean`)

V-CNF2의 끝에서 끝 정리는 배치 쪽 가정 둘(`LateHold`, `Vocab`)을 남겼다. 이번 트랙에서는
`LateHold`를 증명했다. `Vocab`은 두 부분으로 나누었다. 거울 lex-leader 부분은 증명으로
없앴고, 신호 어휘 부분은 정리가 말하는 집합의 정의로 옮겼다. SAT 풀이는 쓰지 않았다.

### 8.1 `LateHold` (증명됨, `CnfLate.lean`)

```
late_hold (hP : PhiSol Mode.formula I.cfg fl I.pins κ pw J) (hF : Fits I κ sg)
  (hl : ∀ q, q < I.cases → ∀ p, pw q p = pwOf I sg q p)
  (hunp : ∀ p, J.unpowered p ↔ unpOf I sg p = true) (hgiven : ∀ p, ¬ J.given p) :
  LateHold I (nuOf I κ sg J)
lateHold_of_phi (hP : PhiSol Mode.formula …) (hV : Vocab I κ pw J sg) : LateHold I (nuOf I κ sg J)
no_phi_layout_of_lrat_wf' … (hP : PhiSol Mode.formula d.inst.cfg fl d.inst.pins κ pw J)
  (hV : Vocab d.inst κ pw J sg) (hcost : …) : False
```

`no_phi_layout_of_lrat_wf'`는 `no_phi_layout_of_lrat_wf`에서 `hL : LateHold …`를 뺀 것이다. 원래
정리는 이름과 모양을 그대로 두었다. 증명은 다음 순서로 간다.

1. **칸 목록.** `mem_cells`: 덤프의 `cells`는 정확히 상자다. 이것을 쉽게 증명하려고
   `Inst.cells`를 `flatMap`/`map`의 함수형 정의로 다시 썼다. 순서는 이전과 같다(z, y, x
   바깥에서 안쪽).
2. **정의의 평가.** `nuOf` 아래에서 rsdsl의 `def`가 기하 관계로 평가된다.
   `eval_conn`, `eval_points`, `eval_hardF`, `eval_strongF`가 각각 decode된 세계의
   `Physics.conn`/`points`, `Geo.hard`/`strong`과 같다. 상자 밖 칸은 rsdsl의 `none`이고,
   decode된 세계에서는 공기다(`dec_box`).
3. **기여 표와 `Feeds`.**
   * `contrib_sound`: `feedContribs`의 항목 중 공식이 참이고 양 끝이 상자 안인 것은
     `Geo.feeds (decode κ)` 관계다.
   * `contrib_complete`: 상자 안 두 칸 사이의 `Geo.feeds` 관계마다 공식이 참인 항목이 있다.
     가루·계단·약전원·토치·리피터·스위치의 여덟 가지 생성 블록을 경우별로 짚는다.
4. **튜플.** `feedTuples_eval`: 묶은 튜플의 OR 공식은 정확히 `Geo.feeds`로 평가된다.
   `feedTuples_complete`: 상자 안 관계는 모두 튜플로 나온다. 이것을 증명하려고 `feedTuples`를
   함수형으로 다시 썼다. 문자열 키 `HashMap` 대신 튜플 동등성으로 `eraseDups`하고, 묶음마다
   같은 키의 기여를 OR한다. 첫 등장 순서는 그대로다.
5. **세 규칙 족.** `late_hold`는 `lateFamilies I (feedTuples I)`의 세 족을 보인다.
   * 건전성: `EagerPhi.sound`. 순방향은 언제나, 역방향은 받는 쪽이 블록이 아닐 때다.
     `Mode.formula`의 `reverse _ j := j != .solid`가 rsdsl의 "가루·리피터는 원천과 똑같은 신호"
     와 맞는다. 그래서 이 정리는 `Mode.formula`에 대해서만 말한다. 원래 정리는 아무 `m`을
     받았지만, 기본 모드 Φ가 `Mode.formula`이다(`Phi.lean`).
   * 정당화: `J.contrib`가 증거다. `PhiSol`의 `site`/`order` 필드로 기여 튜플의 공식이 참이고,
     순위·단계 순서가 맞음을 보인다. 상자 밖 튜플은 Lean이 접지 전에 버리므로 따로 다룰
     것이 없다. 원천이 공기가 아니라는 것(`feeds_src_ne_air`)으로 상자 안 제한을 얻는다.
   * 켜진 것의 원천: `EagerPhi.coverage`와 `feedTuples_complete`.
   `Vocab`에서 읽는 것은 `Fits`(종류가 rsdsl 영역 안), `label`, `unpJ`, `noGiven`뿐이다.

함수형으로 다시 쓴 두 정의의 동작이 같다는 것은 측정이다. 7개 덤프에서 다시 `ALL ACCEPTED`가
나왔다. XOR2의 규칙 족별 개수(예: 건전성 8,976, 정당화 4,640, 켜진 것의 원천 240)와 Rust
라벨별 재접지 수는 5.2절 표와 같다.

### 8.2 어휘 나누기 (`CnfVocab.lean`)

`Vocab`의 필드는 두 종류다.

* **`VocabCore`(Φ 자체의 제한).** `sgBox`, `sgDom`, `airNone`, `label`, `unpSolid`, `unpJ`,
  `switchSig`, `torchSig`, `noGiven`, `observed`가 여기에 든다. rsdsl 모델은 이것들을 Φ의
  규칙으로 적는다. 칸마다 신호 클래스(`Sig`)가 하나씩 있고, 꺼짐 클래스는 블록에만 붙는다.
  레버는 자기 입력 클래스를, 토치는 꺼짐이 아닌 클래스를 싣는다. 주어진 칸은 없다. 출력은
  허용된 칸·종류에서 자기 클래스로 관측된다. Lean의 `PhiSol`은 이보다 거칠다. 경우별 전원
  `pw`만 가지고 클래스 라벨을 모른다. 그래서 이 부분은 증명으로 없앨 수 없다. 예를 들어
  `PhiSol`은 진리표가 인스턴스의 어떤 클래스와도 같지 않은 칸이나, 클래스를 정하지 않은
  출력 관측도 허용한다. 대신 정의에 넣었다.

  ```
  def PhiInst I fl κ := ∃ pw J sg, PhiSol Mode.formula I.cfg fl I.pins κ pw J ∧ VocabCore I κ pw J sg
  def Within I κ := ∀ b, I.maxBlocks = some b → cost I κ ≤ b
  ```

  `PhiInst`는 "이 인스턴스의 Φ(신호 어휘 포함)"이고, Exact 탐색이 대칭 제거 전에 도는 집합이다.
* **`MirrorLex`(대칭 제거 규칙 "대칭 제거").** Φ가 아니다. 증명으로 없앴다.

  ```
  exists_mirrorLex (hW : I.WF) (hm : I.mirrorOk = true) (hκ : PhiInst I fl κ) (hw : Within I κ) :
    ∃ κ', PhiInst I fl κ' ∧ MirrorLex I κ' ∧ Within I κ'
  within_iff_mirrorLex … : (∃ κ, PhiInst I fl κ ∧ Within I κ) ↔
    (∃ κ, PhiInst I fl κ ∧ MirrorLex I κ ∧ Within I κ)
  ```

  증명은 `Domain/Dominance.lean`의 `lex_leader_partial`을 쓴다. 그 정리에 필요한 재료는 넷이다.
  * 닫힘: `phiInst_map`. 거울마다 `PhiSol.map`(`Domain/PhiMirror.lean`)으로 Φ가 보존된다.
    `VocabCore.map`으로 어휘가 보존된다. 핀은 `pins_map`으로 보존되고, 여기에 `Inst.symOk`가
    쓰인다.
  * 비용: `cost_map`. 거울은 블록 수를 바꾸지 않는다.
  * 키: `mirrorLex_of_key`. `Domain/PhiMirrorTrust.lean`의 `chainSat_iff_key`·`lexLe`와 같은
    방식으로, 키 순서에서 최소인 배치가 `Same` 사슬 규칙을 만족함을 보인다. 덤프된 거울
    튜플이 `groupTuples`와 같다는 것이 조건이다. `lexLe_get`이 리스트 비교를 위치별 비교로
    바꾼다.
  * 거울 비트 `mbit`은 `gK`에 대해 불변이다(`mbit_gK`).

  `rust_mirror_rule_preserving`과 `leaderClosed_free`는 Rust 거울 규칙 일반에 대한 정리다. 여기서는
  같은 재료(`PhiSol.map`, `chainSat_iff_key`)를 덤프의 튜플 목록에 직접 맞추었다. 덤프의 튜플이
  Rust `mirror_tuples`가 만든 것과 같은지는 증명이 아니라 계산으로 확인한다(8.4절).

### 8.3 끝에서 끝 정리 (증명됨)

```
no_phiInst_of_lrat
  (h : check d finalCnf numVars = .ok r) (hok : r.ok = true) (hwf : d.inst.wf = true)
  (hm : d.inst.mirrorOk = true)
  (hl : LRAT.check proof (dimacsCnf finalCnf.toList) = true) (fl : Flags) :
  ¬ ∃ κ, PhiInst d.inst fl κ ∧ Within d.inst κ
```

가정은 계산된 판정 넷(`cnf-check`의 `ok`, `Inst.wf`, `Inst.mirrorOk`, `lrat-check`)뿐이다.
`LateHold`도, lex-leader도 가정이 아니다. 뜻은 "기본 모드 Φ(어휘 포함, 선택 규칙 묶음 `fl`은
아무것이나)의 Kind 배치 중 `max_blocks` 이하인 것은 없다"이다.

`Audit.lean`은 다음 정리의 공리를 `[propext, Classical.choice, Quot.sound]`로 고정한다.
`lexLe_get`만 `[propext, Quot.sound]`이다.
* `CnfLate`: `mem_cells`, `contrib_sound`, `contrib_complete`, `feedTuples_eval`,
  `feedTuples_complete`, `late_hold`, `lateHold_of_phi`, `no_phi_layout_of_lrat_wf'`
* `CnfVocab`: `VocabCore.map`, `cost_map`, `phiInst_map`, `lexLe_get`, `mirrorLex_of_key`,
  `exists_mirrorLex`, `within_iff_mirrorLex`, `no_phiInst_of_lrat`

`sorry`와 `native_decide`는 없다.

### 8.4 `Inst.mirrorOk` 검사 (측정)

`Inst.mirrorOk`는 두 가지를 계산한다.

1. 덤프에 나오는 거울 그룹(0 = `flip_x`, 1 = `flip_y`, 2 = 둘 다)마다 인스턴스가 대칭이다.
   레버 자리와 출력 자리가 거울을 따라 자리로 간다(`symOk`).
2. 덤프된 튜플 목록이 정확히 그룹별 `groupTuples`의 이어 붙임이다. 칸 순서는 `cells` 또는
   `length_first`의 (y, z, x) 순서 중 하나다. `groupTuples`는 거울이 움직이는 칸에 순서대로
   번호를 매기고 상을 붙인다.

`cnf-check`는 이 값을 출력하고 종료 판정(`ok && wf && mirrorOk`)에 넣는다. 7개 덤프의 결과는
다음과 같다.

| 인스턴스 | 그룹 | 튜플 | `mirrorOk` | 검사 시간(실측) |
|---|---|---|---|---|
| not | 1 | 4 | true | 0.48 s(첫 실행), 다시 돌리면 0.01 s |
| nor2 | 1 | 8 | true | 0.04 s |
| nor2_big | 3 | 84 | true | 0.55 s |
| or2 | 3 | 72 | true | 0.36 s |
| and2 | 3 | 72 | true | 0.36 s |
| nand2 | 3 | 72 | true | 0.37 s |
| xor2 | 3 | 144 | true | 1.93 s |

모두 `ALL ACCEPTED`이다. 시간은 `/usr/bin/time -p`의 real이고, 다른 세션과 CPU를 나눠 쓰는
환경에서 쟀다. not의 첫 실행은 실행 파일을 처음 읽는 비용이 섞였다.

### 8.5 `opt-check` 연결 (하지 않음, 필요한 것)

이번에도 `opt-check`에 잇지 않았다. 이유와 필요한 일은 다음과 같다.

* **덤프가 테스트 전용이다.** `exact/cnf_grounding.rs`의 `dump`는 `#[cfg(test)] mod
  cnf_grounding` 안에 있다. 그것이 쓰는 `dsl::grounding_instance`도 `#[cfg(test)]`이다. 라이브러리
  빌더(`library.rs::add_entry`)에서 쓰려면 둘을 일반 코드로 옮겨야 한다. 덤프 자체는 싸다.
  XOR2가 87 ms에 4 MB 정도다(5.1절).
* **반박 대상이 다르다.** 라이브러리의 `"lrat"` 항목은 base CNF에 저장된 게으른 절
  (`<stem>.lazy`)을 더한 CNF를 반박한다. base CNF는 확인 시점에 다시 부호화한다.
  `no_phiInst_of_lrat`는 덤프의 최종 CNF 바로 그것의 반박을 요구한다. 그래서 둘 중 하나가
  필요하다.
  * 게으른 절이 비어 있음을 확인한다. 기본 모드에서는 비어 있을 것으로 보이지만 측정하지
    않았다.
  * 게으른 절이 Φ에서 나온다는 것을 증명하고 `check`에 넣는다. 게으른 컷은 지금 6절의 "덮지
    않는 절"이다.
* **설정.** 빌더 설정(`optimize = false`, 라이브러리 끔, `refute_budget`)이 `configProblems`를
  통과해야 한다. 기본 모델 매개변수에 상자 대칭이 켜진 경우는 통과한다(5.1절의 7개가 그렇다).
  그 밖의 설정은 `UNSUPPORTED`다.
* **저장과 검사.** 항목 옆에 `<stem>.vcnf`(와 `.cnf`)를 저장한다. `opt-check`는 `"lrat"` 항목에서
  `cnf-check`의 `check`·`Inst.wf`·`Inst.mirrorOk`를 돌린다. 그런 다음 같은 최종 CNF에 대해
  `LRAT.check`를 돌린다. 지금 `opt-check`는 `LratCheck.parseDimacs`로 읽은 CNF를 쓰므로, 그것과
  `dimacsCnf`가 같다는 논증(7.5절)도 함께 남는다.
* **현재 라이브러리.** `tools/fast_opt_l2/library`에 커밋된 항목 18개는 모두 `search-tree`이고
  `"lrat"` 항목은 없다(측정). 그래서 연결해도 지금 확인할 항목이 없다. 연결하면 새 LRAT 항목을
  만들어야 하고, 그러려면 SAT 풀이가 필요하다. 이번 트랙의 범위(SAT 풀이 없음) 밖이다.

### 8.6 남은 것

* 가정: `CnfRules.lean`의 전사(인스턴스마다 `cnf-check`로 측정), Lean 컴파일 코드의 실행,
  `dimacsCnf` = `parseDimacs`(논증).
* 정의: `PhiInst`의 어휘 부분(`VocabCore`). 증명할 대상이 아니다. Lean `PhiSol`에 클래스 라벨을
  더하면 `PhiInst`가 그 확장된 Φ와 같다는 것을 보일 수 있다. 하지만 그것은 Φ의 정의를 바꾸는
  일이다.
* 덮지 않은 설정: 병합 가루, `symmetry_breaking` 등 `configProblems`가 거부하는 것(7.5절).
* `opt-check` 연결: 8.5절.
