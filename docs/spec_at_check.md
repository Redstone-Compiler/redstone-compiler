# 실제 회로의 핀별 배선 하한과 검증된 상한

현재 저장된 원본 27개 중 전가산기와 디코더 19개가 통과했다. 가산기 8개는
레버가 가루에 붙어 원본 그대로는 거부됐고 받침을 추가한 8개가 모두 통과했다.
[전체 결과](real_circuit_intervals.json)는 원본과 수리본을 별도 행으로 기록한다.
거부한 원본의 U는 null이다. 같은 NBT가 서로 다른 핀 계약 경로에 있을 수 있어
파일 단위로 센다. 통과한 파일에서 검사한 입력은 경로별 중복을 포함해 262,464행이다.

정적 판정은 입력 전환 시의 동작까지 보장하지 않는다. [연속 구동 감사](real_circuit_lns.md)에서
이전 2,581블록 배치와 두 수리본이 같은 반례에서 실패했다. 이 보고서는 두 핀 계약 모두
2,767블록 배치로 교체한 뒤 다시 측정한 결과다.

## 재현

저장소 루트에서 Python 3.9 이상과 Lean을 사용한다. 메모리 측정은 macOS와 Linux의
`wait4`를 이용한다. Python 패키지 설치나 SAT 실행은 필요 없다.

```sh
python3 tools/wire_bound/intervals.py --check
python3 tools/wire_bound/shared.py --check
python3 tools/wire_bound/spec_at.py
python3 tools/wire_bound/test_intervals.py
(cd formal && lake build && lake exe site-export)
```

두 `--check` 명령은 검사기를 빌드하고 전수 검사를 재실행한다. 측정값을 제외한
결과가 커밋된 JSON과 달라지면 실패한다. 첫 번째는 기본 보고서 35행, 두 번째는
[공유 받침 보고서](real_circuit_shared.json) 8행을 검사한다. `spec_at.py`는 저장형과
스트리밍 검사기의 변조 시험을, `test_intervals.py`는 응답 해석과 방향 및 전원 차이
검사를 실행한다. Lean 빌드와 감사 결과는 `sorry 0, native 0, audited 1312/1312`였다.

새 고정 파일을 추가할 때는 `python3 tools/wire_bound/intervals.py`로 검사 대상과
감사 가드, 기본 보고서를 갱신한다. 이어서 `python3 tools/wire_bound/shared.py`로
공유 받침 보고서를 갱신한다. 생성된 Lean 파일만 대조하려면
`python3 tools/wire_bound/targets.py --check`를 쓴다.

* [run.py](../tools/wire_bound/run.py)는 `test/real_lns/`와 그 아래 `pins-fixed/`,
  `pins-strict/`에서 알려진 회로의 `<회로>-<블록 수>.nbt`와 동명 `.interface.json`을 읽는다.
  상대 경로에서 확장자를 뺀 값이 키다. 모르는 회로 또는 누락된 인터페이스는 오류다.
  임시 탐색 결과인 `target/real-lns/`의 파일은 검사 대상이 아니다. 로컬에서 변경 중인
  입력은 `source_status`로 표시한다. 소스 변경을 커밋한 뒤 결과를 재생성한다.
* [targets.py](../tools/wire_bound/targets.py)는 기존 원본 핀 인스턴스와 같은 파일이면 그
  이름을 재사용한다. 나머지는 `pins-fixed/`를 pf, `pins-strict/`를 ps로 줄이고 하이픈을
  기준으로 lowerCamelCase를 만들며 숫자 항목 앞에는 밑줄을 붙인다.
  예를 들어 `pfAdder8_2767`과 `psAdder8_2767`은 별개다. 기존 19개 이름을 유지해
  이름공간 31개와 배선 정리 62개가 됐다. 함수, 순서가 있는 입력과 출력 좌표, 지정된
  부착 면이 모두 같은 경우를 합치면 고유한 핀 배치는 22개다. 같은 호스트의 `lake env lean RedstoneFormal/SpecWireInst.lean`은
  의존성 빌드 후 0.56초에서 0.76초로 늘었다. 생성 대상은 이 파일과 `SpecAtCheck.lean` 및
  `Audit.lean`의 표시된 구간이다.
* `source_contract`는 파일 출처다. `phiPins_occupied_box`는 점유 상자, `phiPins_nbt_box`는
  NBT 전체 상자의 수평 경계에 모든 레버가 있는지 나타낸다. 둘 다 별도 관측값이다.
  `SpecAtK` 자체는 수평 경계를 요구하지 않는다. 배선 하한 L은 해당 파일의 `WireInst.wire`
  값이다. [배선 하한 문서](wire_lower_bound.md)의 기존 종합 하한에는 다른 논리도 포함된다.

## 판정 표

벽시계 시간은 프로세스 시작, JSON 해석, 후보 계산과 검사를 포함한다.
8비트에는 `--workers 10`를 사용했고 입력 조합이 16개 이하인 회로는 작업 하나로
검사했다. 원본 가산기의 거부 사유는 모두 레버 받침 위반이다.

| 입력 | 구분 | L | 블록 | U | 판정 | ms |
|---|---|---:|---:|---:|---|---:|
| fa-exopt-62 | 원본 | 14 | 62 | 62 | PASS | 883.3 |
| fa-ex13x7-109 | 원본 | 20 | 109 | 109 | PASS | 23.9 |
| fa-baseline-264 | 원본 | 40 | 264 | 264 | PASS | 28.4 |
| adder2-583 | 원본 | 68 | 583 | — | REJECT | 21.5 |
| adder2-583 | 수리 | 68 | 587 | 587 | PASS | 42.0 |
| adder8-2791 | 원본 | 174 | 2791 | — | REJECT | 27.3 |
| adder8-2791 | 수리 | 174 | 2807 | 2807 | PASS | 9535.3 |
| dec-native-350 | 원본 | 21 | 350 | 350 | PASS | 30.5 |
| dec-matrix-2413 | 원본 | 109 | 2413 | 2413 | PASS | 104.0 |
| dec-whole-exact-3090 | 원본 | 178 | 3090 | 3090 | PASS | 128.7 |
| dec-voxel-2003 | 원본 | 103 | 2003 | 2003 | PASS | 90.1 |
| pins-fixed/fa-baseline-322 | 원본 | 55 | 322 | 322 | PASS | 31.0 |
| pins-fixed/fa-baseline-412 | 원본 | 60 | 412 | 412 | PASS | 33.0 |
| pins-fixed/adder2-599 | 원본 | 82 | 599 | — | REJECT | 21.8 |
| pins-fixed/adder2-599 | 수리 | 82 | 603 | 603 | PASS | 42.8 |
| pins-fixed/adder2-643 | 원본 | 82 | 643 | — | REJECT | 21.3 |
| pins-fixed/adder2-643 | 수리 | 82 | 647 | 647 | PASS | 45.0 |
| pins-fixed/adder8-2767 | 원본 | 200 | 2767 | — | REJECT | 27.2 |
| pins-fixed/adder8-2767 | 수리 | 200 | 2783 | 2783 | PASS | 8659.3 |
| pins-fixed/adder8-2909 | 원본 | 200 | 2909 | — | REJECT | 27.6 |
| pins-fixed/adder8-2909 | 수리 | 200 | 2925 | 2925 | PASS | 9381.3 |
| pins-fixed/dec-matrix-2467 | 원본 | 112 | 2467 | 2467 | PASS | 107.6 |
| pins-fixed/dec-matrix-2627 | 원본 | 119 | 2627 | 2627 | PASS | 115.1 |
| pins-fixed/dec-whole-exact-3830 | 원본 | 242 | 3830 | 3830 | PASS | 164.3 |
| pins-fixed/dec-whole-exact-4060 | 원본 | 242 | 4060 | 4060 | PASS | 185.4 |
| pins-fixed/dec-voxel-2174 | 원본 | 112 | 2174 | 2174 | PASS | 104.4 |
| pins-fixed/dec-voxel-2254 | 원본 | 116 | 2254 | 2254 | PASS | 101.8 |
| pins-strict/fa-baseline-384 | 원본 | 65 | 384 | 384 | PASS | 35.2 |
| pins-strict/adder2-599 | 원본 | 82 | 599 | — | REJECT | 22.7 |
| pins-strict/adder2-599 | 수리 | 82 | 603 | 603 | PASS | 44.0 |
| pins-strict/adder8-2767 | 원본 | 200 | 2767 | — | REJECT | 27.6 |
| pins-strict/adder8-2767 | 수리 | 200 | 2783 | 2783 | PASS | 8693.5 |
| pins-strict/dec-matrix-2739 | 원본 | 125 | 2739 | 2739 | PASS | 119.2 |
| pins-strict/dec-whole-exact-3862 | 원본 | 244 | 3862 | 3862 | PASS | 170.0 |
| pins-strict/dec-voxel-2570 | 원본 | 135 | 2570 | 2570 | PASS | 116.1 |

힌트 생성과 행 검사 시간은 병렬 검사 전에 전체 범위에 고르게 놓인 64개 입력에서
따로 측정한 평균이다. RSS는 작업자 전체가 포함된 단일 Lean 프로세스의 최고치다.
기본 보고서 v2의 `measurement.process_rss_bytes`는 이전 버전의 개별 작업자 메모리와
측정 범위가 다르다.

| 수리본 | 입력 수 | 힌트 µs/행 | 검사 µs/행 | RSS MiB |
|---|---:|---:|---:|---:|
| adder8-2791 | 65536 | 20.6 | 1179.3 | 102.4 |
| pins-fixed/adder8-2767 | 65536 | 19.9 | 1196.5 | 109.8 |
| pins-fixed/adder8-2909 | 65536 | 20.6 | 1234.1 | 105.3 |
| pins-strict/adder8-2767 | 65536 | 19.2 | 1173.7 | 105.5 |

## 판정의 의미와 한계

[SpecAtCheck.lean](../formal/RedstoneFormal/SpecAtCheck.lean)의
`RedstoneFormal.Spec.Pinned.checkParallel_sound`는 다음과 같다.

```lean
theorem checkParallel_sound {t : Target} {c : Cert} {workers : Nat} {hint : Nat → Array Nat}
    (h : checkParallel t c workers hint = true) :
    let w := arrWorld t.I.box c.layout
    SpecAtK t.I t.lev t.out t.ld t.od w ∧
      t.lower ≤ blocks w t.I.box.cells ∧ blocks w t.I.box.cells = c.count
```

* `Target.wire`에 인스턴스별 정리를 직접 넣는다. `lev`, `out`, `ld`, `od`, 함수와 하한은
  정리의 타입과 일치해야 한다. `nearby_of_feed`가 여섯 면과 여덟 계단 이웃으로 충분함을
  보이며 `stageOK_sound`가 단계 부등식에서 `GateAcyclic`을 얻는다. 각 입력의 안정 상태와
  출력을 검사한 뒤 안정 상태의 존재와 유일성, 진리표와 가산기의 주기성을 사용해 모든
  자연수 입력과 모든 안정 상태로 확장한다.
* [SpecAtHints.lean](../formal/RedstoneFormal/SpecAtHints.lean)은 각 가루 칸에서 14칸 이내의
  구동원을 미리 찾고 단계 순으로 게이트와 가루의 후보 값을 계산한다. 한 행씩 생성해
  `settledOn`과 모든 출력을 독립적으로 다시 판정한다. 생성기의 정확성을 가정하지 않는다.
  `List.range`는 입력 번호만 담는다. 전체 입력의 상태 배열을 보관하지 않는다.
* 작업자 수가 양수이면 입력 x는 반드시 `x % workers` 조각에 있다.
  `checkParallel_eq_checkStream`은 작업마다 별도로 만든 상자와 블록 배열이 같은
  배치를 나타내며, 모든 작업의 논리곱이 순차적인 `checkStream` 결과와 같음을 보인다.
  하나의 Lean 프로세스가 전체 배치를 한 번 읽고 모든 결과를 모은다.
  `formal/.lake/build/bin/spec-at-check --parallel 12 < 파일.layout.json`으로 직접
  실행할 수 있다. 작업 수는 1부터 64까지다. 진단용 `--part`의 부분 통과는 보고서에서
  전체 통과로 인정하지 않는다. Python은 종료 코드, 17종 블록 수, 하한, 작업 수와
  전체 입력 수를 대조한다.
* 기존 `Pinned.check_sound`도 같은 결론이다. 작은 회로에서 `--generate`로 저장하는
  JSON은 `layout`, 단계 배열 `stages`와 행별 `rows`를 담는다. 두 경로의 레이아웃은
  이름, NBT 상자 크기, 비트 순서의 inputs, 함수 순서의 outputs, 블록 수 count와
  `Search.kindIdx` 배열 kinds를 담는다. 인덱스는 `(x * sy + y) * sz + z`다.
  상태는 가루 0–15, 레버·토치·리피터 0/1, 저장형의 나머지 칸은 0이다.
* 신뢰 범위에는 NBT 및 인터페이스 변환, JSON 해석, 컴파일된 Lean 실행과
  보고서 작성이 들어간다. 병렬 판정 수합은 Lean 정리로 검증했다. 각 파일의 SHA-256을 기록한다. 커널은 일반 건전성 정리를 검사했다.
  개별 NBT의 바이트부터 시작하는 커널 증명, 최소성, 실제 게임의 틱·잠금·소손 판정은
  범위 밖이다. 미지원 블록은 outside-fragment, 받침은 부품별 support, 핀은 pins 또는
  pin mismatch, 단계는 stage, 안정 상태는 state, 오출력은 output으로 구별한다.
  거부는 다른 실현 가능한 배치가 없다는 뜻이 아니다.

## 받침 수리와 변조 시험

[mount.py](../tools/wire_bound/mount.py)는 기존 옆 고체를 우선하고 없으면 빈 옆 칸에
고체를 추가한다. 같은 비용이면 −x를 우선한다. 이번 파일은 모두 −x로 붙일 수 있었다.
원본 핀 좌표와 출력은 보존했다. 2비트는 +4, 8비트는 +16으로 자유 핀 결과가
[기존 실험 7절](real_circuit_lns.md)과 일치한다. 고체가 없던 레버는 인스턴스에서
`ld = none`이므로 같은 배선 하한을 적용한다. **부착 방향이 바뀌어 원래 LNS의
엄격 계약을 보존했다고 볼 수 없다.** 수리 NBT와 인터페이스는 `target/spec-at/mounted/`에
경로별로 생성하며 다시 읽은 NBT의 블록 수로 U를 계산한다.

저장형을 통과한 원본 19개에 각각 받침 삭제와 수 보정, 출력 반전, 레버 힌트 반전,
출력 핀 교환, 고체 힌트 변경, 단계 초기화를 적용한 114건을 거부했다. 62블록
전가산기의 (0, 1, 2) 리피터를 반대로 돌리면 8행이 안정돼도 두 행이 틀린다.
스트리밍 경로에서도 이 사례, 받침 삭제, 핀 교환을 거부했다. 109블록 전가산기에서
(0, 7, 1)의 가루만 지우면 **입력 5 한 행만** 틀린다. 단일 실행과 세 조각 실행에서
모두 잡았다. 세 조각 중 둘은 부분 통과했고 나머지 한 조각이 입력 5를 보고했다.

병렬 검사는 작업 1, 3, 8, 64개에서 정상 입력을 통과시켰고 같은 변조를 거부했다.
한 행만 틀리는 입력에서는 언제나 5를, 두 행이 틀리는 입력에서는 처음 틀리는 3을 보고했다.

## Rust 시뮬레이터와의 대조

[SwitchGap 조건](lean_differential_p1.md)에 따라 레버의 받침이 아닌 이웃 고체에
토치가 붙거나 그 고체를 리피터가 읽으면 Rust의 약전원 처리로 두 모델의 결과가
갈릴 수 있다. `switch_gap`에 해당 좌표를, `rust_lean_divergence_risk`에 위험 여부를
기록한다. 이 표시는 Lean 판정을 바꾸지 않는다. 현재 원본과 두 수리 방식의 43개 행에서
이 패턴은 발견되지 않았다. 다른 원인까지 포함한 두 모델의 동등성을 보장하지는 않는다.

수리 전후의 레버 좌표와 인터페이스 파일을 대조한다. 각 새 받침에는 이웃 가루와
그 받침을 읽는 토치·리피터 좌표를 기록한다. `test_intervals.py`는 합성 NBT에서
네 방향의 레버·벽 토치·리피터를 읽어 고정한 방향 표와 대조한다. 이 시험은 Python
변환기만 실행한다. 실제 수리본의 Rust 실험은 [공유 받침 문서](shared_mounts.md)에 있다.
