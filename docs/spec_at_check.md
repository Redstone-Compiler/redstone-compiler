# 실제 회로의 핀별 배선 하한과 검증된 상한

`bfea03f`의 원본 27개 중 전가산기와 디코더 19개가 통과했다. 가산기 8개는
레버가 가루에 붙어 원본 그대로는 거부됐고 받침을 추가한 8개가 모두 통과했다.
[전체 결과](real_circuit_intervals.json)는 원본과 수리본을 별도 행으로 기록한다.
거부한 원본의 U는 null이다. 같은 NBT가 서로 다른 핀 계약 경로에 있을 수 있어
파일 단위로 센다. 통과한 파일에서 검사한 입력은 경로별 중복을 포함해 262,464행이다.

## 재현

저장소 루트에서 Python 3.9 이상과 Lean을 사용한다. 메모리 측정은 macOS와 Linux의
`wait4`를 이용한다. Python 패키지 설치나 SAT 실행은 필요 없다.

```sh
python3 tools/wire_bound/intervals.py
python3 tools/wire_bound/intervals.py --check
python3 tools/wire_bound/spec_at.py
(cd formal && lake build && lake exe site-export)
```

첫 명령은 대상과 감사 가드를 생성하고 검사기를 빌드한 다음 모든 원본과 수리본을
검사해 JSON을 쓴다. 두 번째는 생성물 변경 없이 다시 검증해 시각·자원 측정값을 제외한
결과가 달라지면 실패한다. 빠른 생성물 비교만 하려면 `python3 tools/wire_bound/targets.py --check`를
쓴다. 세 번째는 소규모 저장형 인증서와 두 경로의 변조 시험이다. 빌드와 감사 결과는
`sorry 0, native 0, audited 1310/1310`이었다.

* [run.py](../tools/wire_bound/run.py)는 `test/real_lns/`와 그 아래 `pins-fixed/`,
  `pins-strict/`에서 알려진 회로의 `<회로>-<블록 수>.nbt`와 동명 `.interface.json`을 읽는다.
  상대 경로에서 확장자를 뺀 값이 키다. 모르는 회로 또는 누락된 인터페이스는 오류다.
  임시 탐색 결과인 `target/real-lns/`의 파일은 검사 대상이 아니다. 로컬에서 변경 중인
  입력은 `source_status`로 표시한다. 소스 변경을 커밋한 뒤 결과를 재생성한다.
* [targets.py](../tools/wire_bound/targets.py)는 기존 원본 핀 인스턴스와 같은 파일이면 그
  이름을 재사용한다. 나머지는 `pins-fixed/`를 pf, `pins-strict/`를 ps로 줄이고 하이픈을
  기준으로 lowerCamelCase를 만들며 숫자 항목 앞에는 밑줄을 붙인다.
  예를 들어 `pfAdder8_2581`과 `psAdder8_2581`은 별개다. 기존 19개 이름을 유지해
  31개 기하, 62개 배선 정리가 됐다. 같은 호스트의 `lake env lean RedstoneFormal/SpecWireInst.lean`은
  의존성 빌드 후 0.56초에서 0.76초로 늘었다. 생성 대상은 이 파일과 `SpecAtCheck.lean` 및
  `Audit.lean`의 표시된 구간이다.
* `source_contract`는 파일 출처다. `phiPins_occupied_box`는 점유 상자, `phiPins_nbt_box`는
  NBT 전체 상자의 수평 경계에 모든 레버가 있는지 나타낸다. 둘 다 별도 관측값이다.
  `SpecAtK` 자체는 수평 경계를 요구하지 않는다. 배선 하한 L은 해당 파일의 `WireInst.wire`
  값이다. [배선 하한 문서](wire_lower_bound.md)의 기존 종합 하한에는 다른 논리도 포함된다.

## 판정 표

프로세스 시작, JSON 해석, 후보 계산과 검사를 포함한 벽시계 시간이다. Rust 검증과 동시에 측정했으며 첫 실행에는 실행 파일을 처음 여는 비용도 들어간다. 원본 가산기의 거부 사유는 모두 레버 받침 위반이다.

| 입력 | 구분 | L | 블록 | U | 판정 | ms |
|---|---|---:|---:|---:|---|---:|
| fa-exopt-62 | 원본 | 14 | 62 | 62 | PASS | 942.9 |
| fa-ex13x7-109 | 원본 | 20 | 109 | 109 | PASS | 52.0 |
| fa-baseline-264 | 원본 | 40 | 264 | 264 | PASS | 60.0 |
| adder2-583 | 원본 | 68 | 583 | — | REJECT | 37.7 |
| adder2-583 | 수리 | 68 | 587 | 587 | PASS | 63.0 |
| adder8-2791 | 원본 | 174 | 2791 | — | REJECT | 70.6 |
| adder8-2791 | 수리 | 174 | 2807 | 2807 | PASS | 21075.7 |
| dec-native-350 | 원본 | 21 | 350 | 350 | PASS | 39.9 |
| dec-matrix-2413 | 원본 | 109 | 2413 | 2413 | PASS | 128.5 |
| dec-whole-exact-3090 | 원본 | 178 | 3090 | 3090 | PASS | 153.3 |
| dec-voxel-2003 | 원본 | 103 | 2003 | 2003 | PASS | 109.9 |
| pins-fixed/fa-baseline-322 | 원본 | 55 | 322 | 322 | PASS | 74.5 |
| pins-fixed/fa-baseline-412 | 원본 | 60 | 412 | 412 | PASS | 81.6 |
| pins-fixed/adder2-599 | 원본 | 82 | 599 | — | REJECT | 41.9 |
| pins-fixed/adder2-599 | 수리 | 82 | 603 | 603 | PASS | 64.0 |
| pins-fixed/adder2-643 | 원본 | 82 | 643 | — | REJECT | 39.8 |
| pins-fixed/adder2-643 | 수리 | 82 | 647 | 647 | PASS | 67.4 |
| pins-fixed/adder8-2581 | 원본 | 200 | 2581 | — | REJECT | 69.0 |
| pins-fixed/adder8-2581 | 수리 | 200 | 2597 | 2597 | PASS | 19771.4 |
| pins-fixed/adder8-2909 | 원본 | 200 | 2909 | — | REJECT | 56.6 |
| pins-fixed/adder8-2909 | 수리 | 200 | 2925 | 2925 | PASS | 18871.7 |
| pins-fixed/dec-matrix-2467 | 원본 | 112 | 2467 | 2467 | PASS | 186.8 |
| pins-fixed/dec-matrix-2627 | 원본 | 119 | 2627 | 2627 | PASS | 161.6 |
| pins-fixed/dec-whole-exact-3830 | 원본 | 242 | 3830 | 3830 | PASS | 230.5 |
| pins-fixed/dec-whole-exact-4060 | 원본 | 242 | 4060 | 4060 | PASS | 178.8 |
| pins-fixed/dec-voxel-2174 | 원본 | 112 | 2174 | 2174 | PASS | 140.9 |
| pins-fixed/dec-voxel-2254 | 원본 | 116 | 2254 | 2254 | PASS | 128.2 |
| pins-strict/fa-baseline-384 | 원본 | 65 | 384 | 384 | PASS | 35.0 |
| pins-strict/adder2-599 | 원본 | 82 | 599 | — | REJECT | 23.4 |
| pins-strict/adder2-599 | 수리 | 82 | 603 | 603 | PASS | 45.2 |
| pins-strict/adder8-2581 | 원본 | 200 | 2581 | — | REJECT | 36.8 |
| pins-strict/adder8-2581 | 수리 | 200 | 2597 | 2597 | PASS | 17545.1 |
| pins-strict/dec-matrix-2739 | 원본 | 125 | 2739 | 2739 | PASS | 188.6 |
| pins-strict/dec-whole-exact-3862 | 원본 | 244 | 3862 | 3862 | PASS | 308.1 |
| pins-strict/dec-voxel-2570 | 원본 | 135 | 2570 | 2570 | PASS | 160.4 |

아래는 8비트 수리본의 프로세스 8개 병렬 측정이다. 힌트 생성과 행 검사는 첫 프로세스에서 전체 범위에 고르게 놓인 64개 입력을 따로 측정한 평균이다. RSS는 단일 프로세스 최고치 중 최댓값이다.

| 수리본 | 입력 수 | 힌트 µs/행 | 검사 µs/행 | RSS MiB |
|---|---:|---:|---:|---:|
| adder8-2791 | 65536 | 26.8 | 1857.1 | 47.2 |
| pins-fixed/adder8-2581 | 65536 | 20.6 | 1192.0 | 47.3 |
| pins-fixed/adder8-2909 | 65536 | 154.4 | 3081.1 | 47.1 |
| pins-strict/adder8-2581 | 65536 | 21.9 | 1465.8 | 47.2 |

## 판정의 의미와 한계

[SpecAtCheck.lean](../formal/RedstoneFormal/SpecAtCheck.lean)의
`RedstoneFormal.Spec.Pinned.checkStream_sound`는 다음과 같다.

```lean
theorem checkStream_sound {t : Target} {c : Cert} {workers : Nat} {hint : Nat → State}
    (h : checkStream t c workers hint = true) :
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
* 작업자 수가 양수이면 입력 x는 반드시 `x % workers` 조각에 있다. 이 사실을 위 정리가
  사용한다. 프로세스마다 같은 JSON 바이트와 작업자 수를 넘기고 지정된 조각 번호와
  입력 수, 17개 종류별 블록 수, 하한 및 종료 코드를 모두 비교한다. 조각 하나는
  `PART`만 출력한다. 단일 프로세스 실행은 `formal/.lake/build/bin/spec-at-check --stream 파일.layout.json`,
  병렬도 조절은 `intervals.py --workers 4`처럼 한다. 조각 수는 1부터 64까지다.
* 기존 `Pinned.check_sound`도 같은 결론이다. 작은 회로에서 `--generate`로 저장하는
  JSON은 `layout`, 단계 배열 `stages`와 행별 `rows`를 담는다. 두 경로의 레이아웃은
  이름, NBT 상자 크기, 비트 순서의 inputs, 함수 순서의 outputs, 블록 수 count와
  `Search.kindIdx` 배열 kinds를 담는다. 인덱스는 `(x * sy + y) * sz + z`다.
  상태는 가루 0–15, 레버·토치·리피터 0/1, 저장형의 나머지 칸은 0이다.
* 신뢰 범위에는 NBT 및 인터페이스 변환, JSON 해석, 컴파일된 Lean 실행, 동일 입력에 대한
  조각 수합이 들어간다. 각 파일의 SHA-256을 기록한다. 커널은 일반 건전성 정리를 검사했다.
  개별 NBT의 바이트부터 시작하는 커널 증명, 최소성, 실제 게임의 틱·잠금·소손 판정은
  범위 밖이다. 미지원 블록은 outside-fragment, 받침은 부품별 support, 핀은 pins 또는
  pin mismatch, 단계는 stage, 안정 상태는 state, 오출력은 output으로 구별한다.
  거부는 다른 실현 가능한 배치가 없다는 뜻이 아니다.

## 받침 수리와 음성 대조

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
