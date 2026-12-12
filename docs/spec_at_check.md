# 실제 회로의 고정 핀 인증서 검사

기준 커밋 `868833b`의 전가산기 2개와 디코더 3개가 각자의 핀과 부착 방향에서
`SpecAtK` 검사를 통과했다. 입력은 총 64행이다. 2비트 가산기는 레버 4개가 모두
가루에 붙어 있어 거부됐다. 이 판정은 [배선 하한](wire_lower_bound.md) 5.2절의
파일별 핀 기하에 적용된다. 핀을 옮긴 새 배치에는 그 배치의 인스턴스를 써야 한다.

## 재현

저장소 루트에서 Lean 도구가 PATH에 있는 환경으로 실행한다. Python은 표준 라이브러리만 쓴다.

```sh
(cd formal && lake build && lake build spec-at-check && lake exe site-export)
python3 tools/wire_bound/spec_at.py
formal/.lake/build/bin/spec-at-check target/spec-at/fa-exopt-62.json
```

Python이 원본 NBT와 같은 이름의 `.interface.json`을 읽는다.
`target/spec-at/` 아래의 `*.layout.json`을 입력으로 `spec-at-check --generate`가
인증서를 생성한다. 별도 프로세스로 인증서 파일을 다시 읽어 판정한다. 스크립트는
기대한 판정이나 거부 사유가 하나라도 다르면 실패한다. 각 정상 파일의 실행 시간은
한 번 측정한 `verify` 시간이며 JSON 파싱, 힌트 생성과 프로세스 시작은 제외했다.

| 파일 | WireInst | 배선 하한 | 블록 | 리피터 | 입력 행 | 판정 | ms |
|---|---|---:|---:|---:|---:|---|---:|
| fa-exopt-62 | faExopt | 14 | 62 | 8 | 8 | 통과 | 0.707 |
| fa-ex13x7-109 | faEx13x7 | 20 | 109 | 19 | 8 | 통과 | 1.112 |
| dec-native-350 | decNative | 21 | 350 | 47 | 16 | 통과 | 7.637 |
| pins-fixed/dec-matrix-2627 | pfDecMatrix_2627 | 119 | 2627 | 172 | 16 | 통과 | 59.142 |
| pins-fixed/dec-voxel-2254 | pfDecVoxel_2254 | 116 | 2254 | 152 | 16 | 통과 | 57.695 |
| pins-fixed/adder2-643 | adder2 | 82 | 643 | 40 | 16 | 받침 위반 | — |

하한 열은 `SpecWireInst`의 `wire`만 사용한다. 예를 들어 62블록 전가산기의 기존
종합 하한 17에는 별도 논리가 포함된다. 거부된 가산기의 블록 수 643은 이 문제의
실현 가능한 상한으로 인증되지 않았다. 지원하지 않는 종류로 건너뛴 파일은 0개다.

## 정리와 신뢰 범위

[SpecAtCheck.lean](../formal/RedstoneFormal/SpecAtCheck.lean)의
`RedstoneFormal.Spec.Pinned.check_sound`는 다음과 같다.

```lean
theorem check_sound {t : Target} {c : Cert} (h : check t c = true) :
    let w := arrWorld t.I.box c.layout
    SpecAtK t.I t.lev t.out t.ld t.od w ∧
      t.lower ≤ blocks w t.I.box.cells ∧ blocks w t.I.box.cells = c.count
```

* `target?`가 각 `SpecWireInst`의 `lev`, `out`, `ld`, `od`를 직접 참조한다.
  `Target.wire`에 그 인스턴스의 정리를 넣으므로 함수나 핀, 하한이 맞지 않으면
  타입 검사를 통과할 수 없다. 출력 진리표는 검사기에서 정한다.
* `nearby_of_feed`는 모든 신호 관계가 여섯 면과 여덟 계단 이웃에 포함됨을 보인다.
  `stageOK_sound`는 이 범위의 단계 부등식과 토치 받침 검사에서 `GateAcyclic`을 얻는다.
  각 입력에 대해 `settledOn`과 출력값을 확인하고, 안정 상태의 존재와 유일성 및 입력의
  주기성을 이용해 모든 자연수 입력과 모든 안정 상태로 확장한다.
* Lean 커널이 일반 건전성 정리를 검증했다. 파일별 `check = true`는 컴파일한 실행 파일이
  판정했다. NBT 변환, JSON 해석과 컴파일된 실행을 신뢰한다. 각 NBT에 대한 커널 내부의
  개별 참 증명, 최소성, 실제 게임의 틱 지연·잠금·소손 동작은 이 결과에 포함되지 않는다.
  힌트 생성이 실패하거나 검사가 거부돼도 다른 배치의 존재 여부는 알 수 없다.
* `lake build`와 `lake exe site-export` 통과. `sorry 0, native 0, audited 1285/1285`.
  새 가드는 `nearby_of_feed`, `stageOK_sound`, `mountOK_sound`, `check_sound`이다.

## 형식과 음성 대조

인증서 JSON의 `layout`은 대상 이름 `name`, NBT 상자 `size=[sx,sy,sz]`, 비트 순서의
`inputs`와 함수 순서의 `outputs` 좌표 배열, `Search.kindIdx` 번호 배열 `kinds`,
주장한 블록 수 `count`를 담는다. NBT 좌표를 컴파일러 순서로 바꾼 뒤 선형 인덱스
`(x * sy + y) * sz + z`를 사용한다. `stages`는 칸별 자연수 단계다.
`rows[x]`는 입력 x에서 가루의 세기 0–15, 레버·토치·리피터의 켜짐 0/1,
나머지 칸의 0을 담는 배열이다. S0에는 천장 레버가 없고 리피터는 입력 방향만 사용한다.

통과한 5개 파일 각각에서 받침 삭제와 블록 수 보정, 출력 힌트 반전, 입력 레버 힌트 반전,
출력 핀 순서 반전, 고체 칸 힌트 변경, 단계 전체 초기화를 따로 적용했다. 30개 모두
거부됐다. 추가로 62블록 전가산기의 (0, 1, 2) 리피터를 반대로 돌리고 힌트를 새로 생성했다.
8행이 모두 안정 상태였지만 입력 3에서 합이 1이고 자리올림이 0이어서 출력 검사에서 거부됐다.
