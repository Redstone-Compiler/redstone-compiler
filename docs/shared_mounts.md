# 가산기 레버 두 개에 받침 하나 쓰기

> 과거 실험의 환경변수 명령은 [설정 변환 도구](../tools/spec_search/README.md#실험-설정)로 JSON으로 옮긴 뒤 실행한다.
> 최신 프로필과 하한은 [Spec 탐색](spec_search.md)에서 확인할 수 있다.


[기본 측정](spec_at_check.md)의 가산기 수리는 입력마다 고체를 하나씩 놓는다.
현재 가산기 고정 파일 8개에서는 두 칸 떨어진 레버가 쌍을 이루므로 중간 빈칸에
고체를 놓고 서로 마주 보는 방향으로 레버를 붙일 수 있다. 이때 받침의 추가
비용이 절반이 된다. 아래 표에서 U는 받침을 포함한 전체 블록 수다.
[공유 받침 보고서](real_circuit_shared.json)에 원본과 수리본의 SHA-256,
인터페이스 지문, 레버별 변경 내역과 검사 결과를 기록했다.

| 원본 | 배선 하한 L | 개별 받침 U | 공유 받침 U | 점유 상자 경계 레버 수 (원본 → 공유) |
|---|---:|---:|---:|---:|
| adder2-583 | 68 | 587 | 585 | 2 → 2 |
| adder8-2791 | 174 | 2807 | 2799 | 0 → 0 |
| pins-fixed/adder2-599 | 82 | 603 | 601 | 2 → 2 |
| pins-fixed/adder2-643 | 82 | 647 | 645 | 2 → 2 |
| pins-fixed/adder8-2767 | 200 | 2783 | 2775 | 0 → 0 |
| pins-fixed/adder8-2909 | 200 | 2925 | 2917 | 0 → 0 |
| pins-strict/adder2-599 | 82 | 603 | 601 | 2 → 2 |
| pins-strict/adder8-2767 | 200 | 2783 | 2775 | 0 → 0 |

## 정적 입력과 입력 전이

공유 받침의 전기적 영향은 배치만으로 판정하기 어렵다. 컴파일된 Lean 검사기로
2비트 파일마다 16개, 8비트 파일마다 65,536개 입력에서 정착 상태와 합을 확인했다.
NBT는 6종이며 같은 NBT가 두 경로에 있는 경우도 파일별로 세어 총 262,208개
정적 입력을 검사했다.

이전 8비트 배치 `adder8-2581`은 Rust 정적 전수 검사와 289회 연속 구동을
통과했지만, 무작위로 입력을 25,000회 바꿨을 때 25회 실패했다.
예를 들어 (63, 60)에서 (93, 162)로 바꾸면 255 대신 127이 나왔다.
개별 받침 2,597블록과 공유 받침 2,589블록 수리본도 정적 검사에는 통과했으나
전이 검사에서 실패했다. 이에 따라 해당 배치를 두 경로에서 모두 제외하고
같은 핀을 쓰는 `fixed2/step-02767`으로 교체했다. [LNS 실험](real_circuit_lns.md)
11.7절에 반례와 검사 조건을 기록했다.

교체한 [2,767블록 원본의 Rust 검사 기록](../test/real_lns/pins-fixed/adder8-2767.verification.json)에서
정적 입력 65,536개, 기존 연속 구동 289회, 반례 4쌍, 시드를 고정한 추가 구동
100,000회가 모두 통과했다. 이 원본은 레버가 가루에 붙어 있어 Lean의 받침
검사에서는 거부된다.

## 재현

저장소 루트에서 다음 명령 하나로 커밋된 보고서를 검증할 수 있다.
이전 실행에서 만든 파일이 없어도 된다.

```sh
python3 tools/wire_bound/shared.py --check
```

`--check`는 Lean 대상 목록과 원본 파일의 지문을 확인한 뒤 수리본을 다시 만든다.
`target/spec-at/shared/`에 NBT나 인터페이스가 이미 있으면 바이트 단위로
대조하고, 없으면 새로 쓴다. 전수 검사 후 `measurement`를 제외한 모든 필드를
커밋된 보고서와 대조한다. 검사 시간과 메모리 사용량은 실행마다 달라질 수 있다.
성공하면 이번 실행의 결과를 `target/spec-at/shared.json`에도 남긴다.

기준을 갱신할 때는 Lean 대상을 먼저 동기화하고 `python3 tools/wire_bound/shared.py`를
실행한다. 이 명령은 수리본과 공유 받침 보고서를 덮어쓴다. 기본 측정 JSON과 원본
NBT는 그대로 둔다. 수리 과정에서 쌍을 만들지 못하거나 점유 범위나 레버 좌표가
바뀌면 실패한다. 임의의 배치에서 가능한 모든 짝 조합을 탐색하지는 않는다.

공유 받침 8개를 Rust에서 별도로 확인하려면 다음과 같이 실행한다.

```sh
RL_VERIFY="$(python3 -c 'import json; print(",".join(r["circuit"]+":"+r["nbt"] for r in json.load(open("target/spec-at/shared.json"))["rows"]))')" \
  RL_EXHAUSTIVE=1 RL_WALK_STEPS=5000 cargo test --release --no-default-features --lib real_lns_verify -- --ignored --nocapture
```

교체한 8비트 배치의 수리 방식 두 가지를 비교하려면 위의 `shared.py --check`로
공유 받침을 만든 뒤 아래 명령을 실행한다. 두 경로가 같은 NBT를 쓰므로
`pins-fixed`의 개별 받침과 공유 받침을 한 번씩 검사한다.

```sh
python3 tools/wire_bound/intervals.py --check
RL_VERIFY=adder8:target/spec-at/mounted/pins-fixed/adder8-2767.nbt,adder8:target/spec-at/shared/pins-fixed/adder8-2767.nbt \
  RL_EXHAUSTIVE=1 RL_WALK_STEPS=5000 cargo test --release --no-default-features --lib real_lns_verify -- --ignored --nocapture
```

`shared.py --check`는 Lean 검사 결과와 수리 산출물을 재검증한다. Rust 명령은
정적 입력 전수 검사 외에 2비트에서 순서 있는 256쌍을, 8비트에서 기존의 연속
구동 289회와 반례 4쌍을 검사한다. `RL_WALK_STEPS=5000`은 8비트 파일마다
시드를 고정한 입력열 20개를 각각 5,000회씩 추가 구동한다. 8비트의 모든 입력
전이나 게임의 실제 틱에 관한 보장은 없다.

핀 좌표와 점유 상자는 그대로이며 레버 부착 면은 바뀐다. 2비트에서 경계에 있던
레버 2개가 유지되지만 4개 전부가 경계에 있어야 하는 규칙을 충족하지는 않는다.
경로의 fixed와 strict는 파일의 출처다. 위 구간은 레버 방향을 고정하지 않은
`SpecAtK`에 한정된다. LNS의 핀 계약 유지나 블록 수의 최적성은 주장하지 않는다.
검사기 건전성 정리와 신뢰 가정은 [기본 측정](spec_at_check.md)과 같다.
