# 가산기 레버 두 개에 받침 하나 쓰기

[기본 측정](spec_at_check.md)의 가산기 수리는 입력마다 고체를 하나씩 놓는다.
`bfea03f`의 가산기 8개에서는 두 칸 떨어진 레버가 쌍을 이루므로 중간 빈칸에
고체를 놓고 서로 마주 보는 방향으로 레버를 붙일 수 있다. 이때 받침의 추가
비용이 절반이 된다. 아래 표에서 U는 받침을 포함한 전체 블록 수다.

| 원본 | 배선 하한 L | 개별 받침 U | 공유 받침 U | 점유 상자 경계 레버 수 (원본 → 공유) |
|---|---:|---:|---:|---:|
| adder2-583 | 68 | 587 | 585 | 2 → 2 |
| adder8-2791 | 174 | 2807 | 2799 | 0 → 0 |
| pins-fixed/adder2-599 | 82 | 603 | 601 | 2 → 2 |
| pins-fixed/adder2-643 | 82 | 647 | 645 | 2 → 2 |
| pins-fixed/adder8-2581 | 200 | 2597 | 2589 | 0 → 0 |
| pins-fixed/adder8-2909 | 200 | 2925 | 2917 | 0 → 0 |
| pins-strict/adder2-599 | 82 | 603 | 601 | 2 → 2 |
| pins-strict/adder8-2581 | 200 | 2597 | 2589 | 0 → 0 |

## 재현

저장소 루트에서 실행한다. 아래 첫 명령은 커밋된 고정 파일과 동기화된 Lean
대상을 사용한다. 기본 측정 JSON과 원본 NBT는 갱신하지 않는다.

```sh
python3 tools/wire_bound/shared.py
python3 tools/wire_bound/shared.py --check
```

첫 실행은 `target/spec-at/shared/` 아래에 NBT와 인터페이스, 검사기 입력을 쓰고
`target/spec-at/shared.json`에 결과를 기록한다. 두 번째 실행은 수리본을 임시
폴더에서 다시 생성해 바이트 단위로 대조하고 전수 검사를 반복한다. 예상과 다른
배치에서 쌍을 만들지 못하거나 점유 범위나 레버 좌표가 바뀌면 실패한다.
임의의 레이아웃에서 가능한 모든 짝 조합을 탐색하지는 않는다.

Rust에서 별도로 확인하려면 다음과 같이 실행한다.

```sh
RL_VERIFY="$(python3 -c 'import json; print(",".join(r["circuit"]+":"+r["nbt"] for r in json.load(open("target/spec-at/shared.json"))["rows"]))')" \
  RL_EXHAUSTIVE=1 cargo test --release --lib real_lns_verify -- --ignored --nocapture
```

각 파일의 입력 16개 또는 65,536개를 컴파일된 Lean 검사기로 전수 확인했다.
공유 받침의 전기적 영향은 배치만으로 판정할 수 없으므로 수리 후에도 모든 입력을
다시 검사한다. Rust의 별도 전이 검사는 2비트에서 순서 있는 256쌍을 모두 검사하고
8비트에서는 289회 연속 구동한다. 게임의 실제 틱에 관한 보장은 없다.

핀 좌표와 점유 상자는 그대로이며 레버 부착 면은 바뀐다. 2비트에서 경계에 있던
레버 2개가 유지되지만 4개 전부가 경계에 있어야 하는 규칙을 충족하지는 않는다.
경로의 fixed와 strict는 파일의 출처다. 위 구간은 레버 방향을 고정하지 않은
`SpecAtK`에 한정된다. LNS의 핀 계약 유지나 블록 수의 최적성은 주장하지 않는다.
검사기 건전성 정리와 신뢰 가정은 [기본 측정](spec_at_check.md)과 같다.
