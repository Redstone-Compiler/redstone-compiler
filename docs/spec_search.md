# 작은 회로를 빈 상자에서 합성하기

`spec_search`는 조합 Verilog를 읽어 고정 크기 상자에서 레버를 포함한 비공기 블록 수를 최소화한다.
입력 1~3비트, 서로 다른 출력 함수, 1~128칸 상자를 지원한다. 저장된 배치나 SAT 호출은 없다.
저장소 루트에서 `cargo spec-search`를 쓰면 `--release --no-default-features --example spec_search`로 실행되어 CaDiCaL과 rsdsl이 의존성에서도 빠진다.
기존 API `exact::native::search`는 `spec_search::search`로 옮겼다. 기존 NBT 뷰어 링크의 `native-*` 파일명은 유지한다.

```sh
(cd formal && lake build anytime-check)
cargo spec-search half_adder target/ha --nodes 1000 --check
cargo spec-search my.v target/custom --box 3x4x4 --ms 2500 --check
```

결과 디렉터리는 비어 있어야 한다. 파일 입력은 프로젝트 Verilog 파서의 문법을 따른다.
예를 들어 `module g(a,b,y); input a,b; output y; assign y=a & ~b; endmodule`을 쓸 수 있다.
입력 이름을 정렬한 순서대로 첫 번째가 경우 번호의 최하위 비트다. 출력 마스크의 q번째 비트가 경우 q의 값이다.

## 엔진과 검증 범위

| 모듈 | 역할 |
|---|---|
| `spec_search` | 진리표에서 후보를 만들고 `Spec` 탐색 트리를 생성한다. `cargo test-spec`으로 검사한다. |
| `shared` | 넷리스트, 배치, 블록 종류, 시뮬레이션과 비용 계산을 공유한다. |
| `exact` | 기존 Φ SAT 배치기다. 기존 호출자 호환을 위해 기본 Cargo 기능에 `sat`가 포함된다. |

`tools/spec_search/check.sh`는 의존성 분리와 두 빌드를 확인하고 SAT 없이 테스트한다.
`result.json`은 CLI의 엔진(`spec_search`), 모델(`Spec`), 저장 배치 사용 여부(`seeded: false`)를 기록한다.
연구용 LNS의 초기 배치나 매트릭스 디코더의 고정 배치는 이 CLI의 결과와 구분한다.

[Aeneas](aeneas_evaluation.md)는 [exact-core](exact_core_aeneas.md)의 전파와 1~2입력 정적 하한, `stage-relax`의 단계 계산을 Lean에 연결한다.
배치 후보에서 의존 간선을 만드는 코드와 3입력 하한, 탐색기 전체는 이 증명 범위에 포함되지 않는다.
각 실행의 하한은 별도로 `--check`로 검증하고 NBT는 시뮬레이터에서 재생한다.

## 알고리즘

1. 출력 진리표와 그 보수 각각을 입력 리터럴의 곱항으로 덮는다. 아직 덮지 않은 행을 가장 많이 포함하는 항부터 택한다.
   레버, 반전 토치, 받침, 가루의 신호를 계산하고 여러 출력이 공유하는 신호를 합친다.
   가루 아래 받침에 레버를 붙여 일부 경우에는 강전원, 나머지 경우에는 약전원을 공급하는 후보도 만든다.
2. 신호 종류가 적은 후보부터 실제 좌표와 방향을 탐색한다. 출력 시작점과 물리적 복제 여유를 바꾸며
   먼저 1,024회씩 시도하고 필요하면 100,000회로 늘린다. 이 단계는 상한만 제안한다.
3. [분기 한정 탐색](anytime_driver.md)은 독립적으로 모든 블록 종류에서 시작한다. 기본 한도는 저장 노드 50,000개,
   탐색 시간 2,500ms다. 시간 한도는 후보 탐색과 트리 탐색에 적용하며 진행 중인 작업, 준비, 내보내기와 Lean 검사는 더 걸릴 수 있다.
   트리의 일부만 출력할 때는 잘린 부분을 열린 잎으로 남긴다. 3입력은 검사 비용 때문에 루트만, 1~2입력에서 50,000노드를 넘으면 깊이 8까지만 출력한다.
4. 해가 있으면 RCELL을 만들고 추가 받침이 없는지 확인한다. 안정화한 NBT를 다시 읽어서 핀, 블록 수, 모든 입력 조합과 순서 있는 전이, 토치 번아웃을 검사한다.
   전이는 출발 상태를 안정화하고 대기한 뒤 하나씩 독립적으로 검사한다.

항상 `result.json`과 `certificate.json`을 생성한다. 해가 있으면 `layout.rcell`, `layout.nbt`, `layout.outputs.json`도 생성한다.
`--check`는 Lean의 컴파일된 `anytime-check`를 실행하고 `checker.log`를 남긴다.
`optimal`은 검사기가 인정한 하한과 검증된 배치 비용이 같을 때만, `infeasible`은 하한이 무한일 때만 쓴다.
그 외에는 배치가 있으면 `feasible`, 없으면 `unknown`이다. 개별 인증서의 핀 규칙은 `witness.pins`에서 확인한다.

## 재현 결과

`--nodes 1000 --check`로 실행했다. 아래 하한은 이번 인증서의 값이며 [다른 증명](spec_relations.md)의 하한과 다를 수 있다.
여덟 배치 모두 레버가 수평 경계에 있다. NBT 뷰어에서 `native-`로 검색하면 된다.

| 예제 | 상자 | Lean 하한 | 블록 수 | NBT 전이 |
|---|---|---:|---:|---:|
| inverter | 1×3×2 | 3 | 3 | 4 |
| nor2 | 2×4×3 | 4 | 4 | 16 |
| or2 | 2×4×3 | 4 | 4 | 16 |
| and2 | 2×4×3 | 9 | 9 | 16 |
| nand2 | 2×4×3 | 8 | 8 | 16 |
| xor2 | 2×6×4 | 9 | 14 | 16 |
| half_adder | 3×6×4 | 11 | 15 | 16 |
| mux | 3×6×4 | 10 | 14 | 64 |

반가산기는 추가로 Lean 커널에서 `ha15_specWit`을 검사했다.
`SpecIntervals.lean`의 `ha_spec_interval15`와 `ha_spec_any_interval15`는 각각 경계 핀과 자유 핀에 대해 [11, 15]를 증명한다.
CLI는 출력 이름순으로 carry, sum을 기록한다. 정리에서는 같은 배치에 벤치마크 순서인 sum, carry를 적용한다.
이 결과는 해당 상자의 `Spec`에만 적용된다. 더 큰 가산기의 최적성은 별도로 검증해야 한다.
