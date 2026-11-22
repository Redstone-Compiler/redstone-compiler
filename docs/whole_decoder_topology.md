# 논리 연결을 명시한 whole-decoder Exact 실험

## 대상

`examples/whole_decoder_exact.rs`에 `WHOLE_CONNECTIVITY=direct|merged`를 추가했다. 모델 생성기는 `examples/support/whole_topology.rs`다. 기존 `WHOLE_LOGICAL_TORCHES=1`은 함수별 토치 개수만 지정했지만, 새 모드는 원래 논리 입력과의 연결도 제약한다.

입력은 기존 Verilog의4입력/7출력 decoder, positive flatten 후24 NOR/28 net이다. 모든 게이트와 배선을 동시에 하나의 SAT 모델로 푼다. 물리 좌표, 블록, 입력 위치, 앞 단계에서 인증한 신호를 고정하지 않는다. construct, template, Global PnR, 행렬 fallback은 호출하지 않는다.

## 두 가지 연결 계약

- **direct**: DFF처럼 각 원래 피연산자가 토치 받침에 들어오는 `Contrib`에 직접 나타나야 하며 다른 함수의 기여를 금지한다. 긴 배선은 가능하지만 받침 도달 전의 OR 합류는 이 계약에서 허용하지 않는다.
- **merged**: 각 셀에 어느 논리 입력/게이트의 출력에서 도달했는지 나타내는 `Origin`을 둔다. 실재하는 스위치/토치만 원천이 되며, `Contrib`와 원천별 엄격히 증가하는 순위로 경로를 증명한다. NOR 받침의 도달 원천 집합은 원래 fan-in 집합과 일치해야 한다. 중간 셀은 도달 원천들의 OR 함수를 운반한다. 부분 OR 함수를 vocabulary에 명시적으로 추가한다.

강전원 블록에서 dust로 전달할 때는 일반 `Origin` 대신 `StrongOrigin`을 읽는다. OR bus에서 약전원을 받은 받침이 그 OR 전체를 강전원으로 다시 공급하는 잘못된 설명을 막는다. 원천마다 경로 순위도 별도로 둔다. 공유 OR bus에서 서로 다른 입력의 전달 방향이 반대인 경우에 같은 순위를 강제하지 않기 위해서다.

두 모드 모두 논리 게이트당 토치 하나이며 좌표·방향·배선은 자유다. 기존 전기 조건과 simulator 검증을 유지한다. 지정 netlist·유한 박스·vocabulary·rank 상한 안의 Exact이며, 임의의 Boolean 등가 구현 전체를 보존하는 정리나 최소성 증명이 아니다. 현재 생성기는 combinational NOR/input만 받으며 중복 논리 함수와 상수 게이트는 명시적으로 거절한다. merged의 부분 OR 열거는 fan-in8 이하로 제한한다.

## 회귀 검증

```sh
cargo test --release --example whole_decoder_exact
```

- direct: 두 스위치가 같은 받침을 구동하는 NOR를 수용하고, 지정 입력 하나를 누락한 모델은 거절한다.
- merged: 두 강전원 블록 사이의 dust OR에서 NOR 받침으로 보내는 fixture를 수용한다. 같은 fixture는 direct에서 거절한다. 필요한 입력 하나를 누락한 merged 모델도 거절한다.
- 연결 여부와 진리표를 구분하는 회귀: `g=NOR(a,b), h=NOR(a), out=NOR(g,h,c)`에서 g는 논리적으로 중복이므로 실제 배선에서 g→out을 빼도 진리표는 같다. 그 고정 배치를 기존 기능 모델은 수용하지만 두 연결 모델은 거절한다. g→out을 요구하지 않는 netlist로 바꾸면 두 모델 모두 같은 배치를 수용한다.

고정 fixture를 사용하는 것은 위의 작은 회귀뿐이다. decoder 발견 실행의 고정 셀은0개다.

## 재현

```sh
cargo build --release --example whole_decoder_exact
python3 tools/alu_display/whole_decoder_topology_sweep.py \
  target/alu-display/whole-topology-new
```

기본 순차 실행: direct8×10×6/120초, merged8×10×6/180초, merged10×12×6/300초. 앞 두 시도는4 workers, 큰 박스는 메모리 사용을 고려해1 worker, seed1, timing 상한 없이 optimize=false로 최초 해를 찾는다. 외부 wall 상한은 각 SAT 예산+180초다. `--merged-only`, `--larger-only`, `--workers N`으로 필요한 시도를 선택한다. 모든 입력 위치가 자유이고 출력은 `observable`이다. 이전 driving 출력·8tick 상한 실험과 조건이 다르므로 제약 하나의 개선률을 측정하는 A/B 비교가 아니다.

각 시도에 env, 생성 RSDsl, config, attempt JSON, 로그를 저장한다. summary에는 모델 SHA256, 결과, 변수/절, encoding/solver 시간, 고정 셀 수, refinement 수를 기록한다. NBT를 얻으면 다시 읽어서16개 정적 입력·256개 순서쌍 전이를 검증한다. 검증된 해가 나온 경우에만 sweep을 조기 종료한다.

## 실행 결과

2026-11-15 완료한3회 모두 **UNKNOWN**이다. 새 NBT는 없으며 simulator refinement는 모두0회다. 즉 SAT 후보를 얻은 뒤 물리 검증에서 거절된 것이 아니라, 최초 후보 발견 전에 시간 예산이 끝났다. UNKNOWN은 불가능 증명이 아니다.

| 모델 | 박스 | workers | 변수 | 절 | 생성 | 실제 SAT | 결과 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| direct | 8×10×6 | 4 | 1,015,691 | 6,584,086 | 56.933초 | 120.068초 | UNKNOWN |
| merged | 8×10×6 | 4 | 6,633,135 | 33,474,342 | 25.294초 | 181.444초 | UNKNOWN |
| merged | 10×12×6 | 1 | 12,287,619 | 61,106,874 | 45.722초 | 300.166초 | UNKNOWN |

모든 실행은 fixed/removable/given 셀0개, 입력 위치 지정0개다. 모델 크기가 커져 연결 제약 추가만으로 최초 해를 찾는 데 성공하지는 못했다. 특히 merged는 원천별 경로 증명과 부분 OR 함수들을 추가해 변수와 절 수가 크게 늘었다.

중간 merged 초판은 제약 생성 단계에서 중단했다. 프로파일에서 보수 함수 판정을 칸마다 반복하는 것을 확인해, 동일한 판정을 memoized derived fact인 `topology_complement`로 옮겼다. 이 중단은 SAT의 UNKNOWN/UNSAT 결과로 세지 않는다. 첫 direct 측정은 이 생성 최적화 이전의 모델이고, 원본 RSDsl과 해시를 그대로 보존한다.

작은 merged 실행은 관측 시점 약34GB, lifetime peak 약43GB였다. 장비 메모리가64GB이므로 큰 박스는 자동4-worker 실행을 막고1-worker로 따로 실행했다. 큰 박스는 관측 시점 약12GB, peak 약30GB였다. 수치는 macOS `sample`의 physical footprint 표시이며, 전체 시계열 측정은 아니다.

요약은 `tools/alu_display/whole_decoder_topology_results.json`에 보존했다. 원본은 다음 디렉터리의 env/model/config/attempt/log다.

- `target/alu-display/whole-topology-20261115/`: direct 결과와 중단한 merged 초판.
- `target/alu-display/whole-topology-cached-20261115/`: 생성 최적화 후 작은 merged.
- `target/alu-display/whole-topology-large-20261115/`: 큰 merged,1 worker.

회귀3개와 `cargo check --release --example whole_decoder_exact`가 통과했다. 기존 행렬 NBT와 viewer 파일은 이번 실험에서 변경하지 않았다.
