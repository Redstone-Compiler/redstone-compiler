# Spec 합성 회귀 검사

저장소 루트에서 실행한다. Python 표준 라이브러리와 이미 빌드한 두 실행 파일을 사용한다.

```sh
cargo build --locked --release --no-default-features --example spec_search
(cd formal && lake build anytime-check)
python3 tools/spec_search/bench.py
python3 -B tools/spec_search/test_bench.py
```

[baseline.json](baseline.json)은 커밋 `f95378e6`에서 측정한 내장 예제 8개와 Verilog 19개를 담는다.
`binary/01`부터 `binary/14`까지는 두 입력의 비상수 진리표 14개다. 입력 이름순으로 첫 번째가 최하위 비트다.
기준 결과는 고정 상자에서 최적 11개, 하한과 상한이 다른 16개, 독립적인 입력 전이 468개다.

각 사례를 `--profile benchmark --nodes 1000 --ms 10000 --check`로 실행한다.
탐색은 한 스레드에서 수행하며 비동기 LNS와 백그라운드 배치 탐색을 끈다. Lean 검사 시간은 탐색 시간 한도에서 제외한다.
특정 사례를 반복하거나 한도를 바꿔도 통과 기준은 그대로다.

```sh
python3 tools/spec_search/bench.py --repeat 2 --output target/spec-bench-ci
python3 tools/spec_search/bench.py --case binary/02 --case binary/04 --nodes 1 --ms 2500
```

모든 반복에서 같은 상자와 입력·출력 이름, 진리표, 핀 조건을 유지해야 한다. Lean 하한은 기준 이상,
레버를 포함한 블록 수는 기준 이하여야 한다. `phi`는 모든 레버가 수평 경계에 있는 경우다.
`any` 기준은 `phi` 배치도 허용한다. 배치가 달라져도 NBT의 좌표·종류·방향이 Lean 증인과 일치해야 한다.
입력 레버 순열과 핀 이름·위치는 RCELL 및 인터페이스와 대조한다. 출력의 동작은 Rust CLI가 내보낸 NBT를 다시 읽어
모든 입력 조합과 대기 후의 모든 순서쌍에서 검사한다. 어느 한 사례라도 실패하면 종료 코드가 0이 아니다.

기본 결과 경로는 매번 새로 만드는 `target/spec-bench-*`이다. `--output`은 새 경로나 빈 폴더를 받는다.
`report.json`에 실행 파일과 기준 데이터의 SHA-256, 각 배치의 해시, 탐색 노드 수, 후보 방문 수, CLI 경과 시간과
Lean의 JSON 읽기·하한·증인 검사 시간을 밀리초로 기록한다. 전체 경과 시간에는 Python의 대조 작업도 포함된다.
이전 기준에서 방문 수가 바뀌어도 통과할 수 있다. 경과 시간은 성능 비교용이다.

`baseline.json`은 이전 결과를 보존한다. `bench.py`의 `FLOORS`는 새 정리로 강화한 하한이 다시 떨어지는 것도 막는다.
기본 27개에서 15개는 하한과 상한이 같아야 한다. 각 행의 `delta`는 이전 하한·상한·노드·방문 수와의 차이다.
`--repeat`에서 동일한 입력의 배치 해시, 구간, 핀, 작업량이 달라지면 실패한다. 시간 제한으로 일찍 중단되면 차이가 날 수 있다.

## 실험 설정

일반 합성은 [네 가지 CLI 프로필](../../docs/spec_search.md#실행-프로필)을 쓴다. 별도의 `#[cfg(test)]` 연구 드라이버만
`SPEC_EXPERIMENT`로 JSON 파일 하나를 읽는다. 설정을 생략하면 기본값으로 실행한다. 파일을 쓰면 기본값을 포함한
설정 전체가 `--nocapture` 로그에 나온다. 예전 변수 이름이 설정되어 있으면 잘못된 조건으로 측정하지 않도록 중단한다.
파일에 쓸 수 있는 키와 기본값은 [experiment.rs](../../src/transform/place_and_route/local_placer/spec_search/experiment.rs)에 있다.
알 수 없는 키, 잘못된 타입이나 분기 순서, 잘못된 핀 계약은 허용하지 않는다.

| 그룹 | 대상 |
|---|---|
| `anytime` | 시간별 구간, 탐색 비교, 검사기 재생 |
| `tree` | S1–S6 탐색 한도, 순서, 증명 검사 |
| `status` | 상태 보고서에 포함할 사례와 예산 |
| `geo`, `cert`, `cert2` | 클래스 열거와 기하 인증서 생성 |
| `survivor` | 후보의 물리 배치 실험 |
| `lns` | 저장 배치를 이용한 대형 회로 이웃 탐색 및 재검증 |

```sh
mkdir -p target
printf '%s\n' '{"anytime":{"instances":["half_adder"],"secs":1,"check":true}}' >target/experiment.json
SPEC_EXPERIMENT=target/experiment.json cargo test --release --no-default-features --lib anytime_bench -- --ignored --nocapture
```

이전 문서의 환경변수 앞부분만 [migrate.py](migrate.py)에 인자로 넘기면 같은 형식의 JSON이 나온다.
실행 명령은 별도로 지정한다. 변환기는 입력값을 실행하거나 셸 환경을 읽지 않는다.

```sh
python3 tools/spec_search/migrate.py ANY_INST=half_adder ANY_SECS=1 ANY_CHECK=1 >target/experiment.json
python3 tools/spec_search/migrate.py S4_CASE=nand2 S2_THREADS=4 S3_NOCHECK=0 >target/tree.json
SPEC_EXPERIMENT=target/tree.json cargo test --release --no-default-features --lib fast_opt_s4_a_tier -- --nocapture
```

[이전 이름 목록](legacy.tsv)에서 각 설정의 이동 위치를 확인할 수 있다. `0`과 `1`은 각각 거짓과 참으로 해석한다.
따라서 `S3_NOCHECK=0`은 `tree.check=true`다. `ANYTIME_CHECK`와 `FS_CHECKER` 실행 경로 변경은 지원하지 않는다.
저장소의 Lean 바이너리를 사용한다. 동일 필드로 합쳐진 옛 설정에 서로 다른 값을 쓰려면 실험을 분리한다.
