# 공통 비교 로직 리팩터링 구현 계획

| 항목 | 내용 |
|---|---|
| 구현 시작점 | `e7b2da9`의 수정 동작을 보존한다. 이전 반례의 재현 기준은 `349911e`다. |
| 상태 | 결함 수정 일부가 반영됐다. 공통 비교 패키지와 목적별 정책은 설계안이다. |
| 첫 작업 | 아래 인수인계 표에서 현재 구현을 확인한 뒤 1절의 테스트 2개를 실행한다. 이미 통과하면 동작을 보존하며 책임을 분리한다. |
| 성공 기준 | 평가 범위가 바뀌면 격차와 진단을 보류한다. 서로 다른 배치나 학습 시점에서 통과한 수치를 모아 한 모델을 추천하지 않는다. 유효한 비교는 그대로 계산한다. |

## 구현 모델에게 전달할 요청문

> 이 문서의 1절부터 시작해 6절의 체크리스트 순서로 구현해 줘. 2~4절은 설계 기준이고 5절은 테스트 목록이야. 각 단계에서 먼저 반례와 정상 대조군을 실행하고 수정 뒤 다시 실행해. 기능별로 같은 조건 검사를 복사하지 말고, 평가 대상·모델·실행 환경을 해석하는 함수를 공유해. 기준 커밋 이후 이미 고쳐진 항목은 재현 결과를 남기고 중복 수정하지 마. 한 번에 한 단계씩 검증하되 단계마다 승인을 기다릴 필요는 없어. 작업을 마치면 7절에 따라 검증하고, 실제로 달라진 사용자 판정과 확인하지 못한 환경을 보고해. 사용자가 작성한 변경은 보존하고 별도 요청 없이 커밋, 푸시, 태그, 릴리스는 하지 마.

저장소 루트에서 [기여 가이드](../CONTRIBUTING.md), [리뷰 가이드](validation/review.md), [한국어 PRD](PRD.md)의 6.3절, 8절, 9.9절, 10.12절을 함께 읽는다. `349911e` 대비 달라지는 판정은 **변경**으로 표시했다. `e7b2da9`에 이미 반영된 항목은 회귀 방지 기준으로 사용한다. 이 결정은 수정 단계에서 테스트와 한국어·영어 문서에 함께 반영한다.

**범위**는 기준값 비교, 평가 기록의 시계열과 train/val 비교, 학습 규모 간 비교, 현재 실행과 곡선의 연결, 배포 적격성 및 두 순위다. 수렴 판정식, 포화 곡선 적합식, 시드 통계, 새 프레임워크, 모델 재학습은 이번 작업에서 다루지 않는다. 프로젝트를 정적으로 읽는 경계와 의존성을 유지한다. 분석 대상의 Python 코드를 실행하거나 체크포인트를 로드하지 않는다.

### 현재 작업을 이어받을 때

`349911e..e7b2da9`의 변경 파일 39개와 검사용 사본의 해시가 모두 일치했다. 1절의 두 예제는 `349911e`에서 각각 실패했고 `e7b2da9`에 해당하는 사본에서는 둘 다 통과했다. 아래 명령의 기존 테스트 106개도 통과했다. 전체 검증은 7절에서 다시 수행한다. 다음 모델은 이 두 문제를 처음부터 다시 풀기보다 **기존 해결책을 유지하면서 6절의 단계 1부터 공통 판정 타입을 도입**하면 된다.

| 먼저 찾을 코드 | 있으면 재사용할 동작 | 남은 작업 |
|---|---|---|
| `evaluation_splits.CurrentSplit`, `image_issues`, `scored_class_ids`, `evaluation_conditions.keeps_every_label` | 평가 당시 유효 ID 복원과 부분집합·제외 정보 비교 | 중복 해석을 없애고 과거 필터 원본이 출력에서 사라지지 않는지 확인 |
| `evaluations.record_step`, `evaluation_rules._left_out_gap` | 시점 해석과 불명확한 제외 정보 보류 | 최신 기록 선택과 시계열 키의 기준 일치 확인 |
| `environment_best._weights_difference`, `_configuration_difference`, `_in_one_configuration` | 다른 실행과 시점, 교차 배치 측정 거부 | 판단 근거를 공통 타입으로 옮기고 적격성·표시 계층과 분리 |
| `ScalingRun.labelled`, `ultralytics_adapter.read_scaling_runs` | 훈련·평가에 사용된 라벨 ID 전달 | 현재 점 연결과 두 후보 사이의 순위 비교를 서로 다른 정책으로 유지 |

```bash
python -m pytest -p no:cacheprovider -q tests/test_evaluation_splits.py tests/test_evaluation_rules.py::TestOneSeries tests/test_environment_best.py::TestConstraints tests/test_analyze_scaling.py::TestSameClassesHoweverWritten
```

`TestOneSeries`는 `e7b2da9`에서 추가됐다. 이전 커밋에 작업한다면 해당 파일의 기존 테스트를 실행하고 C04를 추가한다. 이미 동작하는 코드의 재작성과 판정 기준 변경을 한꺼번에 하지 않는다.

## 1. 먼저 고정할 반례 두 개

`git rev-parse HEAD`와 `git status --short --branch --untracked-files=all`로 출발점을 기록한다. `e7b2da9` 이후의 변경은 `git diff --stat e7b2da9..HEAD`로 확인한다. 특히 `tests/test_evaluation_splits.py`의 `TestClassFilters`, `tests/test_evaluation_rules.py`의 `TestOneSeries`, `tests/test_environment_best.py`의 `TestConstraints`, `tests/test_analyze_scaling.py`의 병합 필터 테스트를 확인한다. 시작할 때 `git diff -- tests`와 `git diff --cached -- tests`도 읽는다. 이미 같은 사례가 있으면 독립 파일을 복제하지 말고 빠진 검증만 보완한다. 아래 코드는 개발 의존성이 설치된 환경에서 `tests/test_comparison_regressions.py`에 둘 수 있는 테스트다. 경로가 이미 있다면 기존 내용을 보존하고 테스트만 추가한다.

```python
from pathlib import Path

import test_environment_best as env
import test_evaluation_splits as splits
from conftest import ProjectSpec, build_project


def test_current_yaml_cannot_expand_a_past_filter(tmp_path: Path) -> None:
    root = build_project(tmp_path, ProjectSpec())
    then = splits._name(root, splits.ALL)
    splits._with_args(root, classes=[0])
    for names in (splits.ALL, splits.ONE, splits.ALL):
        splits._name(root, names)
        metric, _ = splits._compared(root, then, then)
        assert metric["comparability"] in {"PARTIAL", "NOT_COMPARABLE"}
        assert metric["gap_pp"] is None
        assert metric["provenance"]["conditions"]["classes"] == [0]


def test_both_limits_must_hold_for_one_batch(tmp_path: Path) -> None:
    records = [
        env._accuracy("a", 0.47),
        env._bench("a-speed", model="a", throughput=130, extra={"batch_size": 8}),
        env._bench("a-memory", model="a", peak_memory=1, extra={"batch_size": 1}),
        env._accuracy("b", 0.37),
        env._bench("b-hw", throughput=110, peak_memory=1.4),
    ]
    settings = [env._setting("a", "a", "a-speed", "a-memory"), env._setting("b", "b", "b-hw")]
    limits = [{"metric_id": "throughput", "limit": 100}, {"metric_id": "peak_memory", "limit": 2}]
    out = env._environment(env._write(tmp_path, records, settings, constraints=limits))
    assert env._setting_out(out, "a")["eligible"] is False
    assert out["rankings"]["measured_accuracy"]["best"] == ["b"]
```

```bash
python -m pytest -p no:cacheprovider -q --tb=short tests/test_comparison_regressions.py
```

이전 커밋 `349911e`에서 두 테스트가 실제로 실패했다. 첫 사례는 현재 YAML에서 cup이라는 이름만 지우면 과거의 `classes=[0]`이 사라지고 `SAME_CONDITIONS`와 −3.2%p가 나온다. 두 번째 사례는 배치 8의 속도와 배치 1의 메모리를 합친 A가 `eligible=true`가 된다. import 오류나 스키마 오류로 실패했다면 반례를 재현한 것이 아니다. 수정 전에 5절의 정상 대조군도 넣어 전부 보류하는 구현을 걸러낸다.

## 2. 구조와 책임

핵심 질문은 **“이 판정을 내리는 데 필요한 조건 중 무엇이 같고, 다르고, 확인되지 않았는가?”**다. 같은 속성이라도 목적에 따라 역할이 바뀐다. 예를 들어 epoch는 시계열에서 정렬 기준이고, 한 시점의 품질 제약을 검증할 때는 일치 조건이다.

### 2.1 파일 배치

기본 경로는 [스킬의 scripts 디렉터리](../skills/performance-is-errthing/scripts/)다. 저장소 루트의 `scripts/`에는 설치 확인 도구가 있으므로 혼동하지 않는다.

```text
skills/performance-is-errthing/scripts/
  comparison/
    __init__.py    공개 함수와 타입만 노출
    types.py       비교 입력, 목적, 판정 사유, 결과
    evaluation.py  평가기, 평가 세트, 클래스, 지표별 조건
    model.py       모델·실행·시점·체크포인트 관계
    runtime.py     측정 연결과 여러 제약의 공동 충족
    policy.py      4절의 목적별 검사 조합과 그룹 키
```

- 새 패키지는 표준 라이브러리, `common.py`, `metric_definitions.py`, `evaluation_conditions.py`, `evaluation_splits.py`의 순수 함수에 의존할 수 있다. 기존 모듈이 패키지를 역으로 import하지 않게 한다. 이동한 함수의 원본은 지우고 필요한 경우 기존 이름에 얇은 호출부만 둔다.
- `run_conditions.py`, `analyze_training.py`, `analyze_scaling.py`, `ultralytics_adapter.py`가 프레임워크별 자료를 변환한다. 크기 후보 집합 계산과 학습 인자 해석은 이 계층에 둔다. `evaluation_rules.py`의 시점 해석처럼 여러 곳에서 쓰는 순수 함수는 공통 계층으로 이동한다.
- 공통 코드는 파일 I/O, 모델 실행, 점수 재계산, Markdown 생성을 하지 않는다. [계층 분리 테스트](../tests/test_adapter_separation.py)의 `ENGINE_MODULES`에 신규 파일 전체를 넣거나 `comparison/**/*.py`를 자동 수집한다. 해당 테스트는 주석과 문자열의 프레임워크 전용 단어도 검사한다. 하위 모듈에서 어댑터나 규칙 모듈을 import하지 않는다.
- Python 3.10과 스킬 폴더 단독 설치를 지원한다. 패키지 내부는 상대 import, 호출부는 `from comparison import ...` 형식을 쓴다. 저장소 루트의 모듈이나 신규 필수 라이브러리에 의존하지 않는다.

### 2.2 내부 API 제안

아래는 역할을 보여 주는 타입 설계다. 실제 선언은 Python 3.10의 `Enum`과 `@dataclass(frozen=True)`로 작성한다. 원본 레코드는 수정하지 않는다.

```text
compare(left, right, *, purpose, context) -> Decision
series_key(record, metric_id, step_unit) -> hashable key
check_runtime_group(selected_measurements) -> Decision

Decision
  status      SAME_CONDITIONS | PARTIAL | NOT_COMPARABLE
  issues      정렬된 Issue의 튜플

Issue
  code        subset_differs, filter_scope_unknown, step_differs 등의 내부 상수
  field       dataset.subset, model.checkpoint, conditions.batch_size 등
  kind        mismatch | missing | uncertain
  side        left | right | both | group
```

**입력**은 측정 1건과 해당 지표 정의를 함께 참조한다. 다음 필드를 공통 형태로 변환하되, 입력 경로에서 제공하지 않는 필드와 있어야 하는데 빠진 필드를 구분한다.

| 묶음 | 필요한 정보 |
|---|---|
| 평가 | 지표 ID와 정의, task, 평가기 패키지·버전, 데이터셋 ID, split, split_hash, subset, unnamed_classes, 클래스 필터·병합, 박스 유형, 기타 조건 |
| 모델 | 모델 ID·버전, training_run, checkpoint 이름·해시, step의 단위·값 |
| 실행 환경 | device, precision, batch_size, input_size, includes_pre_post와 해당 지표의 required_conditions |
| 출처 | evaluation_id 또는 실행 식별자, source 종류·경로, 증거가 평가 당시 기록인지 현재 관측인지, 어댑터가 발견한 불확실성 |
| 목적별 추가 입력 | 허용 입력 크기 집합, 학습 조건, 학습 부분집합·seed, 포화 기준 ε 등. 필요한 목적에만 전달한다. |

**판정 순서**

1. 원본 값의 유효성·스키마는 기존 로더에서 검사한다. 측정 불가인 값으로 격차나 순위를 만들지 않는다.
2. 비교 목적에 적용되는 필드만 검사한다. 명시적 충돌이 하나라도 있으면 `NOT_COMPARABLE`, 충돌 없이 필수 증거만 부족하면 `PARTIAL`, 남은 사유가 없으면 `SAME_CONDITIONS`다. 충돌과 누락이 함께 있으면 두 사유를 모두 남긴다.
3. 사유는 고정된 우선순위와 필드명으로 정렬하고 중복을 제거한다. 예를 들어 평가기 패키지 불일치와 해시 누락이 동시에 있으면 패키지 불일치를 먼저 표시한다. 사용자 입력 전체를 오류 문구에 복사하지 않는다.
4. 호출부가 이 결과를 기존 출력 계약으로 변환한다. `Decision`과 `Issue`를 새 JSON 필드로 직렬화하지 않는다. 기존 `evaluations.compare`는 비교 결과와 격차를 함께 반환하므로 내부 비교기와 이름이 충돌하면 `compare_conditions` 같은 별칭을 쓴다.

한 레코드의 누락값을 다른 레코드로 채우지 않는다. A가 day, B가 미상, C가 night일 때 B를 거쳐 A와 C가 같은 그룹으로 합쳐지면 안 된다. 그룹은 정규화된 키로 나누고, 그룹 전체에 필요한 증거를 다시 검사한다. 대량 시계열은 기존처럼 키 기반으로 묶고 정렬한다.

## 3. 근거를 읽고 보존하는 규칙

### 3.1 평가 당시의 사실과 현재 관측을 분리한다

**변경.** [analyze_training.py](../skills/performance-is-errthing/scripts/analyze_training.py)의 `_dataset_classes`와 `_accuracy_provenance`, [run_conditions.py](../skills/performance-is-errthing/scripts/run_conditions.py)의 `RunConditions.among`을 먼저 확인한다. 현재 `data.yaml`이 가리키는 클래스 수만으로 과거의 필터를 삭제하지 않는다.

- 입력 필터는 원래 선택한 ID가 드러나도록 `provenance.conditions.classes`에 보존한다. 정렬과 중복 제거는 허용한다. 비교에 쓸 값은 별도로 만든다.
- 현재 데이터셋은 변경 경고 및 추가 확인에 쓴다. 과거에 빠진 클래스 수·해시·평가기 버전을 현재 데이터나 비교 상대의 값으로 채우지 않는다. 단, 기존 어댑터가 별도 규칙에 따라 프로젝트 평가기 버전을 판단하는 과정은 유지한다.
- 명시된 두 필터가 같은 집합이면 현재 YAML과 무관하게 그 항목은 일치한다. 두 필터가 명백하게 서로 다른 ID를 선택하면 불일치다. 한쪽만 필터가 있을 때 “전체를 포함하는 필터”임을 입증할 자료가 부족하면 보류한다. 다른 조건이 일치해도 격차는 계산하지 않는다.
- **변경.** `single_cls=true`면 원래 ID에 필터가 먼저 적용될 수 있다. 병합 후 클래스 수 1이나 YAML 이름 개수로 `[0]`을 전체로 간주하지 않는다. 단, 실제로 쓰인 병합 전 ID를 확인한 경우에는 그 ID 전체를 빠짐없이 선택하는 필터와 생략을 같게 볼 수 있다. 예를 들어 원래 ID가 0과 1이면 `[0]`은 다르고 `[0, 1]`은 같다. 원래 필터가 같으면 종전처럼 비교할 수 있다.

### 3.2 기존 기록으로 필터 적용 범위를 확인하는 순서

**변경.** 첫 구현은 기존 입력 스키마로 진행한다. 아래 순서대로 각 기록의 평가 범위를 먼저 판단하고 두 결과를 대조한다.

1. 같은 명시 필터끼리 또는 둘 다 필터 생략이면 새 근거를 요구하지 않는다. 평가 해시와 제외 정보의 충돌 여부는 여전히 따로 검사한다.
2. 필터와 전체를 비교하려면 그 평가에서 사용한 **필터 적용 전의 원래 클래스 ID 집합**이 필요하다. 어댑터가 평가 당시 기록과 일치함을 확인한 경우에만 현재 파일에서 복원한다. 현재 파일로 다시 계산한 해시와 해당 실행의 기록 해시가 같아야 한다. 8절처럼 로더와 해시 계산기가 서로 다른 표본을 선택했다는 근거가 있다면 해시만으로 복원을 인정하지 않는다. 공통 비교기는 파일을 직접 읽지 않는다.
3. 비병합 평가에서 `unnamed_classes="none"`을 기록했으면 현재 이름 목록이 줄어도 그 사실로 당시 평가에 포함된 라벨을 빼지 않는다. 당시 제외 표시가 해시라면 현재 파일에서 계산한 제외 표시와 일치하는 등 당시의 제외 목록을 확정할 수 있을 때만 그 목록을 적용한다. 확인할 수 없는 제외 목록이나 달라진 파일은 미상으로 처리한다. 병합 평가는 해당 버전의 실제 제외 규칙을 적용하고, 병합되기 전 ID를 보존한다.
4. 당시 유효한 ID가 0과 1이면 `[0]`과 전체는 불일치, `[0,1]`과 전체는 일치다. ID 1뿐인 이미지가 제외돼 0만 남았다는 근거가 있으면 `[0]`도 전체와 같다. 빈 라벨만 있거나 범위가 불명확할 때 빈 집합이라는 이유로 모든 필터를 동일시하지 않는다. 평가에 쓰인 ID를 복원할 수 없다면 필터와 전체의 동등성은 `PARTIAL`로 보류한다.
5. 학습 규모 비교에서는 평가와 학습 양쪽에 같은 필터가 적용될 수 있다. 평가에서 전부 선택해도 학습 데이터에서 일부 ID가 빠졌다면 학습 조건이 다르다. 학습 목록과 평가 목록의 근거를 각각 확인한다. `ScalingRun.subset`은 학습 이미지 집합이고 `dataset.subset`은 평가 부분집합이다. 서로 대입하지 않는다.

`RunConditions.among`, `ScalingRun.scored_classes`, 시계열 키, 현재 실행과 곡선의 연결, 후보와 곡선의 연결에 이 해석을 공유한다. 단순히 `set(range(현재 클래스 수))`가 필터에 포함되는지를 보는 경로가 남지 않게 한다. 동일한 파일은 경로와 제외에 영향을 주는 조건이 같을 때만 한 번 읽어 재사용한다.

**후속 선택지.** 원본을 보관하지 않는 프로젝트에서도 필터가 전체인지 확인해야 한다면 별도 호환성 변경으로 기록 확장을 검토한다. `class_count_at_evaluation`은 당시 이름 개수일 뿐이므로 단독으로 원래 ID 집합을 입증하지 못한다. 필요하다면 당시의 유효 ID 집합 또는 그 범위를 입증하는 자료를 함께 설계한다. 이 단계가 필요한 근거와 기존 형식에서 보류되는 실례를 먼저 기록한다.

| 나중에 근거를 추가할 입력 | 함께 점검할 경로 |
|---|---|
| `inspector.yaml`의 `training_runs[]`, `baselines[].evaluation` | `inspector-config.schema.json`, `training_record`, `_accuracy_provenance`, `_baseline_record` |
| `evaluations.json`의 `evaluations[].dataset`, `baselines[].dataset` | `evaluations.schema.json`의 공통 dataset 정의, `record_evaluation.py`, `evaluations.py` |
| `scaling_runs.yaml`의 `runs[]` | `scaling-runs.schema.json`, `read_scaling_run`, `ScalingRun`. 이 경로에는 현재 `unnamed_classes` 필드가 없다. |
| 출력 | `report.schema.json`의 `accuracy_evaluation`, provenance, dataset 참조, 기존 출력 읽기 테스트 |

[입력·출력 스키마](../skills/performance-is-errthing/assets/schemas/)의 `additionalProperties: false`와 기존 입력 `version: 1` 호환성을 유지한다. 도구 버전 `0.13.0`과 출력 스키마 버전 `0.14.0`은 별도로 관리된다. 내부 리팩터링에 릴리스 버전 변경을 섞지 않는다.

### 3.3 공통 정규화와 누락값

| 항목 | 구현 규칙 |
|---|---|
| 평가기 | `common.evaluator_key`, `version_key`를 재사용한다. `1.4.2`와 `1.4.2.0`은 동일하다. 기준값 비교에서 패키지 충돌은 불일치, 버전 미상이나 다른 버전은 기존대로 `PARTIAL`이다. |
| 분할 | 같은 평가 대상을 요구한다면 알려진 `split_hash`가 같아야 한다. 양쪽이 split 이름을 기록하는 경로에서는 이름도 비교한다. 범용 baseline에는 최상위 `split` 필드가 없으므로 이를 필수로 추가하지 않는다. |
| 부분집합 | **변경.** `dataset.subset`의 서로 다른 명시값은 불일치다. 명시한 부분집합과 전체도 불일치다. 이 입력에서 생략과 null은 모두 별도 부분집합을 지정하지 않은 전체를 뜻한다. ID가 같아도 서로 다른 해시를 덮어쓰지 않는다. |
| 제외된 라벨 | `evaluation_splits.unnamed_differ`와 `leaves_open`을 공유한다. `"none"`은 미지정과 다르다. 같은 해시의 다른 기록이나 관련 val에 제외 근거가 있을 때 미기록 쪽을 보류한다. 양쪽이 병합된 경우의 기존 예외는 유지하되 필터 일치와 별개로 처리한다. |
| 클래스 | `evaluation_conditions.read_condition`, `class_ids`, `comparable`을 사용한다. `0`, `0.0`, `"0"`, `"[0]"`은 해당 입력 경로가 허용할 때 동일하다. `"1 2"`와 `"12"`는 구분한다. 클래스 이름의 대소문자를 임의로 바꾸지 않는다. |
| 기본값 | 생략한 `single_cls`와 false는 같다. 박스 유형 생략 시 기본값 규칙이 있는 경로에서만 `axis_aligned`를 적용한다. 어댑터가 박스 유형을 판정할 수 없다고 한 경우는 미상으로 유지한다. |
| 시점 | `evaluations.record_step`(`349911e`의 `evaluation_rules._step`)처럼 레코드의 step과 지표 단계의 step 양쪽을 읽는다. `epoch=5`와 `iteration=5`를 같은 시점으로 취급하지 않는다. |
| 수치 | `evaluations.normalize`, `exact_decimal`, `exact_difference`, `settled`와 기존 seed 판단을 유지한다. 표시에 쓴 반올림 값으로 조건을 다시 판정하지 않는다. |

## 4. 목적별 비교 정책

아래 이름은 내부 정책 구분용이다. 호출부는 정해진 목적을 선택하고 자신만의 예외 목록을 추가하지 않는다.

| 목적 | 반드시 확인할 조건 | 허용하는 차이 또는 예외 |
|---|---|---|
| `BASELINE` | 지표와 정의, 평가기, 평가 대상, 두 기록이 선언한 조건 및 지표의 필수 조건 | 모델이나 훈련 실행은 달라도 된다. 학습 어댑터는 `trained_input_sizes` 후보의 교집합을 검사한다. |
| `THROUGHPUT_BASELINE` | `device, imgsz, precision, batch, includes_pre_post` | 기존 `inspector.yaml` 처리량 경로에는 평가 세트 해시를 요구하지 않는다. |
| `SERIES` | 모델 ID·버전, task, training_run, 데이터셋 ID와 평가 대상, 평가기, 정규화된 조건, 지표, step 단위 | 시점과 체크포인트는 달라질 수 있다. 실제 학습 데이터 규모를 기록하지 않는 일반 평가 기록에 새 필수값을 요구하지 않는다. |
| `TRAIN_VAL` | 같은 모델·버전, 데이터셋 ID, 지표, 평가기, 필수 조건, 시점 및 체크포인트 | train과 val은 서로 다른 분할이다. 두 분할 해시가 같아야 한다는 검사를 적용하지 않는다. |
| `SCALING_RUNS` | 평가 대상·평가기·박스 유형·클래스, 모델과 학습 조건, 등록된 지표 | 학습 규모·학습 부분집합·seed는 실험 축이다. 같은 규모의 독립 반복을 허용한다. 학습 예정 epochs와 최고 성능을 기록한 epoch를 구분한다. |
| `OBSERVED_ON_CURVE` | 현재 실행의 고유 기록이 곡선의 평가 조건·학습 조건과 맞는지 | 곡선의 첫 실행에서 현재 실행에 없는 해시나 평가기를 빌려오지 않는다. 현재 점만 보류할 수 있다. |
| `QUALITY_LINK` | 한 후보의 정확도와 품질 제약 간 모델, 학습 시점, 평가 대상, 평가기, 양측의 품질 관련 조건 | mAP50과 mAP50-95처럼 지표 ID는 달라도 된다. 동일 레코드와 내보낸 모델의 예외는 아래 규칙을 따른다. |
| `RUNTIME_LINK` | 배포 장치, 모델 ID·버전, 정확도에 필요한 조건과 벤치마크가 선언한 관련 조건 | 정확도 측정 장치·배치와 배포 장치·배치는 달라도 된다. 별도 벤치마크의 평가기와 split을 품질 기준으로 검사하지 않는다. |
| `RUNTIME_GROUP` | **변경.** 같은 후보에서 연결된 런타임 제약을 함께 만족하는 기기, 배치, 정밀도와 관련 설정 | 다른 후보의 배치는 달라도 된다. 전후처리 범위가 양쪽에 명시되면 비교한다. |
| `MEASURED_RANK` | 적격 후보의 평가 지표·평가기·split·부분집합·제외 정보·클래스·박스 유형 | 다른 모델끼리 비교한다. 후보별 입력 크기나 정밀도 차이는 허용한다. |
| `SATURATION_RANK` | 적격 후보 모두의 유효한 추정치, 배포 지표, 공통 ε·평가기·평가 대상·클래스·박스 유형 | 후보 자신의 정확도 기록과 곡선의 입력 크기·클래스·박스 유형도 확인한다. 곡선끼리 같은 평가 세트를 써야 한다. 실측 순위의 해시와 포화 순위의 해시가 같을 필요는 없다. |

### 4.1 시계열과 train/val 예외

- `_setup_key`는 `_series`와 `_latest` 양쪽에 영향을 준다. 설정 키에 부분집합·제외 정보를 반영하고 지표별 시계열과 최신 관측 선택을 모두 시험한다. 서로 다른 부분집합의 마지막 관측이 다른 그룹을 지우면 안 된다.
- `training_run`이 없으면 같은 시계열로 판단하지 않는다. `unnamed_classes` 미기록과 `none`을 같은 상태로 묶기 전, 같은 해시에 명시적인 제외 기록이 있는지 검사한다. 제외 정보 누락으로 판단할 수 없는 시계열은 `not_applied`와 구체적인 사유를 남긴다. 모든 출처가 동일한 `FILE` 경로라면 기존 `_setup_gap`에서 허용하던 평가기 버전, 해시, 필수 조건의 누락 예외만 유지한다. 명시된 충돌이나 중복 step까지 허용하지 않는다. 같은 단위에서 시점이 중복되거나 시점이 한 개면 진단을 보류한다.
- train/val은 `_checkpoint_issue`와 `_pair_issue`의 기존 보수성을 유지한다. 양쪽 체크포인트 이름이 같고, 어느 한쪽에 해시가 있으면 양쪽에 같은 해시가 있어야 한다. 이름만 있으면 같은 훈련 실행과 명시적 동일 step이 있어야 한다. 동일 해시가 있고 양쪽 모두 step이 없는 경우도 기존 테스트대로 처리한다.

### 4.2 배포 후보 한 개를 판정하는 순서

1. 정확도 레코드와 각 제약에 연결된 측정을 수집한다. `metric_definitions`의 kind와 required_conditions를 읽는다. 정의되지 않은 사용자 지표를 임의로 품질 또는 속도 지표로 해석하지 않는다.
2. 품질 제약은 같은 레코드의 다른 지표라면 자체 근거를 인정한다. 이 경우에도 기기와 필수 조건은 확인한다. **변경.** 별도 기록이 명시한 training_run이나 같은 실행의 step이 충돌하면 `unmeasured`다. 자체 품질값과 연결한 동일 지표의 값은 정규화한 뒤 같은 한계로 검사한다. 둘의 통과 여부가 다르면 `unmeasured`다. 둘 다 통과하거나 둘 다 미달이면 각각 `pass` 또는 `fail`을 유지한다. 같은 장치에서 유효한 후보가 여러 개면 기존처럼 보류한다.
3. 내보내기 때문에 체크포인트의 파일명·해시만 달라질 수 있다. 그것만으로 다른 모델이라고 단정하지 않는다. 기존 입력처럼 양쪽에 실행·시점 정보가 전혀 없으면 명시적인 측정 연결 및 기존 동일 설정 검사를 유지한다. 한쪽만 시점 또는 실행을 생략한 구형 입력도 기존 연결을 유지하되, 동일하다고 확인된 증거로 채워 넣지 않는다. 내보내기는 알려진 시점 충돌을 무시할 근거가 아니다.
4. 런타임 제약은 먼저 각 측정의 장치와 필수 필드를 확인한다. `latency_p50`, `latency_p95`, `throughput`은 입력 크기·배치·정밀도·장치·전후처리 포함 여부가 필요하다. `peak_memory`는 배치·정밀도·장치가 필요하다. 메모리에 전후처리 플래그만 없다는 이유로 거부하지 않는다.
5. **변경.** 연결에 성공한 런타임 측정 전체를 한 번 더 검사한다. 배치나 정밀도가 다르면 통과한 것으로 보였던 충돌 측정을 `unmeasured`로 바꾸고 후보를 제외한다. 이미 한계를 위반한 `fail`은 유지한다. 측정 원본은 지우지 않는다. 입력 크기를 양쪽이 명시하면 같아야 한다. 측정 범위 `includes_pre_post`는 두 측정이 모두 명시했다면 일치해야 한다. 이 필드가 필요 없는 메모리 측정에서의 생략은 허용한다. 충돌할 때 연결 순서로 하나를 고르지 않는다.
6. 정확도가 측정됐고 모든 제약이 `pass`일 때만 적격이다. 적격 후보 사이의 실측 비교와 포화 비교를 각각 실행한다. 한 순위가 보류돼도 별개로 유효한 다른 순위는 유지한다.

### 4.3 내부 판정을 사용자 결과로 번역하기

| 호출부 | 일치하지 않거나 근거가 부족할 때 |
|---|---|
| 학습·처리량 기준값 | 현재 측정은 보존한다. `gap_pp` 또는 `gap_fps`는 null로 두고 사유를 적는다. 같은 조건인 정확도 기준값이 여럿이면 기존처럼 `PARTIAL`이다. |
| 일반 평가 기준값 | 지표가 일치하는 각 baseline에 대해 `gap`, `gap_unit`, `change`를 null로 두고 `reasons`에 근거를 기록한다. |
| 시계열·train/val | 서로 다른 시계열을 분리한다. 적용할 근거가 부족한 진단은 `not_applied`와 reason·needs를 남긴다. `not_observed`는 정상적으로 검사한 경우에만 사용한다. |
| 포화 추정 | 서로 다른 실행 조건이면 `UNKNOWN`과 `incomparable_runs`를 사용한다. 현재 실행만 곡선에 연결할 수 없을 때는 현재 점과 그에 의존하는 격차만 보류한다. |
| 배포 | 연결을 입증할 수 없으면 `unmeasured`, 값과 연결 ID는 null, 사유 필수다. 유효한 측정이 한계를 어겼을 때만 `fail`이다. 순위 보류 시 기존 reason 구조를 사용한다. |

## 5. 구현 후 반드시 통과할 사례

테스트 ID는 작업 기록에서 쓰는 참조 번호다. 각 행마다 실패 사례와 정상 대조군을 함께 둔다. 임시 프로젝트는 기존 테스트의 팩토리로 만들고 이전 대화, 로컬 절대 경로, 외부 ZIP, 다운로드에 의존하지 않는다.

| ID | 입력을 바꾸는 방법 | 확인할 결과와 대조군 |
|---|---|---|
| C01 | 1절의 과거 필터 사례. 기준값 쪽만 `[0]`인 경우도 반복 | YAML 이름을 바꿔도 잘못된 격차가 생기지 않는다. 양쪽 필터가 `[0]`인 경우에는 원래 격차를 유지한다. |
| C02 | [ScalingProject](../tests/test_analyze_scaling.py)로 규모 2·4·8·16장에 각각 두 시드를 만든다. 점수는 0.35·0.45·0.50·0.53에 두 번째 시드만 0.001을 더한다. 평가기 8.4.226, 이름 1개, 각 라벨에 원래 ID 0과 1의 정상 박스 한 개씩, 전부 `single_cls=true`. 16장에만 `classes=[0]`을 넣는다. | 원래 두 객체 중 한 개만 선택하므로 `UNKNOWN / incomparable_runs`가 되어야 한다. 8→16장 +3.00%p와 D* > 8을 출력하면 실패다. 모두 필터 생략 시에는 기존 추정을 유지한다. |
| C03 | 일반 baseline은 day, 평가 기록은 night, 나머지 조건과 상위 해시는 같다. 이후 한쪽 subset을 제거한다. | 처음과 한쪽만 없는 경우 모두 `NOT_COMPARABLE`이다. 둘 다 day이거나 한쪽은 null이고 다른 쪽은 생략이면 기존 비교로 복귀한다. 앞 두 경우 격차가 없다. |
| C04 | 같은 실행의 epoch 5·10·15에 80%·86%·70%, 허용 하락 2%p. 마지막 항목의 subset만 바꾸고, 별도 사례에서 `unnamed_classes`만 none에서 다른 해시로 바꾼다. | 서로 다른 그룹을 잇는 16%p 하락 경고가 없다. 원래대로면 경고가 있다. 동일 파일 출처라도 명시적 충돌을 무시하지 않는다. |
| C05 | 1절의 배치 반례에 A의 배치 1 실측 40 fps·1 GiB, 배치 8 실측 130 fps·3 GiB를 모두 준비하고 연결 ID만 바꾼다. | 같은 배치 조합은 각각 속도 또는 메모리에서 fail이다. 교차 조합은 unmeasured다. 세 경우 모두 B가 1위다. A의 배치 8 메모리를 1 GiB로 바꾸고 배치 8끼리 연결하면 A가 1위다. |
| C06 | A의 epoch 100 기록에 mAP50-95 47%, mAP50 54%를 둔다. 같은 훈련 실행의 epoch 5 mAP50은 72%다. B는 37%와 62%, 제약은 mAP50 ≥ 60%다. | A를 epoch 100과 연결하면 fail, epoch 5와 연결하면 unmeasured다. B가 계속 1위다. 같은 시점에 파일명만 바뀐 내보내기 대조군도 확인한다. |
| C07 | A 정확도와 품질 제약의 해시는 같게 유지하고 `unnamed_classes`를 한쪽만 변경한다. 별도 사례에서 A와 B의 적격 정확도 기록에 각각 day와 night를 넣는다. | 전자는 A만 제외한다. 후자는 적격 후보 사이의 실측 순위 전체를 보류한다. 이름과 해시가 같은 정상 기록은 순위를 유지한다. |
| C08 | train과 val의 해시를 다르게 두고 같은 체크포인트를 가리킨다. 이후 한쪽 체크포인트 해시만 바꾼다. | 처음은 진단 가능하다. 변경 후 `not_applied`다. 한쪽 해시 누락, 이름만 있고 실행·시점 미상인 경우도 거부한다. |
| C09 | 각 후보의 포화 실험은 동일 평가 세트다. 실측 정확도 세트만 다른 해시로 바꾼다. 이어서 현재 실행의 기록된 해시를 제거한다. | 포화 순위 자체를 실측 해시 차이로 차단하지 않는다. 현재 실행을 곡선 위에 올릴 때는 그 실행 자체의 근거가 없으므로 보류한다. 두 사례를 독립 테스트로 만든다. |
| C10 | `0.403 fraction`과 `40.3 percent`, `0,2`와 `2, 0`, `1.4.2`와 `1.4.2.0`, `single_cls=false`와 생략을 각각 교환한다. | 판정과 추천이 같다. 잘못된 `1 2`를 `12`로 합치지 않는다. 사용자 정의 지표와 회귀의 낮을수록 좋은 방향도 보존한다. |
| C11 | 명시적인 평가기 패키지 충돌과 해시 누락을 함께 주고 입력 목록 순서를 뒤집는다. day·미상·night도 순열을 바꾼다. | 불일치가 우선이며 누락 사유도 남는다. 순서에 따라 승자·비교 가능 여부·진단이 바뀌지 않는다. 원본 입력 순서를 보존하는 배열은 ID로 대응해 검사한다. |

**C06·C07 구현 주의.** [배포 테스트의 도우미](../tests/test_environment_best.py)에서 `_bench`는 기본 평가기가 `_accuracy`와 다르다. 품질 제약용 `measured`에는 `measured["evaluator"] = dict(accuracy["evaluator"])`를 적용하고 같은 모델 ID, 유효한 배포 장치, 동일한 입력 크기·정밀도·분할 해시를 준다. 정확도 레코드 자체를 장치의 제약 측정으로 연결하면 그 레코드에도 `conditions.device`를 적는다. C06에서는 같은 `training_run`을 유지한다. 시점만 다른 경우와 같은 시점의 값만 충돌하는 경우도 따로 검증한다. C07에서는 `dataset.unnamed_classes`만 `"none"`에서 `OTHER_HASH`로 바꾼다. 각각 실제 거부 사유까지 단언해야 잘못된 평가기나 기기 때문에 우연히 통과하는 일이 없다.

측정값만 바꾸면 조건 비교 결과는 일정해야 한다. 단, 연결한 기록이 동일 지표의 원래 측정과 모순되는지 검사하는 단계는 별도다. 표기 변경과 의미 변경을 한 테스트에서 동시에 하지 않는다.

## 6. 작업 순서와 완료 기준

각 단계에서 새 테스트를 실제로 실행한다. 중간에 작업을 넘기면 마지막으로 통과한 단계, 아직 실패하는 테스트 ID, 다음 실행 명령을 남긴다. `pytest`의 `-k` 필터로 검사할 경우 수집한 테스트가 0개인 결과를 성공으로 기록하지 않는다. 아래 항목을 작업 단위로 사용한다.

### 단계 0 · 기준 동작 확보

- [ ] 1절의 두 테스트와 C01·C05 대조군을 작성하거나 기존 테스트에서 대응 사례를 확인한다. 이어서 각 단계의 나머지 사례를 해당 구현보다 먼저 추가한다.
- [ ] [골든 테스트](../tests/test_golden.py), [어댑터 분리 테스트](../tests/test_adapter_separation.py), [스키마 테스트](../tests/test_schemas.py)를 먼저 실행한다. 실패가 이미 있었다면 수정 전 로그를 분리한다.
- [ ] `tests/test_comparison_regressions.py`의 두 테스트에 대해 예상 판정이 달라서 실패했는지 확인한다. 예상과 다르면 HEAD와 테스트 데이터를 먼저 대조한다.

### 단계 1 · 공통 타입과 검사 함수

- [ ] 2절의 패키지를 추가하고 `tests/test_comparison.py`에 정규화, 사유 우선순위, 비교 방향, 누락 처리, 입력 불변성 테스트를 둔다. 양방향 비교인 정책에서만 좌우 대칭을 요구한다.
- [ ] `evaluation_conditions.py`와 `evaluation_splits.py`의 기존 해석을 재사용한다. 한쪽에 기본값이 생략된 경우, 양쪽 필수 조건이 동시에 없는 경우, 해시가 같아도 subset이 다른 경우를 따로 검증한다.
- [ ] 계층 분리 테스트에 새 모듈을 등록한다. 제품 호출부 연결 전에는 기존 JSON과 Markdown에 변화가 없어야 한다.

### 단계 2 · 과거 근거와 기준값 비교

- [ ] 3절의 기존 근거 복원 경로를 먼저 구현한다. 현재 이름만 달라진 경우와 라벨 파일 자체가 달라진 경우를 구분한다. `tests/test_record_evaluation.py`에서 기록 후 다시 읽는 동작을 확인한다. 3.2절의 선택적 스키마 확장은 이번 완료 조건에서 제외한다.
- [ ] `analyze_training._accuracy_provenance`, `_class_issues`, `_compare`, `_with_baseline`과 `evaluations.compare`의 공통 판정을 연결한다. `analyze_training.throughput_metric`은 기존 처리량 전용 조건을 유지한다. 격차 계산과 기준값 선택 순서는 기존 호출부에서 담당한다.
- [ ] **테스트 변경 근거를 남긴다.** `tests/test_analyze_training.py`, `tests/test_analyze_scaling.py`, `tests/test_environment_best.py`에 같은 이름의 `test_a_filter_that_keeps_every_class_is_none`이 있다. 당시 근거가 충분한 경우와 현재 YAML만 있는 경우로 분리한다. **변경.** 필터 보존에 한해 기존 “provenance에서 필터가 사라진다”는 기대를 교체한다. 입력에서 필터를 생략했다면 필터를 새로 만들지 않는다. 이 테스트들을 삭제하거나 단언을 느슨하게 바꾸는 데 그치지 않는다.
- [ ] C01·C03·C10을 통과시키고 기준값 중복, 다른 평가기, 회귀 지표, 표시 정밀도 테스트를 다시 실행한다.

### 단계 3 · 진단

- [ ] [evaluation_rules.py](../skills/performance-is-errthing/scripts/evaluation_rules.py)의 `_setup_key`, `_series_key`, `_setup_gap`, `_latest`가 같은 평가 범위 정의를 사용하게 한다. `_setup_key`가 다른 지표 간 관계 검사에도 쓰이므로 지표 ID는 시계열 키에서만 추가한다.
- [ ] `_checkpoint_issue`, `_pair_issue`와 후보 페어 선택을 함께 검토한다. 진단의 수치 기준과 원인 문구는 바꾸지 않는다.
- [ ] C04·C08·C11과 `tests/test_framework_logs.py`를 실행한다. 동일 로그의 정상 시계열과 서로 다른 실행의 동일 epoch를 구분한다.

### 단계 4 · 배포 후보와 실측 순위

- [ ] [environment_best.py](../skills/performance-is-errthing/scripts/environment_best.py)의 `_measurement_issue`와 `_evaluation_difference`에서 연결 목적을 선택한다. `_constraint`에서 연결할 수 있는 측정을 찾고 `_setting`에서 런타임 조합을 검증한 뒤 적격성을 확정한다.
- [ ] `_measured_ranking`에서 후보 간 평가 대상 검사를 적용한다. 한 후보만 연결할 수 없을 때와 여러 적격 후보를 비교할 수 없을 때의 출력을 구분한다.
- [ ] C05·C06·C07을 통과시킨다. 장치가 다른 정확도 평가, 동일 레코드의 품질값, 중복 측정, 공동 1위, seed 불확실성 테스트를 유지한다.

### 단계 5 · 포화 추정 연결

- [ ] [analyze_scaling.py](../skills/performance-is-errthing/scripts/analyze_scaling.py)의 `read_scaling_run`과 `_check_comparable`에서 필터 원본과 정규화 결과를 분리한다. `REQUIRED_FIELDS`, `COMPARED_FIELDS`, 알 수 없는 학습 인자 거부, 같은 부분집합·seed 및 복사된 결과 거부를 보존한다.
- [ ] [ultralytics_adapter.py](../skills/performance-is-errthing/scripts/ultralytics_adapter.py)의 `_evaluation_issues`와 `_observed`는 분석한 실행 자체의 근거를 쓴다. `environment_best._saturation`과 `_saturation_ranking`은 후보와 해당 곡선의 연결, 후보별 곡선 간 비교를 분리한다.
- [ ] C02·C09를 통과시킨다. 지원하지 않는 지표와 박스 유형 충돌은 계속 보류한다. 실측 D*와 곡선에서 읽는 정확도의 기존 범위 제한을 유지한다.

### 단계 6 · 중복 제거와 문서

- [ ] 호출부에 남은 검사 중 어떤 것이 정책 공통이고 어떤 것이 어댑터 전용인지 확인한다. 중복된 버전·필터·subset 비교를 제거한다. `generate_report.py`는 결정을 다시 내리지 않고 결과를 표시한다.
- [ ] [한국어 PRD](PRD.md), [영문 PRD](PRD.en.md), [설정 예제](../skills/performance-is-errthing/references/configuration.md), [결과 해석](../skills/performance-is-errthing/references/interpreting-results.md), [모듈 경계](../CONTRIBUTING.md), [변경 기록](../CHANGELOG.md)의 Unreleased 항목을 갱신한다. 과거 기록을 현재 YAML로 소급해 채우면 안 되는 이유와 배치 혼합 예시를 넣는다.
- [ ] 골든 출력 변화는 사례 ID와 연결해 파일별로 검토한다. 테스트 실패를 없애려고 골든 파일을 일괄 갱신하지 않는다. 구버전 보고서 검증과 플러그인 단독 설치 경로도 확인한다.

## 7. 확인 명령과 인수 조건

저장소 루트에서 개발용 가상환경을 활성화한다. 개발 의존성이 없다면 전용 가상환경에 [requirements-dev.txt](../requirements-dev.txt)를 설치한다. 블록의 명령을 한 줄씩 실행하고, 부분 테스트에는 커버리지를 붙이지 않는다.

```bash
git rev-parse HEAD
git status --short --branch --untracked-files=all
python -m pytest -p no:cacheprovider -q tests/test_packaging.py tests/test_adapter_separation.py tests/test_schemas.py tests/test_golden.py
```

다음 명령은 파일이 추가된 단계부터 해당 줄을 실행한다. 1절의 테스트를 기존 모듈에 통합했다면 그 모듈 경로로 바꿔 실행한다. 아래 6줄은 각각 공통 코드, 기준값, 진단, 배포, 규모 비교, 출력 검증에 대응한다.

```bash
python -m pytest -p no:cacheprovider -q tests/test_comparison.py tests/test_comparison_regressions.py tests/test_adapter_separation.py
python -m pytest -p no:cacheprovider -q tests/test_analyze_training.py tests/test_evaluations.py tests/test_evaluation_splits.py tests/test_record_evaluation.py
python -m pytest -p no:cacheprovider -q tests/test_evaluation_rules.py tests/test_framework_logs.py
python -m pytest -p no:cacheprovider -q tests/test_environment_best.py tests/test_seed_noise.py
python -m pytest -p no:cacheprovider -q tests/test_analyze_scaling.py tests/test_training_images.py tests/test_saturation.py tests/test_measured_d_star.py
python -m pytest -p no:cacheprovider -q tests/test_report.py tests/test_shown_numbers.py tests/test_golden.py tests/test_schemas.py
```

최종 검사는 [CI 설정](../.github/workflows/ci.yml)과 [별도 반례 모음](../tests/review_probes.py)을 함께 따른다.

```bash
ruff check skills tests scripts
mypy skills/performance-is-errthing/scripts --ignore-missing-imports
python -m pytest -p no:cacheprovider -q -ra tests/review_probes.py
python -m pytest -p no:cacheprovider -q -rs --cov --cov-report=term:skip-covered
python scripts/check_install.py
git diff --check HEAD
git status --short --branch --untracked-files=all
```

**완료 조건**

- [ ] C01~C11의 반례와 정상 대조군이 모두 자동 테스트에 들어갔다. 불충분한 근거로 격차·경고·추천을 생성하지 않는다.
- [ ] 전체 pytest와 별도 반례 모음에 실패가 없다. 커버리지는 저장소 설정의 80% 이상이다. 기존 테스트 개수를 고정된 합격 기준으로 쓰지 않는다.
- [ ] 출력 JSON이 스키마를 통과하고 Markdown의 사유·단위·비교 방향이 JSON과 일치한다. 구형 입력·출력도 읽을 수 있다.
- [ ] 동일 입력을 고정된 시각과 장치 정보로 두 번 실행해 결과가 같음을 확인했다. 레코드·연결 ID 순서를 바꿔도 판정이 같다.
- [ ] 정적 검사와 번들 예제가 통과한다. 개발 환경에서의 성공과 CI의 런타임 전용 설치 검증을 구분해 보고한다.

**구현 완료 보고 형식**은 다음과 같다.

```text
검토한 커밋과 작업 트리
완료 단계 / 보류 단계 / 보류 이유
C01~C11별 수정 전 결과 → 수정 후 결과 → 테스트 경로
의도적으로 바뀐 기존 테스트와 골든 출력, 그 이유
pytest / 별도 반례 / 커버리지 / Ruff / mypy / 설치 예제
실제로 확인하지 못한 환경과 남은 위험
```

## 8. 별도 작업으로 남길 입력·통계 문제

다음 문제는 비교기에 들어오기 전부터 근거가 틀리거나, 비교 뒤에 통계를 계산하는 과정에서 발생한다. 이미 별도 수정 중일 수 있으므로 확인하고, 이번 공통화만으로 해결됐다고 보고하지 않는다.

| 후속 작업 | 재현 기준 |
|---|---|
| 실제 로더와 파일 목록·라벨 해석 일치 | 중간 행 끝 공백 또는 라벨의 UTF-8 BOM으로 로더가 3장 중 2장을 읽을 때 원래 3장과 같은 평가 세트로 확정하지 않는다. |
| 버전 파일 파싱 | TOML 주석·키 순서, 괄호가 있는 정확한 버전 지정에서 충돌 후보를 누락하지 않는다. |
| 실행 수집 순서 | 읽을 수 없는 항목이 맨 앞에 있어도 뒤의 다른 실행에서 발생한 제외 이미지 경고가 사라지지 않는다. |
| 포화 구간 해석 | 중심 곡선의 D*는 범위 안이지만 부트스트랩 400개 중 204개가 외삽 한도를 넘는 경우, 해당 구간의 해석 한계를 표시하는 정책을 별도로 검증한다. |
