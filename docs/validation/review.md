# performance-is-errthing 코드 리뷰 가이드

리뷰 결과를 처음 읽는 사람이 같은 커밋에서 같은 입력으로 다시 확인할 수 있게 기록한다. 이 문서는 **저장소 코드를 검토할 때** 쓴다. 모델을 새로 학습하거나 사용자 프로젝트를 검사할 필요가 없다.

## 다른 모델에 붙여 넣을 요청문

> `docs/validation/review.md`를 읽고 순서대로 한국어로 리뷰해 줘. 범위는 마지막으로 리뷰를 마친 커밋 이후부터 현재 HEAD까지와 미커밋 변경이야. 기준 커밋을 모르면 확인 가능한 범위를 먼저 밝혀 줘. 원본 파일을 고치거나 커밋하지 마. 기본 테스트와 별도 반례를 모두 실행하고, 이전 지적마다 해결 여부를 재현해 줘. 변경된 로직에서 새 경계 사례도 하나 이상 확인해 줘. 결과는 심각도순으로 파일·줄, 입력, 기대값, 실제값, 재현 명령을 붙여 줘. 못 돌린 항목과 이유도 밝혀 줘.

범위를 지정하려면 끝에 “기준 커밋은 `<해시>`야. 이 커밋 자체는 제외해 줘.”를 덧붙인다.

**진행 순서** 범위 기록 → 환경 준비 → 기본 검사 → 이전 반례 → 변경별 검증 → 결과 보고. 테스트가 통과해도 변경된 로직과 최종 리포트를 직접 확인한다.

## 1. 무엇이 바뀌었는지 먼저 확인한다

저장소 루트에서 시작한다. 명령은 macOS와 Linux의 bash·zsh 기준이다.

```bash
git rev-parse --show-toplevel
git status --short --branch --untracked-files=all
git log -12 --oneline --decorate
git rev-parse HEAD
git diff --cached --stat
git diff --stat
git diff --check HEAD
```

- 사용자가 정한 범위가 우선이다. 그다음으로 직전 **완료된 리뷰**의 마지막 커밋을 찾는다. 중간에 멈춘 리뷰의 커밋은 포함한다.
- 기준을 모르면 임의로 “이후 전체”라고 쓰지 않는다. 예를 들어 최신 커밋과 미커밋 변경만 확인했다면 그 범위를 적는다. PR이라면 대상 브랜치와의 `git merge-base`를 사용한다.
- `git diff HEAD`는 추적 중인 변경만 보여 준다. 상태 목록의 `??`에서 관련 소스·테스트·문서를 따로 읽는다. 비밀값이나 개인 데이터는 출력하지 않는다.

아래 첫 줄은 **과거 리뷰 예시**다. 실제 리뷰의 기준 해시로 바꾼다. 해당 해시가 없거나 HEAD의 조상이 아니면 범위를 다시 확인한다.

```bash
BASE=6f86156
git merge-base --is-ancestor "$BASE" HEAD
git log --reverse --oneline "$BASE"..HEAD
git rev-list --count "$BASE"..HEAD
git diff --stat "$BASE" HEAD
git diff --check "$BASE" HEAD
git diff "$BASE" HEAD
git diff HEAD
```

큰 변경은 `git diff --name-status "$BASE" HEAD`로 목록부터 보고 파일별로 나눠 읽는다. 중간 커밋에서 추가했다가 되돌린 변경은 `git show <해시> -- <경로>`로 확인한다. 긴 출력이 잘렸다면 남은 부분을 읽고 검토 범위를 기록한다.

## 2. 작업 파일을 보존한다

의존성은 [requirements-dev.txt](../../requirements-dev.txt)를 따른다. 기존 가상환경이 있으면 사용한다. 아래 명령은 한 셸에서 이어 실행한다. 셸이 매번 초기화되는 도구라면 같은 환경 변수와 가상환경 경로를 다음 호출에도 전달한다.

```bash
REVIEW_TMP=$(mktemp -d)
echo "$REVIEW_TMP"
unset UPDATE_GOLDEN PYTEST_ADDOPTS
export PYTHONDONTWRITEBYTECODE=1
export COVERAGE_FILE="$REVIEW_TMP/.coverage"
export MYPY_CACHE_DIR="$REVIEW_TMP/mypy"
export RUFF_CACHE_DIR="$REVIEW_TMP/ruff"
if [ -f .venv/bin/activate ]
then
  source .venv/bin/activate
  python -V
  python -m pip show pytest pytest-cov jsonschema PyYAML ruff mypy types-PyYAML
fi
```

`.venv`가 없거나 의존성이 부족하면 사용할 수 있는 Python 3.10 이상으로 임시 환경을 준비한다. 설치가 불가능하면 사용 가능한 검사만 진행하고 빠진 검사를 기록한다.

```bash
python3 -m venv "$REVIEW_TMP/venv"
source "$REVIEW_TMP/venv/bin/activate"
python -m pip install -r requirements-dev.txt
```

- `UPDATE_GOLDEN=1`은 비교할 파일을 덮어쓴다. 리뷰 중에는 켜지 않는다. 자동 수정 옵션, 원본 브랜치 전환, 커밋, 푸시, 릴리스 명령도 사용하지 않는다.
- 반례는 `tmp_path`나 임시 복제본에 만든다. 분석 대상의 코드를 import하거나 체크포인트를 로드하지 않는다. 테스트는 신뢰하는 저장소에서만 실행한다.
- 전체 테스트에는 Git 이력이 필요하다. [릴리스 테스트](../../tests/test_release_script.py)가 임시 복제본을 만든다. ZIP이나 `git archive`만 풀어 놓은 디렉터리에서는 이 검사가 실패할 수 있다.

## 3. 기본 검사를 실행한다

먼저 구조·스키마·기존 출력부터 확인한다. 이어서 [CI](../../.github/workflows/ci.yml)와 같은 범위의 정적 검사와 전체 테스트를 실행한다. 각 명령을 따로 실행하고 바로 종료 코드와 결과를 적는다. 마지막 명령의 성공만 보면 앞선 실패를 놓친다. 실패해도 독립적인 검사는 이어 간다.

```bash
python -m pytest -p no:cacheprovider -q tests/test_packaging.py tests/test_adapter_separation.py tests/test_schemas.py tests/test_golden.py
ruff check skills tests scripts
mypy skills/performance-is-errthing/scripts --ignore-missing-imports
python -m pytest -p no:cacheprovider -q --cov --cov-report=term:skip-covered
python scripts/check_install.py
```

| 검사 | 판정 기준 | 실패하면 먼저 볼 곳 |
|---|---|---|
| 빠른 검사 | 실패·수집 오류 없음 | 버전 정보, 어댑터 경계, 스키마, JSON과 Markdown의 변경 이유 |
| Ruff·mypy | 각각 종료 코드 0 | 첫 오류의 파일과 줄, 실행한 도구 버전 |
| 전체 pytest | 실패 0건, [커버리지 기준](../../pyproject.toml) 충족 | 실패한 테스트를 단독 실행하고 경고·건너뜀도 기록 |
| 번들 예제 | 각 예제가 `ok`, 종료 코드 0 | 실패한 예제의 출력 형식과 파일 변경 여부 |

부분 테스트에는 `--cov`를 붙이지 않는다. 현재 전체 커버리지 기준은 80%다. 테스트 개수는 버전에 따라 달라진다. 개발 환경에서 예제가 통과해도 런타임 의존성만 설치한 환경이나 다른 OS까지 확인한 것은 아니다.

## 4. 이전 리뷰의 반례를 다시 확인한다

[review_probes.py](../../tests/review_probes.py)는 2027-01-02부터 기본 pytest와 CI에서 함께 실행된다. 반례만 따로 볼 때 아래 명령을 쓴다. 그보다 앞선 커밋에서는 기본 pytest가 수집하지 않으므로 이 명령을 별도로 실행해야 한다.

```bash
python -m pytest -p no:cacheprovider -q -ra --tb=short tests/review_probes.py
```

- **FAILED** 실패한 줄을 읽는다. 기대값과 실제값이 다른지, 대조군 준비나 코드 import가 깨졌는지 구분한다. 여러 테스트가 같은 원인으로 실패할 수 있다.
- **PASSED** 해당 입력에서 기대한 결과가 나왔다. 기존 반례와 정상 대조군이 모두 통과하는지 확인한다.
- **SKIPPED / ERROR / 수집 0건** 검증 보류다. 권한, 의존성, 입력 형식, 변경된 헬퍼를 확인한다. 출력 문구가 달라진 경우 원본 JSON을 직접 읽는다.
- **단독 재실행** 실패 목록에 나온 `경로::함수명[매개변수]` 전체를 작은따옴표로 감싼다.

```bash
python -m pytest -p no:cacheprovider -vv --tb=long 'tests/review_probes.py::test_box_ranking[measured_accuracy]'
```

### 반례별로 무엇을 확인하는가

아래는 `04ad415`를 검토할 때 사용한 입력이다. 표의 기대 동작은 리뷰 기준이며, 수정 구현이 다른 방식으로 안전하게 거절하면 실제 이유를 읽고 판정한다.

| 테스트 이름에서 `test_`를 뺀 부분 | 입력을 바꾸는 방법 | 기대 동작 |
|---|---|---|
| `unit_change` | 오차 22 한 개와 12 열다섯 개. 단위를 0.1배로 바꾸고 임계값도 0.23에서 0.023으로 변경 | 두 단위 모두 실제 차이가 기준 미만이다. 최종 진단과 원인 제시 여부가 같아야 한다 |
| `variance_contains_raw_value` | 2,000개 오차에서 반올림한 요약만 제공 | 표시한 분산 범위가 원자료 분산 4.4161843764를 포함한다 |
| `box_ranking` 두 경우 | 같은 박스 종류에서 순위가 나오는지 확인한 뒤 B만 회전 박스로 변경 | 실측·포화 양쪽에서 종류가 다른 두 설정의 우열을 단정하지 않는다 |
| `obb_control`, `obb_conflict`, `obb_baseline_order` | OBB 로그, 상충하는 task, 일반·회전 기준값의 순서 교환 | 일치 시 +4.139%p, 불일치·상충 시 격차 없음. 배열 순서가 결론을 바꾸지 않는다 |
| `unlinked_split` | 검증 이미지를 교체한 뒤 원래 학습 경로를 찾을 수 없게 만든다 | 현재 중복은 알리되 이 실행의 검증 세트가 바뀌었다고 단정하지 않는다 |
| `classify_long_field`, `coco_unreadable_csv` | 긴 CSV 필드, 읽을 수 없는 CSV | 분석이 끝나고 확인 가능한 COCO 정보는 보존된다. 권한 제한을 재현할 수 없으면 건너뛴다 |
| `coco_same_name_ids`, `coco_absent_count` | 이름이 같은 두 ID를 바꾸거나 한 클래스를 val·test에서 모두 제거 | ID를 구분하거나 중복 이름을 명시적으로 거부한다. 클래스 수와 클래스·split 쌍의 수를 구분한다 |
| `kitti_holdout` 세 경우 | 시드 0, 시드 1, 두 시드 합산으로 각각 4개·5개 규모를 따로 적합 | 각 적합에서 `fit_unavailable`이 `unstable_fit`으로 시작하는지 확인한다(`71b4c03`부터 곡선 실패는 `reason_code`가 아니라 여기에 기록되고, `reason_code`는 D* 판정의 사유다: seed 하나면 `undetermined_d_star`, 둘이면 없음). `holdout=None`만으로는 4개 규모를 검사했는지 알 수 없다 |

macOS·Python 3.13에서 `04ad415`의 기본 테스트는 통과했다. 이 커밋에는 아직 `review_probes.py`가 없어서 같은 코드의 임시 복제본에 반례 파일을 추가해 실행했다. 별도 반례는 11개 실패, 4개 통과였다. 통과한 항목은 OBB 대조군과 KITTI 세 경우다. **이 개수는 과거 실행 기록이다.** 2026-12-25에 `b380126`과 그 뒤의 미커밋 변경을 같은 환경에서 실행했을 때는 15개가 모두 통과했다. 새로 수정한 뒤에는 각 항목의 결과를 다시 확인한다. 수정 담당자는 해결한 반례를 해당 `test_*.py`에 옮겨 기본 검사에 포함하고 이 표의 경로를 갱신한다.

### 새로 생긴 문제인지 확인하는 방법

같은 반례를 기준 커밋에서도 실행한다. 아래 예시는 1단계의 `BASE`와 2단계의 `REVIEW_TMP`를 사용한다. 원본은 그대로 두고 커밋된 코드만 별도 디렉터리에 복제한다. 복제가 실패하면 그 디렉터리에서 후속 명령을 실행하지 않는다.

```bash
CASE='tests/review_probes.py::test_unit_change'
current_rc=0
python -m pytest -p no:cacheprovider -q --tb=short "$CASE" || current_rc=$?
echo "현재 종료 코드 $current_rc"
BASE_DIR=$(mktemp -d "$REVIEW_TMP/base.XXXXXX")
if git clone -q --local --no-hardlinks --no-checkout . "$BASE_DIR" &&
  git -C "$BASE_DIR" checkout -q --detach "$BASE" &&
  cp tests/review_probes.py "$BASE_DIR/tests/review_probes.py"
then
  base_rc=0
  (cd "$BASE_DIR" && python -m pytest -p no:cacheprovider -q --tb=short "$CASE") || base_rc=$?
  echo "기준 커밋 종료 코드 $base_rc"
else
  echo "기준 커밋 준비 실패. 발생 시점 확인 불가"
fi
```

| 기준 커밋 | 현재 | 판정 |
|---|---|---|
| 통과 | 같은 입력에서 실패 | 이번 범위에서 생긴 회귀 후보. 미커밋 변경이 있으면 깨끗한 HEAD에서도 비교 |
| 같은 증상으로 실패 | 실패 | 기존 문제 지속 |
| 실패 | 통과 | 해당 반례 해결 후보. 정상 대조군·경계값과 최종 출력까지 재확인 |
| 통과 | 통과 | 이 입력으로는 문제를 재현하지 못함 |
| 실행 불가 | 어떤 결과든 | 발생 시점 미확인. 과거 버전의 헬퍼·입력 차이를 제품 결함으로 세지 않음 |

## 5. 이번 변경에 맞는 새 반례를 만든다

기존 테스트의 기대값이 틀릴 수도 있다. 변경된 입력 하나를 골라 **입력 → 파서 → 판정 → JSON → Markdown** 순서로 읽는다. PRD와 구현이 일치해도 사용자가 잘못된 결론을 내릴 수 있는지 따져 본다.

| 변경 분야 | 먼저 읽을 테스트 (`tests/` 아래) | 한 번에 바꿀 조건 |
|---|---|---|
| 회귀·분류·지표 관계 | `test_diagnostic_evidence.py`, `test_regression_properties.py`, `test_evaluation_rules.py` | 단위, 반올림 자릿수, 배열 순서, 임계값 바로 아래·같음·위 |
| 기준값·배포 순위 | `test_analyze_training.py`, `test_environment_best.py`, `test_evaluations.py` | 평가기 버전, split 해시, 박스 종류, 측정 조건 하나만 변경 |
| 학습·수렴·포화 | `test_progress.py`, `test_analyze_scaling.py`, `test_saturation.py`, `test_real_cases.py` | 최고점 재도달, 마지막 결측, 최소 규모 전후, 최대 규모 전체 제외 |
| 데이터·누수 | `test_analyze_dataset.py`, `test_coco_dataset.py`, `test_robustness.py` | 같은 파일명에 다른 내용, 라벨만 교체, 누락 라벨, 서로 다른 split 조합 |
| 프레임워크·장치 | `test_framework_logs.py`, `test_run_selection.py`, `test_profile_hardware.py` | 대상 실행, 기록 출처, 버전 누락, 장치 조회 실패 |
| 출력·읽기 범위 | `test_report.py`, `test_schemas.py`, `test_golden.py`, `test_scan_project.py` | 임시 파일만 사용해 경로 범위, 민감정보 제외, 오류 사유, 동일 입력 반복 확인 |

1. **기대값부터 쓴다.** 유효한 예제에서 정상 판정을 먼저 확인한다. 다음에는 조건 하나만 바꾼다. 예를 들어 평가기 버전만 다르면 수치는 남아도 `gap_pp`는 없어야 한다.
2. **독립적으로 계산한다.** 검사 대상 함수의 반환값을 기대값으로 그대로 쓰지 않는다. 아래 예시는 원래 단위와 변환 단위에서 모두 `False`가 나와야 한다.
3. **최종 출력까지 본다.** 내부 계산이 맞아도 최종 진단이 반올림값으로 돌아갈 수 있다. JSON의 상태, 근거, 비교 조건, 격차와 Markdown의 수치·주의 문구를 짝지어 본다. `UNKNOWN`을 0이나 정상으로 읽지 않는다.
4. **실험의 한계를 남긴다.** 실제 로그와 합성 입력, 시드 평균의 구간 포함 여부와 개별 시드의 포함률, 추정 거절과 예측 정확도 검증을 구분한다. [실험 기록](real-cases.md)의 원자료가 없으면 재계산한 범위까지만 적는다.

```bash
python - <<'PY'
from decimal import Decimal as D
for u in (D(1), D("0.1")):
    errors = [22*u] + [12*u]*15
    mae = sum(errors) / len(errors)
    rmse = (sum(e*e for e in errors) / len(errors)).sqrt()
    threshold = D("0.23") * u
    print(u, rmse - mae, threshold, rmse - mae > threshold)
PY
```

## 6. 근거를 남기고 종료한다

```bash
git rev-parse HEAD
git status --short --branch --untracked-files=all
git diff --check HEAD
```

시작할 때와 비교한다. 작업 중 다른 변경이 들어왔다면 원복하지 말고 검사한 시점과 이후 변경을 구분한다. 실패한 테스트 수를 결함 수로 옮겨 적지 않는다.

**우선순위 예시** P1은 잘못된 모델 추천·판정, 정상 입력의 분석 중단, 읽기 범위 위반처럼 사용자 결정이나 데이터에 직접 영향을 준다. P2는 특정 조건에서의 잘못된 집계·진단이나 예외 처리 누락이다. P3는 실제 결과를 바꾸지 않는 문서·테스트 공백이다. 영향과 재현 범위에 따라 조정한다.

**단계 종료** P1이 남아 있으면 그 검증 단계를 끝내지 않는다. 영향이 제한적인 P2·P3는 기록해 두고 다음 단계와 병행한다.

아래 형식으로 짧게 보고한다. 문제가 없으면 “확인한 범위에서 새 결함을 발견하지 못했습니다”라고 적고 검증 한계를 덧붙인다.

```text
[우선순위] 사용자가 받는 잘못된 결과
- 위치와 재현 명령   파일#L줄, 단독 실행 명령
- 입력과 기대        바꾼 한 조건, 독립적으로 구한 기대값
- 실제와 영향        실제 출력, 어떤 판단이 달라지는지
- 수정 제안          지켜야 할 조건과 추가할 테스트

검토 범위            기준..HEAD, 커밋 수, 포함한 미커밋 변경
이전 지적            항목별 해결 / 지속 / 재현 못 함 / 검증 보류
실행 결과            OS·Python, 기본 pytest·커버리지, 반례, Ruff·mypy, 예제
확인하지 못한 것     이유, 다음에 실행할 명령이나 필요한 원자료
작업 파일            시작과 종료 사이 달라진 파일
```
