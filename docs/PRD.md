# performance-is-errthing — 제품 요구사항 문서 (PRD)

[English](PRD.en.md) | **한국어**

| 항목 | 내용 |
|---|---|
| 문서 버전 | 0.3.0 |
| 대상 릴리스 | v0.8 |
| 최종 수정 | 2026-12-06 |
| 상태 | Draft |

## 목차

1. [개요](#1-개요)
2. [용어 및 표기 규칙](#2-용어-및-표기-규칙)
3. [지원 범위](#3-지원-범위)
4. [입력](#4-입력)
5. [실행 경계](#5-실행-경계)
6. [지표 체계](#6-지표-체계)
7. [증거 모델](#7-증거-모델)
8. [데이터 포화 규모 추정 (v0.2)](#8-데이터-포화-규모-추정-v02)
9. [학습 진척 막대와 실행 환경 (v0.3–v0.5)](#9-학습-진척-막대와-실행-환경-v03v05)
10. [범용 평가 계약 (v0.3부터)](#10-범용-평가-계약-v03부터)
11. [리포트](#11-리포트)
12. [검증 기준](#12-검증-기준)
13. [미결정 사항](#13-미결정-사항)
14. [참고 문헌](#14-참고-문헌)

---

## 1. 개요

### 1.1 목적

performance-is-errthing은 Claude Code Skill 형태의 읽기 전용 진단 도구이다. 사용자가 `/performance-is-errthing`을 실행하면 현재 프로젝트의 데이터, 모델, 학습 결과, 실행 환경을 분석하고, **비교 가능한 근거가 있는 항목에 한하여** 기준값과의 격차와 개선 효과를 검증할 방법을 제시한다.

### 1.2 설계 원칙

| 원칙 | 설명 |
|---|---|
| 결정적 계산 | 수집과 계산은 Python 스크립트가 수행한다. Claude는 결과 JSON을 해석하여 설명할 뿐 수치를 생성하지 않는다. 동일한 입력은 동일한 출력을 낸다. |
| 개별 지표 | 단위와 의미가 다른 지표를 하나의 종합 점수로 합산하지 않는다. |
| 근거 명시 | 모든 수치는 출처, 측정 조건, 계산 방법을 함께 기록한다. |
| 계산 거절 | 근거가 부족한 항목은 `UNKNOWN`과 사유를 출력한다. 계산 거절은 오류가 아닌 정상 결과이다. |

### 1.3 비목표 (Non-goals)

- 시스템의 이론적 최대 성능을 정의하거나 "잠재 성능 대비 달성률"을 산출하지 않는다. 포화 막대에 표시하는 포화 지점 성능([9.3](#93-포화-막대-v04))은 사용자가 측정한 실험과 명시한 $\epsilon$ 기준에서 나온 값이며 최대 성능이 아니다. 막대도 비율이 아닌 지표 값과 %p로 표기한다.
- 코드 수정, 모델 교체, 학습 또는 추론을 수행하지 않는다.
- 비교 조건이 일치하지 않는 외부 수치를 현재 프로젝트의 기준값으로 사용하지 않는다.

---

## 2. 용어 및 표기 규칙

### 2.1 요구 수준

이 문서의 **반드시(MUST)**, **해서는 안 된다(MUST NOT)**, **권장(SHOULD)**, **선택(MAY)**은 [RFC 2119](https://www.rfc-editor.org/rfc/rfc2119)의 의미를 따른다.

### 2.2 용어

| 용어 | 정의 |
|---|---|
| 지표 ID (`metric_id`) | 지표를 식별하는 고정 문자열. 예: `box_map50_95` |
| 기준값 (baseline) | 현재 값과 비교할 대상 값. 사용자 지정값 또는 비교 조건이 일치하는 벤치마크 |
| 평가기 (evaluator) | 지표를 계산한 패키지와 그 정확한 버전. 예: `ultralytics==8.3.40` |
| 비교 가능성 (comparability) | 두 값이 동일한 지표와 동등한 평가 조건에서 측정되었는지에 대한 판정 |
| 분석 장치 | Skill이 실행되는 장치 |
| 학습 장치 / 배포 장치 | 모델을 학습한 장치 / 모델을 실제 운용할 장치 |

### 2.3 값과 단위

- 비율형 지표(mAP, precision, recall)는 **[0, 1] 범위로 저장해야 한다(MUST).**
- 격차는 %p 단위로 다음과 같이 계산한다.

  $$\text{gap\_pp} = 100 \times (\text{current} - \text{baseline})$$

- 처리속도 격차는 fps 단위로 계산하며 `gap_fps`에 기록한다. `gap_pp`와 `gap_fps`는 서로 대체할 수 없다.

  $$\text{gap\_fps} = \text{current\_fps} - \text{baseline\_fps}$$

- 리포트는 격차를 비율(예: "기준 대비 96.2%", "기준 처리속도의 85%")로 표기해서는 안 된다(MUST NOT). 표기 형식은 다음과 같다.
  - 정확도: `현재 82.0%, 기준 85.2%, 차이 −3.2%p`
  - 처리속도: `현재 25.5 fps, 기준 30.0 fps, 차이 −4.5 fps`

---

## 3. 지원 범위

### 3.1 릴리스별 범위

| 릴리스 | 범위 |
|---|---|
| **v0.1** | Ultralytics YOLO 객체 탐지(Detection) 프로젝트의 설정·데이터·학습 로그 정적 분석, Linux 환경의 CPU 및 NVIDIA GPU 정보 수집, 근거가 포함된 JSON 및 Markdown 리포트 |
| v0.2 | 사용자가 제공한 데이터 규모별 실험 결과를 이용한 조건부 데이터 포화 규모 추정 및 예측 검증 |
| v0.3 | YOLO 파일 없이 분류·회귀 등의 평가 결과를 `evaluations.json`으로 읽고 기준값과 비교 ([10](#10-범용-평가-계약-v03부터)), 학습 막대, Linux·macOS·Windows와 GPU 없는 장치 지원 ([9](#9-학습-진척-막대와-실행-환경-v03v05)) |
| v0.4 | 포화 막대, 데이터 추가 효과, 성능 하락 감지 ([9.3](#93-포화-막대-v04)–[9.5](#95-성능-하락-감지-v04)) |
| v0.5 | 배포 장치 제약 안에서의 환경 최선 ([9.9](#99-환경-최선-v05)) |
| v0.6 | 기존 YOLO 분석을 Ultralytics 어댑터로 분리하고 `metrics`에 지표 정의를 통합 ([10.9](#109-구현-단계)의 3단계, breaking) |
| v0.7 | Detectron2·MMDetection 3.x 학습 로그 어댑터와 프레임워크 감지 ([10.11](#1011-지원-프레임워크-v07), 5단계의 첫 연동) |
| v0.8 | 평가 기록 진단 규칙: 성능 저하, 수렴, train/val 격차, 지표 관계 관찰 ([10.12](#1012-평가-기록-진단-규칙-v08), 6단계의 첫 범위) |
| v0.10 | COCO 데이터 검사: 이미지·주석 연결, 클래스 분포, 잘못된 상자, split 간 중복 ([10.13](#1013-coco-데이터-검사-v010)). 클래스별 F1·혼동행렬·IoU별 AP·오차 분포를 진단 근거로 받아 지표 관계의 원인 제시 ([10.14](#1014-진단-근거-v010)) |
| 향후 | MMDetection 2.x 로그, 분류 데이터 검사 ([10.9](#109-구현-단계)), 자세 추정(Pose), Raspberry Pi·Hailo 등 엣지 장치별 검증, 연구 근거 데이터베이스 확장 |

v0.1 리포트는 연구 데이터베이스와 포화 규모 추정 없이 완결되어야 한다(MUST).

### 3.2 지원 환경

| 항목 | v0.2 지원 (v0.1과 동일, v0.3의 실행 환경은 [9.7](#97-실행-환경)) |
|---|---|
| 작업 유형 | Object Detection |
| 프레임워크 | `ultralytics` 8.x (YOLOv8, YOLO11) |
| 데이터 형식 | YOLO 형식 (`data.yaml` + `labels/*.txt`) |
| 운영체제 | Linux |
| 하드웨어 조회 | CPU, NVIDIA GPU |

`ultralytics` 8.x는 지원 범위를 나타낼 뿐이며, 지표 비교에는 정확한 평가기 버전을 사용한다([6.4](#64-평가기-버전) 참조).

---

## 4. 입력

### 4.1 프로젝트 파일

| 입력 | 추출 항목 |
|---|---|
| `data.yaml` | train / val / test 경로, 클래스 수 및 이름 |
| `labels/**/*.txt` | split별 이미지·라벨 수, 클래스 분포, 빈 라벨, 형식 오류 (박스 크기 분포는 이후 릴리스) |
| `images/**` | 파일 수, 바이트 해시 (해상도 분포는 이후 릴리스) |
| `runs/**/args.yaml` | model, epochs, batch, imgsz, optimizer, lr0, device, seed 등 학습 설정 |
| `runs/**/results.csv` | epoch별 loss, precision, recall, mAP50, mAP50-95 |
| 잠금 파일 및 패키지 메타데이터 | 평가기 버전 ([6.4](#64-평가기-버전) 참조) |
| `inspector.yaml` (선택) | 사용자 설정: 기본 지표, 장치 지정, 정확도 기준값, 처리속도 측정값과 기준값, 수렴·누수 점검 매개변수 ([스키마](../skills/performance-is-errthing/assets/schemas/inspector-config.schema.json)) |

모델 가중치 파일(`.pt`, `.onnx` 등)은 존재 여부와 크기만 기록하며, 로딩해서는 안 된다(MUST NOT).

### 4.2 시스템 조회

Skill은 다음 허용 목록에 포함된 명령과 경로만 사용해야 한다(MUST).

| 명령 / 경로 | 용도 |
|---|---|
| `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv` | GPU 사양 |
| `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv` | GPU 활동률 및 메모리 사용량 |
| `lscpu`, `/proc/cpuinfo`, `/proc/meminfo`, `/etc/os-release` | CPU, RAM, OS |
| `nvcc --version` | CUDA 툴킷 버전 |
| `sysctl -n machdep.cpu.brand_string`, `sysctl -n hw.memsize`, `sysctl -n hw.ncpu`, `sysctl -n hw.physicalcpu` | macOS의 CPU(Apple 칩 이름 포함), RAM, 스레드·코어 수 (v0.3) |
| 운영체제 조회: macOS 버전, Windows 버전, Windows 프로세서 이름(레지스트리 `HARDWARE\DESCRIPTION\System\CentralProcessor\0`의 `ProcessorNameString`), Windows 전체 메모리(`GlobalMemoryStatusEx`), CPU 스레드 수 | 셸이나 외부 명령 없이 Python 표준 라이브러리로 읽는다 (v0.3) |

### 4.3 장치 역할과 출처

모든 장치 정보는 역할과 출처를 함께 기록해야 한다(MUST).

| 역할 | 출처 |
|---|---|
| `analysis_host` | `DETECTED` |
| `training_device` | `DECLARED` (`args.yaml`) 또는 `USER_SPECIFIED` |
| `deployment_device` | `USER_SPECIFIED`. 지정되지 않으면 `UNKNOWN` |

분석 장치에서 감지한 정보를 학습 장치나 배포 장치의 정보로 간주해서는 안 된다(MUST NOT).

---

## 5. 실행 경계

Skill은 다음 동작을 수행해서는 안 된다(MUST NOT).

- 프로젝트 모듈 import 또는 프로젝트 스크립트 실행
- 모델 체크포인트 로딩
- 패키지 설치
- 학습 또는 추론 실행
- `.env`, 인증 정보 파일, 사용자 홈 디렉터리 설정 파일 읽기

또한 다음을 준수해야 한다(MUST).

- 설정 파일에서는 필요한 필드만 추출하고 나머지는 보관하지 않는다.
- 리포트의 경로는 프로젝트 루트 기준 상대 경로로 기록한다.
- 프로젝트 루트 밖으로 해석되는 경로(절대 경로, `..`, 심볼릭 링크 포함)는 읽지 않는다. 데이터셋 경로가 루트 밖이면 데이터 프로파일을 `UNKNOWN`으로 처리하고, 사유와 필요한 입력을 `data_profile_unavailable`에 기록한다.
- 숨김 파일(예: `.env`), 프로젝트의 숨김 디렉터리 아래 파일(예: `.aws/`, `.kube/`, `.ssh/`), 일반적인 자격증명 파일(개인 키, `credentials.json` 등)로 해석되는 파일은 프로젝트 내부 심볼릭 링크를 거치더라도 읽지 않으며, 이미지 목록 파일도 마찬가지다. 예외는 프로젝트 `.venv/` 아래 패키지 `METADATA`뿐이다. 검증 오류 메시지는 위반한 규칙만 설명하며 입력값을 출력하지 않는다.
- 이미지 목록 파일에서 `./`로 시작하는 항목은 목록 파일의 디렉터리를 기준으로, 그 밖의 상대 경로는 데이터셋 루트를 기준으로 해석한다.
- JSON 리포트는 프로젝트 밖의 경로에만 저장할 수 있다.
- 허용 목록의 명령은 `PATH`에서 찾은 절대경로로 실행한다. 상대 경로 `PATH` 항목, 그리고 분석 대상 프로젝트나 현재 디렉터리 안에 있거나 그곳을 거쳐 찾은 실행파일은 사용하지 않는다.
- 실행 경계는 스크립트 내부의 허용 목록으로 강제한다. `SKILL.md`의 `allowed-tools`는 사전 승인 설정이며 도구 사용을 제한하는 경계가 아니다.

---

## 6. 지표 체계

### 6.1 정확도 지표

| `metric_id` | 정의 | 역할 |
|---|---|---|
| `box_map50_95` | IoU 임계값 0.50–0.95(0.05 간격)에서의 mAP 평균 | **기본 지표** |
| `box_map50` | IoU 임계값 0.50에서의 mAP | 보조 지표 |
| `box_recall_per_class` | 배포 신뢰도 임계값에서의 클래스별 재현율 | 근거가 있을 때만 표시 |

`box_map50_95`는 탐지 성공과 박스 위치 정확도를 함께 반영하므로 범용 기본값으로 사용한다. `box_map50`은 위치 요구 조건이 완화된 관점을 제공하나, 클래스 일치와 IoU ≥ 0.50을 여전히 요구하며 정밀도–재현율 성능을 요약한다는 점에서 단순한 "탐지 여부" 지표가 아니다.

누락된 객체가 주요 관심사인 경우, 배포 신뢰도 임계값에서의 클래스별 재현율을 확인하는 것이 적합하다. v0.2까지는 기존 평가 결과에 해당 값이 포함된 경우에만 이를 표시하며, 직접 계산하지 않는다.

### 6.2 정확도 지표 규칙

| 규칙 | 요구 사항 |
|---|---|
| 기본값 | 기본 지표는 `box_map50_95`, 보조 지표는 `box_map50`이다. |
| 재정의 | `inspector.yaml`의 `primary_metric`으로 명시한 경우에만 기본 지표를 변경할 수 있다(MAY). 재정의 사실은 리포트에 표시해야 한다(MUST). |
| 누락 | 지정된 지표가 없으면 `UNKNOWN`을 반환해야 한다(MUST). 다른 지표로 대체해서는 안 된다(MUST NOT). |
| 비교 | 격차는 동일한 `metric_id`와 비교 가능한 평가 조건 사이에서만 계산한다(MUST). |
| 단위 | [2.3](#23-값과-단위)을 따른다. |

### 6.3 비교 가능 조건

정확도 기준값과 비교하려면 다음 항목이 모두 일치해야 한다. 하나라도 불일치하거나 확인할 수 없으면 `comparability`를 `NOT_COMPARABLE` 또는 `PARTIAL`로 기록하고 격차를 계산하지 않는다.

| 항목 | 예시 |
|---|---|
| `metric_id` | `box_map50_95` |
| 평가 데이터셋과 split | 동일한 평가 세트 (`split_hash`: val 이미지의 상대 경로·이미지 바이트·라벨 내용의 해시). 지금 계산한 해시는 과거 실행이 어떤 파일로 평가됐는지 증명하지 못하므로, `inspector.yaml`의 `training_runs`에 해당 실행의 해시가 기록된 경우에만 학습 실행의 지표에 해시를 붙인다(`split_hash_source: USER_SPECIFIED`). 그렇지 않으면 비교는 `PARTIAL`이다. 현재 해시는 `data_profile.val_split_hash`로 보고한다 |
| 입력 크기 | `imgsz=640` |
| 평가기와 버전 | `ultralytics==8.3.40` |
| 박스 종류 | 축 정렬 박스(detect, segment, pose)와 회전 박스(obb)는 매칭 방식이 다르다. 실행의 종류는 task(args.yaml, 또는 그 task만 기록하는 results.csv 열)로 정하고, 기준값은 `box_type`으로 밝힌다. `box_type`이 없는 기준값은 축 정렬로 본다. 종류가 다르면 `NOT_COMPARABLE`, 실행의 task를 알 수 없거나 results.csv에 다른 박스 종류의 task만 기록하는 열이 있으면 `PARTIAL`이다. 한 지표에 기준값이 여럿이면 순서와 관계없이 조건이 가장 가까운 것을 쓰고, 모든 조건이 맞는 기준값이 둘 이상이면 `PARTIAL`이다 |

처리속도 기준값은 장치, 입력 크기, 정밀도(FP32/FP16/INT8), batch 크기, 전·후처리 포함 여부가 모두 일치해야 한다.

같은 조건에서의 차이도 seed에서 생길 수 있다. VOC 설정 하나에서 seed 10개의 표준편차는 0.73pp였다(real-cases.md 13절). `inspector.yaml`의 정확도 기준값과 `evaluations.json`의 기준값은 `seed_sd`를 적을 수 있다(MAY). seed만 다른 run들에서 그 설정의 지표가 갖는 표준편차이며, `inspector.yaml`에서는 [0, 0.7071](값이 [0, 1]이면 표본 표준편차는 √½을 넘을 수 없다. 0과 1의 두 run이 그 값이다), `evaluations.json`에서는 `raw_value`의 척도로 적되 비율 지표는 0.7071(`raw_scale`이 `percent`면 70.71) 이하, 모든 지표는 10¹² 이하다. 두 단일 run의 차이는 표준편차가 √2·`seed_sd`이므로, `SAME_CONDITIONS` 차이가 2√2·`seed_sd`(정규 노이즈의 약 95%) 안이면 `seed_spread`에 `within: true`로 기록하고, 학습 run의 정확도 지표에는 그 차이가 seed만으로 생길 수 있다는 INFO 관찰을 내고, `evaluations` 표에서는 그 차이를 개선이나 악화로 부르지 않는다. 차이, `change`, 비교 가능성은 그대로다. `seed_sd`가 없으면 seed에 대해 아무것도 말하지 않는다. 이 한도는 기준값과 현재 값이 각각 run 하나라고 가정한다. 기준값이 seed n개의 평균이면 필요보다 넓다(2·`seed_sd`·√(1 + 1/n)이면 된다). `seed_sd`는 seed만 다룬다. VOC 설정 하나에서 장치와 torch 버전을 바꿔도(MPS에서 CUDA로) 흩어짐은 같았고 평균 차이는 seed 노이즈 안이었다. 같은 seed는 두 장치에서 같지는 않지만 비슷한 run을 냈으므로(상관 0.76), 장치가 다른 같은 seed의 두 run에는 한도가 필요보다 넓다. 다른 설정과 버전은 재지 않았다(real-cases.md 13절).

`evaluations.json`의 지연·처리속도 표준 지표(`latency_p50`, `latency_p95`, `throughput`)는 `input_size`, `batch_size`, `precision`, `device`, `includes_pre_post`를 필수 조건으로 가진다. 입력 규격이나 측정 범위(전·후처리 포함 여부)를 모르는 값은 같은 조건으로 비교하지 않는다. 이미지가 아닌 모델은 `input_size`에 입력 규격(예: 시퀀스 길이, 특성 수)을 적는다.

### 6.4 평가기 버전

평가기는 패키지 이름과 **정확한 버전**으로 기록해야 한다(MUST). 동일한 메이저 버전 안에서도 AP 계산 방식이 변경될 수 있기 때문이다([Ultralytics 문서](https://docs.ultralytics.com/guides/yolo-performance-metrics/#object-detection-metrics)).

버전은 다음 우선순위로 확인하며, 사용한 출처를 기록한다.

1. 학습 결과물에 기록된 버전 — 체크포인트를 로딩하지 않고 읽을 수 있는 경우에 한한다. Ultralytics 결과물에는 해당 정보가 없으므로 사용하지 않는다.
2. 잠금 파일(`uv.lock`, `poetry.lock`, 고정된 `requirements.txt` 등)
3. 설치된 패키지의 메타데이터(`*.dist-info/METADATA`) — 파일 읽기만 허용하며 import는 하지 않는다
4. 위 방법으로 확인할 수 없으면 `UNKNOWN`

평가기 버전이 다르거나 `UNKNOWN`인 값끼리의 비교는 `comparability: PARTIAL`로 기록한다.

### 6.5 전체 지표

리포트에 출력할 수 있는 지표는 아래 `metric_id`로 한정되며, 각 지표의 허용 단위·값·상태는 스키마에서 고정한다.

| 지표 | `metric_id` | 단위 | 허용 상태 | 표시 방식 | 계산 조건 | `UNKNOWN` 조건 |
|---|---|---|---|---|---|---|
| Model Performance | `box_map50_95`, `box_map50` | ratio | MEASURED, BENCHMARK, UNKNOWN | 값, 기준값, `gap_pp` | `results.csv`에 해당 열 존재 | 로그 또는 열 누락, 파일 손상 |
| Per-class Recall | `box_recall_per_class` | ratio_by_class | MEASURED, UNKNOWN | 클래스별 재현율과 신뢰도 임계값 | 기존 평가 결과에 포함 | 근거 없음 |
| Training Convergence | `training_convergence` | state (`MET` / `NOT_MET`) | MEASURED, UNKNOWN | 충족 / 미충족 / 판단 불가(`UNKNOWN`) | epoch 수 ≥ `min_epochs` | epoch 부족, 로그 손상 |
| Data Sufficiency | `data_sufficiency` | images | ESTIMATED, UNKNOWN | 측정한 두 배 향상으로 읽은 $D^*$의 경계 `> N` / `< N`, 정해지지 않으면 `UNKNOWN` ([8.7](#87-측정한-두-배-향상으로-읽는-d)) | `scaling_runs.yaml`의 비교 가능한 다중 규모 실험 ([8](#8-데이터-포화-규모-추정-v02)) | [8.5](#85-거절-조건)의 거절 조건 (v0.1에서는 항상 `UNKNOWN`) |
| Memory Utilization | `gpu_memory_used` | GiB | MEASURED, UNKNOWN | 사용량과 측정 시각. 용량은 장치 정보에 기록 | GPU 조회 가능 | 장치 접근 불가 |
| Compute Activity | `gpu_compute_activity` | ratio | MEASURED, UNKNOWN | `utilization.gpu`, 샘플 횟수 및 간격 | GPU 조회 가능 | 장치 접근 불가 |
| Throughput | `throughput` | fps | MEASURED, BENCHMARK, UNKNOWN | 현재 fps, 기준 fps, `gap_fps` | [6.3](#63-비교-가능-조건)의 처리속도 조건 충족 | 조건 불일치 또는 미기재 |
| Runtime Compatibility | `runtime_compatibility` | state_by_check | MEASURED, UNKNOWN | 확인 항목별 `SUPPORTED` / `UNSUPPORTED` / `UNVERIFIED` | 선언된 버전 간 대조 | 연산자 수준 호환성은 v0.2까지 항상 `UNVERIFIED` |

데이터 프로파일(split별 개수, 클래스 분포, 라벨 오류)은 지표가 아니며 리포트의 `data_profile` 섹션에 기록한다. split 간 중복은 `leakage_findings`에 기록한다([6.7](#67-데이터-누수-점검)).

기준값과의 비교(`SAME_CONDITIONS`)는 정확도와 처리속도 지표에만 허용된다. 나머지 지표의 `comparability`는 `N/A`이다.

리포트에는 다음 주의 문구를 포함해야 한다(MUST).

> - `utilization.gpu`는 샘플 구간 중 GPU 커널이 실행된 시간의 비율이며, 최대 연산 성능 대비 효율을 나타내지 않는다([NVIDIA 문서](https://docs.nvidia.com/deploy/nvidia-smi/index.html)).
> - 메모리 사용률이 높은 것이 성능상 바람직하다는 의미는 아니다.

### 6.6 학습 수렴 판정

기본 지표를 기준으로 판정하며, 매개변수는 `inspector.yaml`에서 변경할 수 있다.

| 매개변수 | 기본값 | 설명 |
|---|---|---|
| `min_epochs` | 10 | 판정에 필요한 최소 epoch 수 |
| `window` | 10 | 판정에 사용하는 최근 epoch 구간 |
| `delta` | 0.002 | 아래 두 향상량 모두에 적용하는 임계값 ([0, 1] 단위) |

- 최근 `window` epoch에 대해 다음 두 조건을 모두 만족할 때만 **충족**으로 판정한다: 구간 내 최고값이 구간 이전 최고값보다 `delta` 이하로 높을 것(`max_improvement`), 구간 후반부 평균이 전반부 평균보다 `delta` 이하로 높을 것(`window_rise`, `window`가 홀수면 가운데 값은 제외). 두 번째 조건은 과거 최고점보다 낮은 채로 구간 안에서 상승 중인 곡선이 수렴으로 판정되는 것을 막는다. 두 차이와 `below_best_epoch`가 보는 최고 epoch 대비 하락은 소수 6자리로 반올림한 뒤 `delta`와 비교하므로, 정확히 `delta`인 변화는 넘는 것으로 보지 않는다.
- 충족이어도 처음 `window` 뒤에 최고값과 `delta` 이내인 epoch가 없으면(소수 6자리 반올림, 그런 마지막 epoch는 `last_near_best_epoch`에 기록) 이 판정은 그 값에 다시 도달하지 못했다는 뜻일 뿐이며 그보다 낮은 곳에서 아직 오르고 있을 수 있다고 덧붙인다. epoch 1~3에 최고점이 있는 VOC 실행에서는 이런 판정의 약 3분의 1 뒤에 `delta`를 넘는 상승이 이어졌다(real-cases.md 9절).
- 그 외에는 **미충족**으로 판정하고 마지막 구간의 기울기를 함께 표시한다.
- 과적합 의심 플래그는 검증한 값인 구간 10 epoch와 `delta` 0.002로 판정하며, 수렴 설정의 `window`·`delta`를 따르지 않는다. 기본 지표의 최고 epoch(같으면 가장 이른 것)가 처음 10 epoch 이후이고 마지막보다 10 epoch 이상 앞서며, 최근 10 epoch를 최고 epoch 중심의 10 epoch와 비교해 세 조건을 모두 만족하면 표시한다: 기본 지표 중앙값이 0.002를 넘게 낮고(차이는 소수 6자리로 반올림해 비교한다), val loss 중앙값이 높고, train loss 중앙값이 낮다. loss는 run이 기록한 모든 `val/*_loss`·`train/*_loss` 열의 합이다(detect는 box + cls + dfl, segment·pose·obb는 그 task의 항이 더해진다). 중앙값과 쓴 구간·`delta`는 `overfitting_evidence`에 기록한다. 비교하는 두 구간의 epoch에 train 또는 val loss 값이 없으면 표시하지 않는다. 그 밖의 epoch에 빠진 값은 영향이 없다. 이 플래그는 수렴 판정과 무관하다. epoch 수가 수렴 `window`에 모자라 수렴이 `UNKNOWN`이어도 플래그는 판정한다.

### 6.7 데이터 누수 점검

| 점검 | 방법 | 출력 수준 |
|---|---|---|
| 완전 중복 | split 간 이미지 바이트 해시 비교 | `ERROR` |
| 세션 중복 의심 | 파일명 패턴 기반 휴리스틱 (예: 같은 촬영 세션 접두사가 train과 val에 모두 존재). 기본 패턴은 공통 접두사 오탐을 막기 위해 서로 다른 세션이 2개 이상일 때만 판정하고, 사용자가 지정한 `session_pattern`은 겹침이 하나라도 있으면 보고한다 | `WARNING` |
| 근접 중복 | perceptual hash | v0.2 |

---

## 7. 증거 모델

모든 지표 결과는 다음 구조를 따라야 한다(MUST). 정식 정의는 [`schemas/report.schema.json`](../skills/performance-is-errthing/assets/schemas/report.schema.json)이며, 장치 정보는 [`schemas/hardware.schema.json`](../skills/performance-is-errthing/assets/schemas/hardware.schema.json)을 따른다.

```json
{
  "metric_id": "box_map50_95",
  "value": 0.820,
  "unit": "ratio",
  "status": "MEASURED",
  "comparability": "SAME_CONDITIONS",
  "provenance": {
    "source": "runs/detect/train3/results.csv",
    "measured_at": "2026-11-28T10:12:00Z",
    "evaluator": { "package": "ultralytics", "version": "8.3.40", "version_source": "lockfile" },
    "target": { "model": "yolov8s", "dataset": "data.yaml", "split": "val", "split_hash": "sha256:…" },
    "conditions": { "imgsz": 640 },
    "method": "best_epoch"
  },
  "baseline": null,
  "gap_pp": null,
  "gap_fps": null,
  "uncertainty": null,
  "reason": null
}
```

### 7.1 필드 값

| 필드 | 허용 값 |
|---|---|
| `status` | `MEASURED` (현재 프로젝트에서 직접 측정), `BENCHMARK` (비교 조건이 일치하는 공개 실측값), `ESTIMATED` (통계 모델 추정값), `UNKNOWN` (근거 부족) |
| `comparability` | `SAME_CONDITIONS`, `PARTIAL`, `NOT_COMPARABLE`, `N/A` |
| `method` | `last_epoch`, `best_epoch`, `fit:power_law` 등 |

### 7.2 제약

- `status`가 `UNKNOWN`이면 `value`는 `null`이고 `reason`은 필수이다.
- `gap_pp`와 `gap_fps`는 `comparability`가 `SAME_CONDITIONS`이고 `baseline`이 있을 때만 값을 가진다. `gap_pp`는 정확도 지표에만, `gap_fps`는 `throughput`에만 사용한다.
- 정확도 지표가 `SAME_CONDITIONS`를 주장하려면 `provenance`에 정확한 평가기 버전, 평가 세트 해시(`split_hash`), 입력 크기(`imgsz`)가 있어야 하며, `baseline.evaluation`에도 같은 항목이 있어야 한다. Ultralytics 실행의 `provenance.conditions.box_type`은 기준값의 `box_type`(없으면 `axis_aligned`)과 같아야 한다.
- `throughput`이 `SAME_CONDITIONS`를 주장하려면 `provenance.conditions`와 `baseline.conditions` 모두에 [6.3](#63-비교-가능-조건)의 처리속도 조건 다섯 항목이 있어야 한다.
- 두 조건 값이 실제로 일치하는지는 JSON Schema로 표현할 수 없으므로 스크립트가 검사한다. 스키마는 비교 근거가 존재하는지를 강제한다.

---

## 8. 데이터 포화 규모 추정 (v0.2)

### 8.1 모델

학습 데이터량 $D$에 대한 성능 $A(D)$를 다음 멱법칙으로 근사한다.

$$A(D) = A_\infty - aD^{-b}, \quad a > 0,\ b > 0$$

데이터를 두 배로 늘렸을 때의 예상 향상이 정책값 $\epsilon$ 이하가 되는 최소 규모를 포화 규모 $D^*$로 정의한다.

$$A(2D) - A(D) \le \epsilon \quad\Longrightarrow\quad D^* = \left(\frac{a\,(1 - 2^{-b})}{\epsilon}\right)^{1/b}$$

리포트가 보이는 $D^*$는 이 식의 점추정이 아니라 [8.7](#87-측정한-두-배-향상으로-읽는-d)의 측정한 두 배 향상에서 읽는다. 곡선의 $D^*$와 그 구간은 seed에 따라 크게 달라, 범위 안에 든 구간도 더 많은 seed의 결과를 벗어났다(real-cases.md 15, 16절). 곡선은 $A_\infty$, 홀드아웃, 포화 막대의 정확도 값에 쓴다.

### 8.2 지표 바인딩

- 모든 포화 곡선, $\epsilon$, $D^*$는 하나의 명시적 `metric_id`에 결합되어야 한다(MUST).
- $\epsilon$은 해당 지표와 같은 [0, 1] 단위를 사용한다. 기본값은 `0.01`이다.
- 서로 다른 `metric_id`로 측정된 실험 결과를 하나의 곡선에 함께 적합해서는 안 된다(MUST NOT).

### 8.3 해석상 제약

- $D^*$는 데이터 추가에 따른 **한계 효용이 $\epsilon$ 이하로 떨어지는 규모**를 의미한다. 목표 정확도 달성이나 점근 성능 $A_\infty$에 대한 근접을 의미하지 않는다. 낮은 정확도에서 정체된 모델도 이 조건을 만족할 수 있다.
- 따라서 리포트는 $D^*$와 함께 $A_\infty$ 추정치와 목표 정확도 충족 여부를 별도로 표시해야 한다(MUST).
- $\epsilon$은 실험으로 검증된 보편 기준이 아닌 설정 가능한 정책값이다.

### 8.4 필요 입력

추정에는 `scaling_runs.yaml`에 기록된 다음 조건의 실험 묶음이 필요하다.

| 조건 | 요구 사항 |
|---|---|
| 데이터 규모 수 | 서로 다른 규모 ≥ `min_sizes` (기본 4). 예측 검증([12.2](#122-v02))을 하려면 ≥ `min_sizes` + 1 |
| 학습 조건 | 모든 실험에서 동일 ([8.4.1](#841-학습-조건과-실행-식별-정보) 참조) |
| 평가 세트 | 모든 실험에서 동일한 고정 평가 세트 (`split_hash`로 확인) |
| 지표 | 동일한 `metric_id`와 평가기 버전 (실험별 `evaluator`로 기록, 필수) |
| 반복 | 규모당 seed 또는 부분집합 반복 ≥ 2 (권장, SHOULD) |

단일 학습의 epoch별 성능 곡선은 데이터 규모별 성능 곡선을 대체할 수 없다.

#### 8.4.1 학습 조건과 실행 식별 정보

`args.yaml`의 필드는 두 종류로 나누어 다룬다. 전체 파일 해시를 비교하면 seed만 다른 정상적인 반복 실험까지 거부되기 때문이다.

| 분류 | 필드 예시 | 처리 |
|---|---|---|
| 학습 조건 | `model`, `epochs`, `imgsz`, `batch`, `optimizer`, `lr0`, `lrf`, `momentum`, `weight_decay`, `warmup_epochs`, 증강 매개변수, `pretrained`, `amp` | 정규화한 값의 해시가 모든 실험에서 일치해야 한다(MUST). |
| 실행 식별 정보 | `seed`, `data`, `fraction`, `name`, `project`, `save_dir`, `exist_ok`, `resume`, `device` | 비교에서 제외하고 실험별로 기록한다. `data`와 `fraction`이 실험의 $D$를 결정한다. |
| 출력 전용 | `workers`, `cache`, `plots`, `verbose`, `save*`, `show*`, 내보내기·추론 설정 | 학습 결과에 영향을 주지 않으므로 비교에서 제외한다. |

- 필수 학습 조건 `task`, `model`, `epochs`, `batch`, `imgsz`, `pretrained`, `optimizer`, `lr0`, `seed`가 하나라도 없거나 null인 실험이 있으면 `incomparable_runs`로 거부한다. 남아 있는 필드끼리만 비교하면 조건을 확인하지 못한 채 추정하게 되기 때문이다.
- 비교 대상 필드는 허용 목록으로 관리한다. 목록에 없는 필드가 나타나면 해당 실험 묶음을 `incomparable_runs`로 거부하고 필드 이름을 사유에 포함한다.
- 같은 데이터 규모 안의 반복 실험은 서로 다른 `seed` 또는 서로 다른 데이터 부분집합을 가져야 한다(MUST). 둘 다 같으면 중복 실험으로 간주한다. `seed`는 표기와 무관하게 비교하며(`0`과 `"0"`은 같다), 같은 규모에서 `results.csv`가 바이트 단위로 같은 두 실험은 `seed`나 `fraction`이 달라도 한 실험의 복사본으로 보고 거부한다.

#### 8.4.2 `scaling_runs.yaml`

프로젝트 루트에 두며, 정식 정의는 [`schemas/scaling-runs.schema.json`](../skills/performance-is-errthing/assets/schemas/scaling-runs.schema.json)이다.

```yaml
version: 1
metric_id: box_map50_95      # 모든 실험을 이 지표 하나로 적합한다
epsilon: 0.01                # 선택, 기본 0.01
min_sizes: 4                 # 선택, 기본 4 (4 이상)
max_extrapolation: 4         # 선택, 기본 4
target_value: 0.6            # 선택, 목표 정확도 (§8.3)
runs:
  - results: runs/scale/p20_s0/results.csv
    split_hash: "sha256:…"   # 학습 직후 리포트의 data_profile.val_split_hash
    evaluator: { package: ultralytics, version: 8.4.226 }   # 정확한 버전, 범위 불가
  - results: runs/scale/p20_s1/results.csv
    split_hash: "sha256:…"
    evaluator: { package: ultralytics, version: 8.4.226 }
  # … 규모마다 반복
```

- 각 실험의 학습 데이터량 $D$는 파일에 적지 않는다. 도구가 실험의 `args.yaml` `data`가 가리키는 데이터셋 YAML에서 train 이미지 수를 직접 세고 `fraction`을 곱한다. 따라서 규모별 data YAML과 부분집합 목록 파일은 프로젝트 안에 있어야 한다.
- 각 실험의 성능은 `results.csv`에서 `metric_id`의 최고 epoch 값을 사용한다.
- `split_hash`는 학습 시점의 평가 세트 근거이며, 모든 실험에서 같아야 한다.
- `evaluator`는 그 실험의 검증 지표를 만든 패키지와 정확한 버전이다. `args.yaml`에는 기록되지 않으므로 직접 적는다. 하나라도 없거나 서로 다르면 `incomparable_runs`다.
- 실험 수, 규모 수, 학습 조건 일치 여부는 스크립트가 검사하며, 조건을 만족하지 않으면 파일을 거부하지 않고 [8.5](#85-거절-조건)의 `UNKNOWN`과 사유를 반환한다.

### 8.5 거절 조건

| 조건 | 결과 |
|---|---|
| 데이터 규모 수 < `min_sizes` | `UNKNOWN` (`insufficient_scales`) |
| 필수 학습 조건 또는 실험별 평가기 버전 누락, 평가 세트·프로토콜·지표·평가기 버전 불일치 | `UNKNOWN` (`incomparable_runs`) |
| $a > 0$, $A_\infty \le 1$(부동소수점 허용 오차 $10^{-9}$, 허용 시 1로 정규화)이고 $b$가 $[0.01, 5]$ 내부에 있는 최소제곱 해가 없거나, bootstrap 재적합의 20% 초과가 실패 | 곡선을 내지 않는다(`fit_unavailable`이 `unstable_fit`으로 시작). $D^*$는 [8.7](#87-측정한-두-배-향상으로-읽는-d)로 그대로 판정한다 |
| 나열된 `results.csv`, 그 `args.yaml`, 데이터셋 YAML이 없거나 프로젝트 밖에 있거나 지표 열이 없음 | `UNKNOWN` (`unreadable_run`) |
| [8.7](#87-측정한-두-배-향상으로-읽는-d)의 두 배 향상 구간이 $\epsilon$을 포함하거나, 두 규모 중 하나에 실행이 2회 미만이거나, 최대 규모의 절반 이하인 규모가 없음 | $D^*$만 `UNKNOWN` (`undetermined_d_star`). 측정한 향상과 구간을 사유에 담고, 곡선은 그대로 낸다 |

### 8.6 출력

`metric_id`, $\epsilon$, $D^*$ 진술과 그 근거인 두 배 향상(`doubling_gain`), 관측 최대 데이터량, $A_\infty$ 추정치와 구간, 적합 잔차. 리포트의 `data_scaling` 항목에 적합에 쓴 모든 점과 함께 담는다.

- 곡선의 구간은 잔차 bootstrap(재표본 400회, 고정 seed, 잔차에 $\sqrt{n/(n-3)}$ 보정)으로 구한 90% 백분위 구간이다. 출력은 결정적이며 실험을 나열한 순서와 무관하다(bootstrap은 규모와 값의 순서로 뽑는다).
- 규모가 `min_sizes` + 1 이상이면 가장 큰 규모를 제외하고 적합해 예측하고, 오차(pp)와 90% 예측 구간의 coverage를 보고한다([12.2](#122-v02)).
- 최고 epoch가 마지막 epoch이거나 [6.6](#66-학습-수렴-판정)의 수렴 판정(`inspector.yaml`의 `convergence` 매개변수)이 미충족인 실험은 미수렴 가능성으로 표시한다. 최고 epoch가 마지막보다 앞이어도 마지막 구간에서 계속 오른 실행이 있기 때문이다([12.6](#126-실제-사례-검증)). epoch 수가 판정에 모자라면 최고 epoch 기준만 쓴다. 해당 실험의 정확도가 과소추정될 수 있고, 그 영향으로 $D^*$가 왜곡될 수 있다. 어느 규모가 미수렴인지에 따라 $D^*$는 커질 수도 작아질 수도 있다.
- 최고 epoch가 처음 수렴 `window` 안에 있고 학습이 그 뒤로 계속됐는데 다시 도달하지 못한 실험은 `early_peak_runs`로 표시한다. 그 값은 해당 데이터가 가르친 결과가 아니라 시작 가중치에서 온 값일 수 있다. 그 창 뒤에 최고값과 `delta` 이내인 epoch가 있으면 다시 도달한 것으로 본다. args.yaml상 가중치를 불러오지 않은 실험은 `from_scratch_runs`로 표시하고, 초반 최고값을 학습 일정 탓으로 설명한다. 하락(`data_scale_decline`)의 기준 규모에 이런 실험이 있으면 그것을 첫 번째 가능한 원인으로 낸다(real-cases.md 8절).
- `target_value`가 있으면 관측 최고 실험과 $A_\infty$가 이를 충족하는지 표시한다.

### 8.7 측정한 두 배 향상으로 읽는 D*

관측 최대 규모를 $D_{max}$, 그 절반 이하인 관측 규모 중 가장 큰 것을 $D_h$라 한다. 두 규모에 실행이 각각 2회 이상($n_h$, $n_m$)이면 두 배당 향상을 측정한다.

$$g = \frac{\bar A(D_{max}) - \bar A(D_h)}{\log_2(D_{max}/D_h)}$$

흩어짐은 실행이 2회 이상인 모든 규모 $i$에서 합동으로 추정한다($n_i$회, 표본분산 $s_i^2$).

$$s_p^2 = \frac{\sum_i (n_i - 1)\, s_i^2}{\sum_i (n_i - 1)}$$

90% 구간은 표준오차 $s_p\sqrt{1/n_h + 1/n_m}$에 자유도 $\sum_i (n_i - 1)$의 $t_{0.95}$를 곱하고 같은 $\log_2$로 나눈다.

| 측정 | $D^*$ |
|---|---|
| 구간 하한 > $\epsilon$ | `> D_h` (`{"greater_than": D_h}`): $D_h$에서 두 배로 늘려도 아직 $\epsilon$보다 오른다. 얼마나 위인지는 말하지 않는다 |
| 구간 상한 < $\epsilon$ | `< D_max` (`{"less_than": D_max}`): 두 배당 향상이 데이터가 늘면서 다시 커지지 않을 때만 성립한다고 함께 적는다 |
| 그 밖 | `UNKNOWN` (`undetermined_d_star`) |

- 두 배당 향상이 데이터가 늘수록 줄어든다는 가정(곡선의 형태와 같다) 아래에서만 성립한다. $D_h$부터의 향상이 $\epsilon$보다 크면 $D^* > D_h$이고, 평균 향상이 $\epsilon$보다 작으면 마지막 두 배 구간의 향상도 작으므로 $D^* < D_{max}$이다. $D_{max}$ 너머는 말하지 않는다.
- 반복된 모든 규모 쌍도 같은 가정으로 읽는다. 쌍 $(a, b)$의 두 배당 향상 구간이 $\epsilon$보다 크면 $D^* > \min(a, b/2)$, 작으면 $D^* < \max(a, b/2)$이다. 쌍의 구간은 그 두 규모의 흩어짐만으로 구한다. 이 하한이 상한 이상이면 향상이 줄지 않는다는 뜻이므로 $D^*$를 `UNKNOWN`(`undetermined_d_star`)으로 두고 엇갈린 두 쌍을 사유에 적는다. 이 검사는 판정을 막기만 하며, 검증에 쓴 실제 run의 기본 $\epsilon$ 판정 207건(VOC, african-wildlife, KITTI, yolo11s, yolov8n)은 하나도 막지 않았다.
- $\epsilon$과의 비교는 pp 소수 넷째 자리에서 반올림해 한다. 구간 끝이 $\epsilon$과 같으면 판정하지 않는다.
- 곡선 적합과 무관하게 판정하므로 곡선이 `unstable_fit`이어도 낸다. 비교 조건, `min_sizes`, 하락 감지([9.5](#95-성능-하락-감지-v04))의 거절은 그대로 적용한다.
- 이 규칙은 처음에 두 규모의 흩어짐만 쓰는 형태로 VOC seed 0–19로 정하고, 학습 전에 고정한 기대로 african-wildlife 50회(64–1,027장, seed 10개)에서 검증했다. seed 쌍 45개가 모두 seed 10개와 같은 진술(`> 513`)을 냈다. 검증에서는 `> D_h` 방향만 나왔다(real-cases.md 16절).
- `< D_max` 방향은 같은 데이터에서 Detect head만 학습해(`freeze=23`) 향상을 줄이고, 시험 실행을 보고 정한 $\epsilon$ 2pp와 3pp로 seed 10–19의 50회에서 검증했다. 64–513장으로 판정하고 1,027장은 확인용으로 남겼다. seed 10개는 두 값 모두 `< 513`, seed 쌍 45개 중 반대 진술은 없었고, 남겨 둔 두 배 구간도 $\epsilon$을 넘지 않았다. 기본 $\epsilon$ 1pp에서는 이 데이터로 시험할 수 없었고(층을 얼려도 두 배당 1.5pp 넘게 올랐다), 그 1pp에서 seed 쌍 하나가 `< 513`이라고 했지만 다음 두 배 구간에서 1.96pp가 올랐다. 두 실행의 흩어짐이 우연히 작아 구간이 좁았다(real-cases.md 17절).
- 그래서 흩어짐을 모든 반복 규모에서 추정하도록 바꾸었다. 학습 전에 고정한 기대로 100회(`freeze=22` seed 10–19, `freeze=23` seed 20–29)에서 비교해 틀린 진술이 9건에서 6건으로 줄고 진술 수는 85.8%가 남았다. 차이는 작고, seed 쌍에서는 둘 다 3건이며, 이전 규칙의 구간을 넓혀도 비슷하게 줄어든다. 남은 오류는 향상이 줄어든다는 가정이 깨져서 생긴다. `freeze=23`의 seed 20개는 256→513장에서 1.26pp, 513→1,027장에서 1.75pp 올랐다. 그래서 `< D_max`는 seed를 늘려도 틀릴 수 있다(real-cases.md 18절).

---

## 9. 학습 진척 막대와 실행 환경 (v0.3–v0.5)

### 9.1 목표와 범위

학습이 성능을 어디서 어디까지 끌어올렸는지, 그리고 지금 설정에서 데이터를 더 넣을 여지가 얼마나 남았는지를 막대로 보여준다. 막대는 근거가 있는 만큼만 그려지며, 근거가 없는 부분은 무엇을 측정하면 그려지는지 안내한다. 또한 분석을 Linux·macOS·Windows와 GPU가 없는 장치에서 모두 실행할 수 있게 한다.

| 구분 | 내용 |
|---|---|
| v0.3 | 학습 막대 ([9.2](#92-학습-막대)), 다중 OS·CPU 전용 환경 지원 ([9.7](#97-실행-환경)). 같은 릴리스에서 범용 평가 입력([10](#10-범용-평가-계약-v03부터))도 구현한다 |
| v0.4 | 포화 막대 ([9.3](#93-포화-막대-v04)), 데이터 추가 효과 ([9.4](#94-데이터-추가-효과-v04)), 성능 하락 감지 ([9.5](#95-성능-하락-감지-v04)) |
| v0.5 | 장치 제약 안에서의 환경 최선 ([9.9](#99-환경-최선-v05)) |

### 9.2 학습 막대

분석한 학습 실행 하나의 `results.csv`만으로 그린다.

| 항목 | 정의 |
|---|---|
| 축 | 기본 지표의 값 범위 [0, 1] (표시는 0–100%) |
| 시작점 | 첫 epoch의 값. Ultralytics 로그는 첫 epoch가 끝난 뒤부터 기록하므로 "첫 epoch"로 표기하며 학습 전 성능으로 표기해서는 안 된다(MUST NOT) |
| 현재 값 | 최고 epoch의 값 ([6.1](#61-정확도-지표)의 `best_epoch`) |
| 상승 폭 | `현재 − 시작점` (%p) |
| 함께 표시 | 학습 수렴 판정 ([6.6](#66-학습-수렴-판정))과, 최고 epoch가 마지막 epoch이면 더 학습할 여지가 있다는 표시 |

기본 지표가 `UNKNOWN`이면 학습 막대도 그리지 않고 사유를 표시한다.

### 9.3 포화 막대 (v0.4)

[8](#8-데이터-포화-규모-추정-v02)의 포화 추정이 `ESTIMATED`일 때만 그린다. **데이터량 기준과 정확도를 분리해** 표시한다.

| 항목 | 정의 |
|---|---|
| 축 | 학습 막대와 같은 기본 지표의 0–100% 축 |
| 관측값 | 분석한 학습 실행의 측정값과 그 학습 데이터량 $D_{now}$. 막대를 이 값까지 채운다 |
| 곡선 예측 | 같은 데이터량에서 곡선이 예측하는 값 $A(D_{now})$와 그 구간 |
| 포화 지점 성능 | $A(D^*)$와 그 구간. 데이터를 두 배로 늘려도 향상이 $\epsilon$ 이하가 되는 지점의 예상 성능이며, 막대 위의 표식(`│`)으로 표시한다. 막대의 끝이 아니다 |
| 참고 표시 | 점근 성능 $A_\infty$와 그 구간. 데이터를 무한히 늘려야 닿는 값이며 표식(`┊`)으로 표시한다 |
| 정확도 차이 | $A(D^*) - \text{관측값}$ (%p). 부호를 그대로 표시하며 0으로 바꾸거나 잘라내서는 안 된다(MUST NOT) |
| 데이터량 상태 | $D_{now}$와 [8.7](#87-측정한-두-배-향상으로-읽는-d)의 $D^*$ 진술을 장 단위로 비교한다. `> D_h`이고 $D_{now} \le D_h$이면 포화 규모 미만, `< D_max`이고 $D_{now} \ge D_{max}$이면 이상, 그 밖에는 판정하지 않는다. 정확도 차이와 별도로 표시한다 |
| 제목 | 기본 지표, 모델·입력 크기, $\epsilon$ 기준을 반드시 함께 표시한다(MUST). 포화 지점은 $\epsilon$에 따라 달라지기 때문이다 |
| 구간 | 모든 구간은 [8.6](#86-출력)의 bootstrap 재표본으로 구한다 |

- $D_{now} \ge D^*$는 데이터를 더 넣는 효과가 $\epsilon$ 이하라는 뜻일 뿐, 정확도가 $A(D^*)$에 도달했다는 뜻이 아니다. 예를 들어 $D^*$ = 5,000장, $D_{now}$ = 6,000장, $A(D^*)$ = 52%, 관측값 40%이면 데이터량은 포화 지점을 넘었지만 정확도 차이는 +12.0%p다. 두 판단을 하나의 값이나 가득 찬 막대로 합쳐서는 안 된다(MUST NOT).
- 관측값이 곡선 예측 $A(D_{now})$의 구간보다 낮으면 `below_scaling_curve` 관찰(`WARNING`)을 기록한다. 같은 데이터량의 포화 실험보다 낮다는 사실, 가능한 원인(seed나 데이터 부분집합에 따른 변동, 짧은 학습, 포화 실험과 다른 데이터), 확인 방법을 포함하며, 데이터 추가로 해결된다고 표현하지 않는다.
- 관측값과 곡선 예측에는 분석한 학습 실행을 사용하며, 그 실행의 학습 조건 해시 ([8.4.1](#841-학습-조건과-실행-식별-정보)), `split_hash`, 평가기 버전이 포화 실험 묶음과 모두 일치해야 한다(MUST). 일치하지 않으면 관측값을 표시하지 않고 사유를 기록하며, 곡선과 포화 지점만 표시한다.
- $A(D^*)$와 $A_\infty$의 차이는 $\epsilon / (1 - 2^{-b})$로 항상 0보다 크다. 리포트는 포화 지점 성능을 "최대 성능"으로 표기해서는 안 된다(MUST NOT).
- 포화 추정이 `UNKNOWN`이면 포화 막대 대신 필요한 실험(데이터 규모 수, 반복 수, 기록할 항목)을 안내한다.

### 9.4 데이터 추가 효과 (v0.4)

곡선이 적합되면 같은 곡선으로 다음을 계산하며, 모든 값에 bootstrap 구간을 함께 표시한다.

| 항목 | 계산 |
|---|---|
| 두 배 효과 | $A(2D_{now}) - A(D_{now})$ (%p) |
| 목표까지 필요한 데이터 | `target_value`가 있고 점추정 $A_\infty$보다 작으면 $D_{target} = \left(\frac{a}{A_\infty - \text{target}}\right)^{1/b}$ 장 |

목표가 있으면 목표와 $A_\infty$ 구간의 관계를 다음 세 가지로 구분해 표시한다. 점추정만으로 도달 가능 여부를 단정해서는 안 된다(MUST NOT).

| 관계 | 표시 |
|---|---|
| 목표 < 구간 하한 | 곡선상 도달이 예측되며, 필요한 데이터와 그 구간을 표시한다 |
| 구간 하한 ≤ 목표 ≤ 구간 상한 | 현재 실험으로는 판단할 수 없음. 점추정이 목표보다 높으면 점추정 기준 필요 데이터를 함께 표시한다 |
| 목표 > 구간 상한 | 현재 적합으로는 데이터 추가만으로 도달이 예측되지 않음 (구간 상한과 함께 표시). 모델·입력 크기 등 설정을 바꾸면 곡선 자체가 달라진다는 점을 함께 적는다 |

- 계산값이 관측 최대 규모의 `max_extrapolation`배를 넘으면 수치 대신 `> N (관측 범위 초과)`로 표시한다 ([8.5](#85-거절-조건)).
- $D^*$는 [8.7](#87-측정한-두-배-향상으로-읽는-d)의 진술로만 표시한다. 곡선의 $D^*$ 점추정과 구간, 포화 지점까지 필요한 추가 데이터는 표시하지 않는다(real-cases.md 15, 16절).
- 현재 실행의 데이터 규모가 지원 범위 밖이면 그 규모에서의 곡선 값, 예측 구간, 곡선 아래 여부를 내지 않는다. 데이터를 두 배로 늘린 규모가 지원 범위를 넘으면 두 배 효과도 내지 않는다. 정확도 격차와 데이터 상태는 곡선을 그 규모에서 읽지 않으므로 그대로 낸다.
- $D^*$가 관측 최소 규모보다 작으면 곡선을 데이터 아래로 외삽하지 않고, 관측 최소 규모에서의 곡선 값을 포화 지점 성능으로 쓴다. 부트스트랩 적합에도 같은 규칙을 적용한다.

### 9.5 성능 하락 감지 (v0.4)

데이터를 늘렸을 때 성능이 오히려 떨어지는 구간이 있으면 감소하지 않는 곡선 $A(D)$로 적합해서는 안 된다(MUST NOT). 적합 전에 다음을 검사한다.

- 규모별 평균 성능을 작은 규모부터 비교하여, 어떤 규모의 평균이 그보다 작은 규모들의 최고 평균보다 허용 오차 이상 낮으면 하락으로 판정한다.
- 허용 오차는 `decline_tolerance`(기본 0.005, [0, 1] 단위)와 반복 실험 간 표준편차의 2배 중 큰 값이다. 반복 실험이 없는 규모가 포함되면 `decline_tolerance`만 사용한다.
- 하락이 있으면 포화 추정은 `UNKNOWN (non_monotonic_scaling)`이고, `data_scale_decline` 관찰(`WARNING`)을 기록한다. 관찰은 하락한 규모와 폭, 가능한 원인(추가 데이터의 라벨 오류, 검증 세트와의 분포 차이, 데이터 대비 학습량 부족, 모델 용량과 데이터 규모가 맞물리는 구간의 sample-wise double descent), 확인 방법을 포함한다.
- 하락은 측정한 실험에서 감지할 뿐이며, 측정하지 않은 규모에서의 하락을 예측하지 않는다.

### 9.6 표시 형식

- 막대는 Markdown 리포트에 문자 막대로 표시하며, 같은 값과 출처를 JSON 리포트의 `progress` 섹션에 기록한다.
- 막대는 근거가 있는 항목만 그린다. 근거가 없는 막대 자리에는 필요한 입력을 표시한다.
- 숫자는 지표 값과 %p 차이로만 표기하며, "포화 지점 대비 96%"와 같은 비율로 표기해서는 안 된다(MUST NOT, [2.3](#23-값과-단위)).
- 여러 막대를 하나의 점수나 등급으로 합치지 않는다 ([1.2](#12-설계-원칙)).

```
box_map50_95 학습 막대 (runs/detect/train)
첫 epoch 30.0% → 최고 82.0%  (+52.0%p)  ████████████████████████████████░░░░░░░░  수렴: 충족

box_map50_95 포화 막대 · yolo11n 320 · 데이터를 두 배로 늘려도 +1%p 미만이 되는 지점 기준
0% ████████████████████░│┊░░░░░░░░░░░░░░░░░ 100%   █ 현재 측정 · │ 포화 지점 · ┊ A∞ (참고)
정확도: 현재 측정 50.9% · 같은 데이터량의 곡선 예측 51.2% (50.4–52.0%) · 포화 지점 52.3% (51.5–53.4%), 차이 +1.4%p
데이터량: 현재 4,000장 · 포화 지점 약 5,200장 (3,000–20,000) · 두 배로 늘리면 +0.9%p (0.5–1.3%p)
```

### 9.7 실행 환경

| 항목 | v0.3 지원 |
|---|---|
| 분석 장치 OS | Linux, macOS, Windows |
| GPU 없는 장치 | 지원. GPU 지표는 `UNKNOWN`과 사유를 반환하며 나머지 분석은 그대로 수행한다 |
| CPU·RAM 정보 | Linux: `lscpu`, `/proc/meminfo`. macOS: `sysctl`의 CPU 이름·메모리·스레드·코어 수. Windows: 셸 없이 레지스트리와 운영체제 API로 조회 ([4.2](#42-시스템-조회)) |
| GPU 정보 | NVIDIA (`nvidia-smi`, Linux·Windows). Apple 칩은 CPU 항목에 칩 이름으로 기록하며, GPU 사용률은 관리자 권한이 필요하므로 `UNKNOWN` |

- 추가되는 명령도 [4.2](#42-시스템-조회)의 허용 목록에 정확한 형태로 등록하며, 셸 없이 시간 제한을 두고 실행한다(MUST).
- 리포트의 경로는 OS와 관계없이 `/` 구분자의 상대 경로로 기록한다.
- CI는 Linux, macOS, Windows에서 테스트를 실행한다. 골든 리포트([12.3](#123-v03))는 각 OS의 장치 정보 fixture와 GPU 없는 장치 fixture를 포함한다.
- 분석 장치와 학습 장치는 다를 수 있다. GPU 서버에서 학습한 로그를 GPU 없는 노트북에서 분석해도 학습 막대와 포화 막대는 같게 나와야 한다(MUST).

### 9.8 호환성

- 리포트 `schema_version`을 0.3.0으로 올린다. `progress` 섹션과 새 사유 코드는 추가만 하므로 0.2.0 리포트도 새 스키마로 검증되어야 한다(MUST).
- `scaling_runs.yaml`의 `version: 1`은 그대로 받으며, v0.4에서 `decline_tolerance`를 선택 필드로 추가한다.
- v0.4에서도 성능 하락이 없는 기존 입력의 포화 추정 결과는 v0.2와 같아야 한다(MUST). 골든 리포트로 확인한다.

### 9.9 환경 최선 (v0.5)

배포 장치의 제약(지연 시간, 메모리 등) 안에서 실행할 수 있는 설정(모델, 입력 크기, 정밀도 등) 중 가장 좋은 설정을 **측정한 설정 중 최선**으로 표시한다. 하드웨어는 같은 설정의 정확도를 바꾸지 않고, 사용할 수 있는 설정의 범위를 바꾸기 때문이다. 측정하지 않은 설정의 성능이나 사양표 기반 속도는 추정하지 않는다(MUST NOT).

#### 9.9.1 입력

`evaluations.json`([10.7](#107-입력-evaluationsjson과-실행-경계))의 선택 섹션 `deployment`에 기재한다. 설정의 정확도와 배포 장치 측정값은 모두 평가 기록이다.

```json
"deployment": {
  "device": "RPi 5 + Hailo-8L",
  "accuracy_metric": "box_map50_95",
  "constraints": [
    {"metric_id": "latency_p95", "limit": 50},
    {"metric_id": "peak_memory", "limit": 2.0}
  ],
  "settings": [
    {"setting_id": "yolo11n-320", "accuracy": "n320-val", "measurements": ["n320-hailo"],
     "scaling_runs": "experiments/n320/scaling_runs.yaml"}
  ]
}
```

| 필드 | 내용 |
|---|---|
| `device` | 배포 장치 이름. 측정 기록의 `conditions.device`가 이 값과 같아야 그 장치의 측정으로 인정한다 |
| `accuracy_metric` | 설정을 비교할 정확도 지표. 정의된 지표여야 한다 |
| `constraints` | 제약 지표와 한계값. 한계값의 의미는 지표의 `direction`이 정한다: `lower_is_better`는 이하, `higher_is_better`는 이상이어야 통과 |
| `settings[].accuracy` | `accuracy_metric` 값을 담은 평가 기록의 `evaluation_id` |
| `settings[].measurements` | 배포 장치에서 제약 지표를 측정한 평가 기록의 `evaluation_id` 목록 |
| `settings[].scaling_runs` | 선택. 그 설정의 포화 실험을 기록한 `scaling_runs.yaml` 형식 파일의 프로젝트 상대 경로 |

- 메모리 제약을 위해 표준 지표 `peak_memory`(resource, GiB, `lower_is_better`, 집계 `max`)를 추가한다.
- 존재하지 않는 `evaluation_id`, 중복 `setting_id`, `accuracy_metric`이 없는 정확도 기록, 정의되지 않은 지표는 입력 오류로 거부한다.

#### 9.9.2 제약 판정

| 상태 | 조건 |
|---|---|
| `pass` | 배포 장치에서 측정한 값이 한계값을 만족한다 |
| `fail` | 배포 장치에서 측정한 값이 한계값을 만족하지 않는다 |
| `unmeasured` | 배포 장치에서 측정한 값이 없거나(다른 장치의 측정, `conditions.device` 없음 포함), 측정 기록이 정확도 기록과 같은 설정임을 확인할 수 없거나, 제약 지표의 필수 조건이 없거나, 같은 지표가 둘 이상 측정되어 하나로 정할 수 없다 |

- 모든 제약이 `pass`이고 정확도가 `MEASURED`인 설정만 순위 후보가 된다. `unmeasured`를 통과로 간주하지 않는다(MUST NOT).
- 측정 기록은 정확도 기록과 같은 설정이어야 한다(MUST). 모델 id와 버전이 같고, 정확도 지표의 필수 조건(예: `input_size`)을 양쪽이 같은 값으로 적어야 한다. 측정 기록이 적은 그 밖의 조건(예: `precision`)은 정확도 기록도 같은 값으로 적어야 한다. 정밀도를 모르는 정확도를 INT8 측정과 묶지 않기 위해서다. 정확도에 영향을 주지 않는 `device`, `batch_size`, `includes_pre_post`는 이 비교에서 뺀다. 체크포인트는 배포용 변환으로 달라지므로 비교하지 않는다.
- 측정 기록은 제약 지표의 필수 조건을 모두 적어야 한다. 예를 들어 `latency_p95`는 `includes_pre_post`가 없으면 `unmeasured`다.

#### 9.9.3 순위

두 기준의 순위를 각각 표시하며, 하나의 순위로 섞지 않는다(MUST NOT).

| 기준 | 조건 | 표시 |
|---|---|---|
| 측정 정확도 (기본) | 후보 전체의 정확도 기록이 같은 평가기 패키지·정확한 버전과 `split_hash`를 가지고, 같은 `conditions.box_type`을 가진다(기준값처럼 적지 않으면 `axis_aligned`이므로 obb 기록은 `oriented`를 적어야 한다) | 정확도 순위, 최선과의 차이(지표 단위), "측정한 설정 중 최선". 최선과의 차이가 seed 범위 안인 설정이 있으면 순서가 확정되지 않았다고 표시하고, 그 확인에 필요한 `seed_sd`가 없으면 seed 노이즈를 확인하지 않았다고 표시 |
| 포화 지점 성능 | 모든 후보에 `scaling_runs`가 있고, 모두 `ESTIMATED`이며, 같은 지표·$\epsilon$·평가기 버전·`split_hash`·박스 종류(args.yaml의 task와 results.csv의 task 전용 열로 정하며, 둘이 어긋나면 알 수 없음으로 둔다)를 가진다 | $A(D^*)$ 순위와 구간. 최선의 구간과 겹치는 후보가 있으면 순서가 확정되지 않았다고 표시 |

- 설정은 `seed_sd`를 적을 수 있다(MAY). seed만 다른 run들에서 그 설정의 정확도가 갖는 표준편차이며, 정확도 기록의 `raw_value` 척도로 적고 기준값의 `seed_sd`와 같은 범위로 제한한다([6.3](#63-비교-가능-조건)). 표준편차가 $s_a$와 $s_b$인 두 단일 run의 차이는 표준편차가 $\sqrt{s_a^2 + s_b^2}$이므로, 최선과의 차이가 $2\sqrt{s_a^2 + s_b^2}$(둘이 같으면 2√2·`seed_sd`, 정규 노이즈의 약 95%) 안인 설정은 `within_seed_spread`로 표시하고 `order_established`는 `false`다. 그 안인 설정은 없지만 확인에 필요한 설정이 `seed_sd`를 적지 않았으면 `null`, 그 밖에는 `true`다. 순위와 `best`는 그대로다. VOC 설정 하나에서 seed 10개가 0.73pp 흩어졌으므로(real-cases.md 13절) 측정한 차이가 1pp에 못 미치면 그 차이만으로 설정을 고를 수 없다.
- 곡선의 $D^*$가 지원 범위 밖인 추정은 포화 지점 순위에서 `UNKNOWN`으로 다룬다. 범위 밖의 $A(D^*)$는 외삽값이기 때문이다.
- 조건을 만족하지 않으면 그 기준의 순위는 `UNKNOWN`과 사유를 낸다. 입력 크기 등 설정 자체의 차이는 비교 대상이므로 순위 조건에 포함하지 않는다.
- 최선과 같은 값의 설정이 여럿이면 모두 최선으로 표시한다.
- 리포트는 "이 환경의 최대 성능", "최적 설정"처럼 측정하지 않은 설정까지 포함하는 표현을 써서는 안 된다(MUST NOT).
- 제약 탈락 설정과 미측정 설정은 순위 밖에 사유와 함께 나열한다.

---

## 10. 범용 평가 계약 (v0.3부터)

> v0.3은 이 계약 중 `evaluations.json`으로 평가 기록을 읽고 기준값과 비교하는 부분([10.9](#109-구현-단계)의 2·4단계)을 구현한다. 완료 기준은 **YOLO 파일 없이 분류·회귀 평가 결과를 읽고 기준값과 비교할 수 있다**이다. 기존 YOLO 분석 경로를 어댑터로 옮기고 지표 결과 구조를 통합하는 3단계와 다른 프레임워크 연동은 이후 릴리스에서 한다. 그때까지 [10.2](#102-구성-요소)의 공통 엔진 제약은 v0.3에서 새로 만드는 평가 기록 모듈에 적용한다. 1단계(기존 동작 고정)는 완료되었다.

### 10.1 목표

새 프레임워크나 태스크를 지원할 때 공통 분석 엔진을 수정하지 않아도 되는 구조를 만든다. 범용성의 완료 기준은 지원 목록의 길이가 아니라 이 조건이며, Detectron2·MMDetection 연동이 이를 검증하는 첫 추가 연동이다.

| 구분 | 범위 |
|---|---|
| 포함 | 공통 평가 기록 스키마, 공통 평가 입력 `evaluations.json`, 단위·방향·비교 엔진, Ultralytics 어댑터 분리, 탐지·분류·회귀 예제 검증 |
| 제외 | 텍스트 생성, 외부 API 모델, 비용 지표, 새 프레임워크 어댑터, 새 태스크별 진단 규칙 |

### 10.2 구성 요소

```mermaid
flowchart LR
    A["프레임워크 로그·평가 결과"] --> B["입력 어댑터"]
    C["evaluations.json"] --> D["평가 기록"]
    B --> D
    D --> E["단위·근거·비교 검사"]
    F["태스크별 진단 규칙"] --> E
    E --> G["JSON·Markdown 리포트"]
```

| 구성 요소 | 책임 |
|---|---|
| 공통 엔진 | 지표 정규화, 근거 관리, 기준값 비교, 리포트 생성 |
| 입력 어댑터 | 프레임워크 결과물(Ultralytics `results.csv` 등)을 평가 기록으로 변환 |
| 데이터 형식 파서 | 데이터 형식별 프로파일·누수 점검 (YOLO, COCO 형식) |
| 태스크별 규칙 | 태스크의 기본 지표와 적용 가능한 진단 |
| 하드웨어 수집 | [4.3](#43-장치-역할과-출처)의 장치 역할을 구분한 시스템 정보 수집 (변경 없음) |

- 공통 엔진은 프레임워크 이름, 로그 열 이름, 태스크별 기본 지표를 포함해서는 안 된다(MUST NOT). 기본 지표는 태스크별 규칙이 제공한다.
- 어댑터는 파일을 읽어 평가 기록을 만들 뿐이며, [5](#5-실행-경계)의 실행 경계를 그대로 따른다.

### 10.3 평가 기록

기본 단위는 학습 실행이 아니라 **평가 한 번**이다. 이미 학습된 모델이나 학습 로그가 없는 모델도 평가 기록으로 표현할 수 있어야 한다(MUST).

| 필드 | 내용 |
|---|---|
| `evaluation_id` | 기록 안에서 고유한 식별자 |
| `model` | 모델 ID와 버전 또는 체크포인트 식별자. 체크포인트는 이름과 해시만 기록하며 로딩하지 않는다 |
| `task` | `detection`, `classification`, `regression` |
| `evaluated_at` | 평가 시점 (알 수 없으면 `null`) |
| `split` | `train`, `val`, `test` 중 평가에 사용한 역할 |
| `dataset` | 데이터셋 식별자, 평가 당시 `split_hash`와 그 출처, 사용한 부분집합 |
| `training_run` | 연결된 학습 실행 (없으면 `null`) |
| `step` | 학습 중 평가라면 시점과 단위 ([10.5](#105-평가-시점)) |
| `evaluator` | 지표를 계산한 패키지와 정확한 버전, 버전 출처 ([6.4](#64-평가기-버전)) |
| `conditions` | 지표 정의가 요구하는 평가 조건 (입력 크기, 임계값, 전처리 등) |
| `metrics` | 지표 값 목록 ([10.4](#104-지표-정의와-단위)) |
| `source` | 원본 파일 상대 경로·행·해시와 변환 방법, 출처 종류 (`FILE`: 파일에서 직접 읽음, `USER_DECLARED`: 사용자가 기재) |

- 평가 기록은 추가만 하며 기존 기록을 수정하지 않는다. 재검증 결과는 새 기록으로 추가하고, 과거 학습 실행의 기록과 그 `split_hash`를 덮어써서는 안 된다(MUST NOT).
- `split_hash`의 출처 규칙은 [6.3](#63-비교-가능-조건)을 따른다. 지금 계산한 해시를 과거 평가의 근거로 붙이지 않는다.
- **기록 도구.** `scripts/record_evaluation.py`는 평가 직후 같은 환경에서 실행해 근거를 갖춘 기록 하나를 표준 출력으로 낸다. 프로젝트에는 아무것도 쓰지 않으며 Python 설정을 읽거나 실행하지 않는다(MUST NOT).
  - 평가 세트 해시: 주어진 파일·디렉터리의 각 파일의 바이트와, 주어진 경로를 모두 담는 가장 깊은 디렉터리 기준 상대 경로(심볼릭 링크를 따라가지 않은, 도달한 그대로의 경로)로 계산한다. 따라서 클래스 디렉터리가 공용 이미지로의 링크를 담아도 클래스 이동이 해시를 바꾼다. 이름이 같은 디렉터리(`batch_01/images`, `batch_02/images`)도 구분되고, 세트 전체를 옮겨도 같다. 여러 경로로 닿는 파일은 한 번만 센다. YOLO 데이터 YAML을 주면 리포트의 `val_split_hash`와 같은 방식으로 계산한다.
  - 체크포인트: 이름과 sha256.
  - 평가기 버전: 명령줄 → 실행 중인 Python에 설치된 패키지 메타데이터 → 잠금 파일 순서로 찾고, 출처를 알린다.
  - 조건과 지표 값은 `evaluations.json`과 같은 규칙으로 검사한다. 빠진 근거는 오류가 아니라 `null`이며, 적용되지 않을 비교·진단을 알린다.

### 10.4 지표 정의와 단위

모든 지표 값은 정의와 함께 기록한다.

| 정의 필드 | 내용 |
|---|---|
| `metric_id` | 표준 지표 ID 또는 `custom.` 접두사가 붙은 사용자 정의 ID |
| `kind` | `quality`, `latency`, `throughput`, `resource` |
| `unit` | `ratio`, `ms`, `fps`, `GiB`, `unitless` 등 고정 목록 |
| `direction` | `higher_is_better` 또는 `lower_is_better` |
| `aggregation` | `mean`, `macro`, `micro`, `p50`, `p95` 등 |
| `required_conditions` | 비교에 일치해야 하는 조건 이름 |

- 표준 지표(`box_map50_95`, `box_map50`, `top1_accuracy`, `macro_f1`, `rmse`, `mae`, `latency_p50`, `latency_p95`, `throughput` 등)의 정의는 도구에 고정되어 있으며, 입력이 이를 바꿀 수 없다.
- 사용자 정의 지표는 정의 필드를 모두 기재해야 하며(MUST), 스키마 검증을 거친다. 정의를 느슨하게 받아 추측으로 채우지 않는다.
- 원본 값과 원본 척도(`raw_value`, `raw_scale`)를 함께 보존한다(MUST). 척도는 어댑터가 평가기 문서나 소스에 근거해 선언하며, 값의 크기로 추측해서는 안 된다(MUST NOT). 예를 들어 Detectron2의 COCO AP는 0–100, MMDetection의 COCO 지표는 0–1로 보고된다.
- 격차는 지표 단위로 `현재 − 기준값`이다. 비율형은 %p([2.3](#23-값과-단위)), 지연 시간은 ms, 처리속도는 fps를 쓴다. `direction`은 개선·악화 표시에만 쓰며 부호를 바꾸지 않는다.
- 종합 점수는 만들지 않는다([1.2](#12-설계-원칙)).

**비교 조건.** 기준값과 비교하려면 `metric_id`와 정의, 평가기 패키지와 정확한 버전, `split_hash`, 지표의 `required_conditions`가 모두 일치해야 한다. 모델이나 학습 프레임워크가 달라도 이 조건이 같으면 비교할 수 있지만, 평가기가 다르면 비교할 수 없다. 예를 들어 Ultralytics의 mAP와 pycocotools의 COCO AP는 같은 모델에서도 값이 다르므로 `NOT_COMPARABLE`이다.

- 어느 한쪽이라도 기재한 조건은 양쪽 값이 같아야 한다. 값이 다르면 `NOT_COMPARABLE`, 한쪽에만 있거나 `required_conditions`가 양쪽 모두에 없으면 `PARTIAL`이다.
- 평가기 버전이나 `split_hash`를 알 수 없으면 `PARTIAL`, 평가기 패키지나 `split_hash`가 다르면 `NOT_COMPARABLE`이다. 평가기 버전만 다르면 v0.2 정확도 비교와 같이 `PARTIAL`이다.
- `PARTIAL`과 `NOT_COMPARABLE`에는 격차를 내지 않으며, 리포트 스키마가 이를 강제한다.

### 10.5 평가 시점

- 학습 중 평가는 `step`에 값과 단위(`epoch`, `iteration`, `evaluation_index`)를 기록한다. 로그 한 줄을 epoch 하나로 간주해서는 안 된다(MUST NOT).
- 서로 다른 시점의 지표를 하나의 평가 기록으로 합쳐서는 안 된다(MUST NOT).
- 학습 수렴 판정([6.6](#66-학습-수렴-판정))은 단위가 확인된 시점 계열이 있을 때만 적용하며, `window`와 `min_epochs`는 그 단위로 해석한다.

### 10.6 지원 수준

| 수준 | 할 수 있는 일 | 필요 조건 |
|---|---|---|
| 읽기 | 측정값과 출처 표시 | 유효한 평가 기록 |
| 비교 | 기준값과 격차 계산 | [10.4](#104-지표-정의와-단위)의 비교 조건 일치 |
| 진단 | 관측 사실 → 가능한 원인 → 확인 방법 제시 | 태스크별 규칙의 적용 조건 충족 |

- 리포트는 지표마다 도달한 지원 수준과, 다음 수준에 필요한 입력을 표시한다.
- 진단 규칙은 적용 조건, 거절 조건, 재현 테스트를 갖춰야 한다(MUST).
- 데이터 포화 추정([8](#8-데이터-포화-규모-추정-v02))은 검증된 비율형 정확도 지표에만 적용한다. RMSE, perplexity, 지연 시간 등에는 적용하지 않고 `UNKNOWN`과 사유를 반환한다.

### 10.7 입력 `evaluations.json`과 실행 경계

- 프로젝트 루트의 `evaluations.json`(선택)에 평가 기록을 직접 기재할 수 있다. 어댑터가 없는 모델도 이 파일만으로 읽기·비교 수준의 리포트를 받을 수 있어야 한다(MUST).
- 이 파일에는 YAML 입력과 같은 경계를 적용한다: 크기·깊이 제한, 스키마 검증, 입력값을 출력하지 않는 오류 메시지, 프로젝트 루트 안쪽의 상대 경로만 허용.
- 프레임워크 설정 파일 중 Python 코드를 포함할 수 있는 것(Detectron2 LazyConfig, MMEngine 설정 등)은 실행하거나 import하지 않는다(MUST NOT). 저장된 순수 JSON과 안전한 YAML만 읽고, 부족한 조건은 `evaluations.json`으로 보완한다.

### 10.8 호환성

- v0.3은 평가 기록과 비교 결과를 리포트의 새 `evaluations` 섹션에 추가만 한다. 따라서 `schema_version` 0.3.0을 유지하며 0.2.0 리포트도 계속 검증되어야 한다(MUST).
- 기존 `metrics`를 평가 기록 구조로 통합하는 변경은 breaking이며, v0.6(3단계)에서 `schema_version` 0.6.0과 함께 도입했다. `metrics`의 각 항목에 지표 정의(`definition`), 원본 값(`raw_value`), 원본 척도(`raw_scale`)를 추가하며, 값·상태·비교 가능성·사유는 그대로 유지한다. 정의는 평가 기록과 같은 지표 정의 표에서 가져온다.
- `inspector.yaml`과 `scaling_runs.yaml`의 `version: 1`은 그대로 받아들인다(MUST). 이 파일들의 내용을 `evaluations` 섹션의 평가 기록으로 노출하는 것은 3단계 범위에 넣지 않았으며 이후로 미룬다.
- `evaluations.json`이 없는 Ultralytics 프로젝트는 v0.2와 같은 지표 값, 상태, 비교 가능성, 사유를 내야 한다(MUST).
- `SKILL.md`의 설명은 지원 태스크와 입력 경로에 맞게 바꾼다. 스킬이 호출되는 조건이 바뀌므로 함께 검증한다.

### 10.9 구현 단계

| 단계 | 내용 | 완료 기준 | 릴리스 |
|---|---|---|---|
| 1. 기존 동작 고정 | 대표 YOLO fixture의 리포트와 거절 사례를 골든 파일로 저장 | 구조 변경 후에도 골든 파일과 일치 | 완료 |
| 2. 공통 계약 | 평가 기록·지표 정의 스키마, `evaluations.json` 입력, 단위·방향·비교 엔진 | 어댑터 없이 `evaluations.json`만으로 유효한 리포트 생성 | v0.3 |
| 3. 기존 코드 분리 | 프로젝트 탐색과 `results.csv` 해석을 Ultralytics 어댑터로 이동 | 공통 엔진에 YOLO 열 이름이나 AP 기본값이 없음 | v0.6 |
| 4. 범용성 검증 | 탐지·분류·회귀 예제를 공통 입력으로 처리 | [12.3](#123-v03)의 범용 입력 기준 충족 | v0.3 |
| 5. 프레임워크 연동 | Detectron2·MMDetection 어댑터, COCO 형식 파서 | 실제 로그를 수작업 확인값과 대조하고 지원 버전 명시 | v0.7 (Detectron2·MMDetection 3.x 로그, [10.11](#1011-지원-프레임워크-v07)), COCO 파서는 v0.10 ([10.13](#1013-coco-데이터-검사-v010)) |
| 6. 진단 확장 | 태스크별 데이터 검사·수렴·성능 저하 규칙 | 규칙마다 적용 조건·거절 조건·재현 테스트 | v0.8 (평가 기록의 시점 계열·train/val·지표 관계 규칙, [10.12](#1012-평가-기록-진단-규칙-v08)), v0.10 (지표 관계의 원인을 뒷받침하는 진단 근거, [10.14](#1014-진단-근거-v010)), 분류 데이터 검사는 향후 |

### 10.10 검증 기준

v0.3에서 구현하는 2·4단계의 기준은 [12.3](#123-v03)에 있다. 이후 단계의 기준은 다음과 같다.

| 범주 | 기준 |
|---|---|
| 회귀 | 3단계 후에도 v0.2 골든 fixture의 지표 값, 상태, 비교 가능성, 사유가 v0.2와 같다. 달라지는 것은 스키마 버전과 [10.4](#104-지표-정의와-단위)에서 추가된 필드뿐이다. |
| 분리 | 공통 엔진 모듈(`common`, `evaluations`, `environment_best`, `saturation`, `scaling_fit`, `generate_report`)에 `ultralytics`, `results.csv`, `box_map` 문자열이 없고 어댑터·태스크 규칙 모듈을 import하지 않음을 테스트로 확인한다. 지표 정의와 태스크 기본 지표는 `metric_definitions`, 탐지 관찰 규칙은 `detection_rules`, YOLO 실행 해석은 `ultralytics_adapter`·`scan_project`·`analyze_training`·`analyze_scaling`, Detectron2·MMDetection 로그 해석과 프레임워크 감지는 `framework_logs`, 평가 기록 진단 규칙은 `evaluation_rules`, 진단 근거 해석은 `diagnostic_evidence`가 맡는다. |
| 포화 추정 범위 | `rmse` 등 검증되지 않은 지표로 포화 추정을 요청하면 `UNKNOWN`과 사유를 반환한다. |
| 커버리지 | 테스트 커버리지 80% 이상 |

### 10.11 지원 프레임워크 (v0.7)

5단계의 첫 연동으로 Detectron2와 MMDetection 3.x의 학습 로그를 읽는다. 어댑터(`framework_logs`)는 로그 파일만 읽으며, Python 코드를 담을 수 있는 설정 파일(LazyConfig, MMEngine `.py` 설정)은 읽거나 실행하지 않는다.

| 프레임워크 | 읽는 파일 | 지표 키 | 원본 척도 | 평가 시점 |
|---|---|---|---|---|
| Detectron2 | `metrics.json` (JSONWriter, 한 줄에 JSON 하나, 첫 줄에 `iteration`) | `bbox/AP` → `box_map50_95`, `bbox/AP50` → `box_map50` | `percent` (COCOEvaluator가 0–100으로 보고) | 각 줄의 `iteration` (`iteration` 단위) |
| MMDetection 3.x | `vis_data/scalars.json` (MMEngine LocalVisBackend, 한 줄에 JSON 하나) | `coco/bbox_mAP` → `box_map50_95`, `coco/bbox_mAP_50` → `box_map50` | `fraction` (CocoMetric이 0–1로 보고) | 평가 순번 (`evaluation_index` 단위) |

- **프레임워크 선택.** `--run` 또는 `inspector.yaml`의 `run`(프로젝트 상대 경로의 실행 파일이나 그 파일을 담은 디렉터리)으로 분석할 실행을 지정할 수 있고, 명령줄이 우선한다. 파일을 옮기거나 지우지 않는다. 지정한 경로가 없거나, 프로젝트 밖이거나, 보호 파일이거나, 실행 파일이 아니거나, 디렉터리에 실행 파일이 둘 이상이거나, 디렉터리 안의 실행 파일 이름이 프로젝트 밖이나 보호 파일을 가리키면(내용을 읽기 전에 확인) 거절하며(종료 코드 2) 가장 최근 실행으로 대신하지 않는다(MUST NOT). 지정하지 않으면 프로젝트에서 찾은 실행 파일(`results.csv`, `metrics.json`, `vis_data/scalars.json`) 중 가장 최근에 수정된 파일의 프레임워크를 분석한다. 선택 방식은 리포트의 `framework.selected_by`(0.9.0부터)에 남기고, 여러 실행 중 최근 수정 시각으로 고른 경우에만 그 사실을 관찰로 알린다. 다른 프레임워크의 파일 수는 리포트의 `framework.detected`에 남기며 분석하지 않는다. 아무것도 없으면 `framework.name`은 `null`이고(0.11.0부터, 이전에는 Ultralytics로 표시) Ultralytics 기준으로 필요한 입력을 안내한다. Ultralytics 실행의 task는 `args.yaml`에서 읽어 `framework.task`에 남긴다. box 지표는 detect, segment, pose, obb 실행에서 읽고, segment·pose·obb는 그 값이 실행의 어떤 지표인지 `framework.task_note`에 밝히며 mask와 keypoint 지표는 읽지 않는다. 다른 task(classify, semantic, depth, 또는 Ultralytics가 정의하지 않은 task)의 실행은 box 지표, 수렴, 학습 막대, 데이터 프로파일을 내지 않고 task를 사유로 든다. Ultralytics가 정의하지 않은 task 이름은 리포트에 옮기지 않는다.
- **표시 지표.** 선택한 프레임워크의 지표와 GPU 지표만 보인다. Detectron2·MMDetection 프로젝트에는 `data_sufficiency`, `throughput`, `runtime_compatibility`를 나열하지 않는다.
- **값.** 마지막 평가 줄의 값을 쓰고, 원본 값과 척도를 함께 보존한다([10.4](#104-지표-정의와-단위)). 원본 척도로 [0, 1] 밖이거나(MMDetection의 −1 포함) 유한한 수가 아니면 `UNKNOWN`과 사유를 낸다. 로그의 평가 줄은 모두 평가 기록으로 `evaluations` 섹션에 추가되어 진단 규칙([10.12](#1012-평가-기록-진단-규칙-v08))이 시점 계열로 읽고, `evaluations.json`의 기준값과도 비교할 수 있다. 마지막 평가는 `{framework}-final`, 그 이전 평가는 `{framework}-line-<줄 번호>`이며 이 `evaluation_id`들은 예약되어 사용자가 쓸 수 없다. 평가 줄이 500개를 넘으면 마지막 500개만 기록하고 기록의 `source.method`에 그 사실을 남긴다. Markdown은 이전 평가를 한 표로 줄여 보인다.
- **평가 시점.** MMEngine은 검증 결과의 `step`을 러너 설정에 따라 epoch 또는 iteration으로 기록하지만, 그 설정은 로그에 남지 않는다. 따라서 `step`을 epoch로 간주하지 않고 평가 순번으로 기록한다([10.5](#105-평가-시점)). 같은 이유로 epoch 기준인 학습 수렴 판정과 학습 막대는 두 프레임워크 모두 `UNKNOWN`과 사유를 낸다.
- **데이터.** 데이터 프로파일과 누수 점검은 `inspector.yaml`의 `coco`에 COCO 파일을 적었을 때만 낸다([10.13](#1013-coco-데이터-검사-v010)). 없으면 `UNKNOWN`과 사유를 낸다. 평가 기록의 `dataset.id`는 로그에 없으므로 `unrecorded`이고 `split_hash`는 `null`이다.
- **지원하지 않는 형식.** MMDetection 2.x의 `<timestamp>.log.json`, Detectron2의 TensorBoard 이벤트 파일, COCO 결과 JSON은 읽지 않는다.

**실제 로그 대조.** 공개 모델 zoo 로그 두 개를 내려받아 평가 줄을 그대로 남긴 축약본을 fixture로 두고(`tests/fixtures/frameworks/`, 원본 URL과 sha256 기록), 어댑터 출력을 손으로 읽은 값과 대조한다.

| 로그 | 손으로 읽은 마지막 평가 | 어댑터 출력 | 모델 zoo 표 |
|---|---|---|---|
| Detectron2 `faster_rcnn_R_50_FPN_1x` (run 137257794) | 21행, iteration 89999, `bbox/AP` 37.931116259843556 | `box_map50_95` 0.37931116259843556 (`percent`) | 37.9 |
| MMDetection v3.0 RTMDet-tiny | 52행, 49번째 평가, `coco/bbox_mAP` 0.409 | `box_map50_95` 0.409 (`fraction`) | 41.1 |

RTMDet-tiny의 표 값(41.1)은 같은 학습 로그의 마지막 평가(40.9)와 다르다. 리포트는 로그에 기록된 값을 낸다. 로그 형식은 2026-12-07 기준 각 저장소 `main` 브랜치의 JSONWriter·COCOEvaluator(Detectron2)와 LocalVisBackend·LoggerHook·CocoMetric(MMEngine·MMDetection) 소스로 확인했다.

### 10.12 평가 기록 진단 규칙 (v0.8)

6단계의 첫 범위로, 평가 기록의 시점 계열과 train·val 짝을 읽는 규칙을 둔다. 규칙은 태스크 규칙 모듈(`evaluation_rules`)에 있고 공통 엔진은 규칙을 알지 못한다. 규칙마다 적용 조건, 거절 조건, 재현 테스트를 갖춘다([10.6](#106-지원-수준)).

**임계값.** 규칙의 임계값에는 기본값이 없다. 지표마다 단위와 규모가 다르므로 YOLO 수렴 판정의 기본값([6.6](#66-학습-수렴-판정))을 다른 지표에 쓰지 않는다(MUST NOT). 사용자는 `evaluations.json`의 `diagnostics`에 지표별로 임계값을 그 지표의 단위(비율형은 [0, 1], 지연은 ms 등)로 선언한다. 선언하지 않은 규칙은 적용하지 않고, 그 이유와 필요한 입력을 낸다.

```json
"diagnostics": [
  {"metric_id": "top1_accuracy", "degradation_tolerance": 0.005, "train_val_gap": 0.05,
   "convergence": {"window": 10, "unit": "epoch", "delta": 0.002}},
  {"metric_id": "macro_f1", "relation_gap": 0.05}
]
```

**계열.** 같은 지표를 가진 기록 중 모델 id·버전, 태스크, split, 데이터셋 id·`split_hash`, 평가기 패키지·버전, 조건, `training_run`, step 단위가 모두 같은 기록을 step 값 순서로 묶는다. step이 없거나 값이 `UNKNOWN`인 기록은 넣지 않으며, 임계값을 선언한 지표에 step이 있는 기록이 없으면 그 이유를 낸다. 값이 없는 항목끼리 같다고 해서 같은 설정으로 보지 않는다. `training_run`이 없는 계열은 서로 다른 실행의 평가가 섞일 수 있으므로 적용하지 않는다. 평가기 정확한 버전, `split_hash`, 지표 정의의 필수 조건 중 하나라도 없는 계열도 적용하지 않는다. 다만 모든 기록이 같은 로그 파일 하나에서 읽힌 경우(`source.kind`가 `FILE`이고 경로가 같음)에는 한 실행이 한 평가기로 남긴 기록이므로 이 세 항목이 없어도 계열로 본다. 평가 간격은 고르지 않아도 되며, 구간은 평가 횟수가 아니라 step으로 센다. 같은 step이 둘 이상이면 어느 값인지 정할 수 없으므로 그 계열의 규칙을 적용하지 않는다. 모든 차이는 지표 단위이고, "나아짐"은 지표의 `direction`을 따른다(`lower_is_better`면 감소가 나아짐).

| 규칙 | 적용 조건 | 관찰로 판정하는 경우 | 적용하지 않는 경우 |
|---|---|---|---|
| `performance_degradation` (WARNING) | 2점 이상인 계열, `degradation_tolerance` 선언 | 마지막 값이 계열의 최고값보다 tolerance를 넘게 나쁘다 | tolerance 없음, 2점 미만, step 중복, 설정 미기재 |
| `still_improving` (INFO) | `convergence` 선언, 계열의 step 단위가 선언한 `unit`과 같음, 마지막 구간(마지막 step − `window` 초과 ~ 마지막 step)에 2점 이상, 그 이전에 1점 이상 | 구간 안 최고값이 구간 이전 최고값보다 `delta`를 넘게 나아졌거나, 구간 후반 평균이 전반 평균보다 `delta`를 넘게 나아졌다 ([6.6](#66-학습-수렴-판정)의 두 조건을 방향에 맞게 적용) | 선언 없음, 단위 불일치, 구간 안팎의 점 부족, step 중복, 설정 미기재 |
| `train_val_gap` (WARNING) | `train_val_gap` 선언. train 기록과 val 기록이 같은 모델 id·버전·체크포인트 이름(해시가 있으면 해시까지, 해시가 없으면 같은 `training_run`과 step), 같은 step, 같은 평가기 패키지와 정확한 버전, 같은 데이터셋 id, 같은 조건(지표 정의의 필수 조건 포함) | train 값이 val 값보다 `train_val_gap`을 넘게 낫다 | 선언 없음, 체크포인트 미기재 또는 다름, 해시 없는 체크포인트의 `training_run`이나 step 미기재 또는 `training_run` 다름, 평가기 버전 미상 또는 다름, step·조건·데이터셋 다름, 필수 조건 미기재 |
| `metric_relation` (INFO) | 한 기록에 짝 지표가 모두 측정됨, 아래 표의 두 번째 지표에 `relation_gap` 선언. 시점 계열에 속한 기록은 그 설정의 마지막 step 기록만 본다 | 차이가 `relation_gap`을 넘는다 | 선언 없음, 짝 중 하나가 없거나 `UNKNOWN` |

| 짝 | 차이 | 확인 방법 |
|---|---|---|
| `top1_accuracy`, `macro_f1` | top-1 − macro-F1 | 클래스별 F1과 클래스별 표본 수 |
| `box_map50`, `box_map50_95` | mAP50 − mAP50-95 | IoU 임계값별 AP |
| `rmse`, `mae` | RMSE − MAE | 오차 분포와 큰 오차 표본 |

- `metric_relation`은 기록에 그 짝의 진단 근거가 있고 기록된 지표와 맞을 때만 가능한 원인을 낸다([10.14](#1014-진단-근거-v010)). 근거가 없으면 관찰과 확인 방법만 낸다.
- `still_improving`이 아니면 마지막 구간에서 선언한 `delta` 기준으로 수렴한 것이다. 이는 선언한 임계값에 대한 판정이며 학습이 끝나야 한다는 뜻이 아니다.
- 관찰로 판정한 규칙은 관측 사실 → 가능한 원인 → 확인 방법 형식의 관찰로도 낸다.

**결과.** `evaluations` 섹션의 `diagnostics`에 규칙마다 `rule`, `metric_id`, 대상 `evaluation_ids`, `status`(`observed`, `not_observed`, `not_applied`), 사실, 적용하지 않은 이유를 기록한다. 규칙이 적용된(`observed` 또는 `not_observed`) 기록의 지표는 지원 수준이 `diagnose`가 된다. 이 결과를 담는 리포트는 `schema_version` 0.8.0이며, 0.7.0 이하 리포트도 계속 검증된다.

### 10.13 COCO 데이터 검사 (v0.10)

Detectron2·MMDetection 프로젝트의 데이터셋은 Python 코드에서 등록되므로 읽지 않는다. 대신 `inspector.yaml`의 `coco`에 split마다 COCO 주석 JSON과 이미지 디렉터리를 프로젝트 상대 경로로 적으면, 데이터 형식 파서(`coco_dataset`)가 프로파일과 검사를 낸다. 경로를 추측하지 않으며, 모든 경로는 프로젝트 안이어야 한다(MUST).

```yaml
coco:
  train: {annotations: annotations/instances_train2017.json, images: data/coco/train2017}
  val:   {annotations: annotations/instances_val2017.json,   images: data/coco/val2017}
```

**프로파일.** split마다 이미지 수, 주석이 있는 이미지와 없는(배경) 이미지 수, 인스턴스 수와 그중 crowd 수, 클래스별 인스턴스 수를 낸다. 인스턴스는 알려진 이미지·카테고리를 가리키고 상자가 올바른 주석만 센다. `val_split_hash`는 이미지마다 `file_name`, 이미지 바이트, 그 이미지의 주석(카테고리 이름·상자·crowd)으로 계산한다. 한 파일에서 이름이 같은 카테고리 id들은 개수와 해시 모두에서 `이름 (id N)`으로 구분한다. val 이미지 파일이 없거나 val 이미지 id가 중복되면 항목이 파일을 가리키지 못하므로 비워 둔다. 리포트의 `data_profile.format`은 `coco`이다(0.10.0부터 YOLO 프로파일도 `yolo`를 갖는다).

| 검사 | 심각도 | 판정 |
|---|---|---|
| `missing_image_file` | ERROR | `file_name`의 파일이 이미지 디렉터리 안에 없다(디렉터리 밖을 가리키면 읽지 않고 없는 것으로 센다) |
| `orphan_annotation` | ERROR | 주석의 `image_id`가 파일에 없다 |
| `unknown_category` | ERROR | 주석의 `category_id`가 정의되지 않았다 |
| `duplicate_id` | ERROR | 한 파일 안에서 이미지·카테고리·주석 id가 반복된다 |
| `invalid_box` | ERROR | `bbox`가 유한한 수 네 개가 아니거나 너비·높이가 0 이하다 |
| `category_mismatch` | ERROR | 첫 split과 카테고리 목록(id·이름)이 다르다 |
| `box_out_of_bounds` | WARNING | 상자가 이미지 크기를 1픽셀 넘게 벗어난다(크기가 없으면 검사하지 않는다) |
| `class_absent` | WARNING | train에 인스턴스가 있는 클래스가 val·test에 없다. 클래스마다 한 번 세고, 없는 split을 함께 적는다 |

- split 간 같은 바이트의 이미지(`exact_duplicate`)와 세션 겹침(`session_overlap`)은 YOLO와 같은 방식으로 `leakage_findings`에 낸다.
- 검사 결과는 `data_profile.checks`에 개수와 예시(최대 10개)로 남기고, 관측 사실 → 가능한 원인 → 확인 방법 형식의 관찰로도 낸다.
- 주석 파일이 없거나, 프로젝트 밖이거나, 512 MiB를 넘거나, JSON이 아니거나, `images`·`categories` 항목이 필수 필드를 갖추지 않으면 데이터 프로파일은 `null`이고 사유를 낸다. 사유는 파일 내용을 옮겨 적지 않는다. test split처럼 `annotations`가 없는 파일은 `annotations_provided`가 `false`이고, 주석이 있는/없는 이미지·인스턴스 수는 0이 아니라 `null`(알 수 없음)이며 `class_absent` 검사에서 뺀다. 빈 `annotations` 목록은 주석 0개로 읽는다. 주석 파일이나 이미지 파일을 읽을 수 없으면 리포트를 멈추지 않고 데이터 프로파일을 `null`로 두고 사유를 낸다.
- Ultralytics 프로젝트는 지금처럼 YOLO 데이터 YAML을 읽으며 `coco`를 쓰지 않는다.

### 10.14 진단 근거 (v0.10)

`metric_relation`의 원인을 뒷받침하도록, 평가 기록에 같은 평가에서 나온 세부 결과를 `evidence`로 붙일 수 있다(선택). 근거 해석은 태스크 규칙 모듈(`diagnostic_evidence`)이 맡고 공통 엔진은 근거의 종류만 리포트에 옮긴다.

| 근거 | 태스크 | 내용 | 대응하는 짝 |
|---|---|---|---|
| `per_class` | 분류 | 클래스마다 이름, 표본 수(`support`), F1 (`raw_scale` 선택) | `top1_accuracy`, `macro_f1` |
| `confusion_matrix` | 분류 | `labels`와 정사각 `counts`(행: 실제, 열: 예측) | `top1_accuracy`, `macro_f1` |
| `ap_by_iou` | 탐지 | IoU 임계값(0.50–0.95)마다 AP, 0.50 필수 (`raw_scale` 선택) | `box_map50`, `box_map50_95` |
| `abs_error` | 회귀 | 표본 수, 절대오차 p50·p90·p99·max, 가장 큰 오차 표본(최대 20개) | `rmse`, `mae` |

```json
"evidence": {
  "per_class": {"classes": [{"name": "rose", "support": 900, "f1": 0.94}, {"name": "moon orchid", "support": 40, "f1": 0.786}]}
}
```

**검증.** 근거의 종류가 기록의 태스크와 다르거나, 클래스 이름·레이블·IoU 임계값이 반복되거나, 혼동행렬이 레이블 수와 맞는 정사각 행렬이 아니거나, 표본이 없거나, 척도 적용 후 F1·AP가 [0, 1] 밖이거나, 분위수가 p50부터 max까지 줄어들거나, 가장 큰 오차가 max를 넘으면 거절한다(종료 코드 2). 오류는 위치만 말하고 값을 옮겨 적지 않는다.

**기록된 지표와의 일치.** 근거가 같은 평가의 것인지 확인할 방법은 없으므로, 기록된 지표와 맞는지 대조한다. 맞지 않으면 근거 요약에 그 사실을 적고 원인을 내지 않는다.

| 짝 | 대조 (허용 오차) |
|---|---|
| 분류 | 클래스별 F1의 평균 = `macro_f1`, 혼동행렬이면 정확도 = `top1_accuracy` (0.5%p) |
| 탐지 | IoU 0.50의 AP = `box_map50`, 10개 임계값이 모두 있으면 평균 = `box_map50_95` (0.5%p) |
| 회귀 | `rmse` ≥ `mae`, 분위수가 허용하는 범위 안의 표본 수 × MAE와 표본 수 × RMSE²(각 분위수 이상·이하에 있어야 하는 표본 수로 계산한 하한·상한), 가장 큰 오차들의 제곱합 ≤ 표본 수 × RMSE², 합 ≤ 표본 수 × MAE, 나머지 표본의 MAE ≤ RMSE (1%) |

**원인.** 관찰로 판정한(`observed`) `metric_relation`에만 원인을 낸다. 원인은 근거에서 계산한 값으로만 말하며 새 임계값을 두지 않는다.

- 분류: 표본 수로 가중한 F1을 구해 격차를 둘로 나눈다. 가중 F1 − macro-F1(클래스 크기 효과)이 top-1 − 가중 F1 이상이면 "F1이 낮은 클래스의 표본이 적다"를, 아니면 "일부 클래스가 다른 클래스의 표본에 예측되어 F1을 낮춘다"를 낸다. F1이 가장 낮은 클래스 3개와 표본 수, 혼동행렬이면 가장 많이 혼동한 쌍과 실제보다 많이 예측된 클래스를 함께 적는다.
- 탐지: IoU별 AP와 가장 큰 하락 구간을 적고, "IoU 0.50에서는 찾지만 상자가 정확히 맞지 않는다"를 낸다. AP가 떨어지지 않으면 원인을 내지 않는다. 하락 구간의 두 임계값 사이에 AP가 없으면(예: 0.50과 0.75만 있음) 그 사실을 적고 하락 위치를 특정하지 않는다.
- 회귀: RMSE² − MAE²가 절대오차의 분산임을 적는다. 기록한 모든 수는 적힌 그대로의 십진수(유효숫자 12자리까지, 그 뒤는 부동소수점 잡음)로 읽어 넘치지 않도록 10의 거듭제곱만큼 옮기고, 아래 계산은 모두 분수로 정확히 한다. 나열한 가장 큰 오차를 정렬하고 k = 1, 2, …를 차례로(더 빼도 격차가 늘 줄지는 않는다) 가장 큰 k개를 뺀 RMSE − MAE를 계산한다. 전체 오차의 합 S와 제곱합 Q는 모든 출처가 함께 허용하는 값이다. 출처는 기록한 RMSE와 MAE, 선택 입력인 합계 `sum_abs_error`, `sum_squared_error`, 그리고 모든 표본을 나열했을 때의 오차 값(이때 S와 Q는 한 점이다)이다. 기록한 RMSE·MAE·분위수는 마지막 유효숫자의 반 단위(끝자리 0은 유효숫자가 아니다)와 그 값을 만든 부동소수점 연산의 오차 중 큰 쪽만큼 틀릴 수 있다고 본다. 부동소수점 오차는 값의 10⁻⁹이고, 기록 전체가 10⁻⁹로는 함께 성립하지 않을 때만(float32로 계산했을 때처럼) 10⁻⁵이다. 어느 쪽인지는 기록 전체로 정하고 숫자 하나가 float32에 맞는지로 정하지 않으므로, 단위를 10의 거듭제곱으로 바꿔도 판정이 바뀌지 않는다. 합계는 정의상 합이므로 그 부동소수점 오차만 갖는다. 기록한 0은 자릿수가 없으므로 같은 묶음(RMSE와 MAE, 또는 분위수)에서 0이 아닌 값 중 가장 거친 값처럼 반올림됐다고 보고, 그런 값이 없으면 다른 값들로만 범위를 정한다. 기록한 값이 모두 0이고 합계나 나열한 오차도 없어 오차의 범위를 정할 수 없으면 원인을 주지 않는다(`insufficient_evidence`). 나열한 오차는 정확한 값이다. 나열하지 않은 오차는 순위마다 범위를 둔다. 분위수(각자의 마지막 자리에서 반올림)가 각 값 이상·이하인 개수를 정하고, 어느 것도 나열한 가장 작은 오차보다 크지 않으며, 나열한 오차도 자기 순위의 범위에 맞아야 한다. 나열한 가장 큰 오차는 `max`와 같아야 한다. 그 오차들의 합이 s일 때 제곱합은 범위 안에서 s를 가장 고르게 나눈 값과 큰 순위부터 채운 값 사이에 있다. 이 모두를 만족하는 합계가 영역을 이루고, 없으면 `inconsistent_evidence`이다. 가장 큰 k개를 빼서 격차가 절반 이하가 되는지(처음 그렇게 되는 k가 k*)는 S가 커질수록 쉬워지고 Q가 커질수록 어려워지므로, 영역에서의 극값은 영역의 아래·위 가장자리에 있다. 가장자리는 몇 개의 오차가 함께 움직이는 곡선 조각으로 이루어지며, 각 조각을 정확히 탐색한다. 판정을 내는 점은 분수로 계산하고, 구간을 배제할 때는 제곱근의 유리수 경계를 쓴다. 영역의 모든 합계에서 k*가 같으면 정해진다. 영역이 여러 k*를 허용하거나 탐색(조각마다 400단계)이 그 전에 끝나면 `insufficient_evidence`로 두고 합계(20개 이하면 오차 전체도)를 요청한다. k마다 남은 격차, 분산, 제곱오차에서 차지하는 비율처럼 영역이 하나로 정하지 않는 값은 영역이 허용하는 모든 값을 담는 범위로 보여 준다. 경계를 표본으로 훑는 곳에서는 이웃한 두 표본 사이의 한계를 두 점이 만드는 상자의 모서리에서 잡는다. p값은 같은 표본 수의 독립·평균 0·등분산 정규분포 오차 B = 1,000개 표본(고정 seed, 500개 초과는 500개로 뽑아 비율로 비교)에서 (1 + #{K_b ≤ k*}) / (B + 1)이며 동점을 포함한다. `cause_status`는 p ≤ 0.05이면 `supported`, 넘으면 `not_supported`, 나열한 개수로 격차가 절반이 되지 않거나 k*가 정해지지 않으면 `insufficient_evidence`, 성립하는 합계가 없으면 `inconsistent_evidence`이다. 0.05가 p값의 모의실험 표준오차 2.576배 안에 있으면 근거에 그 사실을 적고 판정은 바꾸지 않는다. 다음 단계 안내도 상태를 따른다. `not_supported`는 더 요청하지 않고 `supported`와 같이 격차 관측 여부와 관계없이 진단 수준이다. `insufficient_evidence`는 합계나 더 많은 오차(20개까지, 이미 20개면 요청하지 않음)를, `inconsistent_evidence`는 지표의 출처 확인을 요청한다. 원인(오차가 소수 표본에 몰려 있다)은 관측된 격차가 `supported`일 때만 내고, 몰림만 말할 뿐 그 원인은 말하지 않으며, 근거에 정규분포 가정을 적는다. 오차를 더 나열하면 맞는 합계가 좁아지기만 하므로 이미 찾은 k*는 바뀌지 않는다. 분위수만으로는 원인을 내지 않는다. 합계나 오차 전체가 주어지고 기록과 맞으면 `relation_gap`은 그것이 허용하는 RMSE − MAE로 k*와 같은 방식으로 탐색해 판정한다. 맞는 모든 합계에서 넘거나 넘지 않으면 그대로 정하고, 합계가 양쪽에 걸치면 기록한 값은 더 거칠므로 그 사유로 `not_applied`로 두고 float64로 누적한 합계나 모든 오차를 요청한다. 사실에는 둘 다 적는다. 기록한 값과 `relation_gap`, `train_val_gap`, `degradation_tolerance`의 비교는 적힌 그대로의 십진수로 하므로 0.1 − 0.01은 0.09와 같다.

**리포트.** 평가 기록은 `evidence`에 근거 종류 목록을, 진단 결과는 `evidence`(근거 요약)와 `cause`를 갖는다(0.10.0부터, 다른 규칙과 근거 없는 결과는 `null`). 원인을 낸 `metric_relation`은 그 지표의 지원 수준을 `diagnose`로 올리고, 관찰에 원인이 들어간다. 관찰로 판정했지만 원인이 없으면 다음 수준에 필요한 입력으로 해당 근거를 안내한다. `record_evaluation.py --evidence FILE`은 근거 JSON을 같은 규칙으로 검사해 기록에 붙인다.

---

## 11. 리포트

### 11.1 형식

| 출력 | 설명 |
|---|---|
| JSON 리포트 | JSON Schema로 검증된 구조화 결과. `--json`으로 표준 출력, `--output`으로 지정한 경로에 저장하며, 프로젝트에 자동으로 쓰지 않는다. |
| Markdown | Claude Code 채팅 창에 표시되는 요약 리포트 |

### 11.2 구성

1. **System Profile** — 장치 역할별 사양과 출처
2. **지표 표** — 값, 상태, 비교 가능성, 출처
3. **평가 기록** — `evaluations.json`의 평가 기록별 값, 출처, 지원 수준, 기준값 비교 (v0.3, [10.7](#107-입력-evaluationsjson과-실행-경계))
4. **학습 진척 막대** — 첫 epoch → 최고 epoch 막대와 그리지 못한 막대의 필요 입력 (v0.3, [9.2](#92-학습-막대)), 포화 막대와 데이터 추가 효과 (v0.4, [9.3](#93-포화-막대-v04)·[9.4](#94-데이터-추가-효과-v04))
5. **데이터 프로파일** — split 구성, 클래스 분포, 누수 점검 결과
6. **학습 요약** — 학습 곡선과 수렴 판정
7. **병목 분석** — 관측 사실 → 가능한 원인 → 확인 실험 → 예상 효과(근거가 있는 경우에만) 순서로 기술
8. **미계산 항목** — `UNKNOWN` 항목과 계산에 필요한 입력

---

## 12. 검증 기준

### 12.1 v0.1

| 범주 | 기준 |
|---|---|
| 정상 동작 | 정상 YOLO 프로젝트 fixture에 대해 스키마 검증을 통과하고, 모든 수치에 `provenance`가 존재한다. |
| 계산 거절 | 다음 각 fixture에 대해 올바른 `UNKNOWN`과 사유를 반환한다: `results.csv` 누락·열 누락·손상, 손상된 `data.yaml`, 존재하지 않는 데이터 경로, GPU 미탑재 또는 조회 불가, 비교 조건이 맞지 않는 벤치마크, 기본 지표 열이 없는 로그(보조 지표로 대체하지 않음을 확인) |
| 누수 점검 | split 간 중복 이미지를 포함한 fixture에서 `ERROR`를 보고한다. |
| 결정성 | 동일 입력에 대한 두 번의 실행 결과가 타임스탬프를 제외하고 동일하다. |
| 보안 | `.env`를 포함한 fixture에서 해당 값이 출력과 로그에 나타나지 않으며, 허용 목록 외 subprocess 호출이 없다. |
| 커버리지 | 테스트 커버리지 80% 이상 |

### 12.2 v0.2

| 범주 | 기준 |
|---|---|
| 예측 정확도 | 가장 큰 데이터 규모를 적합에서 제외하고 예측값과 실측값의 오차를 보고한다. 제외 후에도 `min_sizes` 이상의 규모가 남아야 하므로, 기본 정책에서는 최소 `min_sizes` + 1(= 5)개 규모가 필요하다. |
| 구간 신뢰도 | 실측값이 예측 구간에 포함되는 비율(coverage)을 보고한다. |
| 실측 검증 | 기준 프로젝트에서 데이터 규모 5단계 이상(예: 20 / 40 / 60 / 80 / 100%) × seed 2회 이상의 실험으로 검증한다. |

**실측 결과 (2026-12-05).** PASCAL VOC2007 trainval의 학습 5,011장을 20 / 40 / 60 / 80 / 100%로 나누고, 고정 검증 1,000장에서 seed 0과 1로 학습했다(10회. yolo11n 사전학습, 30 epoch, imgsz 320, batch 16, Ultralytics 8.4.226, MPS).

| 항목 | seed 0 (5회) | seed 0·1 (10회) |
|---|---|---|
| D* (90% 구간) | 6,507장 (3,501–49,653) | 5,228장 (3,036–20,002) |
| A∞ (`box_map50_95`) | 55.3% | 54.8% (52.8–59.9%) |
| 5,011장 제외 예측 오차 | +0.42pp | +0.35pp (예측 52.71%, 실측 평균 52.36%) |
| 90% 예측 구간 coverage | 1/1 | 2/2 |

bootstrap이 실험을 나열한 순서와 무관하게 뽑도록 바뀐 뒤(2026-12-21)에는 seed 0·1의 구간이 D* 3,120–25,302장, A∞ 53.0–60.8%다. 점추정, 홀드아웃 오차와 coverage는 같다. 위 표는 파일 순서로 뽑은 당시 값이며, 다른 절의 값도 같이 바뀐 것은 real-cases.md의 "Changes made from these results"에 있다.

한계: 10회 중 6회는 마지막 epoch가 최고 epoch였고, 수렴 판정([6.6](#66-학습-수렴-판정))으로는 10회 모두 미충족이어서 더 학습하면 정확도가 오를 수 있다(보고서가 경고로 표시). 데이터셋 하나, 제외 규모 하나에 대한 결과이므로 일반적인 정확도를 보장하지 않는다. seed 쌍도 하나뿐이다. 같은 설정을 CUDA에서 seed 10개로 학습하면 seed 쌍 45개 중 19개에서만 추정이 나오고 그 A∞는 54.2–66.2%이며, 10개 전체로는 64.6%(57.6–84.5%)로 이 쌍의 구간보다 높다. 실제 run에서 seed 하나로 적합된 홀드아웃 4건 중 3건은 구간 밖이었다. 그 run 전에 고정한 보정 예측구간은 이 run들로 확인할 수 없어 채택하지 않았다(real-cases.md 14절). seed 10개를 더 학습하면 D*는 11,751장으로 처음 10개의 65,713장과 다르고, seed 쌍의 D*는 2,416–43,247장이다. 구간이 지원 범위 안에 있을 때만 D*를 보여 주는 규칙은 범위 안의 seed 쌍 구간이 두 값을 모두 벗어나 채택하지 않았다. 이 다섯 규모로는 곡선의 D*가 정해지지 않는다(real-cases.md 15절). 그래서 D*는 곡선이 아니라 측정한 두 배 향상에서 읽으며([8.7](#87-측정한-두-배-향상으로-읽는-d)), 이 seed 쌍과 seed 10개는 모두 D* > 2,004장이다(real-cases.md 16절).

### 12.3 v0.3

**완료 기준: YOLO 파일 없이 분류·회귀 평가 결과를 읽고 기준값과 비교할 수 있다.**

| 범주 | 기준 |
|---|---|
| 어댑터 없는 입력 | YOLO 파일 없이 `evaluations.json`만 있는 분류 예제(`top1_accuracy`)와 회귀 예제(`rmse`)가 각각 스키마 검증을 통과하는 리포트를 내고, 각 평가 기록의 값과 출처를 표시한다. |
| 기준값 비교 | 비교 조건([10.4](#104-지표-정의와-단위))이 모두 일치하는 기준값은 `SAME_CONDITIONS`와 지표 단위의 격차를 내고, 하나라도 다르거나 확인할 수 없으면 격차 없이 `PARTIAL` 또는 `NOT_COMPARABLE`과 사유를 낸다. |
| 방향 | `rmse` 기준값 비교에서 격차는 `현재 − 기준값`이고, 값이 낮아진 경우를 개선으로 표시한다. |
| 단위 | 0–100 척도로 선언된 값은 [0, 1]로 변환되고 원본 값과 척도가 보존된다. 비율 지표의 값이 [0, 1] 밖이고 척도 선언이 없으면 변환하지 않고 거절한다. |
| 평가기 | `metric_id`가 같아도 평가기 패키지가 다르면 `NOT_COMPARABLE`이다. |
| 시점 | `iteration` 단위 기록을 epoch로 해석하지 않으며, 서로 다른 시점의 지표를 한 기록으로 합친 입력을 거부한다. |
| 재검증 | 재검증 기록을 추가해도 기존 학습 실행 기록과 그 `split_hash`가 바뀌지 않는다. |
| 기존 동작 | `evaluations.json`이 없는 YOLO 프로젝트의 리포트는 `evaluations` 섹션 추가 외에 골든 리포트와 같다. |
| 학습 막대 | 정상 fixture에서 첫 epoch 값, 최고 epoch 값, 상승 폭이 `results.csv`와 일치한다. 기본 지표가 `UNKNOWN`이거나 정확도 값이 [0, 1] 밖이면 막대를 그리지 않고 사유를 표시한다. |
| 시작점 표기 | 리포트가 첫 epoch 값을 학습 전 성능으로 표기하지 않는다. |
| 다중 OS | CI가 Linux, macOS, Windows에서 통과하고, 각 OS와 GPU 없는 장치의 골든 리포트가 있다. |
| 장치 독립 | 같은 프로젝트를 서로 다른 분석 장치 fixture로 분석해도 장치 정보 외의 결과가 같다. |
| 보안 | v0.1 기준에 더해, 크기·깊이 제한을 넘거나 프로젝트 밖 경로를 가리키는 `evaluations.json`이 입력값 노출 없이 거부되고, 프로젝트나 현재 디렉터리 안의 실행파일이 허용 명령으로 실행되지 않는다. |
| 호환성 | 0.2.0 리포트가 0.3.0 스키마를 통과한다. |
| 커버리지 | 테스트 커버리지 80% 이상 |

### 12.4 v0.4

| 범주 | 기준 |
|---|---|
| 포화 막대 | 알려진 $a$, $b$, $A_\infty$로 만든 실험에서 $A(D_{now})$, $A(D^*)$와 정확도 차이가 해석해와 허용 오차 안에서 일치한다. $D_{now} \ge D^*$이어도 정확도 차이는 부호 그대로 표시된다(예: $D^*$ = 5,000장, $D_{now}$ = 6,000장, $A(D^*)$ = 52%, 관측 40% → +12.0%p). 관측값이 곡선 예측 구간보다 낮으면 `below_scaling_curve`가 기록된다. |
| 현재 위치 조건 | 학습 조건 해시, `split_hash`, 평가기 버전 중 하나라도 포화 실험과 다른 실행은 관측값을 표시하지 않고 사유를 기록한다. |
| 데이터 추가 효과 | 두 배 효과와 목표까지 필요한 데이터가 해석해와 일치하고, 관측 범위를 넘으면 `> N`으로 표시한다. |
| 측정 D* | 반복 2회 이상인 두 규모의 두 배 향상 구간이 $\epsilon$보다 크면 `> D_h`, 작으면 `< D_max`, $\epsilon$을 포함하거나 한 규모에 실행이 하나뿐이면 `UNKNOWN`(`undetermined_d_star`)이며, 곡선이 `unstable_fit`이어도 판정한다. |
| 목표 표현 | 목표가 $A_\infty$ 구간 하한보다 낮은 경우, 구간 안인 경우, 상한보다 높은 경우가 각각 구분되어 표시되며, 도달할 수 없다고 단정하는 표현이 없다. |
| 하락 감지 | 중간 규모에서 성능이 떨어지는 fixture는 `UNKNOWN (non_monotonic_scaling)`과 `data_scale_decline`을 반환한다. 허용 오차 안의 흔들림은 하락으로 판정하지 않는다. |
| 표기 | 리포트에 비율 표기나 포화 지점 성능을 최대 성능으로 부르는 표현이 없고, 데이터량 상태와 정확도 차이를 하나의 값이나 가득 찬 막대로 합치지 않는다. |
| 장치 독립 | 같은 실험을 서로 다른 분석 장치 fixture로 분석해도 포화 막대의 값이 같다. |
| 호환성 | 하락이 없는 기존 입력의 포화 추정 결과가 v0.2와 같다. |
| 커버리지 | 테스트 커버리지 80% 이상 |

### 12.5 v0.5

| 범주 | 기준 |
|---|---|
| 제약 판정 | 배포 장치에서 측정한 값만 제약 판정에 쓰이며, 다른 장치의 측정이나 측정 없음은 `unmeasured`로 순위에서 빠진다. 한계값과 같은 값은 통과한다. |
| 측정 정확도 순위 | 제약을 통과한 설정만 정확도 순으로 나열되고, 최선과의 차이가 지표 단위로 표시된다. `rmse`처럼 낮을수록 좋은 지표는 낮은 값이 최선이다. 최선과의 차이가 seed 범위 안인 설정이 있으면 순서가 확정되지 않았다고, `seed_sd`가 없으면 seed 노이즈를 확인하지 않았다고 표시된다. |
| 비교 조건 | 후보 중 하나라도 평가기 버전이나 `split_hash`가 다르면 측정 정확도 순위는 `UNKNOWN`과 사유를 낸다. |
| 포화 순위 | 모든 후보에 포화 추정이 있을 때만 $A(D^*)$ 순위가 나오며, 최선과 구간이 겹치는 후보가 있으면 순서가 확정되지 않았다고 표시된다. 하나라도 없으면 `UNKNOWN`과 사유를 낸다. |
| 분리 | 측정 정확도 순위와 포화 순위가 하나의 순위나 점수로 합쳐지지 않는다. |
| 표기 | 리포트에 "측정한 설정 중 최선" 외에 측정하지 않은 설정을 포함하는 표현이 없다. |
| 호환성 | `deployment`가 없는 입력의 리포트는 새 섹션 추가 외에 v0.4와 같고, 0.4.0 이하 리포트가 새 스키마를 통과한다. |
| 보안 | `scaling_runs` 경로가 프로젝트 밖을 가리키면 입력값 노출 없이 거부된다. |
| 커버리지 | 테스트 커버리지 80% 이상 |

### 12.6 실제 사례 검증

진단 규칙, 누수·비교 검사, 포화 추정을 실제 학습 실행에서 확인했다(2026-12-08, 학습 끝 하락·train 평가·클래스별 근거는 2026-12-09). 세부 결과는 [docs/validation/real-cases.md](validation/real-cases.md)에 있고, `tests/test_real_cases.py`가 그 결과를 고정한다.

| 범주 | 사례 | 결과 |
|---|---|---|
| 구현 | 공개 모델 zoo 로그 9개(Detectron2 4개, MMDetection 5개), VOC 실행 10회 | 마지막 값 9/9, `performance_degradation`·`still_improving` 18/18, `training_convergence` 10/10이 규칙 정의를 독립 구현한 결과와 같다 |
| 이후 평가와 대조 | 위 19개 계열을 평가마다 잘라 제품 판정 함수를 적용하고(독립 구현과 모든 시점에서 일치), 실제 로그의 다음 구간과 비교 | 정탐 309, 오탐 8, 누락 2(학습률 단계 직전). 항상 "계속 개선"이라고 답해도 319개 중 311개가 맞으며, 규칙은 다음 구간에서 개선이 없던 8개를 모두 놓쳤다. 따라서 이 판정만으로 학습 중단·계속을 정하지 않는다. 학습 도중의 하락은 tolerance 1%p에서 181건 모두 이후에 회복 |
| 부분 IoU 근거 | 9개 로그의 마지막 AP50·AP75를 `ap_by_iou`로 | 9개 모두 기록된 지표와 일치해 원인을 내고, 사이 임계값이 없으므로 하락 위치를 특정하지 않는다. 다른 실행의 AP50이면 원인을 내지 않는다 |
| 정체·학습 끝 하락 | VOC 200장으로 100 epoch 학습한 4회(최고 epoch 1~3) | 정체 구간 320개 시점 중 200개를 수렴으로 판정하고 120개는 epoch 간 잡음 때문에 계속 개선으로 판정했다(전체 639개 중 509개 정답). 4회 모두 최고값보다 6.4~29.0%p 낮게 끝난다 |
| train 평가·클래스별 근거 | 위 4회의 체크포인트 44개와 VOC crop 분류기(사전학습 없이 60 epoch) 7개를 train·val에서 평가한 기록 102개 | `train_val_gap`은 체크포인트마다 하나씩 판정되며, 간격이 epoch 1의 8~13%p에서 마지막 64~83%p로 커진다. 분류기는 마지막에 19.4%p. 혼동행렬 근거로 top-1 74.6%와 macro-F1 65.4%의 차이를 클래스 불균형(지원 가중 F1 74.1%)으로 설명한다 |
| 누수·비교 | VOC 부분집합에 val 중복 5장 주입 | `exact_duplicate` 5건, 제거 후 0건과 `validation_split_changed`, 평가기 버전이 다른 기준값은 `PARTIAL` |
| 포화 | VOC 10회 | 홀드아웃 오차 +0.35pp, 90% 구간 포함 ([12.2](#122-v02)와 같음) |
| 포화, yolo11s | VOC 10회 | 곡선 없음(`unstable_fit`): 가장 작은 규모의 최고값이 epoch 1에 있다. 사전학습 시작점에 가까운 값일 가능성이 크다. 측정한 D*는 > 2,004장(real-cases.md 8, 16절) |
| 포화, yolov8n | VOC 10회 | 곡선 없음(`unstable_fit`): 데이터가 두 배가 될 때의 상승폭이 줄지 않는다. 측정한 D*는 > 2,004장(real-cases.md 8, 16절) |
| 포화, seed 10개 | CUDA의 VOC 50회 | seed 하나 10개 중 3개, seed 쌍 45개 중 19개에서 추정(A∞ 54.2–66.2%). 10개 전체로는 64.6%. 보정 구간은 채택하지 않음(real-cases.md 14절) |
| seed에 따른 D* | CUDA의 VOC 50회 추가 | seed 10–19의 D* 11,751장, 0–9는 65,713장. seed 쌍 D* 2,416–43,247장. 지원 범위 안에서만 D*를 보이는 규칙은 채택하지 않음(real-cases.md 15절) |
| 측정한 두 배 향상으로 읽는 D* | african-wildlife yolo11n 50회(64–1,027장, seed 10개, CUDA) | seed 10개 4.30pp/두 배(3.85–4.76), D* > 513장. seed 쌍 45개 모두 같은 진술. 곡선의 D*를 보이던 이전 보고서는 22쌍에서 추정이 없고 3쌍에서 seed 10개 구간 아래의 점(2,943–4,059장)을 보였다. 학습 전에 기대를 고정했다(real-cases.md 16절) |
| D* < D_max | african-wildlife yolo11n, Detect head만 학습(`freeze=23`), 50회(seed 10–19) | $\epsilon$ 3pp와 2pp에서 seed 10개 `< 513`, seed 쌍 30개와 14개가 같은 진술, 반대 0. 남겨 둔 513→1,027장 향상 1.60pp(1.22–1.99). 기본 1pp에서 seed 쌍 1개가 틀린 `< 513`. 두 규모의 흩어짐만 쓰던 규칙의 값이다. 학습 전에 기대를 고정했다(real-cases.md 17절) |
| 모든 반복 규모의 흩어짐 | african-wildlife yolo11n 100회(`freeze=22` seed 10–19, `freeze=23` seed 20–29) | 틀린 진술 6건(이전 규칙 9건), 진술 수 3,739건(이전의 85.8%). 틀린 진술은 모두 $\epsilon$ 1.5pp의 `< 513`이며, 다음 두 배에서 향상이 커진 탓이다. 학습 전에 기대를 고정했다(real-cases.md 18절) |
| run 간 노이즈 | VOC와 KITTI 설정마다 seed 10개 | best mAP50-95 표준편차 0.73pp(VOC, 1,002장)와 0.36pp(KITTI). 같은 장치에서 같은 seed를 반복하면 같은 run이 나온다. VOC 설정을 CUDA에서 돌리면 0.67pp이고 평균은 0.28pp 높아 seed 노이즈 안이며, 같은 seed는 비슷한 run을 낸다(상관 0.76). seed 간 차이는 `SAME_CONDITIONS`로 보고되므로 기준값에 `seed_sd`를 적을 수 있다(real-cases.md 13절) |
| 포화, KITTI | yolo11n 10회(1,197–5,985장) | 곡선 없음(`unstable_fit`): 데이터가 두 배가 될 때마다 앞 구간만큼 올라 상한이 있는 곡선이 맞지 않는다. 학습 전에 기대를 고정했다. 측정한 D*는 > 2,394장(real-cases.md 12, 16절) |

결과에 따라 다음을 바꿨다. 포화 추정의 미수렴 실행은 최고 epoch가 마지막 epoch일 때뿐 아니라 [6.6](#66-학습-수렴-판정)의 판정이 미충족일 때도 표시한다(VOC에서 6회 → 10회). `performance_degradation`의 첫 번째 가능한 원인은 이후 평가에서 회복될 수 있는 일시적 하락이다. 최고 epoch보다 수렴 `delta` 넘게 낮게 끝난 Ultralytics 실행은 `below_best_epoch` 경고와 학습 막대의 마지막 값으로 표시한다. 전에는 최고 epoch 값만 보여 하락이 드러나지 않았다. `train_val_gap`은 같은 모델 버전·체크포인트의 val 기록과만 짝짓는다. 전에는 모든 val 기록과 짝지어, 기록 74개에서 `not_applied` 1,381건이 나왔다.

학습 중간 정점 뒤의 과적합은 미리 정한 기준을 통과한 실행 2회(한 설정의 시드 2개, 정점 epoch 36·33)로 확인했다. `below_best_epoch`는 두 실행을 모두 잡고 과적합을 첫 원인으로 낸다. 이전 `overfitting_suspected`는 정점 전(그리고 시드 1의 정점 뒤 epoch 74에 한 번) 표시되고 학습 끝에서는 사라진다. 정점 전후 구간과 마지막 구간을 비교하는 규칙을 이 실행들로 골라 정의를 고정한 뒤, 학습 전에 정한 결정 규칙으로 새 실행 6회에서 검증했다. 두 설정의 회복 사례 4건에서 오탐이 없었고, 지속 하락 4건 모두에서 마지막에 표시됐다. 그래서 정점 전(과 정점 뒤 한 번)에만 표시되고 학습 끝에서는 표시되지 않던 `overfitting_suspected`를 이 규칙으로 바꿨다(real-cases.md 7절). 한계: 수렴 규칙은 긴 정체를 수렴으로 판정할 수 있지만, 기본 `delta`에서는 정체 구간의 약 3분의 1을 계속 개선으로 판정한다. VOC 18회를 epoch마다 잘라 다음 20 epoch와 비교하면 충족 판정의 12%는 그 뒤에도 0.2%p 넘게 올랐고 미충족 판정의 48%는 오르지 않았다. 초반 최고점 실행의 충족 판정은 35%가 그 뒤에 올라, 그 경우 판정이 무엇을 뜻하는지 덧붙이도록 바꾸고 새 실행 6회에서 확인했다(real-cases.md 9절). 그래서 정체와 느린 개선을 구분한다는 근거는 없다. `overfitting_suspected`는 train split 정확도가 아니라 loss를 읽는다. 표시한 지속 하락 10건 중 train 정확도가 계속 오른 것은 4건뿐이고, 최고 epoch가 처음 `window` 안이면 표시하지 않는다. VOC에서만 확인했다. yolo11s 실행 4회(학습 전에 기대를 고정)에서도 지속 하락 4건 모두 학습 끝에 표시됐고, yolo11s의 회복 사례 1건에서 오탐이 없었다. 큰 모델의 오탐 근거는 이 1건뿐이다. 회복 사례를 찾으려고 yolo11s를 4회 더 학습했지만 회복 사례는 나오지 않았고, 그 4회의 지속 하락은 모두 학습 끝에 표시됐다. 회귀의 `metric_relation`은 UCI Auto MPG 선형 회귀 하나로만 확인했다(가장 큰 오차 10개를 빼면 RMSE − MAE가 0.929에서 0.418로 줄고, 리포트가 이를 원인으로 설명한다). 오차 꼬리가 정규분포보다 무겁지 않은 scikit-learn diabetes 데이터에서는 최대 오차 19개나 20개를 나열하면 같은 원인이 나왔다. 정규분포 오차도 가장 큰 5분의 1을 빼면 격차가 절반이 되기 때문이다. 그래서 정규분포 오차보다 격차가 적게 남아야 원인을 내도록 바꿨고, diabetes 기록에는 원인이 나오지 않는다(real-cases.md 5절). 표본이 47개인 Engel 식비 데이터에서는 잔차가 정규성을 기각하지 않는데도(Shapiro–Wilk p 0.017) 원인이 나왔다. 정규분포 오차로 시뮬레이션하면 47개 중 10개를 나열할 때 43%가 원인을 받는다. 비교 기준이 표본 크기에 따른 퍼짐이 아니라 모집단 값이었기 때문이다. 그래서 기준을 같은 표본 수의 정규분포 오차가 남기는 격차의 하위 5%로 바꿨다. Engel은 원인이 사라지고 Auto MPG는 유지된다. 학습 전에 기대를 고정한 statsmodels 데이터 4개에서는 3개가 기대와 같았다. 이전 규칙이 원인을 냈던 꼬리가 무겁지 않은 2개에서 원인이 사라졌다. randhie는 꼬리가 무겁지만 4,038개 중 10개를 빼도 격차의 68%가 남아 원인이 나오지 않는다(소수 표본이 아니다). 이 규칙들은 나열한 개수와 순서에 따라 판정이 바뀌어, 격차를 처음 절반으로 줄이는 최소 개수 k*를 정규분포 오차와 비교하는 규칙으로 바꿨다. 미리 정한 기준으로 정규분포 모의실험(정확한 RMSE·MAE에서 오탐 최대 3.9%)과 새 statsmodels 데이터 6개(4개가 꼬리 기준과 일치, anes96은 판정 보류, ccard는 p 0.057로 불일치이며 리포트가 수준 근처임을 표시)에서 확인했다(real-cases.md 5절). COCO 검사는 공식 val2017 주석에서 이미지 40장과 그 주석을 그대로 추려 확인했다. 집계가 독립 계산과 같고, 이미지 하나를 지우면 `missing_image_file`, `image_id` 하나를 바꾸면 `orphan_annotation`이 잡힌다. 전체 val 주석(이미지 5,000장)은 이미지 파일 없이 1.0초, 메모리 193 MiB였다. 공식 train 주석(470 MB, 이미지 118,287장)을 val과 함께 넣으면 14.6초, 메모리 2.8 GB였고, 높이가 0인 train 박스 2개(annotation 918, 2206849)를 `invalid_box`로 잡았다. 나머지 집계는 독립 계산과 같다. val의 범주 하나를 바꾸면 `category_mismatch`, 한 클래스의 val 주석을 지우면 `class_absent`가 잡힌다. 손대지 않아도 v1 범주 1,203개 중 168개가 train에만 있는 LVIS는 train 파일이 512 MiB를 넘고 v1 이미지에 `file_name`이 없어 거절된다(real-cases.md 6절). val 이미지 5,000장을 넣으면 파일 캐시에서 리포트 전체가 1.6–1.9초, 메모리 200 MB였고, val 이미지 20장을 train split에 복사하면 `exact_duplicate` 20이 잡혀 모든 파일의 독립 sha256 계산과 같았다. 1바이트만 다른 복사본은 잡지 않는다. 공식 train과 val 이미지 전체에서 리포트는 독립 sha256 계산과 같았다. 두 split 사이에 바이트가 같은 쌍이 없었고, 그 사이에 심은 복사본 20개를 찾았다. 콜드 디스크 시간은 확인하지 못했다. 포화 추정의 홀드아웃은 데이터셋 하나와 모델 하나(VOC, yolo11n)에서만 확인했다. yolo11s로 같은 실행을 하면 가장 작은 규모(1,002장)의 최고값이 epoch 1에 나와(사전학습 시작점에 가까운 값일 가능성이 크다) 곡선이 맞지 않고, 추정이 나오지 않는다(`unstable_fit`, real-cases.md 8절). KITTI에서 yolo11n으로 학습해도 데이터가 두 배가 될 때의 상승폭이 줄지 않아 추정이 나오지 않는다(`unstable_fit`, real-cases.md 12절). VOC 파일에서 yolov8n도 마찬가지다(`unstable_fit`, 두 배마다 2.20pp, 2.55pp). 리포트가 보여 주지 않는 seed 0의 최대 규모 제외 적합은 폭 0.25pp인 구간으로 그 규모를 0.44pp 빗나간다(real-cases.md 8절).

### 12.7 설치부터 리포트까지

사용자 프로젝트 없이 설치한 그대로 실행되는지 확인한다. 세부 절차와 기록은 [docs/validation/install.md](validation/install.md)에 있다.

- 플러그인에 실행 가능한 예제 6개가 포함된다: 실제 로그로 만든 `ultralytics`, `detectron2`, `mmdetection`과 `evaluations.json`만 있는 `classification`, `regression`, `deployment`.
- `scripts/check_install.py`는 설치된 스킬(또는 저장소의 스킬)로 각 예제의 복사본을 SKILL.md와 같은 명령으로 검사하고, 종료 코드 0, 스키마에 맞는 리포트, 예상 프레임워크, 로그 예제의 `box_map50_95` 측정, 평가 기록, 파일 무변경을 요구한다.
- CI의 `install` 작업은 Linux·macOS·Windows와 Python 3.10·3.13에서 `scripts/requirements.txt`만 설치하고, 플러그인 캐시와 같은 배치의 복사본으로 이 검사를 실행한다.
- 마켓플레이스에서 설치한 v0.10.0을 macOS(Apple M3)의 빈 설정 디렉터리와 새 가상 환경에서 확인했다(2026-12-08). GPU 지표는 NVIDIA GPU가 없어 이유와 함께 `UNKNOWN`이다.

- 실제 NVIDIA 장치(Ubuntu 22.04, RTX 5060 Ti, 2026-12-08)에서 유휴와 학습 부하 모두 장치 정보, `gpu_memory_used`, `gpu_compute_activity`가 같은 시점의 `nvidia-smi` 값과 맞았다.

이 확인에서 `nvidia-smi`가 응답하는 호스트에서만 나타나는 결함을 찾았다. `--gpu-interval 0`은 허용되지만 스키마가 0보다 큰 간격만 받아 리포트가 스키마 검증에 실패했다(종료 코드 3). 이제 스키마는 간격 0을 받는다. 수정 뒤 같은 호스트에서 `check_install.py`가 예제 6개 모두 통과했다. 한계: Windows의 NVIDIA 장치는 확인하지 않았다.

---

## 13. 미결정 사항

| 항목 | 상태 |
|---|---|
| 기본 정확도 지표 | **결정**: `box_map50_95` (보조 `box_map50`) |
| 수렴 판정 기본값(`window`, `delta`)의 실측 기반 조정 | 미결정 |
| `inspector.yaml` 스키마 상세 | **결정**: [`schemas/inspector-config.schema.json`](../skills/performance-is-errthing/assets/schemas/inspector-config.schema.json) |
| 최소 Python 버전 및 의존성 | **결정**: Python ≥ 3.10. 필수 PyYAML, jsonschema ≥ 4.18. v0.2 포화 추정은 표준 라이브러리만 사용 (NumPy, SciPy 불필요) |
| 라이선스 | **결정**: MIT |
| 비용 지표(요청·샘플당 비용과 산정 조건) | 미결정. v0.3 범위 밖 |
| 텍스트 생성·외부 API 모델 지원 | 미결정. v0.3 범위 밖 |
| 범용 평가 입력의 형식 | **결정**: JSON (`evaluations.json`). 프레임워크가 내보내는 결과와 맞추고 YAML 별칭 처리를 피한다 |
| 범용 평가 입력의 사용자 정의 지표 ID | **결정**: `custom.` 접두사, 정의 필드 전체 필수 ([10.4](#104-지표-정의와-단위)) |
| 막대 표기 | **결정**: 포화 막대는 0–100% 축에 관측값을 채우고, $A(D^*)$와 $A_\infty$는 표식으로 표시한다. 데이터량 상태와 정확도 차이는 따로 표시한다 ([9.3](#93-포화-막대-v04)) |
| `decline_tolerance` 기본값의 실측 기반 조정 | 미결정. v0.4는 0.005 |
| 환경 최선 순위 기준 | **결정**: 측정 정확도 순위를 기본으로, 모든 후보에 포화 추정이 있을 때만 포화 지점 성능 순위를 따로 표시한다. 둘을 섞지 않는다 ([9.9.3](#993-순위)) |
| 환경 최선 입력 위치 | **결정**: `evaluations.json`의 `deployment` 섹션. 설정의 정확도와 배포 장치 측정값은 평가 기록으로 기재한다 ([9.9.1](#991-입력)) |
| HTML 리포트 | 미결정. JSON 리포트의 `progress` 섹션으로 이후에 추가할 수 있다 |

---

## 14. 참고 문헌

- Ultralytics. *YOLO Performance Metrics*. https://docs.ultralytics.com/guides/yolo-performance-metrics/
- NVIDIA. *nvidia-smi Documentation*. https://docs.nvidia.com/deploy/nvidia-smi/index.html
- Mahmood, R. et al. *How Much More Data Do I Need? Estimating Requirements for Downstream Tasks*. CVPR 2022.
- Anthropic. *Claude Code — Agent Skills*. https://code.claude.com/docs/en/skills
- Bradner, S. *RFC 2119: Key words for use in RFCs to Indicate Requirement Levels*. https://www.rfc-editor.org/rfc/rfc2119
- Detectron2. *COCOEvaluator* (AP를 0–100으로 보고). https://github.com/facebookresearch/detectron2/blob/main/detectron2/evaluation/coco_evaluation.py
- MMDetection. *CocoMetric* (지표를 0–1로 보고). https://github.com/open-mmlab/mmdetection/blob/main/mmdet/evaluation/metrics/coco_metric.py
- Detectron2. *Lazy Configs*. https://detectron2.readthedocs.io/en/latest/tutorials/lazyconfigs.html
- MMEngine. *Config*. https://mmengine.readthedocs.io/en/latest/advanced_tutorials/config.html
- Nakkiran, P. et al. *Deep Double Descent: Where Bigger Models and More Data Hurt*. ICLR 2020. https://arxiv.org/abs/1912.02292
