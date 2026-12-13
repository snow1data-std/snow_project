# 2팀 폭설 수치 데이터 실행 안내

## 0. 팀별 특이사항

### 2팀 폭설

- **파일:** `snow_dataset_daily.parquet`를 아래 1번의 폭설 폴더에 넣으세요.
- **입력:** 기온·습도·해면기압과 하루 최대 적설심을 사용합니다. 2025년 12월 31일의 24시간 신적설 빈칸은 그대로 두세요.
- **피해 기록:** 고속도로 사고에 재난번호가 없어도 피해는 그대로 셉니다. 눈이 쌓이지 않은 날에 피해가 기록돼 있어도, 피해 날짜를 바꾸지 마세요.
#### 제출한 데이터에서 달라진 점

제출한 Parquet을 그대로 넣으세요. 실행할 때만 `snow_depth_max`를 최대 적설심(`snow_depth`)으로, `disaster_id`를 재난번호(`event_id`)로, `damage_amount`를 물적 피해액(`property_damage_krw`)으로 읽습니다. 고속도로 사고 등 재난번호가 빈 행은 번호만 미확인으로 읽고, 제출한 피해 값과 기록 날짜는 유지합니다. 빈 번호끼리는 같은 사건으로 묶지 않습니다.

원본 파일은 실행 중에 수정하지 않습니다. 두 피해 라벨은 제출값을 그대로 읽고, 학습 정답에는 `damage_occurrence`를 사용합니다.

## 1. 기본 경로에 파일 배치하기

ZIP을 풀면 생기는 `exp_protocols/`와 `dsds_data_up/`을 **같은 상위 폴더에 나란히** 둡니다. 데이터는 `exp_protocols/` 안에 넣지 않습니다. 아래는 두 폴더의 공통 상위 폴더에서 본 경로입니다. 전체 자료와 부분 표본 중 실행할 쪽만 준비하면 됩니다.

### 폴더 구조 한눈에 보기

`exp_protocols/`와 `dsds_data_up/`을 같은 상위 폴더에 두고, 명령은 `exp_protocols/`에서 실행하세요.

~~~text
<상위 폴더>/
├── exp_protocols/                         ← 여기서 명령 실행
│   ├── README.md
│   ├── pipeline.py
│   ├── run_experiment.py
│   ├── configs/
│   │   ├── heavy_snow.yaml
│   │   └── full/heavy_snow.yaml
│   └── data/
│       ├── image/heavy_snow.parquet            ← 해당 재난의 위성 예제
│       └── numeric_results/               ← 수치 결과 출력 위치
└── dsds_data_up/                          ← 별도로 준비
    ├── team2/snow_dataset_daily.parquet                          ← 전체 자료
    └── exp_nasa_encoder/data/team2_heavy_snow.parquet         ← 부분 표본
~~~

전체 데이터와 부분 표본은 실행할 쪽만 준비하면 됩니다. 위성 예제는 위의 `data/image/`에 있습니다.

| 팀 | 전체 제출본을 놓을 곳 | 부분 표본을 놓을 곳 |
|---|---|---|
| 2팀 폭설 | `dsds_data_up/team2/snow_dataset_daily.parquet` | `dsds_data_up/exp_nasa_encoder/data/team2_heavy_snow.parquet` |

- 폴더가 없으면 직접 만드세요. ZIP에는 수치 제출본과 부분 표본이 들어 있지 않습니다. 부분 표본 실행에는 배포자가 제공한 Parquet을 사용하세요.
- 공통 입력은 일평균 기온, 상대습도, 해면기압입니다. 3팀은 `pressure_sea`를 사용합니다. 폭우는 강우량, 폭설은 적설심을 기본 입력에 더합니다. 그 외 검토한 기상 변수는 자기 팀 설정의 `features`에 추가할 수 있습니다.
- 피해 Flag와 피해 여부를 유지합니다. 모델 타깃은 최초 피해 기록일인 `damage_occurrence`입니다. 2팀의 빈 공식 재난번호는 읽을 때 결측으로 처리됩니다.

## 최신 버전에서 먼저 확인할 사항

- 이 버전은 모든 실행에서 `--output`을 지정합니다. 수치 결과를 위성팀에 넘길 때는 `--output data/numeric_results/<재난>/<실행ID>`를 사용하세요. 그 안의 `tabular/`에 결과가 저장됩니다.
- `--no-image`는 위성 열을 모델 입력에서 뺍니다. YAML에 `image:`가 있으면 동일 평가창 비교를 위해 위성 표를 읽고 행정동·날짜가 결합되는지 검사합니다. 결합 0건이면 검증 단계에서도 실행이 중단됩니다.
- 위성 파일을 아직 받지 않았다면 **해당 YAML을 같은 폴더에 복사**한 후 그 복사본에서 `image:` 줄을 제거하세요. 위성 파일이 준비되면 정식 비교에는 같은 위성 표를 지정한 설정으로 수치 기준선을 다시 실행하세요.

## 2. 설치하고 먼저 검증하기

Python 3.11 이상이 설치된 상태에서 `exp_protocols/`로 이동합니다. 가상 환경을 만들어 활성화한 뒤 의존성을 설치하세요. Windows PowerShell에서는 `py -3 -m venv .venv`로 만들고 이후 명령의 `python` 대신 `.\.venv\Scripts\python.exe`를 사용할 수 있습니다.

```bash
cd exp_protocols
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pipeline.py --config configs/full/heavy_snow.yaml --output outputs/snow_check_01 --validate-only --no-image
```

부분 표본은 `configs/full/` 대신 `configs/`를 사용합니다. 출력의 `validation/validation_report.md`에서 PASS를 확인하세요. 다시 실행할 때는 출력 이름을 바꾸세요.

## 3. 모델과 평가 방식 고르기

| 모델 | 옵션 | 입력과 결과 |
|---|---|---|
| Logistic Regression | `--model logistic` | 일별 기상 인코더 벡터를 창 단위로 요약하거나 펼쳐 선형 분류합니다. |
| Random Forest | `--model forest` | 같은 표형 벡터로 여러 결정나무의 예측을 합칩니다. |
| XGBoost | `--model xgboost` | 같은 표형 벡터로 앞선 나무의 오차를 보완합니다. |
| PyTorch 1D CNN | `--model cnn` | 일별 벡터를 날짜 순서대로 받아 시간 방향의 패턴을 학습합니다. |
| Dummy | `--model dummy` | 학습 구간의 클래스 비율을 사용하는 기준선입니다. |

- **`--split split11`**은 2024-12-31까지 학습하고 2025-01-01부터 평가합니다. 별도 검증 구간이 없습니다.
- **`--split pooled`**는 기본값으로 직전 12개월을 학습해 다음 1개월을 평가하고, 월별 평가 예측을 모아 채점합니다. 기본 설정은 **Rolling Window**입니다.
- 기본 입력 창 7일은 한 표본에 쓰는 관측 길이입니다. 분할의 학습·평가 기간과 별개입니다.
- 모델이나 분할 옵션을 생략하면 해당 선택지를 모두 실행합니다.

```bash
python pipeline.py --config configs/full/heavy_snow.yaml --output outputs/snow_lr_01 --no-image --model logistic --split split11 --device cpu
python pipeline.py --config configs/full/heavy_snow.yaml --output outputs/snow_cnn_01 --no-image --model cnn --split split11 --device cpu
```

CUDA 환경에서는 `python -c "import torch; print(torch.cuda.is_available())"`가 `True`인지 확인하고 `--device cuda`를 사용하세요. 결과는 `tabular/fold_metrics.csv`, `tabular/split_metadata.csv`, `tabular/predictions.parquet`에서 확인합니다. CNN과 공통 인코더 파일은 `tabular/checkpoints/`에 각각 저장됩니다. 새 학습을 실행하는 명령이며, 조교가 준 체크포인트를 불러오는 별도 명령은 이 패키지에 없습니다.


## 4. 위성팀에 전달할 수치 결과

```bash
python pipeline.py --config configs/full/heavy_snow.yaml --no-image --model logistic --split split11 --device cpu --output data/numeric_results/heavy_snow/split11_logistic_01
```

`data/numeric_results/`는 위성 입력인 `data/image/`와 나란히 둡니다. 매번 새로운 출력 이름을 지정하세요. 위성팀에는 해당 실행 폴더의 `tabular/predictions.parquet`, `tabular/split_metadata.csv`, `tabular/model_config.yaml`을 전달합니다. 두 모드를 묶어서 자동 비교하려면, 같은 위성 표를 사용하는 YAML로 `run_experiment.py`에서 두 입력 모드를 함께 실행한 뒤 `summary_image_window_paired.csv`를 확인합니다.

`run_experiment.py`를 사용할 때는 `--teams heavy_snow`를 지정하세요.
