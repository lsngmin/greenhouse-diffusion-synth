# 시설원예 환경 예측을 위한 확산 모델 기반 합성 시계열의 실제 데이터 대체 가능성 평가

[English](README.md) | 한국어

논문의 실험, 표, 그림을 재현하기 위한 코드와 결과 파일입니다.

> 정이나, 손수락, 이승민, "시설원예 환경 예측을 위한 확산 모델 기반 합성 시계열의 실제 데이터 대체 가능성 평가", 한국정보전자통신기술학회 논문지, 2026 (게재 승인 2026-11-27).
>
> Evaluating the Potential of Diffusion-Generated Synthetic Time Series to Substitute Real Data for Greenhouse Climate Forecasting

## 요약

가동 초기 온실은 환경 예측 모델을 학습할 실측 자료가 부족합니다. 이 연구는 토마토 온실의 실내온도 예측에서 합성 시계열이 실측 자료를 대신할 수 있는지, 추가했을 때 도움이 되는지를 평가합니다. 확산 모델(Diffusion-TS)로 외부 변수의 실측값을 조건으로 실내온도를 생성하고, 이 자료로 학습한 PatchTST와 GRU를 같은 학습량에서 실측 자료로 학습한 경우와 비교했습니다.

2주 조건에서 조건부 합성 온도로 학습하면 MAE가 실측 대비 PatchTST 0.09℃, GRU 0.13℃ 높았고, 겨울 전체 조건에서는 각각 0.09℃, 0.06℃ 낮았습니다. 합성 자료를 추가한 효과는 실측 자료를 복제한 경우와 비교해 겨울 전체 조건에서만 소폭 나타났습니다. 따라서 2주간의 관측만으로도 가동 초기 온실의 대체 학습 자료를 만들 수 있을 것으로 보입니다.

## 구성

| 경로 | 내용 |
|---|---|
| `src/` | 전처리(`preprocess.py`), Diffusion-TS용 데이터셋(`gh_dataset.py`), 예측 모델 학습과 평가(`forecast.py`) |
| `configs/` | 온실별 전처리 설정과 데이터 분할, Diffusion-TS 설정 |
| `scripts/` | 단계별 실행 스크립트(`01`부터 `06`)와 생성, 평가, 표, 그림 스크립트 |
| `data/processed*/` | 전처리된 24시간 구간(모든 실험의 입력). 출처와 형식은 [data/README.md](data/README.md) |
| `results/synth/` | 논문 실험에 사용한 합성 데이터 |
| `results/forecast/`, `results/fidelity/` | 논문 실험의 시드별 결과 원본 |
| `results/tables.md` | 결과 파일에서 다시 만든 표 |
| `envs/` | 실험에 사용한 두 conda 환경의 패키지 목록 |

## 표와 그림 대응

| 논문 | 만드는 방법 | 사용하는 파일 |
|---|---|---|
| 표 1 (데이터 분할) | `make_tables.py` | `configs/nutricontrol*.json`, `results/forecast/*.json` |
| 표 2 (입출력 변수) | `make_tables.py` (수치 없는 설명용 표) | `scripts/gen_synth.py`, `src/forecast.py` |
| 표 3 (학습 설정) | `make_tables.py` (갱신 횟수) | `results/forecast/exp_val_curve.json`, `src/forecast.py` |
| 표 4 (학습 데이터별 MAE) | `make_tables.py` | `exp_steps.json`, `exp_final_patchtst.json`, `exp_final_gru.json` |
| 표 5 (다른 온실, 계절, 변수) | `make_tables.py` | `exp_final_sites.json` |
| 표 6 (통계적 유사성) | `make_tables.py` | `results/fidelity/exp.json` |
| 그림 1 (실험 절차) | 일러스트 (논문 참조) | 없음 |
| 그림 2 (대체 변화율) | `plot_fig2_substitution.py` | 표 4의 값 |
| 그림 3 (추가 효과) | `plot_fig3_addition.py` | 표 4의 값 |
| 그림 4 (자기상관, 온도차) | `plot_fig4_fidelity.py` | `data/processed/`, `results/synth/` |

## 빠른 확인 (학습 없이 표와 그림만)

GPU 없이 수 초 안에 끝납니다.

```bash
pip install -r requirements.txt
bash scripts/06_tables_figures.sh
```

표는 `results/rerun/tables.md`, 그림은 `results/rerun/figs/`에 만들어집니다. 표는 `results/tables.md`와 같아야 합니다. 논문에 실린 그림 파일은 저장소에 넣지 않았고, 그림 2, 3, 4는 위 스크립트로 다시 그릴 수 있습니다. 그림 2와 4는 실험 환경에서 논문 그림과 바이트 단위로 같게 나오며, 그림 3은 논문용을 Windows 글꼴(맑은 고딕)로 그렸기 때문에 Linux에서는 글꼴만 다르게 나옵니다.

## 전체 재현

### 환경

| 환경 | 용도 | 설치 |
|---|---|---|
| `gh-diff` (Python 3.11, torch 2.6.0 + cu124) | Diffusion-TS, 예측, 유사성 평가, 표와 그림 | `requirements.txt` |
| `dgan` (Python 3.10) | DoppelGANger | `requirements-dgan.txt` |

Diffusion-TS는 공식 구현을 수정 없이 사용했습니다.

```bash
git clone https://github.com/Y-debug-sys/Diffusion-TS third_party/Diffusion-TS
git -C third_party/Diffusion-TS checkout 566307e6cf2d8095e58de4c6e3a6ae965b69b5b5
```

다른 위치에 받았다면 `DTS=/path/to/Diffusion-TS`로 지정합니다.

### 실행 순서

모든 스크립트는 저장소 루트에서 실행하며, 결과는 `results/rerun/`에 따로 저장되어 포함된 결과 파일을 덮어쓰지 않습니다. `GPU=1`처럼 사용할 GPU를 지정할 수 있습니다.

| 단계 | 명령 | 환경 | 설명 |
|---|---|---|---|
| 1 | `bash scripts/01_preprocess.sh` | gh-diff | 원본 CSV에서 24시간 구간 생성. 결과물이 `data/processed*/`에 포함되어 있어 생략 가능 |
| 2 | `bash scripts/02_generate_diffusion.sh` | gh-diff | Diffusion-TS 학습, 무조건부와 조건부 합성 데이터 생성 |
| 3 | `bash scripts/03_generate_gan.sh` | dgan | DoppelGANger 학습과 합성 데이터 생성 |
| 4 | `bash scripts/04_forecast.sh` | gh-diff | 표 3, 4, 5의 예측 실험 82건(각 5시드) |
| 5 | `bash scripts/05_fidelity.sh` | gh-diff | 표 6의 유사성 지표와 판별 점수 |
| 6 | `RES=results/rerun bash scripts/06_tables_figures.sh` | gh-diff | 다시 돌린 결과로 표와 그림 생성 |

4단계와 5단계는 기본으로 포함된 합성 데이터(`results/synth/`)를 사용합니다. 2, 3단계에서 새로 만든 합성 데이터로 돌리려면 `SYNTH_DIR=results/rerun/synth`를 붙입니다. `04_forecast.sh`의 각 줄은 결과 파일에 기록된 실행 인자에서 그대로 만든 것입니다.

## 실험 설정 요약

- **데이터**: NUTRICONTROL, 15분 간격. 주 실험은 Cartagena 토마토 온실 3개 구획의 겨울 자료이며 2024-11-01부터 2025-02-14까지로 학습하고 2025-11-01부터 2026-02-16까지로 평가합니다. 2주 조건은 학습 기간의 앞 14일만 사용합니다(`--max_days 14`).
- **변수**: 실내온도, 외부온도, 외부습도, 일사량, 환기 설정온도. Navarra와 Álava는 실내습도를 추가하고, Álava는 환기 설정온도 대신 난방 배관 온도를 사용합니다.
- **생성**: Diffusion-TS 10,000회 갱신(겨울 전체는 2,000회마다 저장한 모델 중 검증으로 10,000회 선택), 확산 500단계. 조건부 생성은 외부 변수를 실측값으로 고정하고 결측 보간 방식으로 실내온도(해당 실험에서는 실내습도 포함)를 생성합니다. DoppelGANger는 200에폭 단위 검증으로 1,000에폭을 선택했고 2주 조건에도 같은 값을 썼습니다.
- **예측**: 입력 18시간(72스텝), 출력 6시간(24스텝), PatchTST와 GRU, MSE 손실, Adam, 학습률 0.001(코사인 감쇠), 배치 64, 시드 5개. 평가지표는 6시간 구간 전체의 MAE입니다.
- **학습량 통제**: 경사 갱신 횟수를 검증 데이터로 정해(2주 760회, 겨울 전체 PatchTST 3,040회, GRU 6,080회) 같은 기간의 모든 구성에 동일하게 적용했습니다. `forecast.py`는 `--steps`를 배치 수로 나눈 에폭 수로 환산합니다. 표 5의 추가 조건은 PatchTST에 같은 횟수(2주 760회, 전체 3,040회)를 적용했습니다.
- **유사성**: 판별 점수는 2층 GRU 분류기의 |정확도 − 0.5|를 3개 시드로 평균한 값입니다.

## 재현 시 참고

- **표준편차**: 논문의 ±값은 5개 시드의 표본 표준편차(n−1)입니다.
- **변화율**: 논문 본문과 그림 2, 3의 변화율은 소수 둘째 자리로 반올림한 표 4의 값으로 계산했습니다. `make_tables.py`는 반올림 전 평균으로 계산하므로 일부 칸이 1%p 다릅니다(예: 조건부 확산 GRU 2주 +5.5%와 +5.6%).
- **표 6의 GAN 판별 점수**: 논문에는 0.191로 실려 있고, 결과 파일(`results/fidelity/exp.json`)의 값은 0.091입니다(시드별 0.004, 0.266, 0.005).
- **난수**: 합성 데이터 생성과 예측 모델 학습은 GPU와 라이브러리 버전에 따라 수치가 조금 달라질 수 있습니다. 논문의 수치는 포함된 합성 데이터와 결과 파일에서 그대로 재현됩니다.

## 데이터와 코드 출처

- 데이터: Carlavilla-Lázaro 외, "A Multi-Site Greenhouse Climate and Control Dataset from Commercial Facilities in Spain (2021–2026)", Data in Brief, 2026. CC BY 4.0. https://doi.org/10.5281/zenodo.21037153
- Diffusion-TS: Yuan and Qiao, ICLR 2024. https://github.com/Y-debug-sys/Diffusion-TS
- DoppelGANger: Lin 외, IMC 2020. gretel-synthetics 구현 사용.
- PatchTST: Nie 외, ICLR 2023. `src/forecast.py`에 간소화한 구현 포함.

## 사사

This research was supported by the ANCHOR program through the Gangwon ANCHOR Center, funded by the Ministry of Education and the Gangwon State, Republic of Korea (2026-ANCHOR-10-001).

## 라이선스

- 코드(`src/`, `scripts/`, `configs/`): MIT License (`LICENSE`)
- 데이터와 결과(`data/`, `results/`): CC BY 4.0 (`LICENSE-DATA`). `data/`는 NUTRICONTROL 데이터셋(CC BY 4.0, DOI 10.5281/zenodo.21037153)을 가공한 것입니다.
