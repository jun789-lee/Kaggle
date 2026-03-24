# NVIDIA Nemotron Model Reasoning Challenge — Overview

- **마감일**: 2026-06-15 23:59:00
- **평가 지표**: NVIDIA Nemotron Metric (추론 정확도 기반)
- **원본 URL**: https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/overview

---

## 대회 목표

NVIDIA Nemotron 오픈 모델을 활용해 **새로운 추론 벤치마크**에서 성능을 끌어올리는 대회.
단순한 예측이 아닌, **모델 파인튜닝(SFT / RL)** 자체가 경쟁의 핵심이다.

---

## 데이터셋

- `train.csv`: `id`, `prompt`, `answer` 컬럼 구성
- 훈련 데이터의 문제 유형 6가지:
  1. **수 체계 변환** — 숫자가 다른 진법으로 비밀리에 변환됨
  2. **중력 상수 변경** — 물리 상수가 비밀리에 다른 값으로 설정됨
  3. **방정식 변환 규칙** — 비밀 규칙이 방정식에 적용됨
  4. **텍스트 암호화** — 비밀 암호화 규칙이 텍스트에 적용됨
  5. **비트 조작** — 8비트 이진수에 비밀 비트 조작 규칙 적용
  6. **단위 변환** — 측정값에 비밀 단위 변환이 적용됨
- 테스트셋의 문제 유형이 동일한지는 미확인 (Discussion에서 질문 제기됨)

---

## 제출 형식

- 훈련된 모델 어댑터를 `submission.zip`으로 패키징해 제출
- zip 파일 내 `adapter_config.json` 필수 포함
- 최종 답변은 `\boxed{}` 형식으로 출력

---

## 기반 모델

- **Nemotron-3-Nano-30B-A3B-BF16**
  - Kaggle 모델 경로: `metric/nemotron-3-nano-30b-a3b-bf16/Transformers/default/1`

---

## 컴퓨팅 환경

- **GPU**: RTX Pro 6000 (Blackwell, 이 대회 전용)
- **인터넷**: RTX Pro 6000 사용 시 비활성화 필수 (`enable_internet: false`)
- **필수 유틸리티 스크립트**: `ryanholbrook/nvidia-utility-script`
  - torch nightly cu128, causal-conv1d, mamba-ssm 설치

---

## 접근법 요약 (SFT 기준 베이스라인)

```
모델 로드 (BF16)
  → LoRA 설정 (rank=32, target_modules="all-linear")
  → 데이터 포맷: user/assistant 채팅 템플릿 + \boxed{answer}
  → SFTTrainer 학습 (1 epoch, lr=2e-4, bf16, cosine scheduler)
  → adapter 저장 → submission.zip
```

---

## 주요 라이브러리

| 라이브러리 | 역할 |
|---|---|
| `trl.SFTTrainer` | 파인튜닝 |
| `peft.LoraConfig` | LoRA 어댑터 |
| `transformers` | 모델/토크나이저 로드 |
| `NeMo RL` | RLVR/RLHF (고급) |
| `NeMo DataDesigner` | 합성 데이터 생성 |
| `NeMo Curator` | 데이터 큐레이션 |

---

## 유용한 리소스

- Nemotron GitHub: https://github.com/NVIDIA-NeMo/Nemotron
- NeMo RL: https://github.com/NVIDIA-NeMo/RL
- HuggingFace 체크포인트: https://huggingface.co/collections/nvidia/nvidia-nemotron-v3
- NVIDIA Developer Discord: https://discord.com/invite/nvidiadeveloper
- Nemotron Reasoning Discord: https://discord.gg/kRwhDfTW
- 문의: community@nvidia.com
