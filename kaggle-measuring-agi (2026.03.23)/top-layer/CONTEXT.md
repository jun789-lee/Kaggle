# Competition Context — Measuring Progress Toward AGI

## 기본 정보
- **대회명**: Measuring Progress Toward AGI - Cognitive Abilities
- **주최**: Kaggle x Google DeepMind
- **형식**: 해커톤 (예측 모델 제출 X, 벤치마크 설계 제출)
- **마감**: 2026-04-16 (투표: 2026-05-22, 결과: 2026-06-01)
- **상금**: 그랜드 프라이즈 4개 x $25,000 + 트랙상 10개 x $10,000

## 제출물 구성
1. **Task Notebook** — `kaggle_benchmarks` SDK로 @kbench.task() 구현
2. **Benchmark** — Task들 묶은 컬렉션 (최소 5개 AI 모델로 실행 필요)
3. **Writeup** — 1,500단어 이하 에세이 (트랙 선택 필수)

## 5개 트랙
| 트랙 | 핵심 질문 |
|------|-----------|
| Learning | 모델이 새 규칙/개념을 몇 가지 예시만으로 습득해 일반화할 수 있는가? |
| Metacognition | 모델이 자신의 지식 한계와 확신도를 정확히 아는가? |
| Attention | 관련 없는 정보에 산만해지지 않고 핵심에 집중할 수 있는가? |
| Executive Functions | 다단계 계획 수립, 충동 억제, 유연한 전략 전환이 가능한가? |
| Social Cognition | 발화 의도, 타인의 믿음, 사회적 맥락을 추론할 수 있는가? |

## 평가 기준
| 기준 | 비중 |
|------|------|
| Dataset quality & task construction | 50% |
| Writeup quality | 20% |
| Discriminatory power | 15% |
| Community upvotes | 15% |

## 사용 가능 AI 모델
- Anthropic (Claude), Google (Gemini/Gemma), DeepSeek, Qwen, Z.ai
- 쿼터: $50/일, $500/월

## 핵심 SDK 패턴
```python
import kaggle_benchmarks as kbench

@kbench.task(name="태스크 이름", description="설명")
def my_task(llm, question: str, expected: str) -> bool:
    response = llm.prompt(question)
    kbench.assertions.assert_in(expected, response)

results = my_task.evaluate(llm=[kbench.llm], evaluation_data=df, n_jobs=4)
```
