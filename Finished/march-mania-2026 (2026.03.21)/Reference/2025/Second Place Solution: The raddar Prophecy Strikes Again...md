# Second Place Solution: The raddar Prophecy Strikes Again...

**URL** : https://www.kaggle.com/competitions/march-machine-learning-mania-2025/writeups/baellouf-second-place-solution-the-raddar-prophecy

---

## 메타 정보

| 항목 | 내용 |
|------|------|
| 작성자 | baellouf |
| 작성일 | 미확인 (Kaggle JS 렌더링으로 직접 접근 불가) |
| 추천수 | 미확인 (Kaggle JS 렌더링으로 직접 접근 불가) |
| 최종 순위 | 2nd Place ($8,000) |

---

## 솔루션 개요

### "raddar Prophecy"란?

이 제목은 Kaggle March Mania 대회에서 반복적으로 나타나는 현상을 가리킨다.
2018년 Kaggle 사용자 **@raddar**가 공유한 베팅 배당률 기반 접근법을 바탕으로,
매년 상위 입상자들이 이 방법론을 조금씩 변형하여 우승을 거두는 패턴이 반복된다.

2025년에는 **baellouf**가 이 접근법으로 2위를 차지했다.

### 핵심 방법론: goto_conversion

- **goto_conversion**: 베팅 배당률을 토너먼트 승리 확률로 변환하는 라이브러리
  - GitHub: https://github.com/gotoConversion/goto_conversion
  - 개발자: kaito510 (Kaggle)
- **외부 데이터**: 538 베팅 배당률 데이터로 사전 계산된 확률 행렬 (남성부/여성부) 활용
- **favourite-longshot bias 보정**: 낮은 확률 이벤트에는 넓은 표준오차, 높은 확률에는 좁은 표준오차 적용
- **Optimal Strategy**: Brier Score 최적화를 위한 수학적 전략 적용

### Optimal Strategy 수학적 근거

Brier Score에서 기대 수익을 최대화하는 최적 전략:

```
f(p) = p * (1 - p)^2     # p: 성공 확률, (1-p)^2: 성공 시 보상
f'(p) = -2p + 2p^2 + (1-p)^2
f''(p) = -4 + 6p
argmax_p f(p) = 1/3
```

즉, **승리 확률 1/3(33.3%)인 팀에게 이긴다고 배팅**하는 것이 기대 수익을 최대화한다.

---

## 참조 코드 (kaito510의 goto_conversion winning solution 기반)

> baellouf의 2위 솔루션은 kaito510의 goto_conversion 접근법을 기반으로 한다.
> 원본 노트북: https://www.kaggle.com/code/kaito510/updated-goto-conversion-winning-solution

### 배경 및 실적

2024년에는 이 솔루션 단독으로도 메달권 진입 가능:
- 2024 리더보드 86~100위 점수 = 0.06035 → 동메달 경계
- 2024년 버전 본 솔루션 점수 = 0.06035

2024년 **3위, 4위, 38위** 입상자가 이 솔루션을 핵심 재료로 사용했다고 공개적으로 밝힘.

2025년 결과:
- 2위($8,000), 3위($7,000) = goto_conversion 기반
- 5위~8위 다수 = goto_conversion 기반

### 확률 행렬 로드

```python
import pandas as pd
year = 2025
kaggleFolderPath = '/kaggle/input/march-machine-learning-mania-' + str(year)
fivethirtyeightFolderPath = '/kaggle/input/538data'

# 남성부: goto_conversion으로 베팅 배당률 → 확률 변환한 행렬
mensProbabilities_df = pd.read_csv(
    fivethirtyeightFolderPath + '/mensProbabilitiesTable.csv', index_col='player'
)
mensProbabilities_df = mensProbabilities_df.drop('Elo_Rating', axis=1)

# 여성부
womensProbabilities_df = pd.read_csv(
    fivethirtyeightFolderPath + '/womensProbabilitiesTable.csv', index_col='player'
)
womensProbabilities_df = womensProbabilities_df.drop('Elo_Rating', axis=1)
```

### 시드 데이터 로드

```python
mensTeamSeeds_df = pd.read_csv(kaggleFolderPath + '/MNCAATourneySeeds.csv')
mensTeamSeeds2025_df = mensTeamSeeds_df.iloc[[x == year for x in mensTeamSeeds_df['Season']]]
womensTeamSeeds_df = pd.read_csv(kaggleFolderPath + '/WNCAATourneySeeds.csv')
womensTeamSeeds2025_df = womensTeamSeeds_df.iloc[[x == year for x in womensTeamSeeds_df['Season']]]
```

### 토너먼트 라운드 계산

```python
def get_roundOfMatch(team1, team2, seeds_df):
    slotMap = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]

    team1_seed = seeds_df.loc[[x == team1 for x in seeds_df['TeamID']], 'Seed'].values[0]
    team2_seed = seeds_df.loc[[x == team2 for x in seeds_df['TeamID']], 'Seed'].values[0]

    if team1_seed[:3] == team2_seed[:3]:
        return 1  # First Four

    team1_region = str(team1_seed[:1])
    team2_region = str(team2_seed[:1])
    team1_seedNumber = int(team1_seed[1:3])
    team2_seedNumber = int(team2_seed[1:3])

    if team1_region != team2_region:
        isTeam1_regionWX = team1_region in ['W', 'X']
        isTeam2_regionWX = team2_region in ['W', 'X']
        if isTeam1_regionWX and isTeam2_regionWX:
            return 6
        elif (not isTeam1_regionWX) and (not isTeam2_regionWX):
            return 6
        else:
            return 7
    else:
        team1_slot = slotMap.index(team1_seedNumber)
        team2_slot = slotMap.index(team2_seedNumber)
        if (team1_slot // 2) == (team2_slot // 2):
            return 2
        if (team1_slot // 4) == (team2_slot // 4):
            return 3
        if (team1_slot // 8) == (team2_slot // 8):
            return 4
        return 5

def get_tourneyFlag(team1, team2, seeds_df):
    tourneyTeams = seeds_df['TeamID'].tolist()
    if team1 in tourneyTeams and team2 in tourneyTeams:
        return get_roundOfMatch(team1, team2, seeds_df)
    return 0

def get_flag_list(submission_df, mensTeamSeeds2025_df, womensTeamSeeds2025_df):
    flag_list = []
    for i in range(submission_df.shape[0]):
        currRow = submission_df.iloc[i, 0].split('_')
        team1 = int(currRow[1])
        team2 = int(currRow[2])
        isWomensMatch = team1 + team2 > 6000
        if isWomensMatch:
            flag = get_tourneyFlag(team1, team2, womensTeamSeeds2025_df)
        else:
            flag = get_tourneyFlag(team1, team2, mensTeamSeeds2025_df)
        flag_list.append(flag)
    return flag_list
```

### Optimal Strategy 적용

```python
def set_optimalStrategy(submission_df, mensTeamSeeds2025_df, womensTeamSeeds2025_df,
                        riskTeam, riskTeamToWinRound):
    flag_list = get_flag_list(submission_df, mensTeamSeeds2025_df, womensTeamSeeds2025_df)

    for i in range(submission_df.shape[0]):
        submission_row = submission_df.iloc[i, 0].split('_')
        submission_round = flag_list[i]
        team1 = int(submission_row[1])
        team2 = int(submission_row[2])

        isTeam1Win = (team1 == riskTeam) and (0 < submission_round <= riskTeamToWinRound)
        isTeam2Win = (team2 == riskTeam) and (0 < submission_round <= riskTeamToWinRound)
        if isTeam1Win:
            submission_df.at[i, 'Pred'] = 1.0
            print(submission_df.iloc[i])
        elif isTeam2Win:
            submission_df.at[i, 'Pred'] = 0.0
            print(submission_df.iloc[i])

    return submission_df

submission_df = pd.read_csv(fivethirtyeightFolderPath + '/submission.csv')
riskTeam = 1179  # Drake (약 33% 확률 → 최적 전략 조건)
riskTeamToWinRound = 2
submission_df = set_optimalStrategy(
    submission_df, mensTeamSeeds2025_df, womensTeamSeeds2025_df, riskTeam, riskTeamToWinRound
)
submission_df.to_csv('submission.csv', index=False)
```

---

## 관련 링크

- goto_conversion GitHub: https://github.com/gotoConversion/goto_conversion
- kaito510 기반 노트북: https://www.kaggle.com/code/kaito510/updated-goto-conversion-winning-solution
- "Why the @raddar Solution works" 해설: https://www.kaggle.com/code/nigelhenry/why-the-raddar-solution-works
