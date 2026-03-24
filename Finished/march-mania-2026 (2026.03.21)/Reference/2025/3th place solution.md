# 3th place solution

**URL** : https://www.kaggle.com/competitions/march-machine-learning-mania-2025/writeups/w007425y-3th-place-solution

**CODE URL** : https://www.kaggle.com/code/kaito510/updated-goto-conversion-winning-solution

**CODE URL Detail** : https://www.kaggle.com/code/w007425y/ncaa2025-3th-place-solution

---

## 메타 정보

| 항목 | 내용 |
|------|------|
| 작성자 | w007425y |
| 작성일 | 2025-04-10 |
| 추천수 | 미확인 (Kaggle JS 렌더링으로 직접 접근 불가) |
| 최종 순위 | 3rd Place ($7,000) |

---

## 솔루션 개요

kaito510의 goto_conversion 솔루션을 기반으로 하며,
베팅 배당률 기반의 확률 행렬에 추가적인 팀별 리스크 전략을 적용한 솔루션이다.

### 핵심 방법론

- **기반**: kaito510의 goto_conversion winning solution
- **데이터**: 538 베팅 배당률 → goto_conversion 변환 확률 행렬 (남성부/여성부)
- **Optimal Strategy**: Brier Score 최적화 (33.3% 확률 팀에게 베팅)
- **추가 전략**: 여러 팀에 대해 서로 다른 라운드 목표를 설정하는 확장된 리스크 전략

---

## 코드 전문

### 기반 코드 출처

```
Based on：@kaito510 https://www.kaggle.com/code/kaito510/updated-goto-conversion-winning-solution
```

### 데이터 로드

```python
import pandas as pd
year = 2025
kaggleFolderPath = '/kaggle/input/march-machine-learning-mania-' + str(year)
fivethirtyeightFolderPath = '/kaggle/input/538data'
```

### 확률 행렬 로드

```python
# 남성부 확률 행렬 (goto_conversion으로 베팅 배당률 변환)
mensProbabilities_df = pd.read_csv(
    fivethirtyeightFolderPath + '/mensProbabilitiesTable.csv', index_col='player'
)
mensProbabilities_df = mensProbabilities_df.drop('Elo_Rating', axis=1)

# 여성부 확률 행렬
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

### 토너먼트 라운드 계산 함수

```python
def get_roundOfMatch(team1, team2, seeds_df):
    slotMap = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]

    team1_seed = seeds_df.loc[[x == team1 for x in seeds_df['TeamID']], 'Seed'].values[0]
    team2_seed = seeds_df.loc[[x == team2 for x in seeds_df['TeamID']], 'Seed'].values[0]

    isFirstFourMatch = team1_seed[:3] == team2_seed[:3]
    if isFirstFourMatch:
        return 1

    team1_region = str(team1_seed[:1])
    team2_region = str(team2_seed[:1])
    team1_seedNumber = int(team1_seed[1:3])
    team2_seedNumber = int(team2_seed[1:3])

    isRegionSame = team1_region == team2_region
    if not isRegionSame:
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
    isTeam1InTourney = team1 in tourneyTeams
    isTeam2InTourney = team2 in tourneyTeams
    if isTeam1InTourney and isTeam2InTourney:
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

### 확장된 Optimal Strategy (다중 팀 리스크)

kaito510 원본 대비 **여러 팀에 서로 다른 목표 라운드**를 지정하는 방식으로 확장:

```python
def set_optimalStrategy(submission_df, mensTeamSeeds2025_df, womensTeamSeeds2025_df,
                        riskTeams, riskTeamToWinRounds):
    flag_list = get_flag_list(submission_df, mensTeamSeeds2025_df, womensTeamSeeds2025_df)

    if len(riskTeams) != len(riskTeamToWinRounds):
        raise ValueError("The lengths of riskTeams and riskTeamToWinRounds must be the same")

    risk_dict = dict(zip(riskTeams, riskTeamToWinRounds))

    for i in range(submission_df.shape[0]):
        submission_row = submission_df.iloc[i, 0].split('_')
        submission_round = flag_list[i]
        team1 = int(submission_row[1])
        team2 = int(submission_row[2])

        if team1 in risk_dict:
            if (0 < submission_round) and (submission_round <= risk_dict[team1]):
                submission_df.at[i, 'Pred'] = 1.0
                print(submission_df.iloc[i])
        elif team2 in risk_dict:
            if (0 < submission_round) and (submission_round <= risk_dict[team2]):
                submission_df.at[i, 'Pred'] = 0.0
                print(submission_df.iloc[i])

    return submission_df
```

### 리스크 팀 설정 및 제출 생성

```python
submission_df = pd.read_csv('/kaggle/input/538data/submission.csv')

# 단계 1: Drake (1179) - 2라운드까지
riskTeams = [1179]
riskTeamToWinRounds = [2]
submission_df = set_optimalStrategy(
    submission_df, mensTeamSeeds2025_df, womensTeamSeeds2025_df, riskTeams, riskTeamToWinRounds
)

# 단계 2: 여러 팀 - 각 팀별 목표 라운드 설정
# 남성부
riskTeams = [1181, 1120, 1196, 1222, 3163, 3376]
riskTeamToWinRounds = [6, 5, 5, 5, 6, 6]
submission_df = set_optimalStrategy(
    submission_df, mensTeamSeeds2025_df, womensTeamSeeds2025_df, riskTeams, riskTeamToWinRounds
)
```
