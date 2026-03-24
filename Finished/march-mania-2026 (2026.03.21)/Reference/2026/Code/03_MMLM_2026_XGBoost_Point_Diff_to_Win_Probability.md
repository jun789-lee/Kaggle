# MMLM 2026 | XGBoost Point Diff to Win Probability

- **작성자**: Ramazan Turan
- **작성일**: N/A
- **추천수**: 0
- **Public Score**: N/A
- **원본 URL**: https://www.kaggle.com/code/ramazanturann/mmlm-2026-xgboost-point-diff-to-win-probability

---

```python
from sklearn.svm import NuSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, brier_score_loss
import gc
import xgboost as xgb
import statsmodels.api as sm
import tqdm
import numpy as np
import pandas as pd
import warnings
from collections import defaultdict
from scipy.special import expit

warnings.filterwarnings("ignore")
pd.set_option("display.max_column", 999)

data_dir = "/kaggle/input/march-machine-learning-mania-2026"
START_SEASON = 2003
BASE_ELO = 1000
ELO_WIDTH = 400
K_FACTOR = 100
SCALE_PARAM = 10.0
TARGET_SEASONS = [2022, 2023, 2024, 2025]
```

```python
M_regular_results = pd.read_csv(f"{data_dir}/MRegularSeasonDetailedResults.csv")
M_tourney_results = pd.read_csv(f"{data_dir}/MNCAATourneyDetailedResults.csv")
M_seeds = pd.read_csv(f"{data_dir}/MNCAATourneySeeds.csv")

W_regular_results = pd.read_csv(f"{data_dir}/WRegularSeasonDetailedResults.csv")
W_tourney_results = pd.read_csv(f"{data_dir}/WNCAATourneyDetailedResults.csv")
W_seeds = pd.read_csv(f"{data_dir}/WNCAATourneySeeds.csv")

regular_results = pd.concat([M_regular_results, W_regular_results])
tourney_results = pd.concat([M_tourney_results, W_tourney_results])
seeds = pd.concat([M_seeds, W_seeds])

regular_results = regular_results.loc[regular_results["Season"] >= START_SEASON]
tourney_results = tourney_results.loc[tourney_results["Season"] >= START_SEASON]
seeds = seeds.loc[seeds["Season"] >= START_SEASON]

wloc = {'H': 1, 'A': -1, 'N': np.nan}
regular_results['WHome'] = regular_results['WLoc'].map(lambda x: wloc[x])
tourney_results['WHome'] = tourney_results['WLoc'].map(lambda x: wloc[x])


def prepare_data(df):
    df = df[["Season", "DayNum", "LTeamID", "LScore", "WTeamID", "WScore", "NumOT", "WHome",
             "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA", "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF",
             "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA", "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF"]]

    adjot = (40 + 5 * df["NumOT"]) / 40
    adjcols = ["LScore", "WScore",
               "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA", "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF",
               "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA", "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF"]
    for col in adjcols:
        df[col] = df[col] / adjot

    dfswap = df.copy()
    df.columns = [x.replace("W", "T1_").replace("L", "T2_") for x in list(df.columns)]
    dfswap.columns = [x.replace("L", "T1_").replace("W", "T2_") for x in list(dfswap.columns)]
    output = pd.concat([df, dfswap]).reset_index(drop=True)
    output["PointDiff"] = output["T1_Score"] - output["T2_Score"]
    output["win"] = (output["PointDiff"] > 0) * 1
    output["men_women"] = (output["T1_TeamID"].apply(lambda t: str(t).startswith("1"))) * 1
    return output


regular_data = prepare_data(regular_results)
tourney_data = prepare_data(tourney_results)

seeds["seed"] = seeds["Seed"].apply(lambda x: int(x[1:3]))
seeds_T1 = seeds[["Season", "TeamID", "seed"]].copy()
seeds_T2 = seeds[["Season", "TeamID", "seed"]].copy()
seeds_T1.columns = ["Season", "T1_TeamID", "T1_seed"]
seeds_T2.columns = ["Season", "T2_TeamID", "T2_seed"]

tourney_data = tourney_data[["Season", "T1_TeamID", "T2_TeamID", "PointDiff", "win", "men_women"]]
tourney_data = pd.merge(tourney_data, seeds_T1, on=["Season", "T1_TeamID"], how="left")
tourney_data = pd.merge(tourney_data, seeds_T2, on=["Season", "T2_TeamID"], how="left")
tourney_data["Seed_diff"] = tourney_data["T2_seed"] - tourney_data["T1_seed"]
```

```python
boxcols = [
    "T1_Home", "T2_Home",
    "T1_Score", "T1_FGM", "T1_FGA", "T1_FGM3", "T1_FGA3", "T1_FTM", "T1_FTA",
    "T1_OR", "T1_DR", "T1_Ast", "T1_TO", "T1_Stl", "T1_Blk", "T1_PF",
    "T2_Score", "T2_FGM", "T2_FGA", "T2_FGM3", "T2_FGA3", "T2_FTM", "T2_FTA",
    "T2_OR", "T2_DR", "T2_Ast", "T2_TO", "T2_Stl", "T2_Blk", "T2_PF",
    "PointDiff",
]


def summarize_cols(x):
    return pd.Series({
        'WinRatio14d': x['win14days'].sum() / (1 + x['last14days'].sum()),
    })


regular_data['win14days'] = (regular_data['DayNum'] > 118) & (regular_data['T1_Score'] > regular_data['T2_Score'])
regular_data['win14days'] = regular_data['win14days'].map(int)
regular_data['last14days'] = (regular_data['DayNum'] > 118).map(int)

ss_new = regular_data.groupby(['Season', 'T1_TeamID']).apply(summarize_cols, include_groups=False).reset_index()
ss_new['season_team'] = ss_new['Season'].map(str) + '_' + ss_new['T1_TeamID'].map(str)
ratio_dict = dict(zip(ss_new['season_team'].tolist(), ss_new['WinRatio14d'].tolist()))

s = regular_data['Season'].tolist()
t1 = regular_data['T1_TeamID'].tolist()
t2 = regular_data['T2_TeamID'].tolist()
s1 = regular_data['T1_Score'].tolist()
s2 = regular_data['T2_Score'].tolist()

d = defaultdict(lambda: [1, 1])
for i in range(len(s)):
    tup = str(s[i]) + '_' + str(t1[i]) + '_' + str(t2[i])
    if s1[i] > s2[i]:
        d[tup][0] += 1
    else:
        d[tup][1] += 1

match_dict = defaultdict(lambda: 0.5)
for k, v in d.items():
    match_dict[k] = v[0] / v[1]

l1 = regular_data['T1_TeamID'].tolist()
l2 = regular_data['T2_TeamID'].tolist()
s0 = regular_data['Season'].tolist()
s1 = regular_data['T1_Score'].tolist()
s2 = regular_data['T2_Score'].tolist()
h1 = regular_data['T1_Home'].tolist()
h2 = regular_data['T2_Home'].tolist()

home_dict = defaultdict(lambda: [0, 0])
for i in range(len(l1)):
    k = str(s0[i]) + '_' + str(l1[i])
    if s1[i] > s2[i] and h1[i] == -1:
        home_dict[k][0] += 1
    elif s1[i] < s2[i] and h1[i] == -1:
        home_dict[k][1] += 1

for i in range(len(l2)):
    k = str(s0[i]) + '_' + str(l2[i])
    if s1[i] < s2[i] and h2[i] == -1:
        home_dict[k][0] += 1
    elif s1[i] > s2[i] and h2[i] == -1:
        home_dict[k][1] += 1

away_dict = {}
for k, v in home_dict.items():
    away_dict[k] = v[0] / (v[0] + v[1])

l_dict = defaultdict(list)
for i in range(len(l1)):
    k = str(s0[i]) + '_' + str(l1[i])
    l_dict[k].append(1 if s1[i] > s2[i] else 0)
for i in range(len(l2)):
    k = str(s0[i]) + '_' + str(l2[i])
    l_dict[k].append(0 if s1[i] > s2[i] else 1)

awins_dict = defaultdict(lambda: np.nan)
for k, v in l_dict.items():
    awins_dict[k] = np.mean(v)

l_dict = defaultdict(list)
for i in range(len(l1)):
    k = str(s0[i]) + '_' + str(l1[i])
    if s1[i] < s2[i]:
        l_dict[k].append(0)
    else:
        l_dict[k].append(awins_dict[str(s0[i]) + '_' + str(l2[i])])
for i in range(len(l2)):
    k = str(s0[i]) + '_' + str(l2[i])
    if s1[i] > s2[i]:
        l_dict[k].append(0)
    else:
        l_dict[k].append(awins_dict[str(s0[i]) + '_' + str(l1[i])])

awins_dict = defaultdict(lambda: np.nan)
for k, v in l_dict.items():
    awins_dict[k] = np.mean(v)

ss = regular_data.groupby(["Season", "T1_TeamID"])[boxcols].agg("mean").reset_index()

ss_T1 = ss.copy()
ss_T1.columns = ["T1_avg_" + x.replace("T1_", "").replace("T2_", "opponent_") for x in list(ss_T1.columns)]
ss_T1 = ss_T1.rename({"T1_avg_Season": "Season", "T1_avg_TeamID": "T1_TeamID"}, axis=1)
ss_T1['T1_WinRatio14d'] = ss_T1['Season'].map(str) + '_' + ss_T1['T1_TeamID'].map(str)
ss_T1['T1_away_wins'] = ss_T1['T1_WinRatio14d'].map(away_dict)
ss_T1['T1_awins'] = ss_T1['T1_WinRatio14d'].map(awins_dict)
ss_T1['T1_WinRatio14d'] = ss_T1['T1_WinRatio14d'].map(ratio_dict)

ss_T2 = ss.copy()
ss_T2.columns = ["T2_avg_" + x.replace("T1_", "").replace("T2_", "opponent_") for x in list(ss_T2.columns)]
ss_T2 = ss_T2.rename({"T2_avg_Season": "Season", "T2_avg_TeamID": "T2_TeamID"}, axis=1)
ss_T2['T2_WinRatio14d'] = ss_T2['Season'].map(str) + '_' + ss_T2['T2_TeamID'].map(str)
ss_T2['T2_away_wins'] = ss_T2['T2_WinRatio14d'].map(away_dict)
ss_T2['T2_awins'] = ss_T2['T2_WinRatio14d'].map(awins_dict)
ss_T2['T2_WinRatio14d'] = ss_T2['T2_WinRatio14d'].map(ratio_dict)

tourney_data = pd.merge(tourney_data, ss_T1, on=["Season", "T1_TeamID"], how="left")
tourney_data = pd.merge(tourney_data, ss_T2, on=["Season", "T2_TeamID"], how="left")

tourney_data['laplace_matchup'] = tourney_data['Season'].map(str) + '_' + tourney_data['T1_TeamID'].map(str) + '_' + tourney_data['T2_TeamID'].map(str)
tourney_data['laplace_matchup'] = tourney_data['laplace_matchup'].map(match_dict)
```

```python
def expected_result(elo_a, elo_b):
    return 1.0 / (1 + 10 ** ((elo_b - elo_a) / ELO_WIDTH))


def update_elo(winner_elo, loser_elo):
    expected_win = expected_result(winner_elo, loser_elo)
    change_in_elo = K_FACTOR * (1 - expected_win)
    winner_elo += change_in_elo
    loser_elo -= change_in_elo
    return winner_elo, loser_elo


elos = []
for season in sorted(set(seeds["Season"])):
    ss = regular_data.loc[regular_data["Season"] == season]
    ss = ss.loc[ss["win"] == 1].reset_index(drop=True)
    teams = set(ss["T1_TeamID"]) | set(ss["T2_TeamID"])
    elo = dict(zip(teams, [BASE_ELO] * len(teams)))
    for i in range(ss.shape[0]):
        w_team, l_team = ss.loc[i, "T1_TeamID"], ss.loc[i, "T2_TeamID"]
        w_elo_new, l_elo_new = update_elo(elo[w_team], elo[l_team])
        elo[w_team] = w_elo_new
        elo[l_team] = l_elo_new
    elo_df = pd.DataFrame.from_dict(elo, orient="index").reset_index()
    elo_df = elo_df.rename({"index": "TeamID", 0: "elo"}, axis=1)
    elo_df["Season"] = season
    elos.append(elo_df)
elos = pd.concat(elos)

elos_T1 = elos.copy().rename({"TeamID": "T1_TeamID", "elo": "T1_elo"}, axis=1)
elos_T2 = elos.copy().rename({"TeamID": "T2_TeamID", "elo": "T2_elo"}, axis=1)
tourney_data = pd.merge(tourney_data, elos_T1, on=["Season", "T1_TeamID"], how="left")
tourney_data = pd.merge(tourney_data, elos_T2, on=["Season", "T2_TeamID"], how="left")
tourney_data["elo_diff"] = tourney_data["T1_elo"] - tourney_data["T2_elo"]
```

```python
regular_data["ST1"] = regular_data.apply(lambda t: str(int(t["Season"])) + "/" + str(int(t["T1_TeamID"])), axis=1)
regular_data["ST2"] = regular_data.apply(lambda t: str(int(t["Season"])) + "/" + str(int(t["T2_TeamID"])), axis=1)
seeds_T1["ST1"] = seeds_T1.apply(lambda t: str(int(t["Season"])) + "/" + str(int(t["T1_TeamID"])), axis=1)
seeds_T2["ST2"] = seeds_T2.apply(lambda t: str(int(t["Season"])) + "/" + str(int(t["T2_TeamID"])), axis=1)

st = set(seeds_T1["ST1"]) | set(seeds_T2["ST2"])
st = st | set(regular_data.loc[(regular_data["T1_Score"] > regular_data["T2_Score"]) &
                                (regular_data["ST2"].isin(st)), "ST1"])

dt = regular_data.loc[regular_data["ST1"].isin(st) | regular_data["ST2"].isin(st)].copy()
dt["T1_TeamID"] = dt["T1_TeamID"].astype(str)
dt["T2_TeamID"] = dt["T2_TeamID"].astype(str)
dt.loc[~dt["ST1"].isin(st), "T1_TeamID"] = "0000"
dt.loc[~dt["ST2"].isin(st), "T2_TeamID"] = "0000"


def team_quality(season, men_women):
    formula = "PointDiff~-1+T1_TeamID+T2_TeamID"
    glm = sm.GLM.from_formula(
        formula=formula,
        data=dt.loc[(dt["Season"] == season) & (dt["men_women"] == men_women), :],
        family=sm.families.Gaussian(),
    ).fit()
    quality = pd.DataFrame(glm.params).reset_index()
    quality.columns = ["TeamID", "quality"]
    quality["Season"] = season
    quality = quality.loc[quality.TeamID.str.contains("T1_")].reset_index(drop=True)
    quality["TeamID"] = quality["TeamID"].apply(lambda x: x[10:14]).astype(int)
    return quality


glm_quality = []
seasons = sorted(set(seeds["Season"]))
for s in tqdm.tqdm(seasons, unit="season"):
    if s >= 2010:
        glm_quality.append(team_quality(s, 0))
    if s >= 2003:
        glm_quality.append(team_quality(s, 1))
glm_quality = pd.concat(glm_quality).reset_index(drop=True)

glm_quality_T1 = glm_quality.copy()
glm_quality_T2 = glm_quality.copy()
glm_quality_T1.columns = ["T1_TeamID", "T1_quality", "Season"]
glm_quality_T2.columns = ["T2_TeamID", "T2_quality", "Season"]
tourney_data = pd.merge(tourney_data, glm_quality_T1, on=["Season", "T1_TeamID"], how="left")
tourney_data = pd.merge(tourney_data, glm_quality_T2, on=["Season", "T2_TeamID"], how="left")
tourney_data["diff_quality"] = tourney_data["T1_quality"] - tourney_data["T2_quality"]
```

```python
cat_features = [
    "T1_avg_FGM", "T1_avg_FGM3", "T1_avg_FGA3", "T1_avg_FTM", "T1_avg_FTA",
    "T1_avg_OR", "T1_avg_DR", "T1_avg_Ast", "T1_avg_TO", "T1_avg_Stl",
    "T1_avg_opponent_Score", "T1_avg_opponent_FGM", "T1_avg_opponent_FGM3",
    "T1_avg_opponent_FGA3", "T1_avg_opponent_FTM", "T1_avg_opponent_FTA",
    "T1_avg_opponent_OR", "T1_avg_opponent_DR", "T1_avg_opponent_Ast",
    "T1_avg_opponent_TO", "T1_avg_opponent_Stl",
    "T2_avg_FGM", "T2_avg_FGM3", "T2_avg_FGA3", "T2_avg_FTM", "T2_avg_FTA",
    "T2_avg_OR", "T2_avg_DR", "T2_avg_Ast", "T2_avg_TO", "T2_avg_Stl",
    "T2_avg_opponent_Score", "T2_avg_opponent_FGM", "T2_avg_opponent_FGM3",
    "T2_avg_opponent_FGA3", "T2_avg_opponent_FTM", "T2_avg_opponent_FTA",
    "T2_avg_opponent_OR", "T2_avg_opponent_DR", "T2_avg_opponent_Ast",
    "T2_avg_opponent_TO", "T2_avg_opponent_Stl",
]

np.random.seed(0)
cb_model1a = make_pipeline(StandardScaler(), NuSVC(probability=True, nu=0.6, kernel='poly', gamma='scale', degree=2))
cb_model1b = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=100, weights='uniform', p=2, metric='minkowski'))
cb_model2a = make_pipeline(StandardScaler(), NuSVC(probability=True, nu=0.6, kernel='poly', gamma='scale', degree=2))
cb_model2b = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=100, weights='uniform', p=2, metric='minkowski'))

x_train_w = tourney_data.loc[tourney_data["men_women"] == 1, cat_features].values
y_train_w = tourney_data.loc[tourney_data["men_women"] == 1, "PointDiff"].values
cb_model1a.fit(x_train_w, (y_train_w > 0) * 1.0)
cb_model1b.fit(x_train_w, y_train_w)

x_train_m = tourney_data.loc[tourney_data["men_women"] != 1, cat_features].values
y_train_m = tourney_data.loc[tourney_data["men_women"] != 1, "PointDiff"].values
cb_model2a.fit(x_train_m, (y_train_m > 0) * 1.0)
cb_model2b.fit(x_train_m, y_train_m)

preds1a = cb_model1a.predict_proba(x_train_m)[:, 1]
preds1b = cb_model1b.predict(x_train_m)
preds2a = cb_model2a.predict_proba(x_train_w)[:, 1]
preds2b = cb_model2b.predict(x_train_w)

tourney_data['cb_preds1'] = np.nan
tourney_data.loc[tourney_data["men_women"] == 1, 'cb_preds1'] = preds2a
tourney_data.loc[tourney_data["men_women"] != 1, 'cb_preds1'] = preds1a

tourney_data['cb_preds2'] = np.nan
tourney_data.loc[tourney_data["men_women"] == 1, 'cb_preds2'] = preds2b
tourney_data.loc[tourney_data["men_women"] != 1, 'cb_preds2'] = preds1b
```

```python
features = [
    "men_women", "T1_seed", "T2_seed", "Seed_diff",
    "T1_avg_Score", "T1_avg_FGA",
    "T1_awins", "T2_awins",
    "T1_away_wins", "T2_away_wins",
    "laplace_matchup",
    "T1_WinRatio14d", "T2_WinRatio14d",
    "cb_preds1", "cb_preds2",
    "T1_avg_Blk", "T1_avg_PF",
    "T1_avg_opponent_FGA", "T1_avg_opponent_Blk", "T1_avg_opponent_PF",
    "T1_avg_PointDiff",
    "T2_avg_Score", "T2_avg_FGA",
    "T2_avg_Blk", "T2_avg_PF",
    "T2_avg_opponent_FGA", "T2_avg_opponent_Blk", "T2_avg_opponent_PF",
    "T2_avg_PointDiff",
    "T1_elo", "T2_elo", "elo_diff",
    "T1_quality", "T2_quality",
]

xgb_parameters = {
    'eval_metric': 'mae',
    'eta': 0.02,
    'subsample': 0.35,
    'colsample_bytree': 0.7,
    'num_parallel_tree': 10,
    'min_child_weight': 40,
    'max_depth': 4,
    'gamma': 10,
    'objective': 'reg:squarederror',
}


def cauchyobj(preds, dtrain):
    labels = dtrain.get_label()
    c = 5000
    x = preds - labels
    x2 = x ** 2
    c2 = c ** 2
    grad = x / (x2 / c2 + 1)
    hess = -c2 * (x2 - c2) / (x2 + c2) ** 2
    return grad, hess


def point_diff_to_prob(point_diff, scale=10.0):
    return expit(point_diff / scale)


models = {}
for oof_season in set(tourney_data.Season):
    x_train = tourney_data.loc[tourney_data["Season"] != oof_season, features].values
    y_train = tourney_data.loc[tourney_data["Season"] != oof_season, "PointDiff"].values
    x_val = tourney_data.loc[tourney_data["Season"] == oof_season, features].values
    y_val = tourney_data.loc[tourney_data["Season"] == oof_season, "PointDiff"].values

    dtrain = xgb.DMatrix(x_train, label=y_train)
    dval = xgb.DMatrix(x_val, label=y_val)

    models[oof_season] = xgb.train(
        params=xgb_parameters,
        dtrain=dtrain,
        num_boost_round=400,
        obj=cauchyobj,
    )

    pred_diff = models[oof_season].predict(dval)
    pred_prob = point_diff_to_prob(pred_diff, scale=SCALE_PARAM)
    y_val_bin = (y_val > 0) * 1
    mae = mean_absolute_error(y_val, pred_diff)
    bscore = brier_score_loss(y_val_bin, pred_prob)
    print(f"OOF Season {oof_season} | MAE: {mae:.4f} | Brier: {bscore:.4f}")

stage1_path = f"{data_dir}/SampleSubmissionStage1.csv"
stage2_path = f"{data_dir}/SampleSubmissionStage2.csv"
try:
    sample = pd.read_csv(stage1_path)
    print("Using Stage 1 file")
except:
    sample = pd.read_csv(stage2_path)
    print("Using Stage 2 file")

print(f"Total rows: {len(sample):,}")

id_parts = sample["ID"].str.split("_", expand=True)
sample["Season"] = id_parts[0].astype(int)
sample["T1_TeamID"] = id_parts[1].astype(int)
sample["T2_TeamID"] = id_parts[2].astype(int)
sample["men_women"] = sample["T1_TeamID"].apply(lambda t: 0 if str(t)[0] == '1' else 1)
sample["Pred"] = np.nan

season_mask = sample["Season"].isin(TARGET_SEASONS)
X = sample[season_mask].copy().reset_index(drop=True)
print(f"Rows for target seasons: {len(X):,}")

X = pd.merge(X, ss_T1, on=['Season', 'T1_TeamID'], how='left')
X = pd.merge(X, ss_T2, on=['Season', 'T2_TeamID'], how='left')
X = pd.merge(X, seeds_T1, on=['Season', 'T1_TeamID'], how='left')
X = pd.merge(X, seeds_T2, on=['Season', 'T2_TeamID'], how='left')
X = pd.merge(X, glm_quality_T1, on=["Season", "T1_TeamID"], how="left")
X = pd.merge(X, glm_quality_T2, on=["Season", "T2_TeamID"], how="left")
X = pd.merge(X, elos_T1, on=["Season", "T1_TeamID"], how="left")
X = pd.merge(X, elos_T2, on=["Season", "T2_TeamID"], how="left")
X["Seed_diff"] = X["T2_seed"] - X["T1_seed"]
X["elo_diff"] = X["T1_elo"] - X["T2_elo"]
X["diff_quality"] = X["T1_quality"] - X["T2_quality"]
X['laplace_matchup'] = X['Season'].map(str) + '_' + X['T1_TeamID'].map(str) + '_' + X['T2_TeamID'].map(str)
X['laplace_matchup'] = X['laplace_matchup'].map(match_dict)

x_test_m = X.loc[X["men_women"] != 1, cat_features].values
x_test_w = X.loc[X["men_women"] == 1, cat_features].values

X['cb_preds1'] = np.nan
X.loc[X["men_women"] != 1, 'cb_preds1'] = cb_model1a.predict_proba(x_test_m)[:, 1]
X.loc[X["men_women"] == 1, 'cb_preds1'] = cb_model2a.predict_proba(x_test_w)[:, 1]

X['cb_preds2'] = np.nan
X.loc[X["men_women"] != 1, 'cb_preds2'] = cb_model1b.predict(x_test_m)
X.loc[X["men_women"] == 1, 'cb_preds2'] = cb_model2b.predict(x_test_w)

preds_diff_all = []
for oof_season in set(tourney_data.Season):
    gc.collect()
    dtest = xgb.DMatrix(X[features].values)
    preds_diff_all.append(models[oof_season].predict(dtest))

mean_pred_diff = np.array(preds_diff_all).mean(axis=0)
X['Pred'] = point_diff_to_prob(mean_pred_diff, scale=SCALE_PARAM)

sample.loc[season_mask, "Pred"] = X['Pred'].values
sample["Pred"] = sample["Pred"].fillna(0.5)
sample["Pred"] = sample["Pred"].clip(0.025, 0.975)

assert len(sample) == sample["ID"].nunique(), "Duplicate ID found!"
assert sample["Pred"].isna().sum() == 0, "NaN predictions remaining!"

print(f"Total rows: {len(sample):,}")
print(f"Pred mean: {sample['Pred'].mean():.4f}")
print(f"Pred std: {sample['Pred'].std():.4f}")
print(f"Pred range: [{sample['Pred'].min():.4f}, {sample['Pred'].max():.4f}]")
print(sample.groupby("Season")["Pred"].count())

sample[["ID", "Pred"]].to_csv("submission.csv", index=False)
print("submission.csv saved.")
```

---

## 댓글

수집 불가 (Kaggle 공식 API가 댓글 조회를 미지원)
