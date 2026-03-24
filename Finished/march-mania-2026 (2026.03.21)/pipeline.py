"""
March Machine Learning Mania 2026 — Single-file Pipeline
Metric: Brier Score (lower is better)
Deadline: 2026-03-19
Run: python pipeline.py
"""
import os, re, csv, warnings
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
warnings.filterwarnings("ignore")

# ── 0. CONFIG ────────────────────────────────────────────────────────────────
FEATURES = {
    "seed":    True,   # Seed 차이
    "winrate": True,   # 정규시즌 승률
    "elo":     True,   # ELO 레이팅 (K=20, 시즌별 초기화)
    "massey":  True,   # Massey Ordinals 전체 시스템 평균/중앙값 랭크
    "effic":   True,   # 공수 효율 (Offensive/Defensive Efficiency)
    "glm":     True,   # GLM Quality (Bradley-Terry 변형, statsmodels OLS)
    "tourney": True,   # 역대 토너먼트 승률 + 최고 진출 라운드
}
MODEL = "lgbm"          # "lgbm" | "logreg" | "ensemble"
EXPERIMENT_NOTE = ""    # 실험 메모 (예: "massey 전체 시스템 추가")

SEED = 42
RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
SUBMISSIONS_DIR = os.path.join(os.path.dirname(__file__), "submissions")
EXPERIMENTS_CSV = os.path.join(os.path.dirname(__file__), "experiments.csv")

# CV: 이 연도들을 순서대로 validation fold로 사용
CV_VAL_YEARS = [2022, 2023, 2024, 2025]
# 제출 대상 연도
SUBMISSION_YEAR = 2026

np.random.seed(SEED)


# ── 1. LOAD DATA ─────────────────────────────────────────────────────────────
def load(fname):
    return pd.read_csv(os.path.join(RAW_DIR, fname))


def load_all():
    data = {}
    data["m_compact"]  = load("MRegularSeasonCompactResults.csv")
    data["m_detailed"] = load("MRegularSeasonDetailedResults.csv")
    data["m_tourney"]  = load("MNCAATourneyCompactResults.csv")
    data["m_seeds"]    = load("MNCAATourneySeeds.csv")
    data["w_compact"]  = load("WRegularSeasonCompactResults.csv")
    data["w_detailed"] = load("WRegularSeasonDetailedResults.csv")
    data["w_tourney"]  = load("WNCAATourneyCompactResults.csv")
    data["w_seeds"]    = load("WNCAATourneySeeds.csv")
    data["massey"]     = load("MMasseyOrdinals.csv")
    data["sub"]        = load("SampleSubmissionStage2.csv")
    return data


# ── 2. FEATURE ENGINEERING ───────────────────────────────────────────────────

def feat_seed(seeds):
    """시드 번호 추출 (Season, TeamID, SeedNum)"""
    df = seeds.copy()
    df["SeedNum"] = df["Seed"].apply(
        lambda s: int(re.search(r"\d+", str(s)).group()) if re.search(r"\d+", str(s)) else 16
    )
    return df[["Season", "TeamID", "SeedNum"]]


def feat_winrate(compact):
    """정규시즌 승률 (Season, TeamID, WinRate)"""
    wins = compact.groupby(["Season", "WTeamID"]).size().reset_index(name="W").rename(columns={"WTeamID": "TeamID"})
    losses = compact.groupby(["Season", "LTeamID"]).size().reset_index(name="L").rename(columns={"LTeamID": "TeamID"})
    df = wins.merge(losses, on=["Season", "TeamID"], how="outer").fillna(0)
    df["WinRate"] = df["W"] / (df["W"] + df["L"])
    return df[["Season", "TeamID", "WinRate"]]


def feat_elo(compact, k=20.0, base=1500.0):
    """시즌별 ELO (Season, TeamID, ELO)"""
    records = []
    for season, grp in compact.groupby("Season"):
        elo = {}
        for _, row in grp.sort_values("DayNum").iterrows():
            w, l = int(row["WTeamID"]), int(row["LTeamID"])
            ew, el = elo.get(w, base), elo.get(l, base)
            pw = 1 / (1 + 10 ** ((el - ew) / 400))
            elo[w] = ew + k * (1 - pw)
            elo[l] = el + k * (0 - (1 - pw))
        for tid, rating in elo.items():
            records.append({"Season": season, "TeamID": tid, "ELO": rating})
    return pd.DataFrame(records)


def feat_massey(massey, cutoff=128):
    """
    Massey Ordinals 전체 시스템 → MeanRank, MedianRank
    RankingDayNum <= cutoff (토너먼트 직전) 최신값 사용
    Returns (Season, TeamID, MeanRank, MedianRank, NumSystems)
    """
    df = massey[massey["RankingDayNum"] <= cutoff].copy()
    # 각 (Season, TeamID, SystemName)에서 최신값 선택
    df = df.sort_values("RankingDayNum")
    df = df.groupby(["Season", "TeamID", "SystemName"])["OrdinalRank"].last().reset_index()
    # 시스템별 집계
    agg = df.groupby(["Season", "TeamID"])["OrdinalRank"].agg(
        MeanRank="mean", MedianRank="median", NumSystems="count"
    ).reset_index()
    return agg


def feat_efficiency(detailed):
    """
    공수 효율 (100 possessions 기준)
    Possession = FGA - OR + TO + 0.475*FTA
    Returns (Season, TeamID, OffEff, DefEff)
    """
    df = detailed.copy()
    w_poss = (df["WFGA"] - df["WOR"] + df["WTO"] + 0.475 * df["WFTA"]).clip(lower=1)
    l_poss = (df["LFGA"] - df["LOR"] + df["LTO"] + 0.475 * df["LFTA"]).clip(lower=1)
    avg_poss = (w_poss + l_poss) / 2

    winners = pd.DataFrame({
        "Season": df["Season"], "TeamID": df["WTeamID"],
        "OE": df["WScore"] / avg_poss * 100,
        "DE": df["LScore"] / avg_poss * 100,
    })
    losers = pd.DataFrame({
        "Season": df["Season"], "TeamID": df["LTeamID"],
        "OE": df["LScore"] / avg_poss * 100,
        "DE": df["WScore"] / avg_poss * 100,
    })
    long = pd.concat([winners, losers], ignore_index=True)
    return long.groupby(["Season", "TeamID"]).agg(
        OffEff=("OE", "mean"), DefEff=("DE", "mean")
    ).reset_index()


def feat_glm(compact, seeds):
    """
    GLM Quality (Bradley-Terry 변형)
    OLS: PointDiff ~ -1 + T1_TeamID + T2_TeamID (토너먼트 팀 한정)
    Returns (Season, TeamID, GLMQuality)
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        print("  [GLM] statsmodels 없음 → GLM 피처 스킵")
        return pd.DataFrame(columns=["Season", "TeamID", "GLMQuality"])

    # 점수차 데이터 구성 (T1 < T2 기준 아님, flip으로 2배 증강)
    wins = compact.rename(columns={"WTeamID": "T1", "LTeamID": "T2", "WScore": "S1", "LScore": "S2"})
    losses = compact.rename(columns={"LTeamID": "T1", "WTeamID": "T2", "LScore": "S1", "WScore": "S2"})
    long = pd.concat([
        wins[["Season", "T1", "T2", "S1", "S2"]],
        losses[["Season", "T1", "T2", "S1", "S2"]],
    ], ignore_index=True)
    long["PointDiff"] = long["S1"] - long["S2"]
    long["T1"] = long["T1"].astype(str)
    long["T2"] = long["T2"].astype(str)

    # 토너먼트 팀 집합
    seeds_set = set(
        seeds["Season"].astype(str) + "/" + seeds["TeamID"].astype(str)
    )

    records = []
    for season in sorted(seeds["Season"].unique()):
        data = long[long["Season"] == season].copy()
        if len(data) < 20:
            continue

        # 토너먼트 팀 필터
        st1 = data["Season"].astype(str) + "/" + data["T1"]
        st2 = data["Season"].astype(str) + "/" + data["T2"]
        mask = st1.isin(seeds_set) | st2.isin(seeds_set)
        data = data[mask].copy()
        if len(data) < 20:
            continue

        # 관련 없는 팀 → "0000"으로 묶기
        data.loc[~st1[mask].isin(seeds_set), "T1"] = "0000"
        data.loc[~st2[mask].isin(seeds_set), "T2"] = "0000"

        try:
            glm = sm.OLS.from_formula(
                "PointDiff ~ -1 + T1 + T2", data=data
            ).fit()
            q = pd.Series(glm.params)
            # statsmodels는 버전에 따라 "T1[T.1101]" 또는 "T1[1101]" 형태로 명명
            t1_params = q[q.index.str.startswith("T1[")]
            for param_name, val in t1_params.items():
                tid_match = re.search(r"T1\[T?\.?(\d+)\]", param_name)
                if tid_match:
                    records.append({
                        "Season": season,
                        "TeamID": int(tid_match.group(1)),
                        "GLMQuality": val,
                    })
        except Exception:
            continue

    if not records:
        return pd.DataFrame(columns=["Season", "TeamID", "GLMQuality"])
    return pd.DataFrame(records)


def feat_tourney_history(tourney_compact, seeds):
    """
    역대 토너먼트 성적:
    - TourneyWinRate: 역대 토너먼트 승률
    - MaxRound: 최고 진출 라운드 (승수 기준, 최대 6)
    Returns (Season, TeamID, TourneyWinRate, MaxRound)
    """
    # 라운드별 DayNum 기준 (대략): 136/137=R64, 138/139=R32, 143/144=S16, 145/146=E8, 152/153=F4, 154/155=Champ
    def daynum_to_round(d):
        if d <= 137:   return 1
        elif d <= 139: return 2
        elif d <= 144: return 3
        elif d <= 146: return 4
        elif d <= 153: return 5
        else:           return 6

    tc = tourney_compact.copy()
    tc["Round"] = tc["DayNum"].apply(daynum_to_round)

    records = []
    all_seasons = sorted(tc["Season"].unique())

    for i, season in enumerate(all_seasons):
        # 해당 시즌까지의 역대 성적 (현 시즌 포함 안 함 — 미래 정보 누수 방지)
        hist = tc[tc["Season"] < season]
        if hist.empty:
            continue

        wins = hist.groupby("WTeamID").agg(
            W=("Season", "count"), MaxRound=("Round", "max")
        ).reset_index().rename(columns={"WTeamID": "TeamID"})
        losses = hist.groupby("LTeamID").size().reset_index(name="L").rename(columns={"LTeamID": "TeamID"})
        df = wins.merge(losses, on="TeamID", how="outer").fillna(0)
        df["TourneyWinRate"] = df["W"] / (df["W"] + df["L"])

        # 해당 시즌 토너먼트 참가 팀
        season_teams = seeds[seeds["Season"] == season]["TeamID"].unique()
        for tid in season_teams:
            row = df[df["TeamID"] == tid]
            if row.empty:
                records.append({"Season": season, "TeamID": tid,
                                 "TourneyWinRate": 0.0, "MaxRound": 0})
            else:
                records.append({"Season": season, "TeamID": tid,
                                 "TourneyWinRate": float(row["TourneyWinRate"].iloc[0]),
                                 "MaxRound": int(row["MaxRound"].iloc[0])})

    return pd.DataFrame(records)


# ── 3. BUILD MATCHUP DATASET ─────────────────────────────────────────────────

def merge_diff(df, feat_df, cols, t1_col="Team1", t2_col="Team2"):
    """피처 df를 매치업 df에 머지하고 차이값(Diff) 컬럼 생성."""
    for col in cols:
        for side, tc in [("1", t1_col), ("2", t2_col)]:
            tmp = feat_df[["Season", "TeamID", col]].rename(
                columns={"TeamID": tc, col: f"{col}_{side}"}
            )
            df = df.merge(tmp, on=["Season", tc], how="left")
        df[f"{col}_Diff"] = df[f"{col}_1"] - df[f"{col}_2"]
    return df


def build_matchup_df(tourney_compact, feat_store):
    """토너먼트 경기 → 매치업 피처 데이터셋 구성."""
    rows = []
    for _, row in tourney_compact.iterrows():
        s = int(row["Season"])
        w, l = int(row["WTeamID"]), int(row["LTeamID"])
        t1, t2 = (w, l) if w < l else (l, w)
        label = 1 if t1 == w else 0
        rows.append({"Season": s, "Team1": t1, "Team2": t2, "Label": label})

    df = pd.DataFrame(rows)

    # 피처 머지
    if feat_store.get("seed") is not None:
        df = merge_diff(df, feat_store["seed"], ["SeedNum"])
    if feat_store.get("winrate") is not None:
        df = merge_diff(df, feat_store["winrate"], ["WinRate"])
    if feat_store.get("elo") is not None:
        df = merge_diff(df, feat_store["elo"], ["ELO"])
    if feat_store.get("massey") is not None:
        df = merge_diff(df, feat_store["massey"], ["MeanRank", "MedianRank"])
    if feat_store.get("effic") is not None:
        df = merge_diff(df, feat_store["effic"], ["OffEff", "DefEff"])
    if feat_store.get("glm") is not None:
        df = merge_diff(df, feat_store["glm"], ["GLMQuality"])
    if feat_store.get("tourney") is not None:
        df = merge_diff(df, feat_store["tourney"], ["TourneyWinRate", "MaxRound"])

    return df


def get_feat_cols(df):
    """학습에 사용할 피처 컬럼 목록 (존재하는 것만, Diff 중심)."""
    candidates = [
        "SeedNum_Diff", "SeedNum_1", "SeedNum_2",
        "WinRate_Diff", "WinRate_1", "WinRate_2",
        "ELO_Diff", "ELO_1", "ELO_2",
        "MeanRank_Diff", "MeanRank_1", "MeanRank_2",
        "MedianRank_Diff", "MedianRank_1", "MedianRank_2",
        "OffEff_Diff", "OffEff_1", "OffEff_2",
        "DefEff_Diff", "DefEff_1", "DefEff_2",
        "GLMQuality_Diff", "GLMQuality_1", "GLMQuality_2",
        "TourneyWinRate_Diff", "TourneyWinRate_1", "TourneyWinRate_2",
        "MaxRound_Diff", "MaxRound_1", "MaxRound_2",
    ]
    return [c for c in candidates if c in df.columns]


# ── 4. CROSS-VALIDATION ──────────────────────────────────────────────────────

def train_model(X_train, y_train, feat_cols, model_type):
    if model_type == "lgbm":
        import lightgbm as lgb
        model = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.02,
            num_leaves=31, min_child_samples=10,
            subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, verbose=-1,
        )
        model.fit(X_train, y_train)
        return model

    elif model_type == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
        model.fit(X_scaled, y_train)
        model._scaler = scaler
        return model

    elif model_type == "ensemble":
        import lightgbm as lgb
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        lgbm = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.02,
            num_leaves=31, min_child_samples=10,
            subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, verbose=-1,
        )
        lgbm.fit(X_train, y_train)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        lr = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
        lr.fit(X_scaled, y_train)

        return {"lgbm": lgbm, "logreg": lr, "scaler": scaler}


def predict_proba(model, X, model_type):
    if model_type == "lgbm":
        return model.predict_proba(X)[:, 1]
    elif model_type == "logreg":
        X_scaled = model._scaler.transform(X)
        return model.predict_proba(X_scaled)[:, 1]
    elif model_type == "ensemble":
        p_lgbm = model["lgbm"].predict_proba(X)[:, 1]
        X_scaled = model["scaler"].transform(X)
        p_lr = model["logreg"].predict_proba(X_scaled)[:, 1]
        return np.clip(0.6 * p_lgbm + 0.4 * p_lr, 0.05, 0.95)


def run_cv(df, feat_cols, model_type):
    """Leave-One-Year-Out CV — val: 2022→2023→2024→2025"""
    scores = {}
    for val_year in CV_VAL_YEARS:
        train_mask = df["Season"] < val_year
        val_mask   = df["Season"] == val_year

        if train_mask.sum() == 0 or val_mask.sum() == 0:
            continue

        X_tr  = df.loc[train_mask, feat_cols].fillna(0).values
        y_tr  = df.loc[train_mask, "Label"].values
        X_val = df.loc[val_mask, feat_cols].fillna(0).values
        y_val = df.loc[val_mask, "Label"].values

        model = train_model(X_tr, y_tr, feat_cols, model_type)
        probs = predict_proba(model, X_val, model_type)
        probs = np.clip(probs, 0.05, 0.95)

        brier = brier_score_loss(y_val, probs)
        scores[val_year] = (brier, val_mask.sum())
        print(f"  Val {val_year}: Brier = {brier:.5f}  ({val_mask.sum()}개 경기)")

    if not scores:
        return None, {}

    mean_brier = np.mean([v[0] for v in scores.values()])
    print(f"  {'─'*45}")
    print(f"  Mean CV Brier = {mean_brier:.5f}")
    return mean_brier, scores


# ── 5. LOG EXPERIMENT ────────────────────────────────────────────────────────

def log_experiment(features, model_type, mean_brier, scores, note):
    feat_str = "+".join(k for k, v in features.items() if v)
    row = {
        "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M"),
        "features":   feat_str,
        "model":      model_type,
        "cv_brier":   f"{mean_brier:.5f}",
        "val2022":    f"{scores.get(2022, (None,))[0]:.5f}" if 2022 in scores else "",
        "val2023":    f"{scores.get(2023, (None,))[0]:.5f}" if 2023 in scores else "",
        "val2024":    f"{scores.get(2024, (None,))[0]:.5f}" if 2024 in scores else "",
        "val2025":    f"{scores.get(2025, (None,))[0]:.5f}" if 2025 in scores else "",
        "note":       note,
    }
    file_exists = os.path.isfile(EXPERIMENTS_CSV)
    with open(EXPERIMENTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ── 6. TRAIN FINAL MODEL ─────────────────────────────────────────────────────

def train_final(df, feat_cols, model_type):
    """전체 데이터(2022~2025)로 최종 모델 학습"""
    train_mask = df["Season"].isin(CV_VAL_YEARS)
    X_tr = df.loc[train_mask, feat_cols].fillna(0).values
    y_tr = df.loc[train_mask, "Label"].values
    return train_model(X_tr, y_tr, feat_cols, model_type)


# ── 7. GENERATE SUBMISSION ───────────────────────────────────────────────────

def build_submission_features(sub_df, feat_store):
    """SampleSubmissionStage2.csv 기반으로 2026 예측용 피처 구성"""
    df = sub_df.copy()
    df[["Season", "Team1", "Team2"]] = df["ID"].str.split("_", expand=True).astype(int)

    if feat_store.get("seed") is not None:
        df = merge_diff(df, feat_store["seed"], ["SeedNum"])
    if feat_store.get("winrate") is not None:
        df = merge_diff(df, feat_store["winrate"], ["WinRate"])
    if feat_store.get("elo") is not None:
        df = merge_diff(df, feat_store["elo"], ["ELO"])
    if feat_store.get("massey") is not None:
        df = merge_diff(df, feat_store["massey"], ["MeanRank", "MedianRank"])
    if feat_store.get("effic") is not None:
        df = merge_diff(df, feat_store["effic"], ["OffEff", "DefEff"])
    if feat_store.get("glm") is not None:
        df = merge_diff(df, feat_store["glm"], ["GLMQuality"])
    if feat_store.get("tourney") is not None:
        df = merge_diff(df, feat_store["tourney"], ["TourneyWinRate", "MaxRound"])

    return df


def save_submission(result_df, note):
    os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    suffix = note.replace(" ", "-") if note else "run"
    fname = f"submission_{ts}_{suffix}.csv"
    path = os.path.join(SUBMISSIONS_DIR, fname)
    result_df.to_csv(path, index=False)
    return path


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("=== FEATURE CONFIG ===")
    for k, v in FEATURES.items():
        print(f"  {k:<10}: {'ON' if v else 'OFF'}")

    # ── 1. 데이터 로드
    print("\nLoading data...")
    d = load_all()

    # ── 2. 피처 엔지니어링 (남녀 통합)
    print("Building features...")
    feat_store = {}
    feat_counts = {}

    # seed
    if FEATURES["seed"]:
        seeds_all = pd.concat([d["m_seeds"], d["w_seeds"]], ignore_index=True)
        feat_store["seed"] = feat_seed(seeds_all)
        feat_counts["seed"] = 1  # SeedNum_Diff
    else:
        feat_store["seed"] = None

    # winrate
    if FEATURES["winrate"]:
        compact_all = pd.concat([d["m_compact"], d["w_compact"]], ignore_index=True)
        feat_store["winrate"] = feat_winrate(compact_all)
        feat_counts["winrate"] = 1
    else:
        feat_store["winrate"] = None
        compact_all = pd.concat([d["m_compact"], d["w_compact"]], ignore_index=True)

    # elo
    if FEATURES["elo"]:
        if "compact_all" not in dir():
            compact_all = pd.concat([d["m_compact"], d["w_compact"]], ignore_index=True)
        feat_store["elo"] = feat_elo(compact_all)
        feat_counts["elo"] = 1
    else:
        feat_store["elo"] = None

    # massey (남성부만)
    if FEATURES["massey"]:
        mdf = feat_massey(d["massey"])
        feat_store["massey"] = mdf
        feat_n_sys = d["massey"]["SystemName"].nunique()
        feat_counts["massey"] = 2  # MeanRank_Diff, MedianRank_Diff
        print(f"  massey  : ON  ({feat_n_sys}개 시스템 → MeanRank, MedianRank 사용)")
    else:
        feat_store["massey"] = None

    # efficiency
    if FEATURES["effic"]:
        detailed_all = pd.concat([d["m_detailed"], d["w_detailed"]], ignore_index=True)
        feat_store["effic"] = feat_efficiency(detailed_all)
        feat_counts["effic"] = 2  # OffEff_Diff, DefEff_Diff
    else:
        feat_store["effic"] = None

    # glm (남성부 compact + seeds)
    if FEATURES["glm"]:
        print("  glm     : ON  (GLM Quality 계산 중... 약 30~60초 소요)")
        feat_store["glm"] = feat_glm(d["m_compact"], d["m_seeds"])
        n_glm = len(feat_store["glm"])
        feat_counts["glm"] = 1  # GLMQuality_Diff
        print(f"            → {n_glm}개 (Season, TeamID) 레코드 생성")
    else:
        feat_store["glm"] = None

    # tourney history
    if FEATURES["tourney"]:
        tourney_all  = pd.concat([d["m_tourney"], d["w_tourney"]], ignore_index=True)
        seeds_all    = pd.concat([d["m_seeds"], d["w_seeds"]], ignore_index=True)
        feat_store["tourney"] = feat_tourney_history(tourney_all, seeds_all)
        feat_counts["tourney"] = 2  # TourneyWinRate_Diff, MaxRound_Diff
    else:
        feat_store["tourney"] = None

    # ── 3. 매치업 데이터셋 구성 (남녀 통합)
    print("Building matchup dataset...")
    tourney_all = pd.concat([d["m_tourney"], d["w_tourney"]], ignore_index=True)
    df = build_matchup_df(tourney_all, feat_store)
    feat_cols = get_feat_cols(df)

    total_feats = len(feat_cols)
    print(f"  총 피처: {total_feats}개  →  {feat_cols}")
    print(f"  총 매치업: {len(df)}개 경기 ({df['Season'].min()}~{df['Season'].max()})")

    # ── 4. Cross-Validation
    print(f"\n=== CROSS-VALIDATION (Leave-One-Year-Out, model={MODEL}) ===")
    mean_brier, scores = run_cv(df, feat_cols, MODEL)

    if mean_brier is None:
        print("CV 실패 — 데이터 확인 필요")
        return

    # ── 5. 실험 로그
    log_experiment(FEATURES, MODEL, mean_brier, scores, EXPERIMENT_NOTE)
    print(f"\n=== EXPERIMENT LOGGED ===")
    print(f"  experiments.csv에 기록 완료")

    # ── 6. 최종 모델 학습 (2022~2025 데이터)
    print(f"\nTraining final model on {CV_VAL_YEARS} data...")
    final_model = train_final(df, feat_cols, MODEL)

    # ── 7. 제출 파일 생성
    print("Generating submission...")

    # 2026 피처 구성 (SampleSubmissionStage2 기준)
    sub_feat = build_submission_features(d["sub"], feat_store)
    X_sub = sub_feat[feat_cols].fillna(0).values
    preds = predict_proba(final_model, X_sub, MODEL)
    preds = np.clip(preds, 0.05, 0.95)

    result = d["sub"][["ID"]].copy()
    result["Pred"] = preds

    note_suffix = EXPERIMENT_NOTE if EXPERIMENT_NOTE else "+".join(k for k, v in FEATURES.items() if v)
    path = save_submission(result, note_suffix)

    print(f"\n=== SUBMISSION GENERATED ===")
    print(f"  → {path}")
    print(f"  Pred range: [{preds.min():.4f}, {preds.max():.4f}]")
    print(f"  Rows: {len(result)}")
    print(result.head(3).to_string(index=False))
    print("=" * 55)


if __name__ == "__main__":
    main()
