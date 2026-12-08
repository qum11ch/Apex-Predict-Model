import pandas as pd
from training_utils import (
    TARGET, ranking_metrics, summarize_ranking, regression_metrics,
)

p = pd.read_csv("reports/season_aware_predictions.csv")
session = ["EventGroup", "Event"]

for cb in ["cb_laptime_depth6", "cb_pace_depth4_l2_30"]:
    nn_mean = p.groupby(session)["pred_nn_embeddings_pace"].transform("mean")
    cb_mean = p.groupby(session)[f"pred_{cb}"].transform("mean")
    p[f"pred_hybrid_{cb}"] = nn_mean + (p[f"pred_{cb}"] - cb_mean)

for column in [c for c in p.columns if c.startswith("pred_")]:
    laps = regression_metrics(p[TARGET], p[column])
    seen = (p.loc[p.Seen, TARGET] - p.loc[p.Seen, column]).abs().mean()
    rank = summarize_ranking(ranking_metrics(p, column))
    print(
        f"{column:45s} MAE {laps['MAE_seconds']:.3f}  seen {seen:.3f}  "
        f"Spearman {rank['MeanSpearman']:.3f}  pos {rank['MeanPositionError']:.2f}  "
        f"pole {rank['FastestDriverHitRate']:.2f}"
    )