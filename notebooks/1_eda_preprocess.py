# Cell 1: imports & psychometric helpers
import os, json
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

def cronbach_alpha(df_items):
    item_vars = df_items.var(axis=0, ddof=1)
    total_var = df_items.sum(axis=1).var(ddof=1)
    n_items = df_items.shape[1]
    if n_items <= 1 or total_var == 0:
        return float('nan')
    return (n_items / (n_items - 1)) * (1 - item_vars.sum() / total_var)

def item_total_corrs(df_items):
    total = df_items.sum(axis=1)
    return df_items.apply(lambda col: col.corr(total - col))
# Cell 2: load uploaded CSVs
qpath = Path(r"C:\Users\DELL\OneDrive\Desktop\Chhitiz\chhitiz_audio_only\data\raw\questionnaire.csv")
plog_path = Path(r"C:\Users\DELL\OneDrive\Desktop\Chhitiz\chhitiz_audio_only\data\raw\phone_logs.csv")


df_q = pd.read_csv(qpath)
print("Questionnaire loaded: ", df_q.shape)
print(df_q.columns.tolist())

# detect gad items (expected names: gad7_q1..gad7_q7)
gad_candidates = [c for c in df_q.columns if c.lower().startswith("gad7") or c.lower().startswith("gad_q") or c.lower().startswith("gad")]
if len(gad_candidates) < 7:
    # fallback try explicit names
    gad_candidates = []
    for i in range(1,8):
        for pref in ["gad7_q", "gad_q", "gad7q", "gad", "q"]:
            name = f"{pref}{i}"
            if name in df_q.columns:
                gad_candidates.append(name)
                break
gad_candidates = gad_candidates[:7]
assert len(gad_candidates)==7, f"Expected 7 gad columns, found {gad_candidates}"

# compute gad7 total and binary label
df_q['gad7_total'] = df_q[gad_candidates].sum(axis=1)
df_q['label'] = (df_q['gad7_total'] >= 10).astype(int)

# mapping for subscales (your example mapping)
mapping = {
    "PT": [gad_candidates[0], gad_candidates[1]],
    "W": [gad_candidates[2], gad_candidates[3], gad_candidates[4]],
    "FU": [gad_candidates[5], gad_candidates[6]]
}
for k, cols in mapping.items():
    df_q[f"sub_{k}"] = df_q[cols].sum(axis=1)

if plog_path.exists():
    df_p = pd.read_csv(plog_path)
    if 'participant_id' not in df_p.columns:
        for c in ['id','pid','participant']:
            if c in df_p.columns:
                df_p = df_p.rename(columns={c:'participant_id'})
                break
    agg_cols = [c for c in df_p.columns if c not in ['participant_id','date','timestamp']]
    if agg_cols:
        phone_agg = df_p.groupby('participant_id')[agg_cols].mean().reset_index()
        if 'participant_id' in df_q.columns:
            df_q = df_q.merge(phone_agg, on='participant_id', how='left')

# Cell 3: psychometrics
gad_items_df = df_q[gad_candidates]
alpha_gad7 = cronbach_alpha(gad_items_df)
alpha_subs = {k: cronbach_alpha(df_q[cols]) for k, cols in mapping.items()}
itc = item_total_corrs(gad_items_df).round(3)

print("Cronbach alpha (GAD-7):", alpha_gad7)
print("Subscale alphas:", alpha_subs)
print("Item-total correlations:\n", itc)
#save
df_q.to_csv("data/processed/processed_features_questionnaire.csv", index=False)
itc.to_csv("data/processed/item_total_corrs.csv", index=False)
with open("data/processed/psychometrics_summary.json", "w") as f:
    json.dump({"alpha_gad7": alpha_gad7, "alpha_subscales": alpha_subs}, f, indent=2)


# Cell 4: EDA
plt.figure(figsize=(6,3))
plt.hist(df_q['gad7_total'], bins=range(0,23), alpha=0.8)
plt.title("GAD-7 total distribution")
plt.xlabel("GAD-7 total score"); plt.ylabel("Count")
plt.tight_layout()
plt.savefig("data/processed/gad7_total_hist.png")
plt.show()

# Cell 5: LightGBM baseline (sklearn API)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score
import lightgbm as lgb
import joblib

feat_df = pd.read_csv("data/processed/processed_features_questionnaire.csv")
X = feat_df[[c for c in feat_df.columns if c not in ['label','participant_id']]].fillna(0)
y = feat_df['label'].astype(int).values

scaler = StandardScaler()
Xs = scaler.fit_transform(X)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_metrics = []
models = []
for fold, (tr, val) in enumerate(skf.split(Xs, y)):
    Xtr, Xval = Xs[tr], Xs[val]
    ytr, yval = y[tr], y[val]
    model = lgb.LGBMClassifier(n_estimators=1000, random_state=42)
    model.fit(Xtr, ytr, eval_set=[(Xval, yval)], eval_metric='auc', early_stopping_rounds=20, verbose=False)
    pval = model.predict_proba(Xval)[:,1]
    preds = (pval >= 0.5).astype(int)
    metrics = {
        "fold": fold,
        "auc": float(roc_auc_score(yval, pval)) if len(np.unique(yval))>1 else float('nan'),
        "f1": float(f1_score(yval, preds)) if len(np.unique(yval))>1 else float('nan'),
        "accuracy": float(accuracy_score(yval, preds)),
        "precision": float(precision_score(yval, preds, zero_division=0)),
        "recall": float(recall_score(yval, preds, zero_division=0))
    }
    fold_metrics.append(metrics)
    models.append(model)
    print(f"Fold {fold} metrics:", metrics)

pd.DataFrame(fold_metrics).to_csv("data/processed/questionnaire_cv_metrics.csv", index=False)
joblib.dump(models[0], "data/models_questionnaire/lgb_fold0.joblib")
joblib.dump(scaler, "data/models_questionnaire/scaler.joblib")

# Cell 6: SHAP 
import shap
explainer = shap.TreeExplainer(models[0])
shap_vals = explainer.shap_values(Xs)
sv = shap_vals[1] if isinstance(shap_vals, list) else shap_vals
mean_abs_shap = np.mean(np.abs(sv), axis=0)
feat_names = X.columns.tolist()
imp_df = pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs_shap}).sort_values("mean_abs_shap", ascending=False)
imp_df.head(15).to_csv("data/processed/shap_feature_importance.csv", index=False)
import matplotlib.pyplot as plt
topn = imp_df.head(10)
plt.figure(figsize=(6,4)); plt.barh(topn['feature'][::-1], topn['mean_abs_shap'][::-1]); plt.title("Top 10 features by SHAP"); plt.tight_layout()
plt.savefig("data/processed/shap_top10.png"); plt.show()
