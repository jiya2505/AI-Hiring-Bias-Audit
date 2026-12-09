"""
AI Hiring Bias Audit
Prepared by: Jiya Verma
Educational demonstration only.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "recruitment_data.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

TARGET = "hiring_decision"
SENSITIVE = "gender"
PRIVILEGED = "Male"
UNPRIVILEGED = "Female"
RANDOM_STATE = 42


def make_demo_data(n=1800, seed=RANDOM_STATE):
    """Create reproducible illustrative recruitment data with a controllable group gap."""
    rng = np.random.default_rng(seed)
    gender = rng.choice(["Male", "Female"], n, p=[0.55, 0.45])
    age = rng.integers(21,  fifty := 51, n)
    education = rng.choice(["Bachelor", "Master", "PhD"], n, p=[0.55, 0.35, 0.10])
    experience = np.clip(rng.normal(4.5, 2.8, n), 0, 15).round(1)
    skills = np.clip(rng.normal(70, 13, n), 20, 100)
    interview = np.clip(rng.normal(68, 15, n), 15, 100)
    edu_bonus = pd.Series(education).map({"Bachelor": 0, "Master": 5, "PhD": 8}).to_numpy()
    # Illustrative group penalty intentionally included to demonstrate auditing.
    gender_effect = np.where(gender == "Female", -5.0, 0.0)
    score = (0.035 * (age - 21) + 0.75 * experience + 0.055 * skills
             + 0.045 * interview + edu_bonus + gender_effect
             + rng.normal(0, 5, n))
    probability = 1 / (1 + np.exp(-(score - 12) / 7))
    decision = rng.binomial(1, probability)
    return pd.DataFrame({
        "age": age, "gender": gender, "education": education,
        "experience_years": experience, "skills_score": skills.round(1),
        "interview_score": interview.round(1), TARGET: decision
    })


def load_data():
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded dataset: {DATA_PATH}")
    else:
        df = make_demo_data()
        DATA_PATH.parent.mkdir(exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print("No CSV found. Created illustrative synthetic dataset at data/recruitment_data.csv")
    required = {"age", "gender", "education", "experience_years",
                "skills_score", "interview_score", TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.dropna(subset=[TARGET, SENSITIVE]).copy()
    df[TARGET] = df[TARGET].astype(int)
    return df


def fairness_metrics(y_true, y_pred, sensitive):
    """Binary classification group metrics: privileged minus unprivileged."""
    d = pd.DataFrame({"y": np.asarray(y_true), "pred": np.asarray(y_pred),
                      "group": np.asarray(sensitive)})
    p = d[d.group == PRIVILEGED]
    u = d[d.group == UNPRIVILEGED]

    def rate(frame, condition):
        return float(condition(frame).mean()) if len(frame) else np.nan

    p_selection = rate(p, lambda x: x.pred == 1)
    u_selection = rate(u, lambda x: x.pred == 1)
    p_tpr = rate(p[p.y == 1], lambda x: x.pred == 1)
    u_tpr = rate(u[u.y == 1], lambda x: x.pred == 1)
    p_fpr = rate(p[p.y == 0], lambda x: x.pred == 1)
    u_fpr = rate(u[u.y == 0], lambda x: x.pred == 1)
    return {
        "demographic_parity_difference": p_selection - u_selection,
        "disparate_impact_ratio": (u_selection / p_selection) if p_selection else np.nan,
        "equal_opportunity_difference": p_tpr - u_tpr,
        "average_odds_difference": ((p_fpr - u_fpr) + (p_tpr - u_tpr)) / 2,
        "privileged_selection_rate": p_selection,
        "unprivileged_selection_rate": u_selection,
    }


def reweighing_weights(y, sensitive):
    """Compute Kamiran-Calders-style reweighing sample weights."""
    frame = pd.DataFrame({"y": np.asarray(y), "group": np.asarray(sensitive)})
    joint = frame.groupby(["group", "y"]).size()
    group_count = frame["group"].value_counts()
    label_count = frame["y"].value_counts()
    n = len(frame)
    weights = []
    for group, label in zip(frame.group, frame.y):
        observed = joint.get((group, label), 0)
        expected = (group_count[group] * label_count[label]) / n
        weights.append(expected / observed if observed else 1.0)
    return np.asarray(weights, dtype=float)


def main():
    df = load_data()
    print("\nDataset preview:\n", df.head())
    print("\nClass distribution:\n", df[TARGET].value_counts(normalize=True))
    print("\nGroup distribution:\n", df[SENSITIVE].value_counts())

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    sensitive = df[SENSITIVE]

    numeric = ["age", "experience_years", "skills_score", "interview_score"]
    categorical = ["gender", "education"]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X, y, sensitive, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    model = Pipeline([("preprocess", preprocessor),
                      ("classifier", LogisticRegression(max_iter=1000, class_weight=None))])
    model.fit(X_train, y_train)
    pred_before = model.predict(X_test)
    print("\nBaseline accuracy:", round(accuracy_score(y_test, pred_before), 4))
    print("\nBaseline classification report:\n", classification_report(y_test, pred_before))

    before = fairness_metrics(y_test, pred_before, s_test)

    weights = reweighing_weights(y_train, s_train)
    mitigated = Pipeline([("preprocess", preprocessor),
                          ("classifier", LogisticRegression(max_iter=1000))])
    mitigated.fit(X_train, y_train, classifier__sample_weight=weights)
    pred_after = mitigated.predict(X_test)
    after = fairness_metrics(y_test, pred_after, s_test)
    print("Mitigated accuracy:", round(accuracy_score(y_test, pred_after), 4))

    metrics = pd.DataFrame([before, after], index=["Baseline", "After reweighing"])
    metrics.to_csv(OUT / "fairness_metrics.csv", index_label="model")
    print("\nFairness comparison:\n", metrics.round(4))

    plot_metrics = metrics[["demographic_parity_difference",
                            "equal_opportunity_difference",
                            "average_odds_difference"]]
    ax = plot_metrics.T.plot(kind="bar", figsize=(11, 6))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Fairness metrics: baseline vs reweighing")
    ax.set_ylabel("Difference (privileged − unprivileged)")
    ax.set_xlabel("Metric")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(OUT / "hiring_bias_comparison.png", dpi=160)
    plt.close()

    # Explainability using permutation-free model coefficients; SHAP is optional.
    try:
        import shap
        transformed = model.named_steps["preprocess"].transform(X_test)
        feature_names = model.named_steps["preprocess"].get_feature_names_out()
        explainer = shap.LinearExplainer(model.named_steps["classifier"], 
                                         model.named_steps["preprocess"].transform(X_train))
        shap_values = explainer(transformed)
        shap.summary_plot(shap_values, transformed, feature_names=feature_names,
                          show=False, max_display=12)
        plt.tight_layout()
        plt.savefig(OUT / "shap_summary.png", dpi=160, bbox_inches="tight")
        plt.close()
        print("SHAP summary saved.")
    except Exception as exc:
        print(f"SHAP explanation skipped (optional dependency/runtime issue): {exc}")

    print("\nOutputs saved in:", OUT)
    print("Reminder: educational audit only; never use this demo to make real hiring decisions.")


if __name__ == "__main__":
    main()
