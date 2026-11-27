"""Titanic survival prediction.

Train on train.csv, predict Survived for test.csv, write submission.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parent


def extract_title(name: str) -> str:
    title = name.split(",")[1].split(".")[0].strip()
    mapping = {
        "Mr": "Mr",
        "Mrs": "Mrs",
        "Miss": "Miss",
        "Master": "Master",
        "Ms": "Miss",
        "Mlle": "Miss",
        "Mme": "Mrs",
        "Lady": "Rare",
        "Countess": "Rare",
        "Capt": "Rare",
        "Col": "Rare",
        "Don": "Rare",
        "Dr": "Rare",
        "Major": "Rare",
        "Rev": "Rare",
        "Sir": "Rare",
        "Jonkheer": "Rare",
        "Dona": "Rare",
    }
    return mapping.get(title, "Rare")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Title"] = out["Name"].map(extract_title)
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)
    out["Deck"] = out["Cabin"].fillna("U").astype(str).str[0]
    out["TicketPrefix"] = (
        out["Ticket"]
        .astype(str)
        .str.replace(r"[./]", "", regex=True)
        .str.replace(r"\d", "", regex=True)
        .str.strip()
        .replace("", "NUM")
    )
    return out


def impute(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    combined = pd.concat([train, test], axis=0, ignore_index=True)

    embarked_mode = train["Embarked"].mode().iloc[0]
    combined["Embarked"] = combined["Embarked"].fillna(embarked_mode)

    fare_medians = train.groupby("Pclass")["Fare"].median()
    global_fare = train["Fare"].median()
    combined["Fare"] = combined.apply(
        lambda r: fare_medians.get(r["Pclass"], global_fare) if pd.isna(r["Fare"]) else r["Fare"],
        axis=1,
    )

    age_medians = train.groupby(["Title", "Pclass"])["Age"].median()
    title_medians = train.groupby("Title")["Age"].median()
    global_age = train["Age"].median()

    def fill_age(row):
        if not pd.isna(row["Age"]):
            return row["Age"]
        key = (row["Title"], row["Pclass"])
        if key in age_medians.index and not pd.isna(age_medians.loc[key]):
            return age_medians.loc[key]
        if row["Title"] in title_medians.index and not pd.isna(title_medians.loc[row["Title"]]):
            return title_medians.loc[row["Title"]]
        return global_age

    combined["Age"] = combined.apply(fill_age, axis=1)
    combined["FarePerPerson"] = combined["Fare"] / combined["FamilySize"]

    n_train = len(train)
    return combined.iloc[:n_train].copy(), combined.iloc[n_train:].copy()


def encode(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cat_cols = ["Sex", "Embarked", "Title", "Deck", "TicketPrefix"]
    frames = []
    for col in cat_cols:
        combined = pd.concat([train[col], test[col]], axis=0)
        dummies = pd.get_dummies(combined, prefix=col)
        frames.append(
            (
                dummies.iloc[: len(train)].reset_index(drop=True),
                dummies.iloc[len(train) :].reset_index(drop=True),
            )
        )

    num_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone", "FarePerPerson"]
    x_train = train[num_cols].reset_index(drop=True)
    x_test = test[num_cols].reset_index(drop=True)
    for tr, te in frames:
        x_train = pd.concat([x_train, tr], axis=1)
        x_test = pd.concat([x_test, te], axis=1)
    return x_train, x_test


def main() -> None:
    train_raw = pd.read_csv(ROOT / "train.csv")
    test_raw = pd.read_csv(ROOT / "test.csv")

    train = prepare(train_raw)
    test = prepare(test_raw)
    train, test = impute(train, test)
    x_train, x_test = encode(train, test)
    y = train_raw["Survived"].to_numpy()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "gb": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=42,
        ),
        "rf": RandomForestClassifier(
            n_estimators=400,
            max_depth=6,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
    }

    scores = {}
    for name, model in candidates.items():
        acc = cross_val_score(model, x_train, y, cv=cv, scoring="accuracy")
        scores[name] = acc.mean()
        print(f"{name}: {acc.mean():.4f} +/- {acc.std():.4f}")

    best_name = max(scores, key=scores.get)
    print(f"selected: {best_name} ({scores[best_name]:.4f})")

    # Average the two models; both are strong and their agreement is more stable.
    probs = []
    for model in candidates.values():
        model.fit(x_train, y)
        probs.append(model.predict_proba(x_test)[:, 1])
    blended = np.mean(probs, axis=0)
    pred = (blended >= 0.5).astype(int)

    submission = pd.DataFrame({"PassengerId": test_raw["PassengerId"], "Survived": pred})
    out_path = ROOT / "submission.csv"
    submission.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(submission)} rows, survival rate {pred.mean():.3f})")
    print(f"cv scores: {scores}")


if __name__ == "__main__":
    main()
