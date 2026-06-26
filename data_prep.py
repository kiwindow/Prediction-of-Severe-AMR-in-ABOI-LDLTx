"""Shared data loading / preprocessing for the Severe Rejection classifier.

Same modeling method as 10_分類問題_old, adapted for liverdata8.1.xlsx:
  - target = "Severe Rejection" (last column)
  - the two text columns are encoded:
      * "Relationship to recipient": full one-hot (all categories)
      * "Liver Disease": low-frequency categories (count < MIN_LD) merged into
        "Other", then one-hot
  - all other columns are already numeric (binary blood-type flags etc.)
"""
import pandas as pd

DATA = "liverdata8.1.xlsx"
TARGET = "Severe Rejection"
MIN_LD = 3  # Liver Disease categories with fewer rows are merged into "Other"


def load_data():
    df = pd.read_excel(DATA).dropna(axis=1, how="all")
    y = df[TARGET].astype(int).values
    Xdf = df.drop(columns=[TARGET]).copy()

    # consolidate low-frequency Liver Disease categories into "Other"
    ld = Xdf["Liver Disease"].astype(str)
    keep = ld.value_counts()
    keep = keep[keep >= MIN_LD].index
    Xdf["Liver Disease"] = ld.where(ld.isin(keep), "Other")

    # one-hot encode the two categorical columns
    Xdf = pd.get_dummies(
        Xdf,
        columns=["Relationship to recipient", "Liver Disease"],
        prefix=["Rel", "LD"],
    )

    feat = Xdf.columns.tolist()
    X = Xdf.values.astype(float)
    return X, y, feat
