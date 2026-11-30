"""Two-tier PD model (plan §7, §18.6).

Tier 1: financial PD (GBM-monotone on financial ratios) and non-financial PD (GBM on non-financial features),
        trained independently.
Tier 2: facility PD, a logistic regression on logit(PD_fin), logit(PD_nonfin) and facility features.

Stacking rule: Tier 2 is trained on OUT-OF-FOLD Tier-1 logits. At inference, Tier-1 models refit on all of train.
`stacking="in_sample"` exists only for the leakage experiment and must never be used for a real model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from vcmc.data.us_features import FEATURES_US
from vcmc.models.baselines import build
from vcmc.models.calibration import logit
from vcmc.simulator.world import FACILITY_CAT, FACILITY_NUM, NONFIN_CAT, NONFIN_NUM

TIER2_LOGITS = ["fin_logit", "nonfin_logit"]


def build_nonfin(seed: int) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1),
         NONFIN_CAT),
        ("num", "passthrough", NONFIN_NUM),
    ])
    mask = [True] * len(NONFIN_CAT) + [False] * len(NONFIN_NUM)
    clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=400, min_samples_leaf=40,
                                         l2_regularization=1.0, categorical_features=mask, early_stopping=True,
                                         validation_fraction=0.15, n_iter_no_change=30, random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def build_tier2() -> Pipeline:
    pre = ColumnTransformer([
        ("logits", "passthrough", TIER2_LOGITS),
        ("num", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0.0)), ("sc", StandardScaler())]),
         FACILITY_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), FACILITY_CAT),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=1.0, max_iter=5000))])


@dataclass
class TwoTierModel:
    cfg: dict
    seed: int = 0
    folds: int = 5
    stacking: str = "oof"           # "oof" (correct) or "in_sample" (leakage experiment only)
    target: str = "default"
    fin_model: object = None        # optional FROZEN financial model with predict_pd(X) (trained on other data)
    fin_: Pipeline = None
    nonfin_: Pipeline = None
    tier2_: Pipeline = None
    oof_: pd.DataFrame = field(default=None, repr=False)

    def _fin(self):
        return build("gbm_monotone", self.cfg, self.seed, "us")

    def fit(self, df: pd.DataFrame) -> TwoTierModel:
        y = df[self.target].to_numpy()
        Xf, Xn = df[FEATURES_US], df[NONFIN_NUM + NONFIN_CAT]
        frozen = self.fin_model is not None
        self.fin_ = None if frozen else self._fin().fit(Xf, y)
        self.nonfin_ = build_nonfin(self.seed).fit(Xn, y)
        if self.stacking == "oof":
            oof = np.zeros((len(df), 2))
            skf = StratifiedKFold(self.folds, shuffle=True, random_state=self.seed)
            for tr, va in skf.split(Xf, y):
                if not frozen:
                    oof[va, 0] = self._fin().fit(Xf.iloc[tr], y[tr]).predict_proba(Xf.iloc[va])[:, 1]
                oof[va, 1] = build_nonfin(self.seed).fit(Xn.iloc[tr], y[tr]).predict_proba(Xn.iloc[va])[:, 1]
            if frozen:  # trained on different data and labels: no stacking leakage, no OOF needed
                oof[:, 0] = self.fin_model.predict_pd(Xf)
        elif self.stacking == "in_sample":
            fin_p = self.fin_model.predict_pd(Xf) if frozen else self.fin_.predict_proba(Xf)[:, 1]
            oof = np.column_stack([fin_p, self.nonfin_.predict_proba(Xn)[:, 1]])
        else:
            raise ValueError(self.stacking)
        self.oof_ = pd.DataFrame(logit(oof), columns=TIER2_LOGITS, index=df.index)
        self.tier2_ = build_tier2().fit(pd.concat([self.oof_, df[FACILITY_NUM + FACILITY_CAT]], axis=1), y)
        return self

    def tier1_logits(self, df: pd.DataFrame) -> pd.DataFrame:
        fin_p = (self.fin_model.predict_pd(df[FEATURES_US]) if self.fin_model is not None
                 else self.fin_.predict_proba(df[FEATURES_US])[:, 1])
        return pd.DataFrame({
            "fin_logit": logit(fin_p),
            "nonfin_logit": logit(self.nonfin_.predict_proba(df[NONFIN_NUM + NONFIN_CAT])[:, 1]),
        }, index=df.index)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        t1 = self.tier1_logits(df)
        p2 = self.tier2_.predict_proba(pd.concat([t1, df[FACILITY_NUM + FACILITY_CAT]], axis=1))[:, 1]
        return pd.DataFrame({"pd_fin": 1 / (1 + np.exp(-t1.fin_logit)),
                             "pd_nonfin": 1 / (1 + np.exp(-t1.nonfin_logit)),
                             "pd_facility": p2, **t1}, index=df.index)

    def tier2_coefficients(self) -> dict:
        names = self.tier2_.named_steps["pre"].get_feature_names_out()
        coefs = self.tier2_.named_steps["clf"].coef_[0]
        return {n.split("__", 1)[1]: float(c) for n, c in zip(names, coefs)}
