from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config
from .data_prep import load_scoring_data


def predict_on_new_data() -> None:
    if not config.BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Best model not found at {config.BEST_MODEL_PATH}. "
            "Train models first by running 'python -m src.train'."
        )

    model = joblib.load(config.BEST_MODEL_PATH)
    df = load_scoring_data()

    proba = model.predict_proba(df)[:, 1]
    df_out = df.copy()
    df_out["p_will_buy_again"] = proba
    df_out["buy_again_flag"] = (df_out["p_will_buy_again"] >= config.DEFAULT_THRESHOLD).astype(
        int
    )

    config.SCORING_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(config.SCORING_OUTPUT_PATH, index=False)
    print(f"Saved scored data to {config.SCORING_OUTPUT_PATH}")


if __name__ == "__main__":
    predict_on_new_data()

