"""Train and evaluate laptop price prediction models."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from .data_preprocessing import (
    DEFAULT_DATA_PATH,
    build_preprocessor,
    get_train_test_split,
    load_raw_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def get_models() -> dict:
    """Return the models specified in the project proposal."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=12),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
    }


def train_and_evaluate(
    data_path: Path | str = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[dict, pd.DataFrame]:
    """Train all models and return metrics plus the best pipeline."""
    df = load_raw_data(data_path)
    X_train, X_test, y_train, y_test = get_train_test_split(
        df, test_size=test_size, random_state=random_state
    )

    preprocessor = build_preprocessor()
    results = []
    best_name = None
    best_pipeline = None
    best_r2 = float("-inf")

    for name, model in get_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        results.append(
            {
                "Model": name,
                "MAE (€)": round(mae, 2),
                "R² Score": round(r2, 4),
            }
        )

        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_pipeline = pipeline

    metrics_df = pd.DataFrame(results).sort_values("R² Score", ascending=False)
    return {"best_model_name": best_name, "best_pipeline": best_pipeline}, metrics_df


def save_best_model(pipeline, name: str, models_dir: Path = MODELS_DIR) -> Path:
    """Persist the trained pipeline to disk."""
    models_dir.mkdir(parents=True, exist_ok=True)
    safe_name = name.lower().replace(" ", "_")
    path = models_dir / f"{safe_name}_model.pkl"
    joblib.dump({"model_name": name, "pipeline": pipeline}, path)
    return path


def load_model(models_dir: Path = MODELS_DIR) -> dict:
    """Load the first saved model found in the models directory."""
    model_files = sorted(models_dir.glob("*_model.pkl"))
    if not model_files:
        raise FileNotFoundError(
            f"No trained model found in {models_dir}. Run training first."
        )
    return joblib.load(model_files[0])
