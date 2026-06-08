"""Predict laptop price from specifications."""

from pathlib import Path

import pandas as pd

from .train_models import load_model, train_and_evaluate, save_best_model


def predict_price(specs: dict, models_dir: Path | None = None) -> float:
    """Predict laptop price in euros for a single specification dict."""
    if models_dir is None:
        from .train_models import MODELS_DIR

        models_dir = MODELS_DIR

    saved = load_model(models_dir)
    pipeline = saved["pipeline"]

    sample = pd.DataFrame([specs])
    return float(pipeline.predict(sample)[0])


def ensure_model_trained(models_dir: Path | None = None) -> dict:
    """Train and save the best model if none exists yet."""
    from .train_models import MODELS_DIR

    models_dir = models_dir or MODELS_DIR
    existing = list(models_dir.glob("*_model.pkl"))
    if existing:
        return load_model(models_dir)

    result, metrics = train_and_evaluate()
    save_best_model(result["best_pipeline"], result["best_model_name"], models_dir)
    print(metrics.to_string(index=False))
    return load_model(models_dir)


if __name__ == "__main__":
    saved = ensure_model_trained()
    print(f"\nLoaded model: {saved['model_name']}")

    example = {
        "Company": "Dell",
        "TypeName": "Notebook",
        "Inches": 15.6,
        "ScreenResolution": "Full HD 1920x1080",
        "Cpu": "Intel Core i5 8250U",
        "Ram": 8,
        "Memory": "256GB SSD",
        "Gpu": "Intel UHD Graphics 620",
        "OpSys": "Windows 10",
        "Weight": 2.0,
    }

    price = predict_price(example)
    print(f"Predicted price for example laptop: €{price:,.2f}")
