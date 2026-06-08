#!/usr/bin/env python3
"""Main entry point for the Laptop Price Prediction project."""

from src.train_models import save_best_model, train_and_evaluate


def main() -> None:
    print("=" * 60)
    print("  Laptop Price Prediction — Model Training")
    print("  Federal Urdu University | Data Science Project")
    print("=" * 60)

    result, metrics = train_and_evaluate()

    print("\nModel Evaluation Results:")
    print("-" * 40)
    print(metrics.to_string(index=False))

    model_path = save_best_model(result["best_pipeline"], result["best_model_name"])
    print(f"\nBest model: {result['best_model_name']}")
    print(f"Saved to:   {model_path}")
    print("\nRun `python -m src.predict` to test a sample prediction.")


if __name__ == "__main__":
    main()
