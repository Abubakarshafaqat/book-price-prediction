# Laptop Price Prediction

**Course:** Data Science  
**Institution:** Federal Urdu University of Arts, Science & Technology  
**Submitted by:** Muhammad Naveed, Abubakar Shafaqat (BSCS 7B)

Machine learning project that predicts laptop prices based on hardware specifications such as processor, RAM, storage, GPU, and brand.

## Problem Statement

Laptop prices vary widely depending on hardware specs and brand value. This project builds a predictive system that estimates laptop prices using data analysis and machine learning.

## Objectives

- Collect and preprocess laptop specification data
- Analyze relationships between features and price
- Train prediction models (Linear Regression, Decision Tree, Random Forest)
- Evaluate models using **MAE** and **R² score**

## Project Structure

```
laptop-price-prediction/
├── data/
│   └── laptop_price.csv      # Kaggle laptop price dataset
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory Data Analysis
│   └── 02_model_training.ipynb
├── src/
│   ├── data_preprocessing.py # Data cleaning & feature encoding
│   ├── train_models.py       # Model training & evaluation
│   └── predict.py            # Price prediction
├── models/                   # Saved models (generated after training)
├── main.py                   # Train all models from command line
└── requirements.txt
```

## Setup

```bash
cd laptop-price-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Train models

```bash
python main.py
```

### Make a prediction

```bash
python -m src.predict
```

### Web UI (Streamlit)

```bash
streamlit run app.py
```

Opens a browser app where you can select laptop specs and get a predicted price.

### Run notebooks

```bash
jupyter notebook notebooks/
```

## Methodology

1. **Data Collection** — Kaggle Laptop Price Dataset (`laptop_price.csv`)
2. **Preprocessing** — Handle missing values, encode categorical variables, normalize numeric features
3. **EDA** — Visualize price distributions and feature correlations
4. **Modeling** — Linear Regression, Decision Tree, Random Forest
5. **Evaluation** — Mean Absolute Error (MAE) and R² score

## Tools & Technologies

- Python 3
- Pandas, NumPy, Scikit-learn
- Matplotlib, Seaborn
- Jupyter Notebook

## Dataset Source

[Kaggle Laptop Price Dataset](https://www.kaggle.com/datasets/ironwolf437/laptop-price-dataset)

The included `data/laptop_price.csv` contains 1,303 laptop records with columns: Company, TypeName, Inches, ScreenResolution, Cpu, Ram, Memory, Gpu, OpSys, Weight, and Price_euros.

## Expected Outcome

A machine learning model capable of predicting laptop prices with reasonable accuracy, helping users estimate fair prices and understand how specifications affect cost.
