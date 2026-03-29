# Spam E-Mail Detection

An end-to-end spam email classification system with a modular pipeline architecture. Multiple machine learning models are trained and compared, with the best performer (SVM) selected for deployment via a **FastAPI** backend and **Streamlit** frontend.

## Features

- Modular pipeline: data ingestion → transformation → model training → prediction
- Evaluates 5 classifiers: SVM, Logistic Regression, Random Forest, Decision Tree, KNN
- Automated model comparison with cross-validation and detailed metric CSVs
- Hyperparameter tuning with best parameters logged to output artifacts
- FastAPI REST endpoint for programmatic predictions
- Streamlit UI for interactive spam/ham classification
- Versioned model and feature artifacts under `outputs/`

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Scikit-learn | ML models, TF-IDF vectorizer & evaluation |
| FastAPI | REST API for predictions |
| Uvicorn | ASGI server |
| Streamlit | Interactive web UI |
| BeautifulSoup4 | Email HTML parsing |
| Pandas | Data manipulation |

## Project Structure

```
spam-email-detection/
├── src/
│   ├── components/             # Data ingestion, transformation, model training
│   ├── pipeline/               # Training & prediction pipelines
│   ├── config/config.py        # Configuration settings
│   └── utils/                  # Logging, state management, utilities
├── data/
│   ├── dataset/dataset.csv     # Labeled spam/ham dataset
│   └── models/v1/              # Serialized model & feature extractor
├── outputs/                    # Timestamped training run artifacts & metrics
├── Notebook Experiments/       # Exploration notebook
├── app.py                      # FastAPI / Streamlit application
├── pyproject.toml              # Project metadata
└── requirements.txt            # Python dependencies
```

## Getting Started

### Prerequisites

- Python 3.10+

### Installation

```bash
git clone https://github.com/smunir25/general-ai-spam-e-mail-detection.git
cd general-ai-spam-e-mail-detection
pip install -r requirements.txt
```

### Run Training Pipeline

```bash
python src/pipeline/training_pipeline.py
```

### Run the App

```bash
python app.py
```

Or for Streamlit UI:

```bash
streamlit run app.py
```

## Models Evaluated

| Model | Notes |
|-------|-------|
| SVM | Best performer — selected for deployment |
| Logistic Regression | Strong baseline |
| Random Forest | Ensemble method |
| Decision Tree | Interpretable classifier |
| KNN | Distance-based classifier |

## License

This project is licensed under the MIT License.
