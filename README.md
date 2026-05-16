# 🌍 Real-Time Air Quality Prediction

An end-to-end Machine Learning pipeline and interactive Streamlit dashboard for forecasting air quality sensor readings (such as PM2.5 and Ozone) based on the UCI Air Quality Dataset.

This project encompasses data loading, feature engineering, sequence generation, sequential multi-model training (Sklearn & Keras Keras), and a modern web application for visual analysis and real-time inference.

## 🚀 Features

- **Automated Training Pipeline**: `src/train.py` orchestrates the entire ML lifecycle from raw data to saved models, scalers, and metric plots.
- **Multiple Architectures**: Compares 6 distinct model types on the same test sets:
  - Linear Regression
  - Random Forest
  - Simple LSTM
  - Stacked LSTM
  - Bidirectional LSTM
  - CNN-LSTM
- **Production-Ready Dashboard**: A robust, multi-page Streamlit application (`app/streamlit_app.py`) featuring:
  - High-level project metrics overview.
  - Interactive Plotly comparison charts isolating model R², RMSE, MAE.
  - Data distribution and correlation heatmap analysis.
  - An interactive prediction panel using custom inputs or sample sequences from the test set.

## 📂 Project Structure

```text
air_quality_prediction/
├── app/                  # Streamlit dashboard components and main execution file
│   ├── components/       # UI components (sidebar, prediction panel, visualizations)
│   ├── utils/            # Shared data loading & model-loading utilities
│   └── streamlit_app.py  # MAIN DASHBOARD ENTRY POINT
├── data/                 # Raw and processed data & engineered sequences
├── models/               # Saved trained checkpoints (.h5 / .keras / .joblib)
├── outputs/              # Saved history, testing metrics, and output figures
├── src/                  # Core ML pipeline
│   ├── data_loader.py    # UCI Dataset loader
│   ├── evaluate.py       # Metrics and graph generation function
│   ├── feature_engineering.py 
│   ├── models.py         # Keras Architecture definitions
│   ├── preprocessing.py  # Scaling and sliding-window generation
│   └── train.py          # MAIN TRAINING PIPELINE ENTRY POINT
└── requirements.txt      # Python dependencies
```

## 🛠️ Installation & Setup

1. **Clone and navigate to the project directory:**
   ```bash
   cd /Users/adityayadav/ML_PROJECTS/air_quality_prediction
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On macOS/Linux
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 🧠 Training the Models

To execute the entire data processing and model training pipeline from scratch, run the master script:

```bash
python src/train.py
```
This will automatically generate the sequences, train all 6 models, and persist the best weights and evaluation charts to the `models/` and `outputs/` directories respectively.

## 📊 Running the Dashboard

Once models are trained, launch the interactive UI to explore the capabilities:

```bash
streamlit run app/streamlit_app.py
```

The app will open automatically in your browser at **http://localhost:8501**.

## 💡 Tech Stack
- **Python 3.12+**
- **Data & ML**: `NumPy`, `Pandas`, `Scikit-Learn`, `TensorFlow/Keras`
- **Visualization**: `Plotly`, `Matplotlib`, `Seaborn`
- **Frontend App**: `Streamlit` with modern custom CSS styling
