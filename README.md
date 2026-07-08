# drilling-data-ml-pipeline
Machine Learning and Deep Learning pipeline for simulated drilling data prediction.
# 🛢️ DrillIntel-AI: High-Fidelity Deep Learning Pipeline for Intelligent Drilling & Lithology Analytics

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Oil & Gas](https://img.shields.io/badge/Industry-Oil%20%26%20Gas-00529B?style=for-the-badge)

## 📖 Overview
**DrillIntel-AI** is an end-to-end, industrial-grade AI pipeline developed during my R&D residency at **PetroPalatus**. The project focuses on transforming raw, high-frequency drilling telemetry (MWD/LWD) into actionable geological and operational insights. 
Confidentiality Note: This repository showcases the framework and pipeline logic developed during my R&D residency. To adhere to corporate governance and data protection policies, sensitive field results, proprietary model weights, and raw datasets are excluded from this public version.

By integrating Unsupervised Clustering with Hybrid Deep Learning architectures (CNN-LSTM & Transformers), the system achieves multi-target objectives:
- **Lithology Classification:** Real-time identification of geological formations.
- **Operational Forecasting:** Predictive modeling for Rate of Penetration (ROP) and Pore Pressure.
- **Anomaly Detection:** Identifying drilling dysfunctions and non-productive time (NPT) patterns.

## 📊 Dataset & Geological Scope
To adhere to strict data governance and corporate confidentiality, this project utilizes a **High-Fidelity Synthetic Dataset** that mirrors the geological complexity of Middle Eastern (specifically Iranian) oil fields.

### Key Dataset Statistics:
- **Total Records:** 15,552,000 (representing 6 months of continuous 1Hz drilling).
- **Scale:** Distributed across 16 CSV chunks (1M rows each) for memory-efficient ETL.
- **Simulated Formations:** Modeling distinct physical properties of:
  - *Gachsaran* (Anhydrite/Shale)
  - *Asmari* (Limestone/Dolomite)
  - *Pabdeh/Kazhdumi* (Source Rock Shales)
  - *Dahram* (Deep Carbonate Gas Reservoirs)
- **Features:** 40+ parameters including Drilling Mechanics (WOB, RPM), MWD (Shock, Vibration), and LWD (Gamma Ray, Resistivity, Porosity).

## 🧠 Model Architecture

The pipeline follows a tiered hierarchy to ensure both robustness and high performance:

### Phase 1: Feature Engineering & Baseline (ML)
- **XGBoost & Random Forest:** Used to establish a performance baseline and perform **Feature Importance Analysis** to identify the most predictive sensors for lithology.
- **Dimensionality Reduction:** Implementation of **PCA** for noise attenuation in multi-channel sensor logs.

### Phase 2: Unsupervised Discovery
- **K-Means & GMM:** Clustering operational regimes to label drilling behaviors without supervision.
- **Autoencoders:** Latent space representation for detecting mechanical anomalies through reconstruction error.

### Phase 3: Temporal Deep Learning (DL)
- **1D-CNN:** Capturing local spatial features and sudden "break-points" in formation changes.
- **LSTM / GRU:** Modeling long-term depth dependencies and time-series trends.
- **Hybrid CNN-LSTM:** The core architecture combining convolutional feature extraction with recurrent memory for superior multi-channel forecasting.

### Phase 4: State-of-the-Art (SOTA)
- **Temporal Fusion Transformer (TFT):** Implementing attention-based models to handle long-range dependencies and interpret variable importance across different time horizons.

## Repository Structure
```text
drilling-project/
├── analysis/
│   ├── unsupervised_eda.py
│   └── results/
├── chunks/
│   └── dataset_chunk_*.csv
├── cleaned_chunks/
│   └── clean_dataset_chunk_*.csv
├── data/
│   ├── drilling_data.csv
│   ├── drilling_data_enriched.csv
│   ├── Historical_Data.csv
│   ├── dl_X.npy
│   ├── dl_y.npy
│   └── unsupervised/
├── features/
│   └── features_all.npz
├── models/
│   ├── checkpoints_grd/
│   ├── checkpoints_lstm/
│   ├── train_random_forest.py
│   ├── train_xgboost.py
│   ├── train_hist_gradient_boosting.py
│   ├── train_cnn_lstm.py
│   ├── train_deepar.py
│   ├── train_tft.py
│   ├── unsupervised_enrich.py
│   ├── *.pkl
│   └── *.keras
├── results/
│   ├── anomaly_detection.png
│   ├── lithology_clusters.png
│   ├── transition_zones.png
│   ├── model_comparison.png
│   └── trained artifacts
├── windows/
│   └── windows_dataset_chunk_*.npz
├── feature_engineering.py
├── generate_data.py
├── prepare_dl_windows.py
├── preprocess_stage1.py
├── train_hist_gradient_boosting.py
├── train_random_forest.py
└── train_xgboost.py


## ⚙️ Installation & Requirements
```bash
# Clone the repository
git clone https://github.com/saminsaki/drilling-data-ml-pipeline.git
cd drilling-data-ml-pipeline

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
