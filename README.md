# Wearable Telemetry Stress Classifier: Optimizing High-Stress Recall with LightGBM

An end-to-end, production-grade machine learning pipeline that classifies daily user stress levels (Low, Medium, High) by integrating wearable biometric streams with subjective recovery metrics. 

## 🎯 Project Objective & Business Impact
In health-tech frameworks (e.g., Whoop, Oura, Garmin), missing a critical "High Stress" event is a major pipeline failure that leads to user burnout or unoptimized physical recovery. While default machine learning models optimize for global accuracy, this project focuses on **maximizing High-Stress Recall**—ensuring critical stress states are preemptively caught without entirely destabilizing baseline model precision.

---
## 🛠️ Repository Architecture & Engineering Standards
This repository adheres strictly to production software engineering principles, moving away from loose prototyping notebooks into modular, decoupled Python scripts:

fitness-stress-classifier/
├── config/
│   └── config.yaml          # Centralized hyperparameters, feature maps, and threshold limits
├── data/
│   ├── raw/                 # Immutable source telemetry data
│   └── processed/           # Automated destination pipeline outputs
├── models/
│   └── tuned_lgbm_model.json # Platform-independent, native text model representation
├── notebooks/
│   ├── 1.0-eda-plots.ipynb  # Exploratory Analysis and biomarker tracking
│   └── 2.0-lgbm-tuning.ipynb # Hyperparameter constraint and threshold      evaluation sandbox
├── src/
│   ├── __init__.py          # Python package initialization module
│   ├── data_loader.py       # Automated loading, formatting, and feature engineering
│   ├── train.py             # Model instantiation, stratified splitting, and native export
│   └── predict.py           # Dependency-free recursive JSON tree-traversal pipeline
├── requirements.txt         # Pinned python environment package constraints
└── test_pipeline.py         # Automated production integration test script

---

## 🚀 Advanced Technical Breakthroughs

### 1. Defeating macOS C++ Multi-Threading Deadlocks (Segmentation Fault: 11)
Standard implementations of XGBoost and LightGBM compiled via `pip` routinely trigger unrecoverable `Segmentation fault: 11` memory allocation crashes on Apple Silicon (M-series) Mac architectures. This is caused by a low-level binary conflict where competing mathematical packages overwrite shared OpenMP (`libomp`) memory registers.

**The Solution:** Rather than relying on unstable binary serializers (`joblib`/`pickle`), this project implements a **100% dependency-free inference engine**. The trained LightGBM model is exported natively as a text-based JSON map. A custom recursive function (`predict_tree_leaf`) was engineered to parse the decision nodes line-by-line using pure native Python types. This completely bypassed the broken C++ layer, making the production pipeline **platform-independent** and safe to execute instantly on any system without hardware-specific compiler installations.

### 2. Feature Cannibalization & Mimicking Random Forest Behavior
Exploratory Data Analysis revealed that subjective metrics (`Mood_Score`, `Energy_Level`) heavily dominated tree nodes, "cannibalizing" subtler physiological biomarkers like Heart Rate Variability (`HRV_ms`). To force feature diversity and give physiological indicators a voting voice, the boosting parameters were tightly tuned to mimic Random Forest behavior:
* `colsample_bytree: 0.5` / `feature_fraction: 0.5`: Restricted each split to view only half of available columns.
* `extra_trees: true`: Randomized split thresholds to prevent the gradient booster from settling on greedy thresholds, forcing a more generalized decision boundary over the 8,000+ row dataset.

### 3. Moving the Needle: Strategic Threshold Optimization
By default, LightGBM optimizes for overall accuracy, resulting in a conservative boundary around minority extreme classes. The default model yielded a **High-Stress Recall of only 53%**—missing nearly half of all critical events.

By extracting raw class probabilities via Softmax and executing a vectorized NumPy matrix evaluation loop, a strategic **40% classification threshold** was applied to the High Stress class probability distribution. This targeted adjustment optimization significantly reshaped the performance landscape:


| Metric | Baseline LightGBM Model | Custom 40% Optimized Threshold |
| :--- | :---: | :---: |
| **High Stress Recall** | 53.0% | **80.0%** 🚀 |
| **Low Stress Recall** | 68.0% | **79.0%** |
| **Overall Global Accuracy** | 71.0% | 63.0% |

*Conclusion:* By lowering the risk threshold to 40%, the pipeline secured a **+27% net surge in critical recall**, hitting the optimal "sweet spot" for clinical/burnout tracking safety.

---
## 💻 Quick Start & Verification
To verify that paths, configurations, and inference logic are fully integrated, execute the automated integration test wrapper from your terminal:

```bash
python3 test_pipeline.py
```