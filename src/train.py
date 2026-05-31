import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from lightgbm import LGBMClassifier

# Import your helper data loader module logic directly
from src.data_loader import run_data_pipeline, load_config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def execute_model_training():
    """
    Orchestrates the data separation, initializes single-core LightGBM modeling constraints, 
    trains the classifier, and writes the tree metadata structures natively to JSON.
    """
    # 1. Synchronize data processing layers automatically
    df = run_data_pipeline()
    config = load_config()
    
    # 2. Extract feature sets and target columns outlined inside config.yaml
    all_features = config["features"]["numerical"]
    target_col = config["features"]["target"]
    
    X = df[all_features]
    y = df[target_col].astype(int)

     # 3. Create a stratified 80/20 train/test data split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 4. Pull your explicit hyperparameter numbers directly from config parameters
    params = config["model_parameters"]
    print("🤖 Initializing Mac-safe, Tuned LightGBM Classifier configuration...")

    model = LGBMClassifier(
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        num_leaves=params["num_leaves"],
        min_child_samples=params["min_child_samples"],
        colsample_bytree=params["colsample_bytree"],
        extra_trees=params["extra_trees"],
        class_weight='balanced',
        objective='multiclass',
        num_class=3,
        n_jobs=1,  # Hard locked to 1 core to prevent macOS C++ training freezes
        random_state=42,
        verbose=-1
    )

    # 5. Model execution and training
    print("🏋️‍♂️ Training model on wearable health metrics...")
    model.fit(X_train, y_train)
    
    # 6. Basic validation evaluation check (Using standard single-thread predictions)
    y_probs = model.predict_proba(X_test, num_threads=1)
    y_preds = np.argmax(y_probs, axis=1)
    
    print("\n📊 --- Baseline Model Performance Report (Before Threshold Tuning) ---")
    print(f"Overall Test Accuracy: {accuracy_score(y_test, y_preds):.2%}\n")
    print(classification_report(y_test, y_preds, target_names=["Low", "Medium", "High"]))
    
    # 7. NATIVE EXPORT: Save structural layout parameters directly to JSON text mappings
    # This prevents any binary joblib/pickle compilation errors on your Mac!
    model_relative_path = config["paths"]["json_model"]
    model_absolute_path = os.path.join(BASE_DIR, "..", model_relative_path)
    
    os.makedirs(os.path.dirname(model_absolute_path), exist_ok=True)
    model_json = model.booster_.dump_model()

    with open(model_absolute_path, "w") as f:
        json.dump(model_json, f, indent=2)
        
    print(f"🎉 Model structure successfully exported to: {model_absolute_path}")
    print("🚀 Pipeline deployment is complete.")

if __name__ == "__main__":
    execute_model_training()
    

