import os
import yaml
import pandas as pd

# Resolve config path relative to this script file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "..", "config", "config.yaml")

def load_config(config_path=CONFIG_PATH):
    """Safely loads the central configuration YAML file into a Python dictionary."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)
    
def run_data_pipeline():
    """
    Loads raw fitness telemetry, automates feature engineering, 
    maps categorical fields, and saves the cleaned asset to data/processed/.
    """
    config = load_config()
    
    # 1. Resolve local absolute paths
    raw_path = os.path.join(BASE_DIR, "..", config["paths"]["raw_data"])
    processed_path = os.path.join(BASE_DIR, "..", config["paths"]["processed_data"])
    
    print(f"🔄 Loading raw data from: {raw_path}")
    df = pd.read_csv(raw_path)

    # 2. FEATURE ENGINEERING: Calculate missing Bio_Strain_Index on the fly
    if "Bio_Strain_Index" not in df.columns:
        print("⚙️ Engineering feature: Bio_Strain_Index (Duration * Intensity)")
        df["Bio_Strain_Index"] = df["Training_Duration_Min"] * df["Training_Intensity"]
        
    # 3. CATEGORICAL ENCODING: Expand training type string column into dummy flags
    if "Training_Type" in df.columns:
        print("⚙️ One-Hot Encoding categorical tracking column: Training_Type")
        df = pd.get_dummies(df, columns=["Training_Type"], prefix="Training_Type", dtype=int)
        
    # 4. GENDER ALIGNMENT: Ensure Gender maps cleanly to binary integer values (0/1)
    if "Gender" in df.columns and df["Gender"].dtype == 'object':
        print("⚙️ Mapping string Gender values to binary integers")
        gender_map = {"Female": 0, "Male": 1}
        df["Gender"] = df["Gender"].astype(str).map(gender_map).fillna(0).astype(int)

    # 5. TARGET LABELS SPECIFICATION: Secure case-insensitive text integer mapping
    target_col = config["features"]["target"]
    if target_col in df.columns and df[target_col].dtype == 'object':
        print(f"⚙️ Mapping target labels '{target_col}' to distinct numeric indices")
        target_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
        df[target_col] = df[target_col].astype(str).map(target_mapping)
        
    # Drop any leftover rows that failed label constraints
    df = df.dropna(subset=[target_col])
    
    # 6. EXPORT CLEANSED DATASET
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)
    print(f"✅ Production data layer synchronized successfully at: {processed_path}\n")
    return df

if __name__ == "__main__":
    run_data_pipeline()