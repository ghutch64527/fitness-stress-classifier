import numpy as np
from src.predict import predict_stress_custom

def test_single_row_prediction():
    print("🔄 Initializing light, memory-safe integration test...")

    # Define your exact 17 feature values as raw numeric lists (NO Pandas)
    # Gender is pre-coded as 1.0 (Male)
    mock_row = [[
        32.0,  # Age
        45.0,  # Training_Duration_Min
        3.0,   # Training_Intensity
        7.5,   # Sleep_Duration_Hours
        150.0, # Caffeine_Intake_mg
        62.0,  # Resting_Heart_Rate
        55.0,  # HRV_ms
        8.0,   # Mood_Score
        2.0,   # Muscle_Soreness
        7.0,   # Energy_Level
         1.0,   # Gender (Pre-coded 0/1 numeric)
        82.0,  # Recovery_Score
        0.0,   # Training_Type_Cardio
        1.0,   # Training_Type_HIIT
        0.0,   # Training_Type_Strength
        0.0,   # Training_Type_Yoga
        4.2    # Bio_Strain_Index
    ]]

    # Convert directly to a safe, contiguous NumPy float matrix
    features_matrix = np.array(mock_row, dtype=np.float32)
    

    
    try:
        print("🤖 Sending numeric matrix directly to prediction function...")
        predictions = predict_stress_custom(features_matrix)
        print(f"✅ Success! Predicted Stress Level: {predictions}")
        print("🎉 Pipeline integration test passed perfectly.")

    except Exception as e:
        print(f"\n❌ TEST FAILED: Pipeline crashed with error:\n{str(e)}")

if __name__ == "__main__":
    test_single_row_prediction()