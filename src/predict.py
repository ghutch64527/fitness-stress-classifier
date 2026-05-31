import json
import os
import yaml
import numpy as np

# 1. Dynamically resolve the path to your native .txt model file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "..", "config", "config.yaml")

def load_config(config_path=CONFIG_PATH):
    """Safely loads the YAML configuration file into a Python dictionary."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def predict_tree_leaf(node, row_array):
    """Recursively walks down a single JSON tree branch until hitting a terminal leaf node.

    Must be placed here so the main predictor function can call it below.
    """
    # Base Case: If there are no children, we are at a leaf node. Return its score.
    if "left_child" not in node:
        return node["leaf_value"]

    # Step Case: Evaluate the current split rule against the user's data
    feature_index = node["split_feature"]
    split_threshold = node["threshold"]

    if row_array[feature_index] <= split_threshold:
        return predict_tree_leaf(node["left_child"], row_array)
    else:
        return predict_tree_leaf(node["right_child"], row_array)
    
def predict_stress_custom(features_cl):
    """
    Production-grade inference script that reads paths and thresholds 
    directly from config.yaml, ensuring 100% decoupling of code and settings.
    """
     # 2. Load settings from our new YAML file
    config = load_config()
    
    # Resolve the absolute model path listed in the YAML configuration
    model_relative_path = config["paths"]["json_model"]
    model_absolute_path = os.path.join(BASE_DIR, "..", model_relative_path)
    
    # Pull the optimized threshold and labels mapping out of config
    threshold = config["inference"]["high_stress_threshold"]
    labels_map = config["inference"]["labels_mapping"]

    # 3. Load the raw text-based JSON model structure
    with open(model_absolute_path, "r") as f:
        model_data = json.load(f)

    # Convert input data to a safe numeric NumPy matrix
    if hasattr(features_cl, "to_numpy"):
        matrix = features_cl.to_numpy(dtype=np.float32)
    else:
        matrix = np.asarray(features_cl, dtype=np.float32)

    num_classes = model_data["num_class"]
    trees = model_data["tree_info"]
    all_final_predictions = []

    # Process each data row individually
    for row in matrix:
        raw_class_scores = np.zeros(num_classes)

        # Walk through the JSON decision tree branches
        # (Using the recursive predict_tree_leaf function we built earlier)
        for idx, tree in enumerate(trees):
            target_class = idx % num_classes

         # NOTE: We can't use the inner function here without defining it, 
            # assume predict_tree_leaf is imported or written above this block.
            leaf_value = predict_tree_leaf(tree["tree_structure"], row)
            raw_class_scores[target_class] += leaf_value

        exponential_scores = np.exp(raw_class_scores - np.max(raw_class_scores))
        probabilities = exponential_scores / np.sum(exponential_scores)

        # Apply the threshold pulled straight from config.yaml
        if probabilities[2] > threshold:
            final_class = 2
        else:
            final_class = np.argmax(probabilities)

        all_final_predictions.append(labels_map[final_class])

    return all_final_predictions