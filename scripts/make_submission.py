import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from helpers.data import load_processed_data
from helpers.submission import build_submission, save_submission

# Constants
MODELS_DIR = Path("models/current")
EMBEDDINGS_DIR = Path("embeddings/e5")
SUBMISSIONS_DIR = Path("submissions")

def prepare_features(p, h):
    return np.hstack([
        p, 
        h, 
        np.abs(p - h), 
        p * h
    ])

def main():
    parser = argparse.ArgumentParser(description="Generate Kaggle submission using stacked model.")
    parser.add_argument("--output", type=str, default="submission.csv", help="Name of the output submission file.")
    args = parser.parse_args()

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Test Data and Embeddings
    print("Checking for required files...")
    required_files = [
        EMBEDDINGS_DIR / "test_premise.npy",
        EMBEDDINGS_DIR / "test_hypothesis.npy",
        MODELS_DIR / "label_encoder.joblib",
        MODELS_DIR / "meta_model.joblib",
        MODELS_DIR / "base_xgboost.joblib",
        MODELS_DIR / "base_lightgbm.joblib",
        MODELS_DIR / "base_svm.joblib",
    ]
    
    for f in required_files:
        if not f.exists():
            raise FileNotFoundError(f"Required file not found: {f}. Did you run generate_embeddings.py and train_stacked.py?")

    print("Loading test data and embeddings...")
    _, _, test_df = load_processed_data()
    
    test_p = np.load(EMBEDDINGS_DIR / "test_premise.npy")
    test_h = np.load(EMBEDDINGS_DIR / "test_hypothesis.npy")
    
    # 2. Prepare Base Features
    print("Preparing features...")
    x_test = prepare_features(test_p, test_h)
    
    # 3. Load Label Encoder and Encode Language
    print("Encoding language...")
    le = joblib.load(MODELS_DIR / "label_encoder.joblib")
    test_lang = le.transform(test_df['lang_abv']).reshape(-1, 1)
    
    # 4. Generate Base Model Predictions (probabilities)
    print("Generating base model predictions...")
    meta_test_list = []
    for m_name in ['xgboost', 'lightgbm', 'svm']:
        print(f"Loading and predicting with: {m_name}")
        m = joblib.load(MODELS_DIR / f"base_{m_name}.joblib")
        # Ensure the classes are [0, 1, 2]
        if not np.array_equal(m.classes_, np.array([0, 1, 2])):
             print(f"Warning: Model {m_name} has classes {m.classes_}, expected [0, 1, 2]")
        
        probs = m.predict_proba(x_test)
        meta_test_list.append(probs)
        
    x_meta_test = np.hstack(meta_test_list + [test_lang])
    
    # 5. Predict with Meta-Model
    print("Predicting with meta-model...")
    meta_model = joblib.load(MODELS_DIR / "meta_model.joblib")
    test_preds = meta_model.predict(x_meta_test)
    
    # 6. Build and Save Submission
    print("Building submission...")
    submission = build_submission(test_df, test_preds)
    output_path = SUBMISSIONS_DIR / args.output
    save_submission(submission, output_path)
    
    print(f"Submission saved to {output_path}")

if __name__ == "__main__":
    main()
