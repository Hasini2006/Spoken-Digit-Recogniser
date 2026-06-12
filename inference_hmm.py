import os
import pickle
import numpy as np
from utils import extract_all_features

def predict_spoken_digit_hmm(audio_filename, models, kmeans_codebook):
    try:
        feature_dict = extract_all_features(audio_filename)
        continuous_features = feature_dict['combined_cmvn']
    except Exception as e:
        raise RuntimeError
    discrete_sequence = kmeans_codebook.predict(continuous_features)
    scores = {}
    for digit in range(10):
        scores[digit] = models[digit].score(discrete_sequence)
    predicted_digit = max(scores, key=scores.get)
    return predicted_digit
if __name__ == "__main__":
    model_path = "./results/hmm_models_Discrete_HMM_N5_V128.pkl" 
    codebook_path = "./results/kmeans_codebook_V128.pkl" 
    test_audio = "Data/recordings/0_speaker6_1.wav" 
    
    if not os.path.exists(model_path):
        print(f"ERROR: Cannot find model at {model_path}.")
    elif not os.path.exists(codebook_path):
        print(f"ERROR: Cannot find codebook at {codebook_path}.")
    elif not os.path.exists(test_audio):
        print(f"ERROR: Cannot find test audio at {test_audio}.")
    else:
        print("Loading HMM models and Codebook into memory...")
        with open(model_path, "rb") as f:
            trained_models = pickle.load(f)
            
        with open(codebook_path, "rb") as f:
            codebook = pickle.load(f)
        prediction = predict_spoken_digit_hmm(
            audio_filename=test_audio, 
            models=trained_models,
            kmeans_codebook=codebook
        )
        print(f"\n{'='*30}")
        print(f"System Prediction: Digit {prediction}")
        print(f"{'='*30}\n")