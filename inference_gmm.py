import os
import pickle
import numpy as np

from utils import extract_all_features

def predict_spoken_digit(audio_filename, models):
    try:
        feature_dict = extract_all_features(audio_filename)
        model_input = feature_dict['combined_cmvn']
    except Exception as e:
        raise RuntimeError(f"Failed to extract features from {audio_filename}. Error: {e}")
    scores = {}
    for digit in range(10):
        scores[digit] = models[digit].score(model_input)
    predicted_digit = max(scores, key=scores.get)
    
    return predicted_digit

if __name__ == "__main__":

    model_path = "./results/gmm_models_GMM_K8.pkl" 
    test_audio = "Data/recordings/0_speaker6_1.wav" 
    
    if not os.path.exists(model_path):
        print(f"ERROR: Cannot find model at {model_path}.")
        print("Did you remember to add the pickle saving block to main.py and run it?")
    elif not os.path.exists(test_audio):
        print(f"ERROR: Cannot find test audio at {test_audio}.")
    else:
        print("Loading GMM models into memory...")
        with open(model_path, "rb") as f:
            trained_models = pickle.load(f)
            
        prediction = predict_spoken_digit(
            audio_filename=test_audio, 
            models=trained_models
        )
        print(f"\n{'='*30}")
        print(f"System Prediction: Digit {prediction}")