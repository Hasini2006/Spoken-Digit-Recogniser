import os
import pickle
import numpy as np
import pandas as pd
from gmm import GaussianMixtureModel
from hmm import DiscreteHiddenMarkovModel
from utils import (build_dataset, build_codebook, quantize_audio, calculate_metrics, save_experiment_dashboard, plot_gmm_vs_hmm)

results_dir = "./results"
os.makedirs(results_dir , exist_ok=True)

gmm_experiments = [
    {'name': 'GMM_K2', 'k_components': 2, 'max_iter': 50},
    {'name': 'GMM_K4', 'k_components': 4, 'max_iter': 50},
    {'name': 'GMM_K8', 'k_components': 8, 'max_iter': 50}
]

hmm_experiments = [
    {'name': 'Discrete_HMM_N5_V64',  'n_states': 5, 'vocab_size': 64,  'max_iter': 30},
    {'name': 'Discrete_HMM_N5_V128', 'n_states': 5, 'vocab_size': 128, 'max_iter': 30},
    {'name': 'Discrete_HMM_N7_V128', 'n_states': 7, 'vocab_size': 128, 'max_iter': 30}
]

def run_inference(models_dict, data_split):
    true_labels, pred_labels = [], []
    for true_digit in range(10):
        if not data_split[true_digit]: 
            continue
        for item in data_split[true_digit]:
            scores = [models_dict[m].score(item) for m in range(10)]
            pred_labels.append(np.argmax(scores))
            true_labels.append(true_digit)
    return calculate_metrics(true_labels, pred_labels)

print(f"{'='*50}\nDATA LOADING\n{'='*50}")

raw_data_dir = "Data/recordings"          
cache_file = "Data/dataset_39_cmvn.pkl"   
target_feat = 'combined_cmvn' 

if os.path.exists(cache_file):
    print(f"Found cached data at {cache_file}. Loading into memory...")
    with open(cache_file, 'rb') as f:
        dataset = pickle.load(f)
    print("Data loaded successfully.")
else:
    print(f"No cache found. Extracting '{target_feat}' from audio files...")
    if not os.path.exists(raw_data_dir) or len(os.listdir(raw_data_dir)) == 0:
        raise FileNotFoundError(f"CRITICAL: No files found in '{raw_data_dir}'.")
        
    dataset = build_dataset(raw_data_dir, feature_key=target_feat, val_split=0.2)
    
    with open(cache_file, 'wb') as f:
        pickle.dump(dataset, f)
    print(f"\nExtraction complete. Cached data saved to {cache_file}")

if len(dataset['train'][0]) == 0:
    if os.path.exists(cache_file):
        os.remove(cache_file)
    raise ValueError("Check folder path.")

sample_matrix = dataset['train'][0][0]
print(f"Sample Matrix Shape: {sample_matrix.shape} (Time x Features)")

master_results = []
best_gmm_acc = 0.0
best_hmm_acc = 0.0

print(f"\n{'='*50}\n GMM EXPERIMENTS\n{'='*50}")

for exp in gmm_experiments:
    print(f"\n--- Running: {exp['name']} ---")
    models = {}
    
    for digit in range(10):
        X_train_stacked = np.vstack(dataset['train'][digit])
        gmm = GaussianMixtureModel(n_components=exp['k_components'], max_iter=exp['max_iter'])
        gmm.fit(X_train_stacked)
        models[digit] = gmm
    os.makedirs("./results", exist_ok=True)
    with open(f"./results/gmm_models_{exp['name']}.pkl", "wb") as f:
        pickle.dump(models, f)
    print(f"Saved {exp['name']} models to disk!")
        
    val_acc, val_rec, val_prec, val_f1, val_cm = run_inference(models, dataset['val'])
    test_acc, test_rec, test_prec, test_f1, test_cm = run_inference(models, dataset['test'])
    
    print(f"Val Acc: {val_acc:.2f}% | Test Acc: {test_acc:.2f}%")
    best_gmm_acc = max(best_gmm_acc, test_acc)
    
    dash_path = os.path.join(results_dir, f"Dashboard_{exp['name']}.png")
    save_experiment_dashboard(exp['name'], val_acc, test_acc, val_cm, test_cm, test_rec, test_prec, test_f1, dash_path)
    
    master_results.append({
        'Architecture': 'GMM', 'Experiment': exp['name'], 
        'Val Accuracy': round(val_acc, 2), 'Test Accuracy': round(test_acc, 2)
    })


print(f"\n{'='*50}\nDISCRETE HMM EXPERIMENTS\n{'='*50}")

codebooks = {} 

for exp in hmm_experiments:
    print(f"\n--- Running: {exp['name']} ---")
    v_size = exp['vocab_size']
    
    if v_size not in codebooks:
        codebooks[v_size] = build_codebook(dataset['train'], codebook_size=v_size)
    
    kmeans_model = codebooks[v_size]
    quantized_dataset = {'train': {}, 'val': {}, 'test': {}}
    
    for split in ['train', 'val', 'test']:
        for digit in range(10):
            quantized_dataset[split][digit] = quantize_audio(dataset[split][digit], kmeans_model)
            
    models = {}
    for digit in range(10):
        obs_list = quantized_dataset['train'][digit]
        hmm = DiscreteHiddenMarkovModel(n_states=exp['n_states'], n_observations=v_size, max_iter=exp['max_iter'])
        hmm.fit(obs_list)
        models[digit] = hmm
    os.makedirs("./results", exist_ok=True)
    with open(f"./results/hmm_models_{exp['name']}.pkl", "wb") as f:
        pickle.dump(models, f)
    with open(f"./results/kmeans_codebook_V{exp['vocab_size']}.pkl", "wb") as f:
        pickle.dump(kmeans_model, f)
        
    val_acc, val_rec, val_prec, val_f1, val_cm = run_inference(models, quantized_dataset['val'])
    test_acc, test_rec, test_prec, test_f1, test_cm = run_inference(models, quantized_dataset['test'])
    
    print(f"Val Acc: {val_acc:.2f}% | Test Acc: {test_acc:.2f}%")
    best_hmm_acc = max(best_hmm_acc, test_acc)
    
    dash_path = os.path.join(results_dir, f"Dashboard_{exp['name']}.png")
    save_experiment_dashboard(exp['name'], val_acc, test_acc, val_cm, test_cm, test_rec, test_prec, test_f1, dash_path)
    
    master_results.append({
        'Architecture': 'Discrete HMM', 'Experiment': exp['name'], 
        'Val Accuracy': round(val_acc, 2), 'Test Accuracy': round(test_acc, 2)
    })


print(f"\n{'='*50}\nFINAL EXPERIMENT REPORT\n{'='*50}")
df = pd.DataFrame(master_results)
print(df.to_string(index=False))

comp_path = os.path.join(results_dir, "Final_GMM_vs_HMM_Comparison.png")
plot_gmm_vs_hmm(best_gmm_acc, best_hmm_acc, comp_path)