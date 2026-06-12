import os
import librosa
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def extract_all_features(file_path):
    """
    Hardcoded for 39 features, high-resolution time (hop_length=128), and stability.
    """
    y, sr = librosa.load(file_path, sr=None)

    mfcc_base = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=128, n_fft=512)
    frames = mfcc_base.shape[1]
    width = 9 if frames >= 9 else (frames if frames % 2 != 0 else frames - 1)
    
    if width < 3:
        mfcc_padded = np.pad(mfcc_base, pad_width=((0, 0), (0, 3 - frames)), mode='edge')
        width = 3
    else:
        mfcc_padded = mfcc_base
        
    delta = librosa.feature.delta(mfcc_padded, width=width)
    delta2 = librosa.feature.delta(mfcc_padded, order=2, width=width)
    mfcc_T = mfcc_padded.T
    delta_T = delta.T
    delta2_T = delta2.T
    combined_raw = np.hstack([mfcc_T, delta_T, delta2_T])
    def apply_cmvn(features):
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0)
        return (features - mean) / (std + 1e-8)
    
    return {
        'mfcc_raw': mfcc_T,
        'mfcc_cmvn': apply_cmvn(mfcc_T),
        'combined_raw': combined_raw,
        'combined_cmvn': apply_cmvn(combined_raw)
    }

def build_dataset(data_dir, feature_key='combined_cmvn', val_split=0.2):
    """Processes all .wav files and creates a Train/Val/Test split."""
    dataset = {'train': {d: [] for d in range(10)}, 
               'val': {d: [] for d in range(10)}, 
               'test': {d: [] for d in range(10)}}
    
    spk_1_to_5 = {d: [] for d in range(10)}
    wav_files = [f for f in os.listdir(data_dir) if f.endswith('.wav')]
    
    for filename in tqdm(wav_files, desc=f"Extracting {feature_key}"):
        parts = filename.replace('.wav', '').split('_')
        digit = int(parts[0])
        speaker_id = int(parts[1].replace('speaker', ''))
        
        file_path = os.path.join(data_dir, filename)
        feature_dict = extract_all_features(file_path)
        selected_features = feature_dict[feature_key]
        
        if speaker_id <= 5:
            spk_1_to_5[digit].append(selected_features)
        elif speaker_id == 6:
            dataset['test'][digit].append(selected_features)

    np.random.seed(42)
    for digit in range(10):
        samples = spk_1_to_5[digit]
        indices = np.random.permutation(len(samples))
        split_idx = int((1 - val_split) * len(samples))
        
        dataset['train'][digit] = [samples[i] for i in indices[:split_idx]]
        dataset['val'][digit] = [samples[i] for i in indices[split_idx:]]
        
    return dataset

class KMeans:
    """From-scratch implementation of K-Means clustering."""
    def __init__(self, n_clusters, max_iter=100, tol=1e-4, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids = None

    def fit(self, X):
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        indices = rng.choice(n_samples, self.n_clusters, replace=False)
        self.centroids = X[indices].copy()

        for iteration in range(self.max_iter):
            X_sq = np.sum(X**2, axis=1, keepdims=True)
            C_sq = np.sum(self.centroids**2, axis=1)[np.newaxis, :]
            distances = X_sq + C_sq - 2 * np.dot(X, self.centroids.T)
            labels = np.argmin(distances, axis=1)

            new_centroids = np.zeros_like(self.centroids)
            for k in range(self.n_clusters):
                cluster_points = X[labels == k]
                if len(cluster_points) > 0:
                    new_centroids[k] = np.mean(cluster_points, axis=0)
                else:
                    new_centroids[k] = X[rng.choice(n_samples)]

            shift = np.linalg.norm(self.centroids - new_centroids)
            self.centroids = new_centroids
            if shift < self.tol:
                break
        return self

    def predict(self, X):
        X_sq = np.sum(X**2, axis=1, keepdims=True)
        C_sq = np.sum(self.centroids**2, axis=1)[np.newaxis, :]
        distances = X_sq + C_sq - 2 * np.dot(X, self.centroids.T)
        return np.argmin(distances, axis=1)

def build_codebook(X_train_dict, codebook_size=128):
    print(f"Building Codebook of size {codebook_size} from scratch...")
    all_frames = []
    for digit in range(10):
        if X_train_dict[digit]:
            all_frames.append(np.vstack(X_train_dict[digit]))
            
    all_frames = np.vstack(all_frames)
    kmeans = KMeans(n_clusters=codebook_size)
    kmeans.fit(all_frames)
    return kmeans

def quantize_audio(X_list, kmeans_model):
    discrete_sequences = []
    for X in X_list:
        discrete_seq = kmeans_model.predict(X)
        discrete_sequences.append(discrete_seq)
    return discrete_sequences


def calculate_metrics(true_labels, pred_labels, num_classes=10):
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        cm[t, p] += 1
        
    total_samples = len(true_labels)
    acc = (np.trace(cm) / total_samples) * 100 if total_samples > 0 else 0
    
    rec_dict, prec_dict, f1_dict = {}, {}, {}
    for i in range(num_classes):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
        
        rec_dict[i] = rec * 100
        prec_dict[i] = prec * 100
        f1_dict[i] = f1 * 100
        
    return acc, rec_dict, prec_dict, f1_dict, cm

def save_experiment_dashboard(exp_name, val_acc, test_acc, val_cm, test_cm, test_rec, test_prec, test_f1, save_path):
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(f"Experiment: {exp_name}\nVal Accuracy: {val_acc:.2f}%  |  Test Accuracy: {test_acc:.2f}%", fontsize=22, fontweight='bold')

    ax1 = plt.subplot(2, 2, 1)
    sns.heatmap(val_cm, annot=True, fmt='d', cmap='Blues', ax=ax1, xticklabels=range(10), yticklabels=range(10))
    ax1.set_title("Validation Confusion Matrix", fontsize=16, pad=15)
    ax1.set_xlabel("Predicted Digit"); ax1.set_ylabel("True Digit")

    ax2 = plt.subplot(2, 2, 2)
    sns.heatmap(test_cm, annot=True, fmt='d', cmap='Greens', ax=ax2, xticklabels=range(10), yticklabels=range(10))
    ax2.set_title("Test Confusion Matrix (Speaker 6)", fontsize=16, pad=15)
    ax2.set_xlabel("Predicted Digit"); ax2.set_ylabel("True Digit")

    ax3 = plt.subplot(2, 1, 2)
    digits = np.arange(10)
    width = 0.25
    ax3.bar(digits - width, [test_rec[i] for i in digits], width, label='Recall(%)', color='#4C72B0')
    ax3.bar(digits, [test_prec[i] for i in digits], width, label='Precision(%)', color='#55A868')
    ax3.bar(digits + width, [test_f1[i] for i in digits], width, label='F1-Score(%)', color='#C44E52')
    ax3.set_xlabel('Digit',fontsize=12)
    ax3.set_ylabel('in %',fontsize=12)
    ax3.set_title("Per-Digit Performance on Test Set", fontsize=18, pad=15)
    ax3.set_xticks(digits)
    ax3.set_ylim(0, 105)
    ax3.legend(loc='lower right', fontsize=12)
    ax3.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout(rect=[0, 0.03, 1, 0.93]) 
    plt.savefig(save_path)
    plt.close()

def plot_gmm_vs_hmm(gmm_acc, hmm_acc, save_path):
    plt.figure(figsize=(8, 6))
    bars = plt.bar(['GMM', 'HMM (Discrete)'], [gmm_acc, hmm_acc], color=['gray', 'blue'])
    plt.title('Architecture Comparison: Test Accuracy', fontsize=16)
    plt.ylabel('Accuracy (%)')
    plt.ylim(0, 105)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval:.2f}%', ha='center', va='bottom', fontsize=12)
        
    plt.savefig(save_path)
    plt.close()