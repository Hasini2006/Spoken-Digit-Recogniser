import librosa
import numpy as np

def extract_all_features(file_path, n_mfcc=13, hop_length=512):
    """
    Extracts MFCCs, Deltas, and Double Deltas from an audio file, 
    and applies CMVN. Returns a dictionary of all variations separately.
    
    Parameters:
    - file_path: Path to the .wav file.
    - n_mfcc: Number of MFCCs to extract (usually 13 or 20).
    - hop_length: Number of samples between successive frames.
    
    Returns:
    - Dictionary containing 'mfcc', 'delta', 'delta2', 'combined_raw', and 'combined_cmvn'.
      All matrices are returned in shape (Time_Steps, Features).
    """
    # 1. Load the audio
    y, sr = librosa.load(file_path, sr=None)
    
    # 2. Base MFCC Extraction (Shape: n_mfcc x Time)
    mfcc_base = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
    
    # 3. Safe Delta Calculation (Protects against extremely short audio files)
    frames = mfcc_base.shape[1]
    width = 9 if frames >= 9 else (frames if frames % 2 != 0 else frames - 1)
    
    if width < 3:
        # Pad the audio if it's less than 3 frames to prevent librosa crash
        mfcc_padded = np.pad(mfcc_base, pad_width=((0, 0), (0, 3 - frames)), mode='edge')
        width = 3
    else:
        mfcc_padded = mfcc_base
        
    # Calculate velocity (Delta) and acceleration (Double Delta)
    delta = librosa.feature.delta(mfcc_padded, width=width)
    delta2 = librosa.feature.delta(mfcc_padded, order=2, width=width)
    
    # 4. Transpose all arrays so Time is the rows (Shape: Time x n_mfcc)
    mfcc_T = mfcc_padded.T
    delta_T = delta.T
    delta2_T = delta2.T
    
    # 5. Stack into the 39-feature raw matrix
    combined_raw = np.hstack([mfcc_T, delta_T, delta2_T])
    
    # 6. CMVN Helper Function
    def apply_cmvn(features):
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0)
        # Add 1e-8 to prevent division by zero in absolute silence
        return (features - mean) / (std + 1e-8)
    
    # 7. Package everything into a clean dictionary
    feature_dict = {
        # Individual unnormalized components
        'mfcc_raw': mfcc_T,
        'delta': delta_T,
        'delta2': delta2_T,
        
        # Base MFCCs with CMVN (13 features)
        'mfcc_cmvn': apply_cmvn(mfcc_T),
        
        # The ultimate stacked matrices (39 features)
        'combined_raw': combined_raw,
        'combined_cmvn': apply_cmvn(combined_raw)
    }
    
    return feature_dict