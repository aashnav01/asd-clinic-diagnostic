import librosa
import numpy as np
import pandas as pd
import os
import noisereduce as nr
from scipy.stats import linregress
from scipy.io import savemat
import warnings

warnings.filterwarnings('ignore')

def extract_asd_speech_features(file_path, label, sr=16000):
    # 1. Load and Denoise (Essential for your background noise)
    y, sr = librosa.load(file_path, sr=sr)
    y_denoised = nr.reduce_noise(y=y, sr=sr, stationary=False)
    
    # 2. Trim Silence
    yt, _ = librosa.effects.trim(y_denoised, top_db=25)
    if len(yt) < sr * 2: yt = np.pad(yt, (0, sr*2 - len(yt)), mode='constant')
    
    # 3. Framing: 40ms windows, 75% overlap (ASDSpeech paper)
    frame_length = int(0.04 * sr)
    hop_length = int(frame_length * 0.25)
    
    features = []
    for i in range(0, len(yt) - frame_length, hop_length):
        frame = yt[i:i+frame_length]
        if np.max(np.abs(frame)) < 0.01: continue # Skip near-silence
            
        f_feat = {}
        
        # A. PITCH & JITTER (Prosody)
        # Using a child-specific range to ignore adult voices
        f0 = librosa.yin(frame, fmin=200, fmax=600, sr=sr) 
        f0 = f0[~np.isnan(f0)]
        if len(f0) > 0:
            f_feat['pitch_mean'] = np.mean(f0)
            f_feat['pitch_std'] = np.std(f0)
            f_feat['jitter'] = np.mean(np.abs(np.diff(f0))) / (np.mean(f0) + 1e-10)
        else:
            f_feat.update({'pitch_mean': 0, 'pitch_std': 0, 'jitter': 0})

        # B. SPECTRAL SLOPES (Vocal Effort - Key from PDF)
        D = np.abs(librosa.stft(frame))
        freqs = librosa.fft_frequencies(sr=sr)
        for band, low, high in [('low', 20, 500), ('high', 500, 1500)]:
            mask = (freqs >= low) & (freqs <= high)
            spec = D[mask, :].mean(axis=0)
            if len(spec) > 1:
                f_feat[f'slope_{band}'] = linregress(np.arange(len(spec)), np.log(spec + 1e-10)).slope
            else: f_feat[f'slope_{band}'] = 0

        # C. FORMANT RATIO (Articulatory markers)
        try:
            lpc = librosa.lpc(frame, order=14)
            rts = np.roots(lpc)
            rts = rts[np.imag(rts) >= 0]
            formants = np.sort(np.arctan2(np.imag(rts), np.real(rts)) * (sr / (2 * np.pi)))
            f_feat['f_ratio'] = formants[1] / (formants[0] + 1e-10) if len(formants) >= 2 else 0
        except: f_feat['f_ratio'] = 0

        # D. INTERCONNECTED MFCCs
        mfcc = librosa.feature.mfcc(y=frame, sr=sr, n_mfcc=13)
        for j in range(5): f_feat[f'mfcc_{j}'] = np.mean(mfcc[j])
        
        features.append(f_feat)

    # 4. Grouping into 10 Vocalizations (ASDSpeech paper Logic)
    grouped = []
    if len(features) >= 10:
        for idx in range(min(10, len(features) - 9)):
            group = features[idx:idx+10]
            g_dict = {'label': label}
            for key in group[0].keys():
                vals = [g[key] for g in group]
                g_dict[f'{key}_avg'] = np.mean(vals)
                g_dict[f'{key}_var'] = np.var(vals) # Capture "erraticness"
            grouped.append(g_dict)
    return grouped

def main():
    folders = {'ASD_Group': 1, 'TD_Group': 0}
    all_data = []
    
    # Process Folders
    for folder, label in folders.items():
        files = [f for f in os.listdir(folder) if f.endswith('.wav')]
        for fname in files:
            print(f"Analyzing {fname}...")
            groups = extract_asd_speech_features(os.path.join(folder, fname), label)
            for g in groups:
                g['subject_id'] = fname.split('.')[0]
                all_data.append(g)

    df = pd.DataFrame(all_data).fillna(0)

    # --- HEATMAP FIX: Remove Correlation > 0.95 ---
    corr_matrix = df.drop(columns=['label', 'subject_id']).corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
    df_clean = df.drop(columns=to_drop)
    print(f"Removed {len(to_drop)} redundant features (Heatmap Fix).")

    # --- SUBJECT-LEVEL SPLIT (Crucial for Doctors) ---
    subjects = df_clean['subject_id'].unique()
    np.random.seed(42); np.random.shuffle(subjects)
    
    # 70/15/15 Split
    train_subs = subjects[:int(0.7*len(subjects))]
    val_subs = subjects[int(0.7*len(subjects)):int(0.85*len(subjects))]
    test_subs = subjects[int(0.85*len(subjects)):]

    # Save to MATLAB
    for name, subs in [('train', train_subs), ('val', val_subs), ('test', test_subs)]:
        split_df = df_clean[df_clean['subject_id'].isin(subs)]
        savemat(f'{name}_data.mat', {col: split_df[col].values for col in split_df.columns})
        print(f"{name.capitalize()} set: {len(subs)} children, {len(split_df)} samples.")

if __name__ == "__main__":
    main()