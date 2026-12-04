import pickle
from pathlib import Path
import numpy as np

def inspect_subject(pkl_path: Path):
    print(f"Loading: {pkl_path} ...")
    
    # encoding='latin1' is necessary because WESAD was originally pickled in Python 2
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')
    
    print("\n[1] Top-Level Keys in Pickle File:")
    print(list(data.keys()))
    
    # 1. Chest device signals (RespiBAN sensor - 700 Hz)
    print("\n[2] Chest Signals (sampled at 700 Hz):")
    chest_signals = data['signal']['chest']
    for signal_name, signal_array in chest_signals.items():
        print(f"  - {signal_name:6s} | Shape: {str(signal_array.shape):16s} | Type: {signal_array.dtype}")
    
    # 2. Wrist device signals (Empatica E4 sensor)
    print("\n[3] Wrist Signals (varying sampling rates):")
    wrist_signals = data['signal']['wrist']
    for signal_name, signal_array in wrist_signals.items():
        print(f"  - {signal_name:6s} | Shape: {str(signal_array.shape):16s} | Type: {signal_array.dtype}")
    
    # 3. Ground truth labels
    labels = data['label']
    print(f"\n[4] Ground-truth Labels Shape: {labels.shape}")
    
    unique, counts = np.unique(labels, return_counts=True)
    label_map = {
        0: "Transient / Unlabelled",
        1: "Baseline (Resting)",
        2: "Stress (TSST Test)",
        3: "Amusement (Comedy)",
        4: "Meditation"
    }
    
    print("\n[5] Class Label Distribution (sample count at 700 Hz):")
    for u, count in zip(unique, counts):
        name = label_map.get(u, f"Other ({u})")
        percentage = (count / len(labels)) * 100
        print(f"  Label {u} ({name:24s}): {count:>9,} samples ({percentage:5.1f}%)")

if __name__ == "__main__":
    subject_file = Path("data/raw/WESAD/S2/S2.pkl")
    
    if subject_file.exists():
        inspect_subject(subject_file)
    else:
        print(f"ERROR: Could not find file at '{subject_file}'.")
        print("Please check that S2.pkl is placed inside data/raw/WESAD/S2/")