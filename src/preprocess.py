import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

FS = 700                      # chest sampling rate; labels use it too
KEEP_LABELS = {1, 2, 3, 4}    # baseline, stress, amusement, meditation (0 and 5/6/7 must be ignored)
TEMP_SOURCE = "wrist"         # "wrist" or "chest". S2's chest temp sensor was not fully attached.
TEMP_OK = (20.0, 45.0)        # deg C; anything outside is a sensor glitch (e.g. 382 at the start of S2 wrist temp)
MIN_BEATS = 30                # clean beats needed in a 60 s window


def extract_ecg_features(ecg_chunk: np.ndarray, sampling_rate: int = 700):
    """
    Heart rate and HRV (RMSSD, SDNN) from an ECG chunk.
    Returns None when the window is too noisy, so the caller can skip it
    (the old version filled in a fake HR of 70 instead).
    """
    sos = butter(2, [5, 15], btype="bandpass", fs=sampling_rate, output="sos")
    x = sosfiltfilt(sos, ecg_chunk - np.mean(ecg_chunk))      # keep the QRS spike, drop drift and noise
    k = int(0.05 * sampling_rate)
    env = np.convolve(np.abs(x), np.ones(k) / k, mode="same")  # smoothed envelope, works for either ECG polarity
    peaks, _ = find_peaks(env, height=0.5 * np.percentile(env, 99), distance=int(0.3 * sampling_rate))
    if len(peaks) < 5:
        return None

    ibi = np.diff(peaks) / sampling_rate                       # seconds between beats
    ok = (ibi > 0.33) & (ibi < 1.5)                            # 40-180 bpm
    if ok.sum() < 3:
        return None
    med = np.median(ibi[ok])
    ok &= np.abs(ibi - med) < 0.25 * med                       # drop missed / extra beats
    if ok.sum() < MIN_BEATS:
        return None

    good = ibi[ok]
    hr = 60.0 / good
    pair = ok[:-1] & ok[1:]                                    # only difference NEIGHBOURING clean beats
    d = np.diff(ibi)[pair]
    if len(d) < 10:
        return None
    return {
        "hr_mean": float(hr.mean()),
        "hr_std": float(hr.std()),
        "hrv_sdnn": float(good.std(ddof=1) * 1000.0),
        "hrv_rmssd": float(np.sqrt(np.mean(d ** 2)) * 1000.0),
    }


def extract_eda_features(eda_chunk: np.ndarray) -> dict:
    """Extracts statistical and dynamic properties of Electrodermal Activity."""
    return {
        "eda_mean": float(np.mean(eda_chunk)),
        "eda_std": float(np.std(eda_chunk)),
        "eda_min": float(np.min(eda_chunk)),
        "eda_max": float(np.max(eda_chunk)),
        "eda_dynamic_range": float(np.max(eda_chunk) - np.min(eda_chunk)),
    }


def extract_temp_features(temp_chunk: np.ndarray, temp_fs: int):
    """Mean, std and slope (deg C per MINUTE) of skin temperature. None if the chunk is mostly glitches."""
    valid = (temp_chunk > TEMP_OK[0]) & (temp_chunk < TEMP_OK[1])
    if valid.sum() < 0.5 * len(temp_chunk):
        return None
    t = temp_chunk[valid]
    minutes = np.flatnonzero(valid) / temp_fs / 60.0
    return {
        "temp_mean": float(np.mean(t)),
        "temp_std": float(np.std(t)),
        "temp_slope": float(np.polyfit(minutes, t, 1)[0]),     # best-fit line, not just first vs last sample
    }


def extract_acc_features(acc_chunk: np.ndarray) -> dict:
    """Extracts physical movement magnitude across 3 axes (X, Y, Z)."""
    mag = np.sqrt(np.sum(np.square(acc_chunk), axis=1))
    return {
        "acc_magnitude_mean": float(np.mean(mag)),
        "acc_magnitude_std": float(np.std(mag)),
    }


def process_subject(subject_pkl_path: Path, window_size_sec: int = 60, step_size_sec: int = 30) -> pd.DataFrame:
    print(f"\nProcessing {subject_pkl_path.name}...")
    with open(subject_pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    fs = FS
    win_len = window_size_sec * fs
    step_len = step_size_sec * fs

    chest = data["signal"]["chest"]
    ecg = chest["ECG"].flatten()
    eda = chest["EDA"].flatten()
    acc = chest["ACC"]
    labels = data["label"].flatten()
    if TEMP_SOURCE == "wrist":
        temp, temp_fs = data["signal"]["wrist"]["TEMP"].flatten(), 4
    else:
        temp, temp_fs = chest["Temp"].flatten(), fs

    total_samples = len(labels)
    rows = []
    dropped = {"label": 0, "bad_ecg": 0, "bad_temp": 0}

    for start in range(0, total_samples - win_len + 1, step_len):   # +1 so the last full window is kept
        end = start + win_len
        unique_labels, counts = np.unique(labels[start:end], return_counts=True)
        majority_label = int(unique_labels[np.argmax(counts)])
        if majority_label not in KEEP_LABELS:
            dropped["label"] += 1
            continue

        t0 = int(round(start / fs * temp_fs))
        temp_chunk = temp[t0:t0 + window_size_sec * temp_fs]
        if len(temp_chunk) < window_size_sec * temp_fs:
            dropped["bad_temp"] += 1
            continue

        ecg_feats = extract_ecg_features(ecg[start:end], sampling_rate=fs)
        temp_feats = extract_temp_features(temp_chunk, temp_fs)
        if ecg_feats is None:
            dropped["bad_ecg"] += 1
            continue
        if temp_feats is None:
            dropped["bad_temp"] += 1
            continue

        row = {
            "subject": subject_pkl_path.parent.name,
            "label": majority_label,
            "is_stressed": 1 if majority_label == 2 else 0,
        }
        row.update(ecg_feats)
        row.update(extract_eda_features(eda[start:end]))
        row.update(temp_feats)
        row.update(extract_acc_features(acc[start:end]))

        row["physio_risk"] = int(row["hr_mean"] > 75.0 and (row["hrv_rmssd"] < 55.0 or row["eda_mean"] > 1.0))
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"Extracted {len(df)} windows from {subject_pkl_path.name} | dropped: {dropped}")
    notes = subject_pkl_path.parent / f"{subject_pkl_path.parent.name}_readme.txt"
    if notes.exists() and "### Additional notes ###" in notes.read_text(errors="ignore"):
        print("  readme note:", notes.read_text(errors="ignore").split("### Additional notes ###")[1].strip())
    return df


if __name__ == "__main__":
    raw_data_dir = Path("data/raw/WESAD")
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    subject_files = list(raw_data_dir.glob("**/S*.pkl"))

    if not subject_files:
        print("No subject .pkl files found in data/raw/WESAD/")
    else:
        all_dfs, skipped = [], []
        for pkl_file in sorted(subject_files, key=lambda p: int(p.stem[1:])):
            size_mb = pkl_file.stat().st_size / 1e6
            try:
                all_dfs.append(process_subject(pkl_file))
            except (EOFError, pickle.UnpicklingError):
                print(f"SKIPPED {pkl_file.name}: file is empty or corrupt ({size_mb:.1f} MB on disk). "
                      f"Re-copy it from the original WESAD download.")
                skipped.append(pkl_file.parent.name)

        if not all_dfs:
            raise SystemExit("No subject could be read. Check the .pkl files.")
        final_df = pd.concat(all_dfs, ignore_index=True)
        output_file = processed_dir / "wesad_features_60s.csv"
        final_df.to_csv(output_file, index=False)

        print("\nFeature extraction complete!")
        print(f"Saved dataset to: {output_file}")
        print(f"Total window samples: {len(final_df)} from {final_df.subject.nunique()} subjects")
        if skipped:
            print(f"\nWARNING: these subjects were NOT included because their files are unreadable: {skipped}")
        print("\nTarget distributions:")
        print("Stress state (0 = No, 1 = Stressed):")
        print(final_df["is_stressed"].value_counts())
        print("\nPhysiological risk (0 = Normal, 1 = Risk):")
        print(final_df["physio_risk"].value_counts())

        bal = final_df.groupby("subject")[["is_stressed", "physio_risk"]].mean().round(2)
        print("\nShare of windows labelled 1, per subject:")
        print(bal.to_string())
        for col in bal.columns:
            bad = bal.index[(bal[col] == 0) | (bal[col] == 1)].tolist()
            if bad:
                print(f"WARNING: {col} has only one class for {bad}; those LOSO folds can't be scored with AUROC/F1.")