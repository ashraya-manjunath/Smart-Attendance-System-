import os
import numpy as np
import pandas as pd
from .face_loader import load_faces_detailed


def suggest_threshold(folder_path="data/known_faces", show_debug=False):
    """Compute intra- and inter-person cosine similarity distributions and suggest a threshold.

    Returns: dict with keys: 'threshold', 'intra_sims', 'inter_sims', 'summary'
    """
    emb, labels = load_faces_detailed(folder_path)
    if emb.size == 0:
        return {'threshold': None, 'intra_sims': [], 'inter_sims': [], 'summary': 'No images found.'}

    # compute cosine similarities between all pairs
    # emb assumed L2-normalized
    sims = emb.dot(emb.T)
    n = len(labels)
    intra = []
    inter = []
    for i in range(n):
        for j in range(i+1, n):
            if labels[i] == labels[j]:
                intra.append(float(sims[i, j]))
            else:
                inter.append(float(sims[i, j]))

    if len(intra) == 0 or len(inter) == 0:
        # not enough data to decide
        return {'threshold': None, 'intra_sims': intra, 'inter_sims': inter, 'summary': 'Not enough intra/inter samples.'}

    intra = np.array(intra)
    inter = np.array(inter)

    # candidate thresholds between min and max observed similarities
    all_vals = np.concatenate([intra, inter])
    thresh_candidates = np.linspace(np.min(all_vals), np.max(all_vals), 200)

    best_t = None
    best_j = -1.0
    best_metrics = None
    for t in thresh_candidates:
        tp = np.sum(intra >= t)
        fn = np.sum(intra < t)
        fp = np.sum(inter >= t)
        tn = np.sum(inter < t)
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_t = float(t)
            best_metrics = {'tpr': tpr, 'fpr': fpr, 'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn)}

    summary = f"Recommended threshold {best_t:.3f} (TPR={best_metrics['tpr']:.3f}, FPR={best_metrics['fpr']:.3f})"
    return {'threshold': best_t, 'intra_sims': intra.tolist(), 'inter_sims': inter.tolist(), 'summary': summary, 'metrics': best_metrics}


def write_env_threshold(value, env_path='.env'):
    """Write or update RECOGNITION_THRESHOLD in .env file at project root."""
    try:
        lines = []
        if os.path.exists(env_path):
            with open(env_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

        key = 'RECOGNITION_THRESHOLD'
        val_line = f"{key}={value}\n"
        updated = False
        for i, ln in enumerate(lines):
            if ln.strip().startswith(key + "="):
                lines[i] = val_line
                updated = True
                break
        if not updated:
            lines.append(val_line)

        with open(env_path, 'w', encoding='utf-8') as f:
            f.writelines(lines)
        return True
    except Exception:
        return False


def suggest_and_apply(folder_path="data/known_faces", auto_apply=True):
    res = suggest_threshold(folder_path)
    if auto_apply and res.get('threshold') is not None:
        ok = write_env_threshold(res['threshold'])
        res['applied'] = ok
    else:
        res['applied'] = False
    return res
