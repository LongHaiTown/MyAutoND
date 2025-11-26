import os
import numpy as np
import matplotlib.pyplot as plt

def _ensure_dir(path: str):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def plot_tsne(X, scores, save_path, perplexity=30, random_state=42):
    try:
        from sklearn.manifold import TSNE
    except Exception as e:
        raise ImportError("Missing required package for t-SNE: sklearn") from e

    _ensure_dir(save_path)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state)
    emb = tsne.fit_transform(X)

    plt.figure(figsize=(8, 6))
    sc = plt.scatter(emb[:, 0], emb[:, 1], c=scores, cmap='viridis', s=12, alpha=0.9)
    plt.colorbar(sc, label='score')
    plt.title('t-SNE')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return emb

def plot_kpca(X, scores, save_path, kernel='rbf', n_components=2, **kwargs):
    try:
        from sklearn.decomposition import KernelPCA
    except Exception as e:
        raise ImportError("Missing required package for KernelPCA: sklearn") from e

    _ensure_dir(save_path)
    kpca = KernelPCA(n_components=n_components, kernel=kernel, **kwargs)
    emb = kpca.fit_transform(X)

    plt.figure(figsize=(8, 6))
    sc = plt.scatter(emb[:, 0], emb[:, 1], c=scores, cmap='plasma', s=12, alpha=0.9)
    plt.colorbar(sc, label='score')
    plt.title('Kernel PCA')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return emb

def visualize_differences(X, scores, out_prefix, tsne_kwargs=None, kpca_kwargs=None):
    tsne_kwargs = tsne_kwargs or {}
    kpca_kwargs = kpca_kwargs or {}

    tsne_path = f"{out_prefix}_tsne.png"
    kpca_path = f"{out_prefix}_kpca.png"
    emb_csv = f"{out_prefix}_embeddings.csv"

    # Save embeddings CSV (raw X + scores)
    try:
        import pandas as pd
        df = pd.DataFrame(X)
        df['score'] = scores
        df.to_csv(emb_csv, index=False)
    except Exception:
        # fallback: save as numpy
        np.save(out_prefix + '_embeddings.npy', X)

    # Run plots (may raise ImportError if sklearn/matplotlib missing)
    tsne_emb = None
    kpca_emb = None
    try:
        tsne_emb = plot_tsne(X, scores, tsne_path, **tsne_kwargs)
    except Exception as e:
        print(f"visualization: t-SNE skipped: {e}")

    try:
        kpca_emb = plot_kpca(X, scores, kpca_path, **kpca_kwargs)
    except Exception as e:
        print(f"visualization: KernelPCA skipped: {e}")

    return {
        'tsne_path': tsne_path if tsne_emb is not None else None,
        'kpca_path': kpca_path if kpca_emb is not None else None,
        'emb_csv': emb_csv,
    }
