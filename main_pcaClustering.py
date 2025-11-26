import argparse
import importlib
import os
from os import urandom
import numpy as np
import logging
import matplotlib.pyplot as plt
import optimizer

# Analysis helpers
from analysis.pca_helper import compute_pca
from analysis.clustering_helper import kmeans_cluster, compute_silhouette, elbow_inertia
from analysis.visualization_helper import plot_evr, scatter_2d, plot_elbow_curve, compare_3d_true_vs_pred


def parse_args():
    ap = argparse.ArgumentParser("Test analysis helpers with AutoND dataset")
    ap.add_argument("--cipher", default="speck3264", help="cipher module under ciphers/, e.g. speck3264")
    ap.add_argument("--scenario", choices=["single-key", "related-key"], default="single-key")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--difference", default="", help="hex or int, e.g. 0x1 or 1; if empty, auto-search best difference")
    ap.add_argument("--key-bit", type=int, default=-1, help="override key delta as a single-bit at this index (related-key only)")
    ap.add_argument("--method", type=str, default="evo", choices=["evo", "pso", "ga", "de", "aco", "sa", "gwo"], help="optimizer method when auto-searching difference")
    ap.add_argument("--epsilon", type=float, default=0.1, help="bias threshold epsilon used by optimizer when auto-searching")
    ap.add_argument("--samples", type=int, default=100000)
    ap.add_argument("--pca-components", type=int, default=16)
    ap.add_argument("--kmeans-k", type=int, default=2)
    ap.add_argument("--out", default="", help="optional output dir to save .npy results")
    ap.add_argument("--log-file", default="", help="optional path to write log output")
    ap.add_argument("--verbose",default="true" ,action="store_true", help="enable debug-level logging")
    ap.add_argument("--plot", action="store_true", help="save PCA/cluster figures to output directory")
    ap.add_argument("--elbow-kmax", type=int, default=0, help="if >0, compute elbow inertias for k=2..kmax")
    # Related-key specific (optional separate key delta)
    return ap.parse_args()


def compute_deltas(diff_int: int, plain_bits: int, key_bits: int, scenario: str):
    if scenario == "related-key":
        delta = integer_to_binary_array(diff_int, plain_bits + key_bits)
        delta_key = delta[:, plain_bits:]
    else:
        delta = integer_to_binary_array(diff_int, plain_bits)
        delta_key = 0
    delta_plain = delta[:, :plain_bits]
    return delta_plain, delta_key


# Local copies of helpers from main.py so this script is standalone
def integer_to_binary_array(int_val, num_bits):
    return np.array([int(i) for i in bin(int_val)[2:].zfill(num_bits)], dtype=np.uint8).reshape(1, num_bits)


def make_train_data(encryption_function, plain_bits, key_bits, n, nr, delta_state=0, delta_key=0):
    """Generate dataset: concatenated ciphertexts of (pt0, pt1) vs random, with labels Y in {0,1}."""
    keys0 = (np.frombuffer(urandom(n * key_bits), dtype=np.uint8) & 1)
    keys0 = keys0.reshape(n, key_bits)
    pt0 = (np.frombuffer(urandom(n * plain_bits), dtype=np.uint8) & 1).reshape(n, plain_bits)
    keys1 = keys0 ^ delta_key
    pt1 = pt0 ^ delta_state
    C0 = encryption_function(pt0, keys0, nr)
    C1 = encryption_function(pt1, keys1, nr)
    C = np.hstack([C0, C1])
    Y = np.frombuffer(urandom(n), dtype=np.uint8)
    Y = Y & 1
    num_rand_samples = np.sum(Y == 0)
    C[Y == 0] = (np.frombuffer(urandom(num_rand_samples * C0.shape[1] * 2), dtype=np.uint8) & 1).reshape(num_rand_samples, -1)
    return C, Y


def main():
    args = parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    log_fmt = "[%(asctime)s] %(levelname)s: %(message)s"
    if args.log_file:
        logging.basicConfig(level=log_level, format=log_fmt, handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.log_file, encoding="utf-8")
        ])
    else:
        logging.basicConfig(level=log_level, format=log_fmt)

    logging.info("Starting PCA/KMeans test | cipher=%s scenario=%s rounds=%d samples=%d diff=%s",
                 args.cipher, args.scenario, args.rounds, args.samples, args.difference)

    # Load cipher module from AutoND
    cipher = importlib.import_module(f"ciphers.{args.cipher}")
    plain_bits = cipher.plain_bits
    key_bits = cipher.key_bits
    encrypt = cipher.encrypt
    logging.info("Loaded cipher module ciphers.%s | plain_bits=%d key_bits=%d",
                 args.cipher, plain_bits, key_bits)

    # (find-only mode removed; use main_findingDiffereces.py instead)

    # Determine input difference: parse or auto-search similar to main.py
    if str(args.difference).strip():
        try:
            diff_int = int(args.difference, 0)
        except Exception:
            diff_int = int(args.difference)
        logging.info("Parsed difference '%s' -> int=%d", args.difference, diff_int)
        diff_token = (args.difference if isinstance(args.difference, str) else str(args.difference)).lower().strip()
    else:
        logging.info("No --difference provided; running optimizer to find best difference (method=%s, epsilon=%.4f, rounds=%d)", args.method, args.epsilon, args.rounds)
        # Run optimizer to get best differences for the chosen scenario
        s_tag = f"{args.cipher}_{args.scenario}"
        base_out_for_opt = args.out if args.out else os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(base_out_for_opt, exist_ok=True)
        best_differences, highest_round = optimizer.optimize(
            plain_bits, key_bits, encrypt, scenario=args.scenario, log_file=os.path.join(base_out_for_opt, s_tag), epsilon=args.epsilon, method=args.method, rounds=args.rounds
        )
        diff_int = int(best_differences[0]) if best_differences else 1
        diff_token = hex(diff_int)
        logging.info("Optimizer selected difference=%s (highest_round=%s)", diff_token, str(highest_round))

    # Build deltas
    delta_plain, delta_key = compute_deltas(diff_int, plain_bits, key_bits, args.scenario)
    # If related-key and --key-bit provided, override key delta with single-bit vector
    if args.scenario == "related-key" and isinstance(args.key_bit, int) and args.key_bit >= 0:
        bit = min(max(0, args.key_bit), key_bits - 1)
        dk = np.zeros((1, key_bits), dtype=np.uint8)
        dk[0, bit] = 1
        delta_key = dk
        logging.info("Overriding delta_key with single bit | key_bit=%d", bit)
    logging.debug("Deltas built | delta_plain.shape=%s delta_key.shape=%s",
                  getattr(delta_plain, "shape", None), getattr(delta_key, "shape", None))

    # (delta-key sweep removed; use main_findingDiffereces.py for sweep)

    # Generate dataset using AutoND's make_train_data
    X, y = make_train_data(
        encrypt, plain_bits, key_bits, args.samples, args.rounds, delta_plain, delta_key
    )
    logging.info("Dataset generated | X.shape=%s y.shape=%s", X.shape, y.shape)

    # PCA on dataset
    proj, evr, *_ = compute_pca(X.astype(np.float32), n_components=args.pca_components)
    logging.info("PCA done | proj.shape=%s", proj.shape)
    logging.debug("Explained variance ratio (first 5): %s", evr[:5])

    # KMeans on PCA space
    labels, inertia, centers, sil = kmeans_cluster(proj, n_clusters=args.kmeans_k)
    if sil is None:
        # fallback: compute silhouette explicitly if not provided
        try:
            sil = compute_silhouette(proj, labels)
        except Exception:
            sil = float("nan")
    logging.info("KMeans done | k=%d inertia=%.6f silhouette=%s",
                 args.kmeans_k, inertia, f"{sil:.6f}" if isinstance(sil, float) else str(sil))

    print(f"Dataset: X={X.shape}, y={y.shape}; PCA proj={proj.shape}")
    print(f"Explained variance ratio (first 5): {evr[:5]}")
    print(f"KMeans(k={args.kmeans_k}) inertia={inertia:.4f}, silhouette={sil:.4f}")

    # Build standardized run folder name: <cipher>_r<rounds>_<difference>_<scenario>
    try:
        # diff_token computed above; ensure compact token
        diff_token = (diff_token if isinstance(diff_token, str) else str(diff_token)).lower().strip()
    except Exception:
        diff_token = str(diff_int)
    run_folder = f"{args.cipher}_r{args.rounds}_{diff_token}_{args.scenario}"

    # Decide base output directory
    base_out = args.out if args.out else os.path.join(os.path.dirname(__file__), "analysis_results")
    run_out_dir = os.path.join(base_out, run_folder)
    os.makedirs(run_out_dir, exist_ok=True)

    # Optional plotting
    if args.plot or args.out:
        img_dir = run_out_dir

        # EVR bar chart
        evr_path = os.path.join(img_dir, "pca_evr.png")
        plot_evr(evr, evr_path)
        logging.info("Saved EVR plot: %s", evr_path)

        # PCA scatter colored by dataset labels (cipher vs random)
        pca_labels_path = os.path.join(img_dir, "pca_scatter_labels.png")
        scatter_2d(proj, labels=y, path=pca_labels_path, title="PCA Scatter (dataset labels)")
        logging.info("Saved PCA scatter (labels): %s", pca_labels_path)

        # PCA scatter colored by KMeans cluster labels
        pca_kmeans_path = os.path.join(img_dir, "pca_scatter_kmeans.png")
        scatter_2d(proj, labels=labels, path=pca_kmeans_path, title=f"PCA Scatter (KMeans k={args.kmeans_k})", cmap="tab10")
        logging.info("Saved PCA scatter (KMeans): %s", pca_kmeans_path)

        # Optional elbow plot
        if isinstance(args.elbow_kmax, int) and args.elbow_kmax and args.elbow_kmax > 2:
            k_vals = list(range(2, args.elbow_kmax + 1))
            inertias = elbow_inertia(proj, k_vals)
            elbow_path = os.path.join(img_dir, "kmeans_elbow.png")
            plot_elbow_curve(k_vals, inertias, elbow_path)
            logging.info("Saved KMeans elbow plot: %s", elbow_path)

        # Optional 3D comparison plot if we have at least 3 PCA components
        if args.pca_components >= 3:
            points3d = proj[:, :3]
            try:
                sil_true_3d = compute_silhouette(points3d, y)
            except Exception:
                sil_true_3d = float("nan")
            try:
                sil_pred_3d = compute_silhouette(points3d, labels)
            except Exception:
                sil_pred_3d = float("nan")

            compare_3d_path = os.path.join(img_dir, "pca_compare_3d.png")
            compare_3d_true_vs_pred(
                points3d,
                y_true=y,
                y_pred=labels,
                sil_true=sil_true_3d,
                sil_pred=sil_pred_3d,
                path=compare_3d_path,
                title=f"PCA 3D: True vs KMeans (k={args.kmeans_k})",
            )
            logging.info("Saved PCA 3D comparison: %s (sil_true=%.4f, sil_pred=%.4f)", compare_3d_path, sil_true_3d, sil_pred_3d)

    # Optional save
    if base_out:
        # Always save artifacts to the run-specific folder
        np.save(os.path.join(run_out_dir, "projected_data.npy"), proj.astype(np.float32))
        np.save(os.path.join(run_out_dir, "eigenvalue_ratios.npy"), evr)
        np.save(os.path.join(run_out_dir, "dataset_labels.npy"), y.astype(np.int32))
        np.save(os.path.join(run_out_dir, "kmeans_labels.npy"), labels.astype(np.int32))
        print(f"Saved outputs to: {run_out_dir}")
        logging.info("Saved outputs to: %s", run_out_dir)


if __name__ == "__main__":
    main()

# 
# python.exe main_pcaClustering.py --cipher speck3264 --rounds 8 --samples 20000 --pca-components 2 --kmeans-k 2 --plot --out results_pca --verbose
# 
# python main_pcaClustering.py --cipher speck3264 --scenario related-key --rounds 8 --difference 0x830000000000000 --key-bit 17 --samples 50000 --out analysis_results --plot --elbow-kmax 8
# python main_pcaClustering.py --cipher speck3264 --scenario single-key --rounds 8 --difference 0x400000 --samples 50000 --out analysis_results --plot --elbow-kmax 8