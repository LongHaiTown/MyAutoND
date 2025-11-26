# Lightweight analysis helpers for AutoND

from .pca_helper import compute_pca, pca_eigen_info
from .clustering_helper import kmeans_cluster, compute_silhouette, elbow_inertia
from .visualization_helper import (
    plot_evr,
    scatter_2d,
    scatter_3d,
    plot_elbow_curve,
    visualize_clusters_2d,
    visualize_clusters_3d,
)

__all__ = [
    "compute_pca",
    "pca_eigen_info",
    "kmeans_cluster",
    "compute_silhouette",
    "elbow_inertia",
    "plot_evr",
    "scatter_2d",
    "scatter_3d",
    "plot_elbow_curve",
    "visualize_clusters_2d",
    "visualize_clusters_3d",
]

# python.exe main_pcaClustering.py --cipher speck3264 --rounds 8 --samples 20000 --pca-components 3 --kmeans-k 2 --plot --out results_pca
