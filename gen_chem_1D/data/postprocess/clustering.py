import numpy as np
import umap
from sklearn.cluster import KMeans

from gen_chem_1D.pred_models.features.featurizers import calc_morgan_fp


def calc_UMAP_clustering(df, n_clusters=20, umap_kwargs=None, kmeans_kwargs=None):
    """
    Project molecules into a 2D UMAP embedding (Jaccard metric on Morgan count
    fingerprints) and assign K-Means cluster labels in the reduced space.

    New columns are appended to a copy of the input DataFrame:
        - UMAP_0: first UMAP coordinate
        - UMAP_1: second UMAP coordinate
        - kmeans_cluster: integer cluster label (0 ..., n_clusters - 1)

    Args:
        df: DataFrame containing a SMILES column.
        n_clusters (int): number of KMeans clusters.
        umap_kwargs (dict | None): keyword arguments forwarded to umap.UMAP.
        kmeans_kwargs (dict | None): keyword arguments forwarded to sklearn.cluster.KMeans.

    Returns:
        pd.DataFrame: copy of the input with UMAP coordinates and cluster labels appended.
    """
    df = df.copy()

    # calculate fingerprint representation
    df["_fp"] = df["SMILES"].apply(calc_morgan_fp)
    fp_vectors = np.stack(df["_fp"])
    df = df.drop("_fp", axis=1)

    # define UMAP parameters and then transform the data
    umap_defaults = {
        "metric": "jaccard",
        "n_neighbors": 25,
        "n_components": 2,
        "low_memory": False,
        "min_dist": 0.001,
    }
    if umap_kwargs:
        umap_defaults.update(umap_kwargs)
    umap_model = umap.UMAP(**umap_defaults)
    X_umap = umap_model.fit_transform(fp_vectors)

    # add the projected coordinates to the df
    df["UMAP_0"] = X_umap[:, 0]
    df["UMAP_1"] = X_umap[:, 1]

    # K-Means clustering in UMAP space
    kmeans_defaults = {"n_clusters": n_clusters, "random_state": 0, "n_init": "auto"}
    if kmeans_kwargs:
        kmeans_defaults.update(kmeans_kwargs)
    kmeans = KMeans(**kmeans_defaults).fit(X_umap)
    df["kmeans_cluster"] = kmeans.labels_

    return df
