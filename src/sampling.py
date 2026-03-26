import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

device = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------
# TypiClust Sampling
# ----------------------------
def calculate_typicality(embeddings, k_nn=20):
    # We query k_nn + 1 because the point itself is included in its nearest neighbors (distance 0)
    nbrs = NearestNeighbors(n_neighbors=k_nn + 1, algorithm='auto')
    nbrs.fit(embeddings)
    distances, _ = nbrs.kneighbors(embeddings)

    # Exclude the first column (the distance to the point itself, which is 0)
    avg_distances = distances[:, 1:].mean(axis=1)

    # Avoid division by zero for perfectly identical points
    avg_distances[avg_distances == 0] = 1e-8
    typicality = 1.0 / avg_distances
    return typicality


def sample_typiclust(embeddings, labeled_idx, budget, model, dataset):
    num_samples = embeddings.shape[0]
    labeled_set = set(labeled_idx)
    num_labeled = len(labeled_set)

    # Calculate Typicality for all samples
    typicality = calculate_typicality(embeddings)

    # Cluster the data into L + B clusters where L = number of labelled samples
    # and B = budget. Then, by pigeonhole principle, at least B clusters will
    # contain no labeled samples
    #
    # TODO
    # For experiments with larger budgets limit number of clusters to 500
    # as per F.1 in the paper? This makes sample selection more complicated
    # because we are no longer guaranteed to to have B clusters that don’t
    # intersect the labeled set. Not done here since none of our experiments
    # use a budget >= 500
    num_clusters = min(num_labeled + budget, num_samples)
    kmeans = KMeans(n_clusters=num_clusters, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings)

    # Identify uncovered clusters (with no labeled samples)
    if num_labeled > 0:
        clusters_with_labeled = set(cluster_labels[idx] for idx in labeled_idx)
    else:
        clusters_with_labeled = set()
    uncovered_clusters = [c for c in range(num_clusters) if c not in clusters_with_labeled]

    # Sort uncovered clusters by size in descending order
    cluster_sizes = {c: np.sum(cluster_labels == c) for c in uncovered_clusters}
    sorted_uncovered_clusters = sorted(uncovered_clusters, key=lambda c: cluster_sizes[c], reverse=True)

    # Select budget of the largest uncovered clusters
    selected_clusters = sorted_uncovered_clusters[:budget]

    # From each selected cluster, pick the most typical unlabeled sample
    selected_idx = []
    unlabeled_mask = np.ones(num_samples, dtype=bool)
    if num_labeled > 0:
        unlabeled_mask[list(labeled_set)] = False

    for c in selected_clusters:
        in_cluster = (cluster_labels == c)
        valid_samples = np.where(in_cluster & unlabeled_mask)[0]

        if len(valid_samples) > 0:
            # Find the sample with max typicality in this cluster
            best_idx = valid_samples[np.argmax(typicality[valid_samples])]
            selected_idx.append(best_idx)

    return np.array(selected_idx)


# ----------------------------
# TypiClust Sampling Balanced
# ----------------------------
def sample_typiclust_balanced(embeddings, labeled_idx, budget, model, dataset):
    num_samples = embeddings.shape[0]
    labeled_set = set(labeled_idx)
    num_labeled = len(labeled_set)

    # Calculate Typicality
    typicality = calculate_typicality(embeddings)

    # Clustering
    num_clusters = min(num_labeled + budget, num_samples)
    kmeans = KMeans(n_clusters=num_clusters, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings)

    # Identify uncovered clusters
    if num_labeled > 0:
        clusters_with_labeled = set(cluster_labels[idx] for idx in labeled_idx)
    else:
        clusters_with_labeled = set()
    uncovered_clusters = [c for c in range(num_clusters) if c not in clusters_with_labeled]

    # Compute cluster scores = cluster size * avg typicality
    cluster_scores = {}
    for c in uncovered_clusters:
        indices = np.where(cluster_labels == c)[0]
        size = len(indices)

        if size == 0:
            continue

        avg_typicality = typicality[indices].mean()
        cluster_scores[c] = size * avg_typicality

    # Select top clusters by score instead of size
    selected_clusters = sorted(cluster_scores, key=cluster_scores.get, reverse=True)[:budget]

    # Select most typical unlabeled sample per cluster
    selected_idx = []
    unlabeled_mask = np.ones(num_samples, dtype=bool)
    if num_labeled > 0:
        unlabeled_mask[list(labeled_set)] = False

    for c in selected_clusters:
        in_cluster = (cluster_labels == c)
        valid_samples = np.where(in_cluster & unlabeled_mask)[0]

        if len(valid_samples) > 0:
            best_idx = valid_samples[np.argmax(typicality[valid_samples])]
            selected_idx.append(best_idx)

    return np.array(selected_idx)


# ----------------------------
# Random Sampling
# ----------------------------
def sample_random(embeddings, labeled_idx, budget, model, dataset):
    num_samples = embeddings.shape[0]
    unlabeled = np.setdiff1d(np.arange(num_samples), labeled_idx)
    return np.random.choice(unlabeled, size=budget, replace=False)


# ----------------------------
# Uncertainty Sampling
# ----------------------------
def sample_uncertainty(embeddings, labeled_idx, budget, model, dataset):
    # Initialise with random samples if there is no trained model yet
    if model is None:
        return sample_random(embeddings, labeled_idx, budget, model, dataset)

    all_idx = np.arange(len(dataset))
    unlabeled = np.setdiff1d(all_idx, labeled_idx)

    loader = DataLoader(Subset(dataset, unlabeled), shuffle=False)
    uncertainties = []

    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            logits = model(x)
            probs = F.softmax(logits, dim=1)
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)
            uncertainties.extend(entropy.cpu().numpy())
    uncertainties = np.array(uncertainties)

    # Pick top uncertain samples
    selected_idx = np.argsort(-uncertainties)[:budget]
    return unlabeled[selected_idx]
