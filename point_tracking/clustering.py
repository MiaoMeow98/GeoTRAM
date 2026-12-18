import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class TorchKMeansVectorizedCluster(nn.Module):
    def __init__(
        self, n_clusters=8, max_iters=300, tol=1e-4, n_init=1, spatial_weight=1.0
    ):
        super().__init__()
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.n_init = n_init
        self.spatial_weight = spatial_weight
        self.centroids = None

    def _add_spatial_coordinates(self, X, H, W):
        """
        Add normalized spatial coordinates to feature vectors
        X: [N, D] where N = H*W
        Returns: [N, D+2] with x,y coordinates appended
        """
        assert X.shape[0] == H * W, f"Input shape does not match H*W={H*W}"

        device = X.device
        # Create normalized coordinate grid
        y_coords = torch.linspace(0, 1, H, device=device)
        x_coords = torch.linspace(0, 1, W, device=device)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing="ij")
        spatial_coords = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)

        # Scale spatial coordinates by weight and append to features
        spatial_coords = spatial_coords * self.spatial_weight
        return torch.cat([X, spatial_coords], dim=1)

    @torch.no_grad()
    def _single_kmeans(self, X, prev_centers=None):
        """
        Single run of k-means
        X: [N, D]
        H, W: height and width of the feature grid (default 16x16)
        prev_centers: [n_clusters, D] (optional)
        """
        device = X.device
        # Add spatial coordinates
        # X_with_spatial = self._add_spatial_coordinates(X, H, W)
        X_with_spatial = X

        if prev_centers is not None:
            centroids = prev_centers.to(device)
        else:
            indices = torch.randperm(X_with_spatial.size(0), device=device)[
                : self.n_clusters
            ]
            centroids = X_with_spatial[indices].clone()

        for _ in range(self.max_iters):
            old_centroids = centroids.clone()

            distances = torch.cdist(X_with_spatial, centroids, p=2)
            labels = torch.argmin(distances, dim=1)

            one_hot = F.one_hot(labels, num_classes=self.n_clusters).float()
            counts = one_hot.sum(dim=0).clamp_min(1.0)
            new_centroids = (one_hot.T @ X_with_spatial) / counts.unsqueeze(1)

            centroids = new_centroids

            move_distance = (old_centroids - centroids).abs().max().item()
            if move_distance < self.tol:
                break

        distances = torch.cdist(X_with_spatial, centroids, p=2)
        labels = torch.argmin(distances, dim=1)
        inertia = torch.sum(torch.min(distances, dim=1)[0])

        return labels, centroids, inertia

    @torch.no_grad()
    def forward(self, X, prev_centers=None):
        """
        X: [N, D]
        H, W: height and width of the feature grid (default 16x16)
        prev_centers: [n_clusters, D+2] (optional)
        """

        if prev_centers is not None:
            labels, centroids, _ = self._single_kmeans(X, prev_centers)
            self.centroids = centroids
            return labels, centroids

        best_inertia = float("inf")
        best_labels = None
        best_centroids = None

        for _ in range(self.n_init):
            labels, centroids, inertia = self._single_kmeans(X)

            if inertia < best_inertia:
                best_inertia = inertia
                best_labels = labels
                best_centroids = centroids

        self.centroids = best_centroids
        return best_labels, best_centroids


def merge_temporal_centroids(
    centroids: torch.Tensor,
    similarity_threshold: float = 0.2,
    centroid_validity: torch.Tensor = None,
) -> torch.Tensor:
    """
    Optimized version of temporal centroid merging.

    Args:
        centroids: Tensor of shape [batch, time, num_centroids, embed_dim]
        similarity_threshold: Threshold for merging centroids (default: 0.2)
        centroid_validity: optional bool tensor [batch, time, num_centroids].
            When provided (e.g. from per-frame eigengap), only valid centroid
            slots are considered; zero-padded slots are skipped.

    Returns:
        merged_centroids: (batch, max_unique, embed_dim)
        centroid_mask: (batch, time, max_unique)
    """
    device = centroids.device
    batch_size, num_frames, num_centroids, embed_dim = centroids.shape
    batch_merged_centroids = []

    normalized_centroids = F.normalize(centroids.reshape(-1, embed_dim), p=2, dim=-1)
    normalized_centroids = normalized_centroids.reshape(
        batch_size, num_frames, num_centroids, embed_dim
    )
    max_centroids = 0

    for batch_idx in range(batch_size):
        batch_c = centroids[batch_idx]  # (T, K, D)
        batch_n = normalized_centroids[batch_idx]  # (T, K, D)

        # Filter frame-0 centroids to valid slots only
        if centroid_validity is not None:
            v0 = centroid_validity[batch_idx, 0]  # (K,) bool
            init_c = batch_c[0][v0]  # (K_0, D)
            init_n = batch_n[0][v0]  # (K_0, D)
        else:
            init_c = batch_c[0]
            init_n = batch_n[0]

        unique_centroids = [init_c]
        pool_norm = init_n  # flat (pool_size, D)

        for t in range(1, num_frames):
            if centroid_validity is not None:
                vt = centroid_validity[batch_idx, t]
                current = batch_c[t][vt]
                current_norm = batch_n[t][vt]
            else:
                current = batch_c[t]
                current_norm = batch_n[t]

            if len(current) == 0:
                continue

            similarities = torch.mm(current_norm, pool_norm.t())  # (K_t, pool_size)
            max_sim, _ = similarities.max(dim=1)
            new_mask = max_sim < similarity_threshold

            if new_mask.any():
                unique_centroids.append(current[new_mask])
                pool_norm = torch.cat([pool_norm, current_norm[new_mask]], dim=0)

        unique_centroids = torch.cat(unique_centroids, dim=0)
        batch_merged_centroids.append(unique_centroids)
        max_centroids = max(max_centroids, len(unique_centroids))

    centroid_mask = torch.ones(batch_size, num_frames, max_centroids)

    for i in range(len(batch_merged_centroids)):
        current_num_centroids = len(batch_merged_centroids[i])
        if current_num_centroids < max_centroids:
            batch_merged_centroids[i] = torch.cat(
                [
                    batch_merged_centroids[i],
                    torch.zeros(
                        max_centroids - current_num_centroids,
                        batch_merged_centroids[i].shape[-1],
                    ).to(device),
                ]
            )
            centroid_mask[i, :, current_num_centroids:] = 0
        batch_merged_centroids[i] = batch_merged_centroids[i][None, ...]
    batch_merged_centroids = torch.cat(batch_merged_centroids, dim=0)
    return batch_merged_centroids, centroid_mask.to(device)


def bipartite_matching_for_assignemnt(
    set_a: torch.Tensor,
    set_b: torch.Tensor,
    cluster_mask: torch.Tensor = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Efficiently matches elements from set_a to set_b using cosine similarity.

    Args:
        set_a: Tensor of shape [batch, tokens_a, channels]
        set_b: Tensor of shape [batch, tokens_b, channels]
        temperature: Optional scaling factor for similarity scores (default: 1.0)
                    Higher values make matching more decisive/sharp

    Returns:
        matched_indices: Tensor of shape [batch, tokens_a] containing indices
                        of elements in set_b that each element in set_a matches to
    """
    # Normalize vectors in a single fused operation
    set_a_norm = torch.nn.functional.normalize(set_a, p=2, dim=-1)
    set_b_norm = torch.nn.functional.normalize(set_b, p=2, dim=-1)
    batch_size, set_a_tokens = set_a_norm.shape[:2]
    _, set_b_tokens = set_b_norm.shape[:2]

    # Compute similarity scores with optional temperature scaling
    # Using torch.baddbmm can be more efficient for batch matrix multiplication
    empty_tensor = torch.zeros((batch_size, set_a_tokens, set_b_tokens)).to(
        set_a_norm.device
    )
    scores = torch.baddbmm(
        empty_tensor,
        set_a_norm,
        set_b_norm.transpose(-1, -2),
        beta=0.0,
        alpha=1.0 / temperature,
    )
    # Use torch.max with
    #  dim argument for efficient index selection
    if cluster_mask is not None:
        cluster_mask = cluster_mask.unsqueeze(1)
        scores = scores * cluster_mask
    max_sim, matched_indices = torch.max(scores, dim=-1)

    return matched_indices


def bipartite_soft_matching(k: torch.Tensor, r: int) -> torch.Tensor:
    """
    Adapted from Token Merging (ToMe), CC-BY-NC-4.0 License,
    Copyright (c) Meta Platforms, Inc. and affiliates.
    https://github.com/facebookresearch/ToMe
    See licenses/CC-BY-NC-4.0.txt. This function is not covered by the
    MIT License at the repository root.

    Input is k from attention, size [batch, tokens, channels].
    r is the reduction ratio
    """
    batch_size = k.shape[0]

    k = k / k.norm(dim=-1, keepdim=True)

    # Create index mapping for even and odd tokens
    num_tokens = k.shape[1]
    even_indices = list(range(0, num_tokens, 2))
    odd_indices = list(range(1, num_tokens, 2))

    # Split tokens while keeping track of original indices
    a, b = k[..., even_indices, :], k[..., odd_indices, :]

    scores = torch.matmul(a, b.transpose(-1, -2))

    node_max, node_idx = scores.max(dim=-1)
    edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

    unm_idx = edge_idx[..., r:, :]  # Unmerged Tokens
    src_idx = edge_idx[..., :r, :]  # Merged Tokens
    dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

    def merge(x: torch.Tensor) -> torch.Tensor:
        """Input is of shape [batch, tokens, channels]."""
        # Split using the same even/odd indices
        src, dst = x[..., even_indices, :], x[..., odd_indices, :]
        n, t1, c = src.shape

        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))

        # Create a mask for positions that will be merged
        merge_mask = torch.zeros_like(dst)
        merge_mask.scatter_(-2, dst_idx.expand(n, r, c), 1.0)

        # Count how many tokens are merged into each position
        merge_counts = torch.zeros_like(dst[..., 0])
        merge_counts.scatter_add_(
            -1, dst_idx[..., 0], torch.ones_like(src_idx[..., 0], dtype=torch.float32)
        )
        merge_counts = (
            merge_counts.unsqueeze(-1) + 1.0
        )  # Add 1 for the destination token itself
        # Add the features
        dst = dst.scatter_add(-2, dst_idx.expand(n, r, c), src)
        # Divide by the actual number of merged tokens
        dst = dst * torch.where(merge_mask > 0, 1.0 / merge_counts, 1.0)

        return torch.cat([unm, dst], dim=-2)

    return merge


def get_bipartite_soft_matching(patch_tokens, merge_ratio, iter=12):
    all_tokens = patch_tokens.shape[1]
    for _ in range(iter):
        num_tokens = patch_tokens.shape[1]
        num_merge_tokens = int(num_tokens * merge_ratio / 100)
        merge_fn = bipartite_soft_matching(patch_tokens.clone(), num_merge_tokens)
        patch_tokens = merge_fn(patch_tokens)
    return patch_tokens


def get_temporal_bipartite_clusters(patch_tokens, merge_ratio=25, num_iters=11):
    """
    Modified to use bipartite matching for clustering
    Args:
        patch_tokens: tensor of shape [T, P, Q, D]
    Returns:
        cluster_ids: tensor of shape [B, T, P]
    """

    device = patch_tokens.device
    t, p, q, d = patch_tokens.shape
    patch_tokens = rearrange(patch_tokens, "t p q d -> 1 t (p q) d")
    batch_frame_tokens = rearrange(patch_tokens, "b t p d -> (b t) p d")
    cluster_features = get_bipartite_soft_matching(
        batch_frame_tokens, merge_ratio, iter=num_iters
    )
    cluster_features = rearrange(cluster_features, "(b t) p d -> b t p d", t=t)
    cluster_features, centroid_mask = merge_temporal_centroids(cluster_features)
    num_frames = patch_tokens.shape[1]
    cluster_features = cluster_features.unsqueeze(1).repeat(1, num_frames, 1, 1)
    cluster_features = rearrange(cluster_features, "b t c d -> (b t) c d")
    centroid_mask = rearrange(centroid_mask, "b t c -> (b t) c")

    patch_tokens = rearrange(patch_tokens, "b t p d -> (b t) p d")
    cluster_ids = bipartite_matching_for_assignemnt(
        patch_tokens, cluster_features, centroid_mask
    )
    cluster_ids = rearrange(cluster_ids, "t (p q) -> t p q", t=num_frames, p=p, q=q)
    return cluster_ids.long().cpu().numpy()


def compute_depth_patches(depth_map: np.ndarray, P: int, Q: int) -> np.ndarray:
    """Downsample a DPT depth map to patch-grid resolution.

    Args:
        depth_map : (H, W) depth values (any range, normalised internally)
        P, Q      : patch grid height and width

    Returns:
        depth_patches : (P*Q,) float32, normalised to [0, 1]
    """
    H, W = depth_map.shape
    d = depth_map.astype(np.float32)
    d = (d - d.min()) / (d.max() - d.min() + 1e-10)
    ph, pw = H // P, W // Q
    patches = np.zeros(P * Q, dtype=np.float32)
    for pi in range(P):
        for qi in range(Q):
            patches[pi * Q + qi] = d[
                pi * ph : (pi + 1) * ph, qi * pw : (qi + 1) * pw
            ].mean()
    return patches


def find_last_depth_layer(
    depth_patches: np.ndarray, n_bins: int = 20, min_peak_fraction: float = 0.10
):
    """Histogram peak finding to identify the last (deepest) depth layer.

    Args:
        depth_patches      : (N,) per-patch depth values in [0, 1]
        n_bins             : histogram bins
        min_peak_fraction  : last peak must contain >= this fraction of patches

    Returns:
        (lo, hi) depth range of the last peak, or None if:
          - only one peak found (scene has no distinct background layer)
          - last peak too small (< min_peak_fraction of patches)
    """
    from scipy.signal import find_peaks

    hist, bin_edges = np.histogram(depth_patches, bins=n_bins, range=(0.0, 1.0))
    peaks, _ = find_peaks(hist)

    if len(peaks) <= 1:
        return None

    last_peak_idx = peaks[-1]
    if hist[last_peak_idx] < min_peak_fraction * len(depth_patches):
        return None

    # lower bound = valley between second-to-last and last peak
    second_last_idx = peaks[-2]
    valley_idx = second_last_idx + int(
        np.argmin(hist[second_last_idx : last_peak_idx + 1])
    )
    lo = float(bin_edges[valley_idx])
    hi = 1.0
    return (lo, hi)


def spectral_per_frame_centroids(
    patch_tokens: torch.Tensor,
    K: int = 32,
    alpha: float = 10.0,
    K_knn: int = 20,
    use_eigengap: bool = False,
    K_max: int = 20,
) -> torch.Tensor:
    """Per-frame spectral clustering returning mean-feature centroids.

    For each frame: build KNN affinity graph → normalised Laplacian → K smallest
    eigenvectors → K-means → mean DINO feature per cluster.

    When use_eigengap=True, K is ignored. Each frame independently selects its
    own K_t via the eigengap heuristic (largest gap in that frame's eigenvalue
    spectrum). Centroids are padded to K_max and a boolean validity mask is
    returned so merge_temporal_centroids can skip the zero-padded slots.

    Args:
        patch_tokens : (T, P, Q, D) DINOv2 features
        K            : clusters per frame (ignored when use_eigengap=True)
        alpha        : affinity weight  w = exp(-alpha*(1 - cos_sim))
        K_knn        : neighbours per node
        use_eigengap : if True, select K per frame via eigengap heuristic
        K_max        : maximum K to consider when use_eigengap=True

    Returns:
        use_eigengap=False : torch.Tensor (T, K, D)
        use_eigengap=True  : tuple (centroids (T, K_max, D), validity (T, K_max))
    """
    import scipy.sparse
    import scipy.sparse.linalg
    from sklearn.cluster import KMeans

    T, P, Q, D = patch_tokens.shape
    N = P * Q

    feats = patch_tokens.reshape(T, N, D).cpu().float().numpy()
    norms = np.linalg.norm(feats, axis=-1, keepdims=True)
    feats = feats / (norms + 1e-10)

    def _build_laplacian(f):
        S = f @ f.T
        np.clip(S, -1.0, 1.0, out=S)
        S_tmp = S.copy()
        np.fill_diagonal(S_tmp, -2.0)
        topk = np.argpartition(S_tmp, -K_knn, axis=1)[:, -K_knn:]
        rows_l, cols_l, w_l = [], [], []
        for i in range(N):
            j_arr = topk[i][topk[i] > i]
            if len(j_arr) == 0:
                continue
            w = np.exp(-alpha * (1.0 - S[i, j_arr]))
            rows_l.append(np.full(len(j_arr), i, dtype=np.int32))
            cols_l.append(j_arr.astype(np.int32))
            w_l.append(w.astype(np.float32))
        if not rows_l:
            return None
        r, c, w = np.concatenate(rows_l), np.concatenate(cols_l), np.concatenate(w_l)
        W = scipy.sparse.csr_matrix(
            (np.concatenate([w, w]), (np.concatenate([r, c]), np.concatenate([c, r]))),
            shape=(N, N),
        )
        d = np.array(W.sum(axis=1)).flatten()
        D_isqrt = scipy.sparse.diags(1.0 / np.sqrt(d + 1e-10), format="csr")
        return scipy.sparse.eye(N, format="csr") - D_isqrt @ W @ D_isqrt

    if use_eigengap:
        # Per-frame eigengap: each frame picks its own K_t
        centroids_padded = np.zeros((T, K_max, D), dtype=np.float32)
        validity = np.zeros((T, K_max), dtype=bool)
        frame_Ks = []

        for t in range(T):
            L = _build_laplacian(feats[t])
            if L is None:
                frame_Ks.append(2)
                validity[t, :2] = True
                continue
            vals, vecs = scipy.sparse.linalg.eigsh(
                L, k=K_max, sigma=1e-6, which="LM", v0=np.ones(N)
            )
            order = np.argsort(vals)
            vals = vals[order]
            vecs = vecs[:, order]

            gaps = np.diff(vals)
            K_t = int(np.argmax(gaps)) + 1
            K_t = max(2, min(K_t, K_max))
            frame_Ks.append(K_t)

            labels = KMeans(n_clusters=K_t, random_state=42, n_init=3).fit_predict(
                vecs[:, :K_t]
            )
            for k in range(K_t):
                mask = labels == k
                if mask.any():
                    centroids_padded[t, k] = feats[t][mask].mean(axis=0)
            validity[t, :K_t] = True

        print(
            f"[EIGENGAP] per-frame K: min={min(frame_Ks)} max={max(frame_Ks)} "
            f"mean={np.mean(frame_Ks):.1f}  values={frame_Ks}"
        )
        return (torch.from_numpy(centroids_padded), torch.from_numpy(validity))

    else:
        all_centroids = []
        for t in range(T):
            L = _build_laplacian(feats[t])
            if L is None:
                all_centroids.append(np.zeros((K, D), dtype=np.float32))
                continue
            vals, vecs = scipy.sparse.linalg.eigsh(
                L, k=K, sigma=1e-6, which="LM", v0=np.ones(N)
            )
            vecs = vecs[:, np.argsort(vals)]
            labels = KMeans(n_clusters=K, random_state=42, n_init=3).fit_predict(vecs)
            centroids_t = np.zeros((K, D), dtype=np.float32)
            for k in range(K):
                mask = labels == k
                if mask.any():
                    centroids_t[k] = feats[t][mask].mean(axis=0)
            all_centroids.append(centroids_t)

    return torch.from_numpy(np.stack(all_centroids, axis=0))  # (T, K, D)


def get_temporal_spectral_clusters(
    patch_tokens: torch.Tensor,
    K: int = 32,
    alpha: float = 10.0,
    K_knn: int = 20,
    use_eigengap: bool = False,
    K_max: int = 20,
) -> np.ndarray:
    """Drop-in replacement for get_temporal_bipartite_clusters using per-frame spectral.

    Pipeline: spectral_per_frame_centroids → merge_temporal_centroids → bipartite assignment.

    Args:
        patch_tokens : (T, P, Q, D) DINOv2 features
        K            : clusters per frame (ignored when use_eigengap=True)
        alpha        : affinity weight
        K_knn        : KNN graph neighbours
        use_eigengap : if True, select K automatically via averaged eigengap
        K_max        : max clusters to consider for eigengap

    Returns:
        cluster_ids : (T, P, Q) int32
    """
    device = patch_tokens.device
    t, p, q, d = patch_tokens.shape

    result = spectral_per_frame_centroids(
        patch_tokens, K, alpha, K_knn, use_eigengap=use_eigengap, K_max=K_max
    )

    if use_eigengap:
        cluster_features, validity = result  # (T, K_max, D), (T, K_max)
        cluster_features = cluster_features.to(device)
        validity = validity.unsqueeze(0).to(device)  # (1, T, K_max)
    else:
        cluster_features = result.to(device)  # (T, K, D)
        validity = None

    cluster_features = cluster_features.unsqueeze(0)  # (1, T, K, D)
    cluster_features, centroid_mask = merge_temporal_centroids(
        cluster_features, centroid_validity=validity
    )
    # cluster_features : (1, C, D)   centroid_mask : (1, T, C)

    num_frames = t
    cluster_features = cluster_features.unsqueeze(1).repeat(1, num_frames, 1, 1)
    cluster_features = rearrange(cluster_features, "b t c d -> (b t) c d")
    centroid_mask = rearrange(centroid_mask, "b t c -> (b t) c")

    patch_flat = rearrange(patch_tokens, "t p q d -> t (p q) d")
    cluster_ids = bipartite_matching_for_assignemnt(
        patch_flat, cluster_features, centroid_mask
    )
    cluster_ids = rearrange(cluster_ids, "t (p q) -> t p q", t=num_frames, p=p, q=q)
    return cluster_ids.long().cpu().numpy()


def get_temporal_global_spectral_clusters(
    patch_tokens: torch.Tensor,
    K: int = 12,
    alpha: float = 5.0,
    K_knn: int = 20,
) -> np.ndarray:
    """Global spectral clustering across all frames at once.

    Stacks all T*P*Q patches into a single KNN graph, runs spectral clustering once.
    Bypasses merge_temporal_centroids — cluster IDs are naturally consistent across frames
    because actor patches look similar in DINO space regardless of spatial position.

    Args:
        patch_tokens : (T, P, Q, D) DINOv2 features
        K            : number of global clusters
        alpha        : affinity weight  w = exp(-alpha*(1 - cos_sim))
        K_knn        : neighbours per node in the KNN graph

    Returns:
        cluster_ids : (T, P, Q) int32
    """
    import scipy.sparse
    import scipy.sparse.linalg
    from sklearn.cluster import KMeans

    T, P, Q, D = patch_tokens.shape
    N = T * P * Q  # e.g. 32*16*16 = 8192

    feats = patch_tokens.reshape(N, D).cpu().float().numpy()
    norms = np.linalg.norm(feats, axis=-1, keepdims=True)
    feats = feats / (norms + 1e-10)

    S = feats @ feats.T  # (N, N)
    np.clip(S, -1.0, 1.0, out=S)

    S_tmp = S.copy()
    np.fill_diagonal(S_tmp, -2.0)
    topk = np.argpartition(S_tmp, -K_knn, axis=1)[:, -K_knn:]

    rows_l, cols_l, w_l = [], [], []
    for i in range(N):
        j_arr = topk[i][topk[i] > i]
        if len(j_arr) == 0:
            continue
        w = np.exp(-alpha * (1.0 - S[i, j_arr]))
        rows_l.append(np.full(len(j_arr), i, dtype=np.int32))
        cols_l.append(j_arr.astype(np.int32))
        w_l.append(w.astype(np.float32))

    r = np.concatenate(rows_l)
    c = np.concatenate(cols_l)
    w = np.concatenate(w_l)
    W = scipy.sparse.csr_matrix(
        (np.concatenate([w, w]), (np.concatenate([r, c]), np.concatenate([c, r]))),
        shape=(N, N),
    )

    d = np.array(W.sum(axis=1)).flatten()
    D_isqrt = scipy.sparse.diags(1.0 / np.sqrt(d + 1e-10), format="csr")
    L = scipy.sparse.eye(N, format="csr") - D_isqrt @ W @ D_isqrt

    vals, vecs = scipy.sparse.linalg.eigsh(
        L, k=K, sigma=1e-6, which="LM", v0=np.ones(N)
    )
    vecs = vecs[:, np.argsort(vals)]

    labels = KMeans(n_clusters=K, random_state=42, n_init=3).fit_predict(vecs)
    return labels.reshape(T, P, Q).astype(np.int32)


def compute_solo_flips(labels: np.ndarray) -> np.ndarray:
    """Count solo flip transitions per patch across frames.

    A solo flip at (i,j) in transition t→t+1 is when that patch changes its
    cluster assignment but none of its 4 neighbours changed at the same time.
    Genuinely moving patches change in groups (low solo flips); noisy isolated
    patches accumulate many solo flips.

    Args:
        labels: (T, P, Q) int array of cluster IDs

    Returns:
        solo_flips: (P, Q) int32 array, solo flip count per patch
    """
    T, P, Q = labels.shape
    solo_flips = np.zeros((P, Q), dtype=np.int32)

    for t in range(T - 1):
        changed = labels[t + 1] != labels[t]  # (P, Q) bool

        # any 4-connected neighbour also changed?
        neighbour_changed = np.zeros((P, Q), dtype=bool)
        neighbour_changed[:-1, :] |= changed[1:, :]  # down
        neighbour_changed[1:, :] |= changed[:-1, :]  # up
        neighbour_changed[:, :-1] |= changed[:, 1:]  # right
        neighbour_changed[:, 1:] |= changed[:, :-1]  # left

        solo_flips += (changed & ~neighbour_changed).astype(np.int32)

    return solo_flips


def cluster_coordinates(
    coords: np.ndarray, n_clusters: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Cluster coordinates based on their spatial positions using K-means and find points
    closest to cluster centers.

    Args:
        coords: Array of shape (N, 2) containing (x, y) coordinates
        n_clusters: Number of clusters to create

    Returns:
        tuple of:
            labels: Array of shape (N,) containing cluster assignments
            center_points: Array of shape (n_clusters, 2) containing coordinates of points
                         closest to each cluster center
    """
    from sklearn.cluster import KMeans

    # Ensure coords is the right shape
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must be of shape (N, 2), got {coords.shape}")

    # Handle case where N < n_clusters — sample with replacement to always return n_clusters points
    if len(coords) < n_clusters:
        idx = np.random.choice(len(coords), size=n_clusters, replace=True)
        return coords[idx]

    # Perform K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(coords)
    centroids = kmeans.cluster_centers_

    # Find points closest to each centroid
    center_points = np.zeros((n_clusters, 2))
    for i in range(n_clusters):
        # Get points in this cluster
        cluster_points = coords[labels == i]
        # Calculate distances to centroid
        distances = np.sqrt(np.sum((cluster_points - centroids[i]) ** 2, axis=1))
        # Find the closest point
        closest_idx = np.argmin(distances)
        center_points[i] = cluster_points[closest_idx]

    return center_points


def cluster_coordinates_per_component(
    components, num_points_total, cluster_coordinates_fn
):
    """Cluster coordinates within each connected component.

    Args:
        components: List of arrays containing (y,x) coordinates for each component
        num_points_total: Total number of points to sample across all components
        cluster_coordinates_fn: Function to cluster coordinates within a component

    Returns:
        clustered_points: Array of shape (N, 2) containing final sampled points
    """
    # Calculate points per component proportional to component size
    total_pixels = sum(len(comp) for comp in components)
    points_per_component = []

    for comp in components:
        points_per_component.append(num_points_total)

    all_clustered_points = []
    point_component_labels = []
    for component_idx, (component, n_points) in enumerate(
        zip(components, points_per_component)
    ):
        if len(component) <= n_points:
            clustered_points = component
        else:
            clustered_points = cluster_coordinates_fn(component, n_points)
        all_clustered_points.append(clustered_points)
        point_component_labels.append(np.ones(len(clustered_points)) * component_idx)
    return np.vstack(all_clustered_points), np.concatenate(
        point_component_labels
    ).astype(int)
