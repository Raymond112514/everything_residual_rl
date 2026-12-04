import numpy as np
import torch


class Identity:
    def __init__(self, chunk_dim: int, **_):
        self.dim = chunk_dim

    def fit(self, chunks: np.ndarray) -> None:
        pass

    def to(self, device) -> "Identity":
        return self

    def decode(self, u: torch.Tensor) -> torch.Tensor:
        return u


class PCA:
    def __init__(self, chunk_dim: int, pca_k: int, **_):
        self.chunk_dim = chunk_dim
        self.dim = pca_k
        self.V = None
        self.evr = None

    def fit(self, chunks: np.ndarray) -> None:
        assert len(chunks) >= self.dim, "fewer warmup chunks than pca_k"
        centered = chunks - chunks.mean(0)
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        self.evr = s**2 / (s**2).sum()
        self.V = torch.as_tensor(vt[: self.dim].T.copy(), dtype=torch.float32)

    def to(self, device) -> "PCA":
        self.V = self.V.to(device)
        return self

    def decode(self, u: torch.Tensor) -> torch.Tensor:
        return u @ self.V.T


ACTION_MAPS = {"identity": Identity, "pca": PCA}


def make_action_map(name: str, chunk_dim: int, pca_k: int):
    return ACTION_MAPS[name](chunk_dim=chunk_dim, pca_k=pca_k)
