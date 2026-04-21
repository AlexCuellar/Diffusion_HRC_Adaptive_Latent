"""
Gaussian mixture over trajectory embeddings (same space as diffusion conditioning).

``population_data`` should be ``(N, D)`` float32/float64 — typically episode embeddings
after the same min–max normalization used by ``PushTStateDataset`` (see
``dataset._episode_emb_norm``), so GMM samples can be passed directly to the U-Net
without an extra ``normalize_data`` step.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import BayesianGaussianMixture

ArrayLike = Union[np.ndarray, list]

_STATE_VERSION = 1


class AdaptiveBehaviorGMM:
    """
    Bayesian GMM (Dirichlet-process concentration) fit to embedding vectors.

    The adaptive ``update_posterior`` path is optional; for diffusion conditioning you
    typically only ``fit`` once and ``sample_behavior``.
    """

    def __init__(
        self,
        population_data: Optional[ArrayLike] = None,
        n_components: int = 10,
        weight_concentration_prior: float = 1e-3,
        learning_rate: float = 0.1,
        *,
        max_iter: int = 200,
        random_state: Optional[int] = None,
        _model: Optional[BayesianGaussianMixture] = None,
    ):
        self.learning_rate = float(learning_rate)
        self.n_components = int(n_components)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self._weight_concentration_prior = float(weight_concentration_prior)

        if _model is not None:
            self.model = _model
            return

        if population_data is None:
            raise ValueError("population_data is required unless loading via AdaptiveBehaviorGMM.load().")

        X = np.asarray(population_data, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"population_data must be (N, D), got shape {X.shape}")
        if X.shape[0] < 2:
            raise ValueError("Need at least 2 rows to fit a mixture.")

        self.model = BayesianGaussianMixture(
            n_components=self.n_components,
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=weight_concentration_prior,
            warm_start=True,
            max_iter=self.max_iter,
            random_state=random_state,
        )
        self.model.fit(X)

    @property
    def embedding_dim(self) -> int:
        m = getattr(self.model, "means_", None)
        if m is None or len(m.shape) < 2:
            return 0
        return int(m.shape[1])

    def fit(self, population_data: ArrayLike) -> "AdaptiveBehaviorGMM":
        """Refit from scratch (replaces ``self.model``)."""
        X = np.asarray(population_data, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"population_data must be (N, D), got shape {X.shape}")
        wcp = self._weight_concentration_prior
        if hasattr(self.model, "get_params"):
            wcp = float(self.model.get_params().get("weight_concentration_prior", wcp))
        self.model = BayesianGaussianMixture(
            n_components=self.n_components,
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=wcp,
            warm_start=True,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.model.fit(X)
        return self

    def update_posterior(self, new_observation: ArrayLike) -> None:
        """
        Updates the model with a single new behavior observation (optional / experimental).
        """
        obs = np.asarray(new_observation, dtype=np.float64).reshape(1, -1)
        pseudo_counts = int(self.learning_rate * 100)
        update_batch = np.repeat(obs, max(1, pseudo_counts), axis=0)
        self.model.fit(update_batch)

    def sample_behavior(self, n_samples: int = 1) -> np.ndarray:
        """Sample ``(n_samples, D)`` in the same coordinate system as training data."""
        n_samples = int(n_samples)
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        samples, _ = self.model.sample(n_samples)
        return np.asarray(samples, dtype=np.float32)

    def save(self, path: Union[str, Path]) -> None:
        """Persist model and hyperparameters (joblib)."""
        import joblib

        path = Path(os.path.expanduser(str(path)))
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": _STATE_VERSION,
            "n_components": self.n_components,
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "weight_concentration_prior": self._weight_concentration_prior,
            "model": self.model,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "AdaptiveBehaviorGMM":
        import joblib

        path = Path(os.path.expanduser(str(path)))
        data = joblib.load(path)
        if isinstance(data, AdaptiveBehaviorGMM):
            return data
        if not isinstance(data, dict) or "model" not in data:
            raise ValueError(f"Unrecognized file format: {path}")
        inst = cls(
            population_data=None,
            n_components=int(data.get("n_components", 10)),
            weight_concentration_prior=float(data.get("weight_concentration_prior", 1e-3)),
            learning_rate=float(data.get("learning_rate", 0.1)),
            max_iter=int(data.get("max_iter", 200)),
            random_state=data.get("random_state"),
            _model=data["model"],
        )
        return inst

    def plot_embedding_space(
        self,
        population_data: ArrayLike,
        save_path: Union[str, Path],
        *,
        title: str = "Embeddings vs GMM (95% iso-density ellipses)",
        alpha_points: float = 0.55,
        dpi: int = 150,
    ) -> None:
        """
        Scatter of data in 2D (PCA if D > 2) with mixture-component ellipses in that plane.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError("plot_embedding_space requires matplotlib.") from e

        X = np.asarray(population_data, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"population_data must be (N, D), got {X.shape}")
        d = X.shape[1]
        path = Path(os.path.expanduser(str(save_path)))
        path.parent.mkdir(parents=True, exist_ok=True)

        if d >= 2:
            pca: Optional[PCA] = None
            Z = X
            if d > 2:
                pca = PCA(n_components=2, random_state=0)
                print("Fitting PCA...")
                Z = pca.fit_transform(X)
            means = self.model.means_
            covs = self.model.covariances_
            w = self.model.weights_
            K = means.shape[0]
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.scatter(Z[:, 0], Z[:, 1], s=14, c="#2c3e50", alpha=alpha_points, label="data", zorder=1)
            for k in range(K):
                if w[k] < 5e-2:
                    continue
                if d > 2 and pca is not None:
                    m = pca.transform(means[k : k + 1])
                    comp = pca.components_
                    mc = comp @ covs[k] @ comp.T
                else:
                    m = means[k : k + 1, :2]
                    mc = covs[k, :2, :2]
                _draw_cov_ellipse(ax, m[0], mc, edgecolor="C3", facecolor="none", lw=1.2, alpha=0.85, zorder=2)
                ax.scatter(float(m[0, 0]), float(m[0, 1]), s=40, marker="x", c="C1", zorder=3)
            ax.set_xlabel("dim 1" if d == 2 else "PC1")
            ax.set_ylabel("dim 2" if d == 2 else "PC2")
            ax.set_title(title)
            ax.legend(loc="best")
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            fig.savefig(path, dpi=dpi)
            plt.close(fig)
        else:
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.scatter(X[:, 0], np.zeros_like(X[:, 0]), s=14, alpha=alpha_points, label="data")
            for k in range(self.model.means_.shape[0]):
                if self.model.weights_[k] < 1e-4:
                    continue
                m = float(self.model.means_[k, 0])
                v = float(np.sqrt(max(self.model.covariances_[k, 0, 0], 1e-12)))
                ax.axvspan(m - 2 * v, m + 2 * v, alpha=0.15, color="C3")
            ax.set_title(title + " (1D projection)")
            ax.set_yticks([])
            fig.tight_layout()
            fig.savefig(path, dpi=dpi)
            plt.close(fig)


def _draw_cov_ellipse(ax, mean: np.ndarray, cov: np.ndarray, **kwargs) -> None:
    from matplotlib.patches import Ellipse

    cov = np.asarray(cov, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64).reshape(2)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-12)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    # ~95% for 2D Gaussian
    chi2 = 5.991
    width = 2.0 * float(np.sqrt(vals[0] * chi2))
    height = 2.0 * float(np.sqrt(vals[1] * chi2))
    ell = Ellipse(xy=mean, width=width, height=height, angle=theta, **kwargs)
    ax.add_patch(ell)
