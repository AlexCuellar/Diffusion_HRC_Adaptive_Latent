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

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from scipy.stats import multivariate_normal

ArrayLike = Union[np.ndarray, list]

# v1: dict with sklearn ``model`` only (legacy). v2: full sufficient stats + parameters.
_STATE_VERSION = 2


class AdaptiveBehaviorGMM:
    """
    GMM with explicit ``pi``, ``mu``, ``sigma`` and sufficient statistics ``s0``, ``s1``, ``s2``.

    ``sample_behavior`` draws from ``(pi, mu, sigma)`` so it stays consistent after
    ``update_posterior``. Use :meth:`save` / :meth:`load` for persistence (not raw pickle
    of the object unless you also restore all attributes).
    """

    def __init__(
        self,
        population_data: Optional[ArrayLike] = None,
        n_components: int = 10,
        weight_concentration_prior: float = 1e5,
        learning_rate: float = 0.1,
        *,
        max_iter: int = 200000,
        random_state: Optional[int] = None,
    ):
        self.learning_rate = float(learning_rate)
        self.n_components = int(n_components)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self._weight_concentration_prior = float(weight_concentration_prior)
        self.model: Optional[GaussianMixture] = None

        if population_data is None:
            raise ValueError("population_data is required; use AdaptiveBehaviorGMM.load() to restore from disk.")

        X = np.asarray(population_data, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"population_data must be (N, D), got shape {X.shape}")
        if X.shape[0] < 2:
            raise ValueError("Need at least 2 rows to fit a mixture.")

        self.D = int(X.shape[1])

        self.model = GaussianMixture(
            n_components=self.n_components,
            covariance_type="full",
            n_init=5,
            random_state=self.random_state,
        )
        self.model.fit(X)

        self.s0 = np.asarray(self.model.weights_, dtype=np.float64).copy()
        self.s1 = self.model.means_ * self.s0[:, np.newaxis]
        self.s2 = np.zeros((self.n_components, self.D, self.D), dtype=np.float64)
        for k in range(self.n_components):
            outer_mean = np.outer(self.model.means_[k], self.model.means_[k])
            self.s2[k] = (self.model.covariances_[k] + outer_mean) * self.model.weights_[k]

        self._update_parameters()

    def _reinit_from_sklearn_model(self) -> None:
        """Rebuild s0,s1,s2 and pi,mu,sigma from a fitted sklearn GaussianMixture (legacy load)."""
        if self.model is None:
            raise ValueError("No sklearn model to rebuild from.")
        gm = self.model
        self.D = int(gm.means_.shape[1])
        self.n_components = int(gm.n_components)
        self.s0 = np.asarray(gm.weights_, dtype=np.float64).copy()
        self.s1 = gm.means_ * self.s0[:, np.newaxis]
        self.s2 = np.zeros((self.n_components, self.D, self.D), dtype=np.float64)
        for k in range(self.n_components):
            outer_mean = np.outer(gm.means_[k], gm.means_[k])
            self.s2[k] = (gm.covariances_[k] + outer_mean) * gm.weights_[k]
        self._update_parameters()

    def _update_parameters(self) -> None:
        """M-step: sufficient statistics -> pi, mu, sigma."""
        s0 = np.maximum(self.s0, 1e-16)
        self.pi = s0 / np.sum(s0)
        self.mu = self.s1 / s0[:, np.newaxis]
        self.sigma = np.zeros((self.n_components, self.D, self.D), dtype=np.float64)
        for k in range(self.n_components):
            outer_mu = np.outer(self.mu[k], self.mu[k])
            self.sigma[k] = (self.s2[k] / s0[k]) - outer_mu
            self.sigma[k] += np.eye(self.D) * 1e-6

    @property
    def embedding_dim(self) -> int:
        return int(getattr(self, "D", 0))

    def update_posterior(self, x: ArrayLike) -> None:
        """Online EM-style update for a single observation."""
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.D:
            raise ValueError(f"Expected observation dim {self.D}, got {x.shape[0]}")

        phi = np.zeros(self.n_components, dtype=np.float64)
        for k in range(self.n_components):
            phi[k] = self.pi[k] * multivariate_normal.pdf(x, self.mu[k], self.sigma[k])
        phi /= np.sum(phi) + 1e-10

        lr = self.learning_rate
        self.s0 = (1.0 - lr) * self.s0 + lr * phi
        for k in range(self.n_components):
            self.s1[k] = (1.0 - lr) * self.s1[k] + lr * phi[k] * x
            self.s2[k] = (1.0 - lr) * self.s2[k] + lr * phi[k] * np.outer(x, x)

        self._update_parameters()

    def sample_behavior(self, n_samples: int = 1) -> np.ndarray:
        """Sample ``(n_samples, D)`` from ``(pi, mu, sigma)`` (same space as training)."""
        n_samples = int(n_samples)
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        rng = np.random.default_rng(self.random_state)
        pi = np.asarray(self.pi, dtype=np.float64)
        pi = np.maximum(pi, 1e-16)
        pi /= np.sum(pi)
        comp = rng.choice(self.n_components, size=n_samples, p=pi)
        out = np.empty((n_samples, self.D), dtype=np.float64)
        for i in range(n_samples):
            k = int(comp[i])
            out[i] = rng.multivariate_normal(self.mu[k], self.sigma[k])
        return out.astype(np.float32)

    def save(self, path: Union[str, Path]) -> None:
        """Persist all parameters and sufficient statistics (joblib, format v2)."""
        path = Path(os.path.expanduser(str(path)))
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": _STATE_VERSION,
            "n_components": self.n_components,
            "D": self.D,
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "weight_concentration_prior": self._weight_concentration_prior,
            "s0": np.asarray(self.s0),
            "s1": np.asarray(self.s1),
            "s2": np.asarray(self.s2),
        }
        joblib.dump(payload, path)

    @classmethod
    def _from_state_dict(cls, data: dict[str, Any]) -> "AdaptiveBehaviorGMM":
        inst = object.__new__(cls)
        inst.n_components = int(data["n_components"])
        inst.D = int(data["D"])
        inst.learning_rate = float(data["learning_rate"])
        inst.max_iter = int(data.get("max_iter", 200000))
        inst.random_state = data.get("random_state")
        inst._weight_concentration_prior = float(data.get("weight_concentration_prior", 1e5))
        inst.model = None
        inst.s0 = np.asarray(data["s0"], dtype=np.float64)
        inst.s1 = np.asarray(data["s1"], dtype=np.float64)
        inst.s2 = np.asarray(data["s2"], dtype=np.float64)
        inst._update_parameters()
        return inst

    @classmethod
    def _from_legacy_joblib_dict(cls, data: dict[str, Any]) -> "AdaptiveBehaviorGMM":
        """v1 payload: only sklearn ``model`` (+ hyperparameters)."""
        inst = object.__new__(cls)
        inst.n_components = int(data.get("n_components", data["model"].n_components))
        inst.learning_rate = float(data.get("learning_rate", 0.1))
        inst.max_iter = int(data.get("max_iter", 200000))
        inst.random_state = data.get("random_state")
        inst._weight_concentration_prior = float(data.get("weight_concentration_prior", 1e5))
        inst.model = data["model"]
        inst._reinit_from_sklearn_model()
        return inst

    @classmethod
    def load(cls, path: Union[str, Path]) -> "AdaptiveBehaviorGMM":
        path = Path(os.path.expanduser(str(path)))
        data: Any = joblib.load(path)
        inst = object.__new__(cls)
        inst.n_components = int(data["n_components"])
        inst.D = int(data["D"])
        inst.learning_rate = float(data["learning_rate"])
        inst.max_iter = int(data.get("max_iter", 200000))
        inst.random_state = data.get("random_state")
        inst._weight_concentration_prior = float(data.get("weight_concentration_prior", 1e5))
        inst.model = None
        inst.s0 = np.asarray(data["s0"], dtype=np.float64)
        inst.s1 = np.asarray(data["s1"], dtype=np.float64)
        inst.s2 = np.asarray(data["s2"], dtype=np.float64)
        inst._update_parameters()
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
        """Scatter in 2D (PCA if D > 2) with ellipses from ``mu`` / ``sigma`` / ``pi``."""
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

        means = self.mu
        covs = self.sigma
        w = self.pi

        if d >= 2:
            pca: Optional[PCA] = None
            Z = X
            if d > 2:
                pca = PCA(n_components=2, random_state=0)
                Z = pca.fit_transform(X)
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
            for k in range(self.mu.shape[0]):
                if self.pi[k] < 1e-4:
                    continue
                m = float(self.mu[k, 0])
                v = float(np.sqrt(max(self.sigma[k, 0, 0], 1e-12)))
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
    chi2 = 5.991
    width = 2.0 * float(np.sqrt(vals[0] * chi2))
    height = 2.0 * float(np.sqrt(vals[1] * chi2))
    ell = Ellipse(xy=mean, width=width, height=height, angle=theta, **kwargs)
    ax.add_patch(ell)
