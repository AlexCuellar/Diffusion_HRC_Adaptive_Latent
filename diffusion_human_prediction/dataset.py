#@markdown ### **Dataset**
#@markdown
#@markdown Defines `PushTStateDataset` and helper functions
#@markdown
#@markdown Pipeline: zarr trajectories + ``episode_embeddings.npy`` (per-episode) → model
#@markdown conditioning is always the **embedding** (normalized). Optional zarr ``cluster``
#@markdown is loaded **only for analysis** (``cluster_eval`` on each sample), never for training.

import os
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import zarr


def create_sample_indices(
        episode_ends:np.ndarray, sequence_length:int,
        pad_before: int=0, pad_after: int=0):
    indices = list()
    for i in range(len(episode_ends)):
        start_idx = 0
        if i > 0:
            start_idx = episode_ends[i-1]
        end_idx = episode_ends[i]
        episode_length = end_idx - start_idx

        min_start = -pad_before
        max_start = episode_length - sequence_length + pad_after

        for idx in range(min_start, max_start+1):
            buffer_start_idx = max(idx, 0) + start_idx
            buffer_end_idx = min(idx+sequence_length, episode_length) + start_idx
            start_offset = buffer_start_idx - (idx+start_idx)
            end_offset = (idx+sequence_length+start_idx) - buffer_end_idx
            sample_start_idx = 0 + start_offset
            sample_end_idx = sequence_length - end_offset
            indices.append([
                buffer_start_idx, buffer_end_idx,
                sample_start_idx, sample_end_idx])
    indices = np.array(indices)
    return indices


def sample_sequence(train_data, sequence_length,
                    buffer_start_idx, buffer_end_idx,
                    sample_start_idx, sample_end_idx):
    result = dict()
    for key, input_arr in train_data.items():
        sample = input_arr[buffer_start_idx:buffer_end_idx]
        data = sample
        if (sample_start_idx > 0) or (sample_end_idx < sequence_length):
            data = np.zeros(
                shape=(sequence_length,) + input_arr.shape[1:],
                dtype=input_arr.dtype)
            if sample_start_idx > 0:
                data[:sample_start_idx] = sample[0]
            if sample_end_idx < sequence_length:
                data[sample_end_idx:] = sample[-1]
            data[sample_start_idx:sample_end_idx] = sample
        result[key] = data
    return result


def get_data_stats(data):
    data = data.reshape(-1,data.shape[-1])
    stats = {
        'min': np.min(data, axis=0),
        'max': np.max(data, axis=0)
    }
    return stats

def normalize_data(data, stats):
    ndata = (data - stats['min']) / (stats['max'] - stats['min'])
    ndata = ndata * 2 - 1
    return ndata

def unnormalize_data(ndata, stats):
    ndata = (ndata + 1) / 2
    data = ndata * (stats['max'] - stats['min']) + stats['min']
    return data


def make_mixed_horizon_indices(dense_prefix=16, total_horizon=96, sparse_stride=8):
    dense = np.arange(0, dense_prefix, dtype=np.int64)
    sparse_start = dense_prefix + sparse_stride - 1
    sparse = np.arange(sparse_start, total_horizon, sparse_stride, dtype=np.int64)
    return np.concatenate([dense, sparse], axis=0)


class PushTStateDataset(torch.utils.data.Dataset):
    """
    Sliding-window samples over zarr ``state`` / ``action`` with per-episode **embeddings**
    for diffusion conditioning. Optional ``cluster`` in zarr is exposed as ``cluster_eval``
    (scalar class id) for analysis only.
    """

    def __init__(
        self,
        dataset_path,
        pred_horizon,
        obs_horizon,
        action_horizon,
        episode_embeddings: Union[str, Path, np.ndarray],
        raw_pred_horizon=None,
        action_sample_indices=None,
    ):
        if episode_embeddings is None or (
            isinstance(episode_embeddings, str) and not str(episode_embeddings).strip()
        ):
            raise ValueError(
                "episode_embeddings is required (path to embeddings.npy or an array (n_episodes, E))."
            )

        dataset_root = zarr.open(dataset_path, 'r')
        train_data = {
            'action': dataset_root['data']['action'][:],
            'obs': dataset_root['data']['state'][:],
        }

        cluster_full: Optional[np.ndarray] = None
        if "cluster" in dataset_root["data"]:
            c = np.asarray(dataset_root["data"]["cluster"][:], dtype=np.float32)
            if c.ndim != 2:
                raise ValueError(f"cluster must be 2D (N, C), got shape {c.shape}")
            if c.shape[1] == 1:
                z = (c[:, 0] >= 0.5).astype(np.float32)
                cluster_full = np.stack([1.0 - z, z], axis=1).astype(np.float32)
            elif c.shape[1] == 2:
                cluster_full = c
            else:
                raise ValueError(f"cluster must have 1 or 2 columns, got {c.shape[1]}")

        if isinstance(episode_embeddings, (str, Path)):
            emb_path = os.path.expanduser(str(episode_embeddings))
            emb_raw = np.load(emb_path)
        else:
            emb_raw = np.asarray(episode_embeddings, dtype=np.float32)
        if emb_raw.ndim != 2:
            raise ValueError(f"episode_embeddings must be (n_episodes, E), got {emb_raw.shape}")
        n_eps = len(dataset_root["meta"]["episode_ends"])
        if emb_raw.shape[0] != n_eps:
            raise ValueError(
                f"episode_embeddings rows ({emb_raw.shape[0]}) must match n_episodes ({n_eps})"
            )
        self.embedding_dim = int(emb_raw.shape[1])
        emb_stats = get_data_stats(emb_raw)
        self._episode_emb_norm = normalize_data(emb_raw, emb_stats).astype(np.float32)
        print("EPISODE EMBEDDINGS: ", emb_raw.shape)

        print("ACTION SHAPE: ", train_data["action"].shape)
        print("OBS SHAPE: ", train_data["obs"].shape)
        self.obs_dim = int(train_data["obs"].shape[1])
        episode_ends = dataset_root['meta']['episode_ends'][:]

        if raw_pred_horizon is None:
            raw_pred_horizon = pred_horizon
        if action_sample_indices is None:
            action_sample_indices = np.arange(pred_horizon, dtype=np.int64)
        action_sample_indices = np.asarray(action_sample_indices, dtype=np.int64)
        if np.any(action_sample_indices < 0):
            raise ValueError("action_sample_indices must be non-negative")
        if action_sample_indices.size != pred_horizon:
            raise ValueError("pred_horizon must equal len(action_sample_indices)")
        if np.any(action_sample_indices >= raw_pred_horizon):
            raise ValueError("action_sample_indices must be < raw_pred_horizon")

        indices = create_sample_indices(
            episode_ends=episode_ends,
            sequence_length=raw_pred_horizon,
            pad_before=obs_horizon-1,
            pad_after=action_horizon-1)

        stats = dict()
        normalized_train_data = dict()
        for key, data in train_data.items():
            stats[key] = get_data_stats(data)
            normalized_train_data[key] = normalize_data(data, stats[key])
        stats["embedding"] = emb_stats

        self.indices = indices
        self.stats = stats
        self.normalized_train_data = normalized_train_data

        ends = np.asarray(episode_ends, dtype=np.int64)
        self._sample_episode_ids = np.zeros(len(self.indices), dtype=np.int64)
        for i in range(len(self.indices)):
            buf_start = int(self.indices[i, 0])
            self._sample_episode_ids[i] = int(np.digitize(buf_start, ends))

        n_eps = len(ends)
        self._episode_cluster_id: Optional[np.ndarray] = None
        self._eval_cluster_by_sample: Optional[np.ndarray] = None
        if cluster_full is not None:
            self._eval_cluster_by_sample = np.zeros(len(self.indices), dtype=np.int64)
            ep_starts = np.zeros_like(ends)
            ep_starts[1:] = ends[:-1]
            self._episode_cluster_id = np.zeros(n_eps, dtype=np.int64)
            for ep in range(n_eps):
                s0 = int(ep_starts[ep])
                self._episode_cluster_id[ep] = int(np.argmax(cluster_full[s0]))
            for i in range(len(self.indices)):
                buf_start = int(self.indices[i, 0])
                self._eval_cluster_by_sample[i] = int(np.argmax(cluster_full[buf_start]))

            raw_labels = self._eval_cluster_by_sample
            idx0 = [i for i in range(len(self.indices)) if int(raw_labels[i]) == 0]
            idx1 = [i for i in range(len(self.indices)) if int(raw_labels[i]) == 1]
            self._indices_cluster0 = np.asarray(idx0, dtype=np.int64)
            self._indices_cluster1 = np.asarray(idx1, dtype=np.int64)
        else:
            self._indices_cluster0 = np.empty(0, dtype=np.int64)
            self._indices_cluster1 = np.empty(0, dtype=np.int64)

        self.pred_horizon = pred_horizon
        self.raw_pred_horizon = raw_pred_horizon
        self.action_horizon = action_horizon
        self.obs_horizon = obs_horizon
        self.action_sample_indices = action_sample_indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        buffer_start_idx, buffer_end_idx, \
            sample_start_idx, sample_end_idx = self.indices[idx]

        nsample = sample_sequence(
            train_data=self.normalized_train_data,
            sequence_length=self.raw_pred_horizon,
            buffer_start_idx=buffer_start_idx,
            buffer_end_idx=buffer_end_idx,
            sample_start_idx=sample_start_idx,
            sample_end_idx=sample_end_idx
        )

        nsample['obs'] = nsample['obs'][:self.obs_horizon,:]
        nsample['action'] = nsample['action'][self.action_sample_indices, :]
        ep = int(self._sample_episode_ids[idx])
        emb = self._episode_emb_norm[ep]
        nsample["embedding"] = emb.reshape(1, -1).astype(np.float32)
        if self._eval_cluster_by_sample is not None:
            nsample["cluster_eval"] = torch.tensor(int(self._eval_cluster_by_sample[idx]), dtype=torch.long)
        return nsample
