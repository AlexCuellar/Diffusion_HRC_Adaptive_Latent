#@markdown ### **Dataset**
#@markdown
#@markdown Defines `PushTStateDataset` and helper functions
#@markdown
#@markdown The dataset class
#@markdown - Load data (obs, action) from a zarr storage
#@markdown - Normalizes each dimension of obs and action to [-1,1]
#@markdown - Returns
#@markdown  - All possible segments with length `pred_horizon`
#@markdown  - Pads the beginning and the end of each episode with repetition
#@markdown  - key `obs`: shape (obs_horizon, obs_dim)
#@markdown  - key `action`: shape (pred_horizon, action_dim)
#@markdown  - key `cluster` (optional, separate zarr series): shape (1, 2) one-hot per sample,
#@markdown    ``[1, 0]`` = cluster 0, ``[0, 1]`` = cluster 1. Zarr may store legacy shape ``(T, 1)``
#@markdown    with scalar 0/1; it is converted to one-hot when loading.

import numpy as np
import torch
import zarr
import os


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

        # range stops one idx before end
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

# normalize data
def get_data_stats(data):
    data = data.reshape(-1,data.shape[-1])
    stats = {
        'min': np.min(data, axis=0),
        'max': np.max(data, axis=0)
    }
    return stats

def normalize_data(data, stats):
    # nomalize to [0,1]
    ndata = (data - stats['min']) / (stats['max'] - stats['min'])
    # normalize to [-1, 1]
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

# dataset
class PushTStateDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_path,
                 pred_horizon, obs_horizon, action_horizon,
                 raw_pred_horizon=None, action_sample_indices=None):

        # read from zarr dataset
        dataset_root = zarr.open(dataset_path, 'r')
        # All demonstration episodes are concatinated in the first dimension N
        train_data = {
            # (N, action_dim)
            'action': dataset_root['data']['action'][:],
            # (N, obs_dim)
            'obs': dataset_root['data']['state'][:],
        }
        if "cluster" in dataset_root["data"]:
            c = np.asarray(dataset_root["data"]["cluster"][:], dtype=np.float32)
            if c.ndim != 2:
                raise ValueError(f"cluster must be 2D (N, C), got shape {c.shape}")
            if c.shape[1] == 1:
                z = (c[:, 0] >= 0.5).astype(np.float32)
                train_data["cluster"] = np.stack([1.0 - z, z], axis=1).astype(np.float32)
            elif c.shape[1] == 2:
                train_data["cluster"] = c
            else:
                raise ValueError(f"cluster must have 1 or 2 columns, got {c.shape[1]}")
        self.cluster_tag_dim = train_data["cluster"].shape[1] if "cluster" in train_data else 0
        print("ACTION SHAPE: ", train_data["action"].shape)
        print("OBS SHAPE: ", train_data["obs"].shape)
        if self.cluster_tag_dim:
            print("CLUSTER SHAPE: ", train_data["cluster"].shape)
        # Marks one-past the last index for each episode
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

        # compute start and end of each state-action sequence
        # also handles padding
        indices = create_sample_indices(
            episode_ends=episode_ends,
            sequence_length=raw_pred_horizon,
            # add padding such that each timestep in the dataset are seen
            pad_before=obs_horizon-1,
            pad_after=action_horizon-1)

        # compute statistics and normalized data to [-1,1]
        stats = dict()
        normalized_train_data = dict()
        for key, data in train_data.items():
            stats[key] = get_data_stats(data)
            normalized_train_data[key] = normalize_data(data, stats[key])

        self.indices = indices
        self.stats = stats
        self.normalized_train_data = normalized_train_data

        # Per-sample binary cluster (from raw zarr), for stratified training batches
        if self.cluster_tag_dim:
            raw_c = train_data["cluster"]
            idx0: list[int] = []
            idx1: list[int] = []
            for i in range(len(self.indices)):
                buf_start = int(self.indices[i, 0])
                label = int(np.argmax(raw_c[buf_start]))
                (idx0 if label == 0 else idx1).append(i)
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
        # all possible segments of the dataset
        return len(self.indices)

    def __getitem__(self, idx):
        # get the start/end indices for this datapoint
        buffer_start_idx, buffer_end_idx, \
            sample_start_idx, sample_end_idx = self.indices[idx]

        # get nomralized data using these indices
        nsample = sample_sequence(
            train_data=self.normalized_train_data,
            sequence_length=self.raw_pred_horizon,
            buffer_start_idx=buffer_start_idx,
            buffer_end_idx=buffer_end_idx,
            sample_start_idx=sample_start_idx,
            sample_end_idx=sample_end_idx
        )

        # discard unused observations
        nsample['obs'] = nsample['obs'][:self.obs_horizon,:]
        nsample['action'] = nsample['action'][self.action_sample_indices, :]
        if self.cluster_tag_dim:
            # Episode-constant tag: one timestep is enough (same value along T)
            nsample['cluster'] = nsample['cluster'][:1]
        return nsample
