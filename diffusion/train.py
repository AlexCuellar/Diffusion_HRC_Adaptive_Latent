#@markdown ### **Training**
#@markdown
#@markdown Takes about an hour. If you don't want to wait, skip to the next cell
#@markdown to load pre-trained weights

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel
from diffusers.optimization import get_scheduler

import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm
from torch.utils.data import default_collate

from .dataset import normalize_data


def _dataloader_batch_sizes(dataset_len: int, batch_size: int, drop_last: bool) -> list[int]:
    if dataset_len == 0 or batch_size <= 0:
        return []
    if drop_last:
        n = dataset_len // batch_size
        return [batch_size] * n
    n = (dataset_len + batch_size - 1) // batch_size
    return [min(batch_size, dataset_len - i * batch_size) for i in range(n)]


def _sample_stratified_indices(
    idx0: np.ndarray,
    idx1: np.ndarray,
    n0: int,
    n1: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n0 / n1 rows from cluster-0 / cluster-1 pools; fall back to the other pool if one is empty."""
    parts: list[np.ndarray] = []
    for k, pool, alt in ((n0, idx0, idx1), (n1, idx1, idx0)):
        if k == 0:
            continue
        src = pool if pool.size else alt
        if src.size == 0:
            continue
        rep = k > src.size
        parts.append(rng.choice(src, size=k, replace=rep))
    if not parts:
        raise RuntimeError("stratified cluster batching: no index pools available")
    out = np.concatenate(parts)
    rng.shuffle(out)
    return out


def train(
    noise_pred_net,
    dataloader,
    noise_scheduler,
    device,
    obs_horizon,
    num_epochs,
    dataset=None,
):
    # Exponential Moving Average
    # accelerates training and improves stability
    # holds a copy of the model weights
    ema = EMAModel(
        parameters=noise_pred_net.parameters(),
        power=0.75)

    # Standard ADAM optimizer
    # Note that EMA parametesr are not optimized
    optimizer = torch.optim.AdamW(
        params=noise_pred_net.parameters(),
        lr=1e-4, weight_decay=1e-6)

    # neg_sine LR schedule with linear warmup
    lr_scheduler = get_scheduler(
        name='cosine',
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=len(dataloader) * num_epochs
    )

    use_embedding = bool(dataset is not None and getattr(dataset, "embedding_dim", 0) > 0)
    use_stratified_cluster = bool(
        not use_embedding
        and dataset is not None
        and getattr(dataset, "cluster_tag_dim", 0) > 0
    )
    cluster_stats = dataset.stats["cluster"] if use_stratified_cluster else None
    cdim = int(dataset.cluster_tag_dim) if use_stratified_cluster else 0
    idx0 = dataset._indices_cluster0 if use_stratified_cluster else None
    idx1 = dataset._indices_cluster1 if use_stratified_cluster else None
    rng = np.random.default_rng()

    def run_step(nbatch, p_cluster_override: float | None) -> float:
        nobs = nbatch["obs"].to(device)
        naction = nbatch["action"].to(device)
        B = nobs.shape[0]

        obs_cond = nobs[:, :obs_horizon, :].flatten(start_dim=1)
        if p_cluster_override is not None:
            assert cluster_stats is not None
            if cdim != 2:
                raise ValueError(
                    f"p_cluster conditioning expects 2D one-hot cluster stats, got cluster_tag_dim={cdim}"
                )
            p = float(p_cluster_override)
            raw_row = np.array([[p, 1.0 - p]], dtype=np.float32)
            row = normalize_data(raw_row, cluster_stats)[0]
            cluster_cond = torch.from_numpy(np.tile(row, (B, 1))).to(
                device=device, dtype=nobs.dtype
            )
            obs_cond = torch.cat([obs_cond, cluster_cond], dim=-1)
        elif "embedding" in nbatch:
            emb = nbatch["embedding"].to(device).reshape(B, -1).to(dtype=nobs.dtype)
            obs_cond = torch.cat([obs_cond, emb], dim=-1)
        elif "cluster" in nbatch:
            cluster_cond = nbatch["cluster"].to(device).reshape(B, -1)
            cluster_cond = cluster_cond.to(dtype=nobs.dtype)
            obs_cond = torch.cat([obs_cond, cluster_cond], dim=-1)

        noise = torch.randn(naction.shape, device=device)

        timesteps = torch.randint(
            0, noise_scheduler.config.num_train_timesteps, (B,), device=device
        ).long()

        noisy_actions = noise_scheduler.add_noise(naction, noise, timesteps)

        noise_pred = noise_pred_net(noisy_actions, timesteps, global_cond=obs_cond)

        loss = nn.functional.mse_loss(noise_pred, noise)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()
        ema.step(noise_pred_net.parameters())
        return loss.item()

    with tqdm(range(num_epochs), desc='Epoch') as tglobal:
        for epoch_idx in tglobal:
            epoch_loss = list()
            if use_embedding:
                with tqdm(dataloader, desc='Batch', leave=False) as tepoch:
                    for nbatch in tepoch:
                        loss_cpu = run_step(nbatch, None)
                        epoch_loss.append(loss_cpu)
                        tepoch.set_postfix(loss=loss_cpu)
            elif use_stratified_cluster:
                ds_len = len(dataset)
                bs = dataloader.batch_size
                drop_last = getattr(dataloader, "drop_last", False)
                batch_sizes = _dataloader_batch_sizes(ds_len, bs, drop_last)
                with tqdm(batch_sizes, desc='Batch', leave=False) as tepoch:
                    for B in tepoch:
                        p_cluster = float(torch.rand(1).item())
                        n0 = int(np.rint(p_cluster * B))
                        n1 = B - n0
                        row_ix = _sample_stratified_indices(idx0, idx1, n0, n1, rng)
                        samples = [dataset[int(i)] for i in row_ix]
                        nbatch = default_collate(samples)
                        loss_cpu = run_step(nbatch, p_cluster)
                        epoch_loss.append(loss_cpu)
                        tepoch.set_postfix(loss=loss_cpu)
            else:
                with tqdm(dataloader, desc='Batch', leave=False) as tepoch:
                    for nbatch in tepoch:
                        loss_cpu = run_step(nbatch, None)
                        epoch_loss.append(loss_cpu)
                        tepoch.set_postfix(loss=loss_cpu)
            tglobal.set_postfix(loss=np.mean(epoch_loss))
    return ema, noise_pred_net