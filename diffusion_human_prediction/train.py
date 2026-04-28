#@markdown ### **Training**
#@markdown
#@markdown DDPM training loop: observation windows + **embedding** global conditioning only.

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel
from diffusers.optimization import get_scheduler

import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm


def train(
    noise_pred_net,
    dataloader,
    noise_scheduler,
    device,
    obs_horizon,
    num_epochs,
):
    ema = EMAModel(
        parameters=noise_pred_net.parameters(),
        power=0.75)

    optimizer = torch.optim.AdamW(
        params=noise_pred_net.parameters(),
        lr=1e-4, weight_decay=1e-6)

    lr_scheduler = get_scheduler(
        name='cosine',
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=len(dataloader) * num_epochs
    )

    def run_step(nbatch) -> float:
        nobs = nbatch["obs"].to(device)
        naction = nbatch["action"].to(device)
        B = nobs.shape[0]

        obs_cond = nobs[:, :obs_horizon, :].flatten(start_dim=1)
        if "embedding" not in nbatch:
            raise KeyError("Batch must contain 'embedding' (use PushTStateDataset with episode_embeddings).")
        emb = nbatch["embedding"].to(device).reshape(B, -1).to(dtype=nobs.dtype)
        obs_cond = torch.cat([obs_cond, emb], dim=-1)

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
        for _epoch_idx in tglobal:
            epoch_loss = list()
            with tqdm(dataloader, desc='Batch', leave=False) as tepoch:
                for nbatch in tepoch:
                    loss_cpu = run_step(nbatch)
                    epoch_loss.append(loss_cpu)
                    tepoch.set_postfix(loss=loss_cpu)
            tglobal.set_postfix(loss=np.mean(epoch_loss))
    return ema, noise_pred_net
