# conda activate diffusion_upgraded

python envs/fetch_augment_trajectories.py \
        --in data/fetch_human_data/human_02.zarr \
        --out data/fetch_human_data/human_02_aug.zarr \
        --num 100 \
        --seed 1 \
        --overwrite

python3 run_trajectory_embedding_vae_fetch.py \
        --dataset data/fetch_human_data/human_02_aug.zarr \
        --latent-dim 8 \
        --plot
    
python3 embeddings_gmm/fit_embedding_gmm.py\
        --dataset data/fetch_human_data/human_02_aug.zarr \
        --episode-embeddings checkpoints/trajectory_vae_fetch/embeddings.npy \
        --out checkpoints/GMM/gmm_fetch.joblib \
        --plot checkpoints/GMM/gmm_fetch_pca.png

python3 trajectory_diffusion/diffusion_fetch.py \
        --dataset data/fetch_human_data/human_02_aug.zarr \
        --episode-embeddings checkpoints/trajectory_vae_fetch/embeddings.npy \
        --embedding-gmm checkpoints/GMM/gmm_fetch.joblib \
