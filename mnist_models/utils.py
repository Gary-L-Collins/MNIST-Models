import yaml
from datetime import datetime
import uuid
from pathlib import Path

import torch
import random
import numpy as np
import os

import matplotlib.pyplot as plt

def set_seed(seed_value=0):
    """Set seeds for reproducibility across all devices (CPU and GPU)."""
    random.seed(seed_value)
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value) # if using multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_config(file_path: str=None) -> dict:

    with open(file_path) as fp:
        cfg = yaml.safe_load(fp) or {}

    cfg.setdefault('model', 'mlp')
    cfg.setdefault('model_params', [])
    cfg.setdefault('epochs', 1000)
    cfg.setdefault('lr', 0.001)
    cfg.setdefault('checkpoint', 200)
    cfg.setdefault('out_dir', '.')
    cfg.setdefault('random_seed', 0)

    return cfg

def generate_experiment_folder(parent_directory: str) -> Path:

    _time = datetime.now().strftime("%Y%m%d_%H%M%S")
    pid = f"{_time}_{uuid.uuid4().hex[:8]}"

    p = Path(parent_directory) / pid
    p.mkdir(parents=True, exist_ok=False)

    (p / 'checkpoints').mkdir()
    (p / 'logs').mkdir()

    return p

def plot_latent_space(model, latent_space_indx=[0,1], scale=1.0, n=25, digit_size=28, figsize=15):
    # display a n*n 2D manifold of digits
    figure = np.zeros((digit_size * n, digit_size * n))

    # construct a grid
    grid_x = np.linspace(-scale, scale, n)
    grid_y = np.linspace(-scale, scale, n)[::-1]

    # latent space
    lsize = model.latent_space_size
    lspace = np.zeros((lsize,1))

    for i, yi in enumerate(grid_y):
        for j, xi in enumerate(grid_x):
            lspace[latent_space_indx[0],0] = xi
            lspace[latent_space_indx[1],0] = yi
            z_sample = torch.tensor(lspace.reshape(1,1,1,lsize), dtype=torch.float)
            x_decoded = model.decode(z_sample)
            digit = x_decoded[0].detach().reshape(digit_size, digit_size)
            figure[i * digit_size : (i + 1) * digit_size, j * digit_size : (j + 1) * digit_size,] = digit

    plt.figure(figsize=(figsize, figsize))
    plt.title('VAE Latent Space Visualization')
    start_range = digit_size // 2
    end_range = n * digit_size + start_range
    pixel_range = np.arange(start_range, end_range, digit_size)
    sample_range_x = np.round(grid_x, 1)
    sample_range_y = np.round(grid_y, 1)
    plt.xticks(pixel_range, sample_range_x)
    plt.yticks(pixel_range, sample_range_y)
    plt.xlabel("mean, z [0]")
    plt.ylabel("var, z [1]")
    plt.imshow(figure, cmap="Greys_r")
    plt.show()


