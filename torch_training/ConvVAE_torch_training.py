from mnist_models.torch_models import ConvVAE_torch
from mnist_models.utils import load_config, generate_experiment_folder, set_seed
from mnist_models.data_loader import read_mnist_images, read_mnist_labels

from pathlib import Path

import yaml

from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
from torch.optim import Adam
import torch
from argparse import ArgumentParser
from tqdm import tqdm


def loss_fcn(recon_imgs, imgs, means, logvars, loss_type='bce', beta = 0.5):
    if loss_type == 'bce':
        img_loss = F.binary_cross_entropy(recon_imgs, imgs, reduction="none")
        img_loss = img_loss.flatten(1).sum(dim=1)
    elif loss_type == 'mse':
        img_loss = F.mse_loss(recon_imgs, imgs, reduction="none")
        img_loss = img_loss.flatten(1).sum(dim=1)
    else:
        raise ValueError(f"Unsupported recon loss type: {loss_type}")

    Kl = -0.5 * torch.sum(1 + logvars - means * means - logvars.exp(), dim=1)

    return (img_loss + beta * Kl).mean(), img_loss.mean(), Kl.mean()





def main():
    parser = ArgumentParser(prog='Torch Training')
    parser.add_argument('-c', '--config', type=str)
    args = parser.parse_args()

    cfg = load_config(args.config)

    # generate folder for saving experiments
    exp_folder = generate_experiment_folder(cfg['out_dir'])
    checkpoint_dir = exp_folder / 'checkpoints'
    log_dir = exp_folder / 'logs'

    # checking and generating folders
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # getting experiment parameters
    epochs = cfg['epochs']
    lr = cfg['lr']
    checkpoint = cfg['checkpoint']
    random_seed = cfg['random_seed']
    beta = cfg.get('beta', 0.5)
    loss_type = cfg.get('loss_type', 'bce')

    # getting model
    model_params = cfg['model_params']

    # saving config
    with open(exp_folder / "config.yaml", "w") as fp:
        yaml.safe_dump(cfg, fp)

    # random seed
    set_seed(random_seed)

    # getting data
    train_data_imgs, n_train, shape_m, shape_n = read_mnist_images(Path('./data/train-images.idx3-ubyte'))
    train_data_labels, _ = read_mnist_labels(Path('./data/train-labels.idx1-ubyte'))

    valid_data_imgs, n_valid, _, _ = read_mnist_images(Path('./data/t10k-images.idx3-ubyte'))
    valid_data_labels, _ = read_mnist_labels(Path('./data/t10k-labels.idx1-ubyte'))

    train_data_imgs = torch.from_numpy(train_data_imgs.copy()).float()/255
    train_data_labels = torch.from_numpy(train_data_labels.copy()).long()

    valid_data_imgs = torch.from_numpy(valid_data_imgs.copy()).float()/255
    valid_data_labels = torch.from_numpy(valid_data_labels.copy()).long()

    train_data_imgs = train_data_imgs.reshape(n_train, 1, shape_m, shape_n)
    valid_data_imgs = valid_data_imgs.reshape(n_valid, 1, shape_m, shape_n)

    train_dataloader = DataLoader(
        TensorDataset(train_data_imgs, train_data_labels),
        batch_size=64,
        shuffle=True
    )

    # updating model params
    model_params['input_size'] = [1, shape_m, shape_n]

    # preparing model
    model = ConvVAE_torch(**model_params)
    writer = SummaryWriter(str(log_dir))
    optimizer = Adam(model.parameters(), lr)

    # saving model params
    with open(exp_folder / "model_params.yaml", "w") as fp:
        yaml.safe_dump(model_params, fp)

    # initialize summary writer
    model.eval()

    with torch.no_grad():
        batch = 64
        total_train_loss = 0
        total_train_img_loss = 0
        total_train_Kl = 0
        for i in range(0, n_train, batch):
            start = i
            end = min(i + batch, n_train)
            train_predict, mean, logvar = model(train_data_imgs[start: end])
            train_loss, img_loss, Kl = loss_fcn(train_predict, train_data_imgs[start: end], mean, logvar, loss_type, beta)
            total_train_loss += train_loss.item() * (end - start)
            total_train_img_loss += img_loss.item() * (end - start)
            total_train_Kl += Kl.item() * (end - start)

        total_valid_loss = 0
        total_valid_img_loss = 0
        total_valid_Kl = 0
        for i in range(0, n_valid, batch):
            start = i
            end = min(i + batch, n_valid)
            valid_predict, mean, logvar = model(valid_data_imgs[start: end])
            valid_loss, img_loss, Kl = loss_fcn(valid_predict, valid_data_imgs[start: end], mean, logvar, loss_type, beta)
            total_valid_loss += valid_loss.item() * (end-start)
            total_valid_img_loss += img_loss.item() * (end-start)
            total_valid_Kl += Kl.item() * (end-start)

    writer.add_scalar("loss/train", total_train_loss/n_train, 0)
    writer.add_scalar("loss/train_img", total_train_img_loss/n_train, 0)
    writer.add_scalar("loss/train_kl", total_train_Kl/n_train, 0)
    writer.add_scalar("loss/valid", total_valid_loss/n_valid, 0)
    writer.add_scalar("loss/valid_img", total_valid_img_loss/n_valid, 0)
    writer.add_scalar("loss/valid_kl", total_valid_Kl/n_valid, 0)

    for epoch in tqdm(range(epochs)):

        if (epoch+1) % checkpoint == 0:
            torch.save(model.state_dict(), checkpoint_dir / f'model_weights_{epoch+1}.pth')

        total_loss = 0
        total_img_loss = 0
        total_kl = 0
        model.train()

        for batch_idx, (inputs, labels) in enumerate(train_dataloader):
            optimizer.zero_grad()
            train_predict, mean, logvars = model(inputs)
            train_loss, img_loss, Kl = loss_fcn(train_predict, inputs, mean, logvars, loss_type, beta)
            train_loss.backward()
            optimizer.step()

            with torch.no_grad():
                total_loss += train_loss.item() * len(labels)
                total_img_loss += img_loss.item() * len(labels)
                total_kl += Kl.item() * len(labels)

        writer.add_scalar("loss/train", total_loss/len(train_data_labels), epoch+1)
        writer.add_scalar("loss/train_img", total_img_loss/len(train_data_labels), epoch+1)
        writer.add_scalar("loss/train_kl", total_kl/len(train_data_labels), epoch+1)

        model.eval()
        with torch.no_grad():
            total_valid_loss = 0
            total_valid_img_loss = 0
            total_valid_Kl = 0
            for i in range(0, n_valid, batch):
                start = i
                end = min(i + batch, n_valid)
                valid_predict, mean, logvar = model(valid_data_imgs[start: end])
                valid_loss, img_loss, Kl = loss_fcn(valid_predict, valid_data_imgs[start: end], mean, logvar, loss_type, beta)
                total_valid_loss += valid_loss.item() * (end - start)
                total_valid_img_loss += img_loss.item() * (end - start)
                total_valid_Kl += Kl.item() * (end - start)

        writer.add_scalar("loss/valid", total_valid_loss/n_valid, epoch+1)
        writer.add_scalar("loss/valid_img", total_valid_img_loss/n_valid, epoch+1)
        writer.add_scalar("loss/valid_kl", total_valid_Kl/n_valid, epoch+1)
        writer.flush()

    writer.close()
    torch.save(model.state_dict(), checkpoint_dir / f'model_weights_{epochs}.pth')


if __name__ == '__main__':
    main()

