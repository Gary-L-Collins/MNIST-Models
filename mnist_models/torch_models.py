from typing import Union, List, Tuple

import torch
from torch import nn


def activation(name):
    name = name.lower()
    if name == 'relu':
        return nn.ReLU()
    elif name == 'tanh':
        return nn.Tanh()
    elif name == 'sigmoid':
        return nn.Sigmoid()
    else:
        print("WARNING: Not a valid activation function. Returning ReLU")
        return nn.ReLU()


class MLP_torch(nn.Module):

    def __init__(
            self,
            input_size: int,
            output_size: int,
            sizes: List[int],
            act: str = 'relu',
            dropout: float = 0.1
    ):
        super().__init__()

        if len(sizes) == 0:
            layers = [nn.Linear(input_size, output_size)]
        else:
            layers = [nn.Linear(input_size, sizes[0])]
            for i in range(1, len(sizes)):
                layers.append(activation(act))
                layers.append(nn.Linear(sizes[i-1], sizes[i]))
                if 0 < dropout < 1:
                    layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(sizes[-1], output_size))

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)




class CNN_torch(nn.Module):

    def __init__(
            self,
            input_size: Tuple[int, int, int],
            output_size: int,
            sizes: List[Tuple[int, int, int]],
            mlp_sizes: List[int],
            act: str = "relu",
            dropout: float = 0.2
    ):
        super().__init__()

        # convolution part
        layers_cnn = []
        for i, o, k in sizes:
            # in channels, out channels, kernel size
            layers_cnn.append(nn.Conv2d(i, o, k))
            layers_cnn.append(nn.BatchNorm2d(o))
            layers_cnn.append(activation(act))
            layers_cnn.append(nn.MaxPool2d(2))
            if 0 < dropout < 1:
                layers_cnn.append(nn.Dropout(dropout))

        self.cnn = nn.Sequential(*layers_cnn)

        # precompute flattening
        with torch.no_grad():
            dummy = torch.zeros(1, *input_size)
            cnn_out = self.cnn(dummy)
            flattened_size = cnn_out.view(1, -1).shape[1]

        # mlp
        if mlp_sizes:
            layers_mlp = [nn.Linear(flattened_size, mlp_sizes[0])]
            layers_mlp.append(activation(act))
            for i in range(1, len(mlp_sizes)):
                layers_mlp.append(nn.Linear(mlp_sizes[i - 1], mlp_sizes[i]))
                layers_mlp.append(activation(act))
                if 0 < dropout < 1:
                    layers_mlp.append(nn.Dropout2d(dropout))
            layers_mlp.append(nn.Linear(mlp_sizes[-1], output_size))
        else:
            layers_mlp = [nn.Linear(flattened_size, output_size)]

        self.mlp = nn.Sequential(*layers_mlp)

    def forward(self, x):
        x = self.cnn(x)
        x = torch.flatten(x, start_dim=1)
        x = self.mlp(x)
        return x


class ConvVAE_torch(nn.Module):
    def __init__(self,
                 input_size: Tuple[int, int, int],
                 encoder_sizes: List[Tuple[int, int, int, int, int]],
                 latent_space_size: int,
                 act: str = 'relu',
                 batch_norm: bool = False,
                 dropout: float=0.1,
                 final_activation: str = None,
                 ):

        super().__init__()

        self.latent_space_size = latent_space_size
        # convolution part
        layers_encoder = []
        decoder_specs = []

        C, H, W = input_size
        for i, o, k, s, p in encoder_sizes:
            if i != C:
                raise ValueError(f"Encoder spec expected in_channels={C}, got {i}")

            # in channels, out channels, kernel size
            layers_encoder.append(nn.Conv2d(i, o, k, stride=s, padding=p))

            if batch_norm:
                layers_encoder.append(nn.BatchNorm2d(o))

            layers_encoder.append(activation(act))

            if 0 < dropout < 1:
                layers_encoder.append(nn.Dropout2d(dropout))

            # Compute output spatial size after this encoder layer
            H_out = (H + 2 * p - k) // s + 1
            W_out = (W + 2 * p - k) // s + 1

            # Compute what ConvTranspose2d would produce with output_padding=0
            H_back0 = (H_out - 1) * s - 2 * p + k
            W_back0 = (W_out - 1) * s - 2 * p + k

            out_pad_h = H - H_back0
            out_pad_w = W - W_back0

            if not (0 <= out_pad_h < s):
                raise ValueError(
                    f"Invalid output_padding height={out_pad_h} for layer {(i, o, k, s, p)}"
                )
            if not (0 <= out_pad_w < s):
                raise ValueError(
                    f"Invalid output_padding width={out_pad_w} for layer {(i, o, k, s, p)}"
                )

            decoder_specs.append((i, o, k, s, p, (out_pad_h, out_pad_w)))

            # Update current feature-map size
            C, H, W = o, H_out, W_out

        self.encoder = nn.Sequential(*layers_encoder)

        # precompute flattening
        with torch.no_grad():
            dummy = torch.zeros(1, *input_size)
            encoder_out = self.encoder(dummy)
            flattened_size = encoder_out.view(1, -1).shape[1]

            self.flatten_size = flattened_size
            self.unflatten_size = encoder_out.shape[1:]


        # 1 step mlp, 2 * latent space for mean and variance
        self.mlp_encode = nn.Linear(flattened_size, latent_space_size * 2)

        # mlp decoder
        self.mlp_decode = nn.Linear(latent_space_size, flattened_size)

        # decoder
        layers_decoder = []
        for idx, (i, o, k, s, p, out_pad) in enumerate(reversed(list(decoder_specs))):

            layers_decoder.append(nn.ConvTranspose2d(o, i, k, stride=s, padding=p, output_padding=out_pad))

            is_last = (idx == len(encoder_sizes) - 1)
            if not is_last:
                if batch_norm:
                    layers_decoder.append(nn.BatchNorm2d(i))
                layers_decoder.append(activation(act))
                if 0 < dropout < 1:
                    layers_decoder.append(nn.Dropout2d(dropout))

        if final_activation == "sigmoid":
            layers_decoder.append(nn.Sigmoid())
        elif final_activation == "tanh":
            layers_decoder.append(nn.Tanh())
        elif final_activation is not None:
            raise ValueError(f"Unsupported final activation: {final_activation}")

        self.decoder = nn.Sequential(*layers_decoder)

    def reparameterization(self, mean, logvar, deterministic=False):
        if deterministic:
            return mean
        epsilon = torch.randn_like(logvar)
        z = mean + torch.exp(0.5 * logvar) * epsilon
        return z

    def encode(self, x):
        x = self.encoder(x)
        x = torch.flatten(x, start_dim=1)
        x = self.mlp_encode(x)
        return x

    def decode(self, x):
        x = self.mlp_decode(x)
        x = x.view(x.size(0), *self.unflatten_size)
        x = self.decoder(x)
        return x

    def forward(self, x, deterministic=False):
        x = self.encode(x)
        mean = x[:, :self.latent_space_size]
        logvar = x[:, self.latent_space_size:]
        x = self.reparameterization(mean, logvar, deterministic)
        x = self.decode(x)
        return x, mean, logvar












