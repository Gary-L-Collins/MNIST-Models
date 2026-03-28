from typing import List, Tuple, Callable

import jax
import jax.numpy as jnp
from flax import linen as nn



def activation(name) -> Callable[[jnp.ndarray], jnp.ndarray]:
    name = name.lower()
    if name == "relu":
        return nn.relu
    elif name == "tanh":
        return jnp.tanh
    elif name == "sigmoid":
        return nn.sigmoid
    else:
        print("WARNING: Not a valid activation function. Returning ReLU")
        return nn.relu

class MLP_jax(nn.Module):
    output_size: int
    sizes: List[int]
    act: str = "relu"
    dropout: float = 0.1
    training: bool = True

    def setup(self):
        self.hidden_layers = [nn.Dense(size) for size in self.sizes]
        self.output_layer = nn.Dense(self.output_size)
        self.dropout_layer = nn.Dropout(rate=self.dropout)
        self.act_fn = activation(self.act)

    def __call__(self, x):
        for layer in self.hidden_layers:
            x = self.act_fn(layer(x))
            x = self.dropout_layer(x, deterministic=not self.training)
        return self.output_layer(x)

