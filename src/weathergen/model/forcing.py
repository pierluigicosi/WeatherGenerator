# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Adapter for external forcing (e.g. ERA5 atmosphere) injected at every step of the latent rollout.

The forcing is encoded with the SAME encoder as the model input. Its tokens live in the same latent
space as the rollout tokens, so they are projected (Linear or MLP) and ADDED to the rollout state
before each forecast step:

    tokens_k = tokens_{k-1} + gate * proj(encoder(forcing_k))

`gate` is a learnable scalar initialised to 0, so a model trained without forcing (or a pretrained
checkpoint) starts exactly unchanged and the forcing path is learned gradually.
"""

import torch
import torch.nn as nn

from weathergen.model.layers import MLP


class ForcingAdapter(nn.Module):
    def __init__(
        self, dim: int, net: str = "linear", norm_eps: float = 1e-6, hidden_factor: int = 2
    ):
        super().__init__()
        if net == "linear":
            self.proj = nn.Linear(dim, dim)
        elif net == "mlp":
            self.proj = MLP(
                dim,
                dim,
                hidden_factor=hidden_factor,
                with_residual=False,
                dropout_rate=0.0,
                norm_eps=norm_eps,
                name="forcing_proj",
            )
        else:
            raise ValueError(f"forcing.net must be 'linear' or 'mlp', got '{net}'")
        # zero-initialised gate: no effect at the start of training
        self.gate = nn.Parameter(torch.zeros(1))

    def reset_parameters(self) -> None:
        """Called by load_model for modules that are not in the checkpoint (fresh initialisation)."""
        for m in self.proj.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
        with torch.no_grad():
            self.gate.zero_()  # no effect of the forcing at the start of training

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # keep the dtype of the tokens (the fp32 gate would otherwise promote bf16 to fp32)
        return (self.gate * self.proj(tokens)).to(tokens.dtype)
