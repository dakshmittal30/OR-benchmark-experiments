"""Policy/value networks and observation/masking helpers for CS1.

Two network classes live here:

- :class:`ActorCritic` , the PPO network. Separate 3-layer policy and value
  trunks; defaults to Tanh activations.
- :class:`PolicyNet` , the REINFORCE network. Single 3-layer policy trunk;
  no value head (REINFORCE doesn't use one). Defaults to ReLU activations.

The policy-path computation in :class:`PolicyNet` is identical to the
policy-side of :class:`ActorCritic`. :class:`PolicyNet` exists as a
separate class so REINFORCE doesn't carry an unused value trunk on every
forward pass and so the activation default matches the paper's REINFORCE
network exactly.

The flag ``work_conservation`` switches :func:`mask_logits` between the two
variants used in the paper's *Restricting the policy class* experiment:

- ``True``  , classical: the env's queue-feasibility mask is enforced; the
              policy can only sample work-conserving actions.
- ``False`` , only the idle action is masked out; the policy can sample
              "serve queue X" even when ``q_X == 0`` (the env then treats
              that as IDLE).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def obs_encode(q, scale):
    return np.asarray(q, dtype=np.float32) / scale


def mask_logits(logits, mask, *, work_conservation: bool = True):
    """Apply an action-feasibility mask to PPO logits.

    Parameters
    ----------
    logits : torch.Tensor
        Raw logits over ``[serve_q1, serve_q2, idle]``.
    mask : torch.Tensor
        The env's queue-feasibility mask. Used only when
        ``work_conservation=True``.
    work_conservation : bool
        - ``True`` (default): apply ``mask`` faithfully; infeasible queue
          actions get a huge negative bias.
        - ``False``: ignore ``mask`` entirely; only the idle action (index 2)
          is blocked. The policy is free to "serve" an empty queue; the env
          treats that as an implicit idle (see ``env.TwoClassAsymmetricSlowdownEnv``).
    """
    if work_conservation:
        huge = 1e9
        return logits + (mask - 1.0) * huge
    huge = 1e10
    idle_mask = torch.ones_like(logits)
    idle_mask[..., 2] = 0.0
    return logits + (idle_mask - 1.0) * huge


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=2, act_dim=3, hidden=20, v_hidden3=10, activation="tanh"):
        super().__init__()
        act_fn = nn.ReLU if activation == "relu" else nn.Tanh
        self.pi_trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), act_fn(),
            nn.Linear(hidden, hidden), act_fn(),
            nn.Linear(hidden, hidden), act_fn(),
        )
        self.v_trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), act_fn(),
            nn.Linear(hidden, hidden), act_fn(),
            nn.Linear(hidden, v_hidden3), act_fn(),
        )
        self.pi = nn.Linear(hidden, act_dim)
        self.v = nn.Linear(v_hidden3, 1)

    def forward(self, obs):
        return self.pi(self.pi_trunk(obs)), self.v(self.v_trunk(obs)).squeeze(-1)

    def policy_parameters(self):
        return list(self.pi_trunk.parameters()) + list(self.pi.parameters())

    def value_parameters(self):
        return list(self.v_trunk.parameters()) + list(self.v.parameters())


class PolicyNet(nn.Module):
    """Policy-only network used by REINFORCE.

    A 3-layer MLP that emits action logits over ``[serve_q1, serve_q2, idle]``.
    No value head , REINFORCE doesn't use one. Defaults to ReLU activations,
    matching the paper's REINFORCE network.

    The policy-path computation here is identical to the policy side of
    :class:`ActorCritic`; this class exists so REINFORCE doesn't carry an
    unused value trunk on every forward pass.

    :meth:`forward` returns ``(logits, None)`` so it shares the same calling
    convention as :class:`ActorCritic`.
    """

    def __init__(self, obs_dim=2, act_dim=3, hidden=64, activation="relu"):
        super().__init__()
        act_fn = nn.ReLU if activation == "relu" else nn.Tanh
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), act_fn(),
            nn.Linear(hidden, hidden), act_fn(),
            nn.Linear(hidden, hidden), act_fn(),
        )
        self.pi = nn.Linear(hidden, act_dim)

    def forward(self, obs):
        return self.pi(self.trunk(obs)), None
