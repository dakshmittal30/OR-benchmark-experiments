"""Policy/value networks and observation/masking helpers for CS2.

Two network classes live here:

- :class:`ActorCritic` , the PPO network. Separate 3-layer policy and value
  trunks; defaults to Tanh activations. ``obs_dim`` is 2 for stationary
  scenarios (state ``[q1, q2]``) or 3 when the env's
  ``use_time_in_state=True`` (state ``[q1, q2, t/T]``).
- :class:`PolicyNet` , the REINFORCE network. Single 3-layer policy trunk;
  no value head. Defaults to ReLU activations.

The policy-path computation in :class:`PolicyNet` is identical to the
policy side of :class:`ActorCritic`. :class:`PolicyNet` exists as a
separate class so REINFORCE doesn't carry an unused value trunk on every
forward pass.

The ``work_conservation`` flag on :func:`mask_logits` selects between the
two paper variants:

- ``True``  , apply the env's queue-feasibility mask; the policy can only
              sample feasible actions.
- ``False`` , return logits unchanged. The policy is free to "serve" an
              empty queue; the env then idles server 2 (see
              :class:`or_benchmark.cs2.env.TwoQueueTwoServerNEnv`).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def obs_encode(obs, scale):
    """Scale the queue-length components of the observation by ``scale``,
    leaving any trailing time component untouched.
    """
    obs = np.asarray(obs, dtype=np.float32).copy()
    obs[:2] /= scale
    return obs


def mask_logits(logits, mask, *, work_conservation: bool = True):
    """Apply (or bypass) the queue-feasibility mask on PPO logits.

    Parameters
    ----------
    logits : torch.Tensor
        Raw logits over ``[serve_q1_on_s2, serve_q2_on_s2]``.
    mask : torch.Tensor
        The env's queue-feasibility mask. Used only when
        ``work_conservation=True``.
    work_conservation : bool
        - ``True`` (default): apply ``mask`` , infeasible actions get a
          huge negative bias.
        - ``False``: return logits unchanged. The env's
          ``_desired_s2_action`` (with ``work_conservation=False``) makes
          server 2 idle when the policy picks an empty class.
    """
    if work_conservation:
        huge = 1e9
        return logits + (mask - 1.0) * huge
    return logits


class ActorCritic(nn.Module):
    """PPO actor-critic with separate trunks for policy and value.

    The ``obs_dim`` argument is required (varies by scenario: 2 for
    stationary, 3 when the env's ``use_time_in_state=True``).
    """

    def __init__(self, obs_dim: int = 2, act_dim: int = 2, hidden: int = 20,
                 v_hidden3: int = 10, activation: str = "tanh"):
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

    A 3-layer MLP that emits action logits over ``[serve_q1_on_s2,
    serve_q2_on_s2]``. No value head , REINFORCE doesn't use one. Defaults
    to ReLU activations, matching the paper's REINFORCE network.

    The policy-path computation here is identical to the policy side of
    :class:`ActorCritic`; this class exists so REINFORCE doesn't carry an
    unused value trunk on every forward pass.

    :meth:`forward` returns ``(logits, None)`` so it shares the same
    calling convention as :class:`ActorCritic`.
    """

    def __init__(self, obs_dim: int, act_dim: int = 2, hidden: int = 64,
                 activation: str = "relu"):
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
