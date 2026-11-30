"""Serve OpenPI with optional explicit noise and prefix-condition requests."""

from __future__ import annotations

import logging

import jax
import jax.numpy as jnp
import numpy as np
import tyro

from openpi.models import model as model_module
from openpi.shared import nnx_utils
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from serve_policy import Args, create_policy


class BoltzFlowPolicy:
    def __init__(self, policy):
        self.policy = policy
        self._embed_prefix = nnx_utils.module_jit(policy._model.embed_prefix)
        self.metadata = policy.metadata | {
            "boltzflow_extensions": ["noise", "condition"]
        }

    def infer(self, request: dict) -> dict:
        request = dict(request)
        condition_only = request.pop("boltzflow_condition_only", False)
        noise = request.pop("boltzflow_noise", None)
        if condition_only:
            transformed = self.policy._input_transform(request)
            batched = jax.tree.map(
                lambda value: jnp.asarray(value)[None, ...], transformed
            )
            observation = model_module.Observation.from_dict(batched)
            tokens, mask, _ = self._embed_prefix(observation)
            mask = mask.astype(tokens.dtype)
            condition = jnp.sum(tokens * mask[..., None], axis=1) / jnp.maximum(
                jnp.sum(mask, axis=1, keepdims=True), 1
            )
            return {
                "condition": np.asarray(
                    jax.lax.stop_gradient(condition[0]), dtype=np.float32
                )
            }
        return self.policy.infer(request, noise=noise)


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = tyro.cli(Args)
    policy = BoltzFlowPolicy(create_policy(args))
    WebsocketPolicyServer(
        policy, host="0.0.0.0", port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    main()
