"""Uvicorn application factory with a trained agent in the MahJax registry."""
import os
import jax
import jax.numpy as jnp

from mahjong_rl.agents.neural_agent import encode, distribution, forward
from mahjong_rl.training.checkpointing import read


def create_app():
    from mahjax.ui.app import create_app as make_app
    path = os.environ.get("MAHJONG_POLICY")
    if not path:
        raise ValueError("Set MAHJONG_POLICY to an exported policy or checkpoint selector")
    cfg, params, _ = read(path)
    env = cfg.game.make()

    @jax.jit
    def act(state, key):
        x = encode(env.observe(state), cfg.candidate_head, cfg.ukeire)
        logits, _ = forward(params, x, state.legal_action_mask)
        return jnp.argmax(distribution(logits, state.legal_action_mask)).astype(jnp.int32)

    app = make_app()
    app.state.registry.add_agent(name="Trained Mahjong agent", agent_id="trained", env_ids=[cfg.game.env_id],
                                 act=act, first=True, description=f"Trained for {cfg.game.round_mode} mode")
    return app
