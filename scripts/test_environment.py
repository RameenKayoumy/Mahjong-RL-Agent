"""Play one complete four-player Riichi Mahjong round using legal random moves.

Quick check (from the repository root):
    python -m pip install -r requirements.txt
    python scripts/test_environment.py

This smoke test is NOT an RL agent. Its only purpose is to check that MahJax
initializes, provides observations and legal moves, and finishes an episode.
"""

import argparse

import jax
import numpy as np
import mahjax


def play_game(seed: int = 42, max_steps: int = 3000) -> None:
    # The no-red, single-round environment is a smaller starting point for RL.
    env = mahjax.make("no_red_4p", round_mode="single", observe_type="dict")

    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    state = jax.jit(env.init)(init_key)
    step_fn = jax.jit(env.step)
    initial_score = np.asarray(state.round_state.score)

    # Show the public observation schema; the policy must not inspect hidden tiles.
    observation = jax.jit(env.observe)(state)
    assert observation["hand"].shape == (34,) and observation["action_history"].shape == (3, 200)
    assert state.legal_action_mask.shape == (env.num_actions,)
    print("MahJax initialized successfully")
    print("JAX devices:", jax.devices())
    print("Observation fields (name: shape):")
    for name, value in observation.items():
        print(f"  {name}: {np.shape(value)}")

    rng = np.random.default_rng(seed)
    total_rewards = np.zeros(4, dtype=np.float64)
    actions_taken = 0

    for step_number in range(1, max_steps + 1):
        if bool(state.terminated) or bool(state.truncated):
            break

        # Legal-action masking is essential: not all actions are available
        # in every Mahjong decision state.
        legal_actions = np.flatnonzero(np.asarray(state.legal_action_mask))
        if legal_actions.size == 0:
            raise RuntimeError(f"No legal actions at step {step_number}")

        action = int(rng.choice(legal_actions))
        key, step_key = jax.random.split(key)
        state = step_fn(state, action, step_key)
        actions_taken += 1
        total_rewards += np.asarray(state.rewards, dtype=np.float64)

        if step_number % 50 == 0:
            print(f"Completed {step_number} actions")
    else:
        # Only reached if max_steps actions were taken without a break.
        if not (bool(state.terminated) or bool(state.truncated)):
            raise RuntimeError(
                f"Episode did not finish after {max_steps} actions. "
                "Check the MahJax API or increase --max-steps."
            )

    print("\nSmoke test PASSED: episode finished")
    print("Actions taken:", actions_taken)
    print("Terminated:", bool(state.terminated))
    print("Truncated:", bool(state.truncated))
    print("Cumulative rewards (players 0-3):", total_rewards.tolist())
    print("Net Mahjong points:", ((np.asarray(state.round_state.score) - initial_score) * 100).tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=3000)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    play_game(seed=args.seed, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
