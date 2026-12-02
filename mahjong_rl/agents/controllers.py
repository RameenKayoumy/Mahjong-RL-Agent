"""Controller IDs for JAX dispatch and names accepted by training and evaluation."""

RANDOM, RULE, NETWORK, EASY, MEDIUM, HARD_UKEIRE = range(6)
BASELINES = {"random": RANDOM, "rule": RULE, "easy": EASY, "medium": MEDIUM, "hard": RULE,
             "hard_ukeire": HARD_UKEIRE}
