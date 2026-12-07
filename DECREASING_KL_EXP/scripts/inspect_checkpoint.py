"""List frozen policies, selection scores, and training progress without loading tensor arrays."""
import argparse
import json
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    args = parser.parse_args()
    with np.load(args.path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest"]))
    info = manifest.get("info", {})
    print(json.dumps(dict(kind=manifest["kind"], encoder=manifest["encoder"], members=manifest["members"],
                          game=manifest["config"]["game"], width=manifest["config"]["width"],
                          versions=manifest["versions"], **{k: info.get(k) for k in
                          ("update", "games", "env_steps", "best_update", "best_score")}), indent=2))


if __name__ == "__main__":
    main()
