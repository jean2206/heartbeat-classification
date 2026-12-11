"""Exécuter les groupes du benchmark F2 sur l’entraînement MIT-BIH."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .evaluation import keep_system_awake
from .f2_protocol import CONFIGURATIONS, CPU_THREADS, export_f2_group
from .preprocessing import LABEL_COLUMN, SAMPLE_COLUMNS, load_heartbeat_csv


def load_training(root):
    seen = load_heartbeat_csv(root / "datasets" / "mitbih_train.csv")
    return seen[SAMPLE_COLUMNS].to_numpy(dtype=np.float32), seen[LABEL_COLUMN].to_numpy(dtype=int)


def run_group(group, root):
    signals, labels = load_training(root)
    group_results = root / "results" / group
    checkpoint_root = group_results / ".f2_checkpoints"
    print(f"{group} · {len(labels):,} battements · {len(CONFIGURATIONS[group])} configuration(s)", flush=True)
    with keep_system_awake(), threadpool_limits(limits=CPU_THREADS):
        if group == "classical":
            from .f2_classical import run_f2_classical

            run, diagnostics = run_f2_classical(signals, labels, checkpoint_root=checkpoint_root)
        else:
            from .f2_cnn import run_f2_cnn

            run, diagnostics = run_f2_cnn(signals, labels, group=group, checkpoint_root=checkpoint_root)
    group_results.mkdir(parents=True, exist_ok=True)
    scores = export_f2_group(group_results, group, run, labels, diagnostics)
    print(scores.to_string(index=False), flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=[*CONFIGURATIONS, "finalize", "all"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.group == "all":
        for group in CONFIGURATIONS:
            run_group(group, root)
    elif args.group != "finalize":
        run_group(args.group, root)
        from .f2_notebooks import update_notebooks

        update_notebooks(root, groups=(args.group,))
    if args.group in ("all", "finalize"):
        from .f2_finalize import finalize

        finalize(root)


if __name__ == "__main__":
    main()
