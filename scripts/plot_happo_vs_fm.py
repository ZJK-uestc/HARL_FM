#!/usr/bin/env python3
"""Plot paper-style HAPPO vs HAPPO+FM reward curves from HARL results."""

import argparse
import csv
from pathlib import Path

import numpy as np


DEFAULT_METRIC = "reward/average_episode_reward"
FALLBACK_METRICS = ("reward/average_episode_reward", "critic/average_episode_rewards")


def find_run_dir(path):
    """Return the HARL seed run directory for a path inside one run."""
    path = Path(path).expanduser()
    if path.is_file():
        path = path.parent
    for parent in [path, *path.parents]:
        if parent.name.startswith("seed-"):
            return parent
    return path


def find_event_dirs(root):
    """Return directories that contain TensorBoard event files."""
    root = Path(root).expanduser()
    if root.is_file():
        return [root.parent]
    event_dirs = {path.parent for path in root.rglob("events.out.tfevents*")}
    return sorted(event_dirs)


def load_event_scalars(event_dir, metric):
    """Load one scalar tag from one TensorBoard event directory."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TensorBoard is required to read event files. Activate the HARL "
            "environment or install it with `pip install tensorboard`."
        ) from exc

    accumulator = EventAccumulator(str(event_dir))
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    if metric not in tags:
        return None
    events = accumulator.Scalars(metric)
    if not events:
        return None
    steps = np.asarray([event.step for event in events], dtype=np.float64)
    values = np.asarray([event.value for event in events], dtype=np.float64)
    order = np.argsort(steps)
    return steps[order], values[order]


def list_scalar_tags(root):
    """Collect all scalar tags under a results directory."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TensorBoard is required to list event tags. Activate the HARL "
            "environment or install it with `pip install tensorboard`."
        ) from exc

    tag_to_dirs = {}
    for event_dir in find_event_dirs(root):
        try:
            accumulator = EventAccumulator(str(event_dir))
            accumulator.Reload()
        except Exception:
            continue
        for tag in accumulator.Tags().get("scalars", []):
            tag_to_dirs.setdefault(tag, []).append(str(event_dir))
    return tag_to_dirs


def load_csv_reward_series(root, metric):
    """Load average episode reward from reward_curve.csv as a fallback."""
    if metric not in FALLBACK_METRICS:
        return []
    series = []
    for csv_path in Path(root).expanduser().rglob("reward_curve.csv"):
        with open(csv_path, "r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            steps = []
            values = []
            for row in reader:
                value = row.get("average_episode_reward", "")
                if value == "":
                    continue
                steps.append(float(row["step"]))
                values.append(float(value))
        if steps:
            series.append((np.asarray(steps), np.asarray(values), csv_path.parent))
    return series


def load_seed_series(root, metric):
    """Load one metric for all seed runs under ``root``."""
    run_to_candidates = {}
    for event_dir in find_event_dirs(root):
        loaded = load_event_scalars(event_dir, metric)
        if loaded is None:
            continue
        run_dir = find_run_dir(event_dir)
        steps, values = loaded
        run_to_candidates.setdefault(run_dir, []).append((steps, values, event_dir))

    series = []
    for run_dir, candidates in sorted(run_to_candidates.items()):
        # Prefer the longest scalar stream if a run contains multiple event dirs
        # for the same tag due to TensorBoardX add_scalars layout.
        steps, values, event_dir = max(candidates, key=lambda item: item[0].size)
        series.append((steps, values, run_dir))
    if not series:
        series.extend(load_csv_reward_series(root, metric))
    return series


def rolling_mean(values, window):
    """Apply a trailing rolling mean with identical settings for all algorithms."""
    if window <= 1 or values.size == 0:
        return values.astype(np.float64)
    smoothed = np.empty_like(values, dtype=np.float64)
    for idx in range(values.size):
        start = max(0, idx - window + 1)
        smoothed[idx] = np.mean(values[start : idx + 1])
    return smoothed


def aggregate_seed_series(series, smooth_window, num_points=600):
    """Smooth each seed, interpolate to common timesteps, then aggregate."""
    cleaned = []
    for steps, values, source in series:
        finite = np.isfinite(steps) & np.isfinite(values)
        steps = steps[finite]
        values = values[finite]
        if steps.size < 1:
            continue
        order = np.argsort(steps)
        steps = steps[order]
        values = rolling_mean(values[order], smooth_window)
        unique_steps, unique_idx = np.unique(steps, return_index=True)
        cleaned.append((unique_steps, values[unique_idx], source))

    if not cleaned:
        raise ValueError("No valid scalar series were loaded.")

    min_step = max(float(steps.min()) for steps, _, _ in cleaned)
    max_step = min(float(steps.max()) for steps, _, _ in cleaned)
    if min_step >= max_step:
        common_steps = np.unique(np.concatenate([steps for steps, _, _ in cleaned]))
    else:
        common_steps = np.linspace(min_step, max_step, num_points)

    interpolated = []
    for steps, values, _ in cleaned:
        interpolated.append(np.interp(common_steps, steps, values))
    values = np.vstack(interpolated)
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=0)
    sem = std / np.sqrt(values.shape[0])
    return common_steps, mean, std, sem, cleaned


def plot_curves(happo, happo_fm, metric, smooth_window, output, shade):
    """Render average episode reward curves for HAPPO and HAPPO+FM."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    happo_steps, happo_mean, happo_std, happo_sem, happo_runs = aggregate_seed_series(
        happo, smooth_window
    )
    fm_steps, fm_mean, fm_std, fm_sem, fm_runs = aggregate_seed_series(
        happo_fm, smooth_window
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
    specs = [
        ("HAPPO", happo_steps, happo_mean, happo_std, happo_sem, "#1f77b4"),
        ("HAPPO+FM", fm_steps, fm_mean, fm_std, fm_sem, "#d62728"),
    ]
    for label, steps, mean, std, sem, color in specs:
        band = sem if shade == "sem" else std
        ax.plot(steps, mean, label=label, color=color, linewidth=2.2)
        ax.fill_between(steps, mean - band, mean + band, color=color, alpha=0.18)

    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Average Episode Return")
    ax.grid(True, alpha=0.3, linewidth=0.8)
    ax.legend(frameon=True)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(6, 6))
    ax.set_title(f"HAPPO vs HAPPO+FM Average Episode Return (window={smooth_window})")
    fig.tight_layout()

    output_path = Path(output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if output_path.suffix.lower() != ".pdf":
        fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot: {output_path}")
    if output_path.suffix.lower() != ".pdf":
        print(f"Saved plot: {output_path.with_suffix('.pdf')}")
    print(f"HAPPO runs: {len(happo_runs)}")
    for _, _, source in happo_runs:
        print(f"  - {source}")
    print(f"HAPPO+FM runs: {len(fm_runs)}")
    for _, _, source in fm_runs:
        print(f"  - {source}")
    print(f"Shaded region: seed-wise {shade}.")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Plot HAPPO vs HAPPO+FM reward curves from HARL results."
    )
    parser.add_argument("--happo_dir", type=str, required=True)
    parser.add_argument("--happo_fm_dir", type=str, required=True)
    parser.add_argument(
        "--metric",
        type=str,
        default=DEFAULT_METRIC,
        help="Average episode reward scalar tag. Defaults to reward/average_episode_reward.",
    )
    parser.add_argument("--smooth_window", type=int, default=5)
    parser.add_argument(
        "--output",
        type=str,
        default="happo_vs_fm_average_episode_reward.png",
    )
    parser.add_argument(
        "--shade",
        type=str,
        default="std",
        choices=["std", "sem"],
        help="Use standard deviation or standard error for the shaded region.",
    )
    parser.add_argument(
        "--list_tags",
        action="store_true",
        help="List scalar tags under both input directories and exit.",
    )
    return parser.parse_args()


def main():
    """Entry point."""
    args = parse_args()
    if args.list_tags:
        for name, root in [("HAPPO", args.happo_dir), ("HAPPO+FM", args.happo_fm_dir)]:
            print(f"[{name}] {root}")
            tags = list_scalar_tags(root)
            for tag in sorted(tags):
                print(f"  {tag} ({len(tags[tag])} event dirs)")
        return

    happo = load_seed_series(args.happo_dir, args.metric)
    happo_fm = load_seed_series(args.happo_fm_dir, args.metric)
    if not happo and args.metric == DEFAULT_METRIC:
        for fallback in FALLBACK_METRICS[1:]:
            happo = load_seed_series(args.happo_dir, fallback)
            happo_fm = load_seed_series(args.happo_fm_dir, fallback)
            if happo and happo_fm:
                print(f"Using fallback metric: {fallback}")
                args.metric = fallback
                break

    if len(happo) < 3:
        print(f"Warning: HAPPO has {len(happo)} loaded seed curves; paper plots should use >= 3.")
    if len(happo_fm) < 3:
        print(
            f"Warning: HAPPO+FM has {len(happo_fm)} loaded seed curves; paper plots should use >= 3."
        )
    if not happo:
        raise ValueError(
            f"No HAPPO curves found for metric `{args.metric}` under {args.happo_dir}. "
            "Run with `--list_tags` to inspect available scalar tags."
        )
    if not happo_fm:
        raise ValueError(
            f"No HAPPO+FM curves found for metric `{args.metric}` under {args.happo_fm_dir}. "
            "Run with `--list_tags` to inspect available scalar tags."
        )
    plot_curves(
        happo,
        happo_fm,
        args.metric,
        args.smooth_window,
        args.output,
        args.shade,
    )


if __name__ == "__main__":
    main()
