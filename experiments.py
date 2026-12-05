import csv
import time
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from astar import astar, get_action
from grid import GridEnvironment
from qlearning import QLearningAgent


# Each scenario uses the same start/goal, obstacles, and hazard configurations for both algorithms.
# These layouts are setup for a 10x10 grid environment.
LAYOUTS = {
    "baseline": {
        "obstacles": [(2, 1), (2, 2), (2, 3), (4, 5),
                      (5, 5), (6, 5), (7, 7), (7, 8)],
        "hazards_a": [(5, 3), (6, 3), (3, 7)],
        "hazards_b": [(7, 2), (2, 6), (4, 9)],
    },
    "alternate": {
        "obstacles": [(0, 1), (1, 1), (2, 3), (3, 5),
                      (4, 5), (5, 5), (7, 7), (7, 8)],
        "hazards_a": [(4, 2), (2, 6), (6, 4)],
        "hazards_b": [(4, 7), (1, 6), (8, 3)],
    },
}


def make_environment(layout, interval, size=10):
    env = GridEnvironment(size=size, hazard_interval=interval)
    definition = LAYOUTS[layout]

    for row, col in definition["obstacles"]:
        env.add_obstacle(row, col)

    env.set_hazards(definition["hazards_a"], definition["hazards_b"])

    return env


def initialize_trial(env, start_offset):
    env.reset()
    env.step_count = start_offset
    env.active_hazard_config = (start_offset // env.hazard_interval) % 2

    if env.agent_pos in env.get_hazards():
        raise ValueError("Start cannot be hazardous")


def run_astar(env, offset, max_steps):
    initialize_trial(env, offset)
    total_reward, replans, search_seconds = 0, 0, 0.0
    outcome = "timeout"

    begin = time.perf_counter()

    # Calculate the initial path
    path = astar(env)
    search_seconds += time.perf_counter() - begin

    for step in range(max_steps):
        if path is None:
            outcome = "no_path"
            break

        if len(path) == 1:
            outcome = "success"
            break

        previous_pos = env.agent_pos
        previous_config = env.active_hazard_config

        action = get_action(previous_pos, path[1])
        _, reward, done = env.move_agent(action)
        total_reward += reward

        if env.agent_pos != previous_pos:
            path = path[1:]

        if done:
            outcome = "success" if env.agent_pos == env.goal else "collision"
            break

        # Replan when hazards change or movement fails
        if (step + 1 < max_steps and (env.active_hazard_config != previous_config or env.agent_pos == previous_pos)):
            begin = time.perf_counter()
            path = astar(env)
            search_seconds += time.perf_counter() - begin
            replans += 1

    return {
        "algorithm": "A*",
        "outcome": outcome,
        "success": int(outcome == "success"),
        "steps": env.step_count - offset,
        "reward": total_reward,
        "decision_seconds": search_seconds,
        "replans": replans,
        "training_seconds": 0.0,
    }


def run_qlearning(agent, offset, max_steps):
    env = agent.env
    initialize_trial(env, offset)
    total_reward, decision_seconds = 0, 0.0
    outcome = "timeout"

    for _ in range(max_steps):
        begin = time.perf_counter()
        state = agent.get_state()
        action = agent.choose_action(state, training=False)
        decision_seconds += time.perf_counter() - begin
        _, reward, done = env.move_agent(action)
        total_reward += reward

        if done:
            outcome = "success" if env.agent_pos == env.goal else "collision"
            break

    return {
        "algorithm": "Q-learning",
        "outcome": outcome,
        "success": int(outcome == "success"),
        "steps": env.step_count - offset,
        "reward": total_reward,
        "decision_seconds": decision_seconds,
        "replans": 0,
        "training_seconds": 0.0,  # Training is recorded separately for each seed.
    }


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_trials(rows):
    groups = defaultdict(list)

    for row in rows:
        groups[(row["layout"], row["interval"], row["algorithm"])].append(row)

    summaries = []

    for (layout, interval, algorithm), trials in sorted(groups.items()):
        successful = [r["steps"] for r in trials if r["success"]]
        n = len(trials)
        summaries.append({
            "layout": layout,
            "interval": interval,
            "algorithm": algorithm,
            "trials": n,
            "success_rate": sum(r["success"] for r in trials) / n,
            "average_steps_if_successful": float(np.mean(successful)) if successful else float("nan"),
            "collision_rate": sum(r["outcome"] == "collision" for r in trials) / n,
            "average_reward": float(np.mean([r["reward"] for r in trials])),
            "average_decision_seconds": float(np.mean([r["decision_seconds"] for r in trials])),
            "average_replans": float(np.mean([r["replans"] for r in trials])),
        })

    return summaries


def plot_comparisons(summaries, output_dir):
    metrics = [
        ("success_rate", "Success rate", "success_rate.png"),
        ("average_steps_if_successful", "Average steps (successful trials)", "path_length.png"),
        ("collision_rate", "Hazard collision rate", "collision_rate.png"),
        ("average_decision_seconds", "Decision time per trial (seconds)", "decision_time.png"),
    ]
    layouts = sorted({r["layout"] for r in summaries})
    intervals = sorted({r["interval"] for r in summaries})

    for key, ylabel, filename in metrics:
        fig, axes = plt.subplots(1, len(layouts), figsize=(6 * len(layouts), 4.5), sharey=True, squeeze=False)
        for ax, layout in zip(axes[0], layouts):
            for algorithm, style in [
                ("A*", {"color": "blue", "marker": "o", "linestyle": "-"}),
                ("Q-learning", {"color": "orange", "marker": "s", "linestyle": "--"}),
            ]:
                subset = sorted(
                    (r for r in summaries if r["layout"] == layout and r["algorithm"] == algorithm),
                    key=lambda r: r["interval"]
                )

                if not subset:
                    continue

                ax.plot([r["interval"] for r in subset], [r[key] for r in subset],
                        linewidth=2, markersize=7, label=algorithm, **style)

                if key == "average_steps_if_successful":
                    for row in subset:
                        if np.isnan(float(row[key])):
                            ax.text(row["interval"], 0.035, "N/A", ha="center", va="bottom", fontsize=9, transform=ax.get_xaxis_transform())

            ax.set_title(f"{layout.title()} environment")
            ax.set_xlabel("Hazard interval (actions between switches)")
            ax.set_xticks(intervals)
            ax.grid(alpha=0.3)
            ax.legend(loc="best")

        axes[0][0].set_ylabel(ylabel)

        if key.endswith("rate"):
            axes[0][0].set_ylim(0, 1.05)

        fig.suptitle(f"A* vs Q-learning: {ylabel}")
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)

        plt.close(fig)


def run_experiments(intervals, seeds, episodes, max_steps, output_dir, layouts=list(LAYOUTS)):
    output_dir.mkdir(parents=True, exist_ok=True)
    trials = []
    training_rows = []

    for layout in layouts:
        for interval in intervals:
            offsets = list(range(2 * interval))
            print(f"\n{layout}, hazard interval={interval}: {len(offsets)} initial offsets")

            # The deterministic A* baseline is run once per offset, not repeated for every Q-learning training seed.
            astar_env = make_environment(layout, interval)
            for offset in offsets:
                result = run_astar(astar_env, offset, max_steps)
                trials.append({"layout": layout, "interval": interval, "seed": "", "offset": offset, **result})

            # Each seed learns a new Q-table and is evaluated on the SAME offsets.
            for seed in range(seeds):
                env = make_environment(layout, interval)
                agent = QLearningAgent(env, seed=seed)
                begin = time.perf_counter()
                rewards, successes = agent.train(episodes=episodes, max_steps=max_steps)
                train_time = time.perf_counter() - begin
                training_rows.append({
                    "layout": layout, "interval": interval, "seed": seed,
                    "episodes": episodes, "training_seconds": train_time,
                    "last_500_training_success": float(np.mean(successes[-min(500, len(successes)):])),
                    "last_500_training_reward": float(np.mean(rewards[-min(500, len(rewards)):])),
                })
                print(f"  Q-learning seed={seed}: training {train_time:.1f}s, "
                      f"final 500-episode success={training_rows[-1]['last_500_training_success']:.1%}")
                for offset in offsets:
                    result = run_qlearning(agent, offset, max_steps)
                    trials.append({"layout": layout, "interval": interval, "seed": seed, "offset": offset, **result})

    summaries = summarize_trials(trials)
    save_csv(output_dir / "trials.csv", trials)
    save_csv(output_dir / "summary.csv", summaries)
    save_csv(output_dir / "training.csv", training_rows)
    plot_comparisons(summaries, output_dir)

    print("\nRESULTS (mean steps calculated only for successful runs)")

    for r in summaries:
        print(f"{r['layout']:9s} interval={r['interval']:2d} {r['algorithm']:10s} "
              f"success={r['success_rate']:.1%} "
              f"steps={r['average_steps_if_successful']:.1f} "
              f"collisions={r['collision_rate']:.1%}")
    print(f"\nSaved CSVs and plots to: {output_dir.resolve()}")

    return trials, summaries, training_rows
