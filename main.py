import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

from grid import GridEnvironment
from astar import astar, get_action
from qlearning import QLearningAgent, plot_training, visualize_agent
from experiments import run_experiments


MAX_STEPS = 200
PROJECT_DIR = Path(__file__).resolve().parent
QTABLE_PATH = PROJECT_DIR / "qtable.npy"
QTABLE_PATH_ALTERNATE = PROJECT_DIR / "qtable_alternate.npy"
TRAINING_PLOT_PATH = PROJECT_DIR / "qlearning_training.png"

def create_environment(alternate=False):
    env = GridEnvironment(size=10, hazard_interval=5)

    if alternate:
        obstacles = [
            (0, 1), (1, 1), (2, 3),
            (3, 5), (4, 5), (5, 5),
            (7, 7), (7, 8)
        ]

        config_a=[(4, 2), (2, 6), (6, 4)]
        config_b=[(4, 7), (1, 6), (8, 3)]
    else:
        obstacles = [
            (2, 1), (2, 2), (2, 3),
            (4, 5), (5, 5), (6, 5),
            (7, 7), (7, 8)
        ]
        config_a=[(5, 3), (6, 3), (3, 7)]
        config_b=[(7, 2), (2, 6), (4, 9)]

    for row, col in obstacles:
        env.add_obstacle(row, col)

    env.set_hazards(config_a, config_b)

    return env

def train_qlearning(alternate=False, episodes=20000):
    # Train and save the baseline policy.
    env = create_environment(alternate)
    agent = QLearningAgent(env, seed=42)

    print(f"Training Q-learning for {episodes:,} episodes")
    rewards, successes = agent.train(episodes=episodes, max_steps=MAX_STEPS)

    agent.save(QTABLE_PATH_ALTERNATE if alternate else QTABLE_PATH)
    print(f"Saved trained Q-table: {QTABLE_PATH}")

    print("Close the training graph opens to watch the agent animation.")
    plot_training(
        rewards,
        successes,
        window=500,
        save_path=TRAINING_PLOT_PATH,
        show=True,
    )
    print(f"Saved training graphs to: {TRAINING_PLOT_PATH}")

    return visualize_agent(agent, max_steps=MAX_STEPS, delay=0.3, show=True)

def load_qlearning(alternate=False):
    # Load a saved table without training and animate its policy.
    if alternate:
        path=QTABLE_PATH_ALTERNATE 
    else:
        path=QTABLE_PATH

    path = Path(path).expanduser()
    if not path.is_absolute():
        path = PROJECT_DIR / path
    if not path.is_file():
        print(f"Q-table not found: {path}")
        print("Train an agent first (option 2), or enter an existing .npy file.")
        return None

    env = create_environment(alternate)
    agent = QLearningAgent(env, seed=42)

    try:
        agent.load(path)
    except (OSError, ValueError) as exc:
        print(f"Could not load Q-table: {exc}")
        return None

    print(f"Loaded Q-table: {path}")
    print("Playing the learned policy with exploration disabled; no training required.")

    return visualize_agent(agent, max_steps=MAX_STEPS, delay=0.3, show=True)

def run_astar(alternate=False, max_steps=MAX_STEPS, delay=0.3):
    env = create_environment(alternate)
    env.reset()
    env.render()

    outcome = "step limit reached"
    replans = 0

    # Calculate the initial path
    path = astar(env)
    env.planned_path = path if path is not None else []
    env.update_render()

    for step in range(max_steps):
        # Stop if the window was closed
        if not plt.fignum_exists(env.fig.number):
            outcome = "window closed"
            break

        if path is None:
            outcome = "no path available"
            break

        if len(path) == 1:
            outcome = "goal reached"
            break

        # Determine the next movement and move the agent
        action = get_action(env.agent_pos, path[1])

        # Remember the hazard configuration before moving
        previous_config = env.active_hazard_config
        previous_pos = env.agent_pos

        # Move agent
        _, reward, done = env.move_agent(action)

        # Remove the previous position from the path
        if env.agent_pos != previous_pos:
            path = path[1:]

        if done:
            outcome = ("goal reached" if env.agent_pos == env.goal else "hazard collision")

        # Replan only when hazards change or movement fails
        elif (env.active_hazard_config != previous_config or env.agent_pos == previous_pos):
            path = astar(env)
            replans += 1

            print(f"Replanning at step {env.step_count} (hazard configuration: {env.active_hazard_config})")

        # Update the planned path visualization
        env.planned_path = path if path is not None else []
        env.update_render()

        print(f"Step {step + 1}: position={env.agent_pos}, reward={reward}")

        plt.pause(delay)

        if done:
            break

    print(f"A* result: {outcome} | moves={env.step_count} | replans={replans}")

    # Keep the window open after the simulation
    if plt.fignum_exists(env.fig.number):
        plt.show(block=True)

def run_experiment(episodes=3000, seeds=3):
    # Run experiments.
    output_dir = PROJECT_DIR / "experiments_output"
    print(f"Running experiments: {episodes:,} episodes/seed, {seeds} seeds.")
    print("Comparing baseline and alternate layouts at hazard intervals 3, 5, 10.")

    run_experiments(
        intervals=[3, 5, 10],
        seeds=seeds,
        episodes=episodes,
        max_steps=MAX_STEPS,
        output_dir=output_dir,
    )
    print(f"CSV results and graphs saved in: {output_dir}")

def main():
    alternate=False
    while True:
        print(f"1. Switch environment (currently: {'alternate' if alternate else 'normal'})")
        print("2. Run A* visualization")
        print("3. Train and visualize Q-learning")
        print("4. Load an existing Q-table and visualize")
        print("5. Run A* vs Q-learning experiments")
        print("6. Exit")
        choice = input("Choose an option (1-6): ").strip()
        try:
            if choice == "1": # Switch environment
                alternate = not alternate
            elif choice == "2":
                run_astar(alternate)
            elif choice == "3":
                train_qlearning(alternate)
            elif choice == "4":
                load_qlearning(alternate)
            elif choice == "5":
                run_experiment()
            elif choice == "6":
                print("Exiting...")
                break
        except KeyboardInterrupt:
            print("\nOperation interrupted; returning to the menu.")

    

if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye!")