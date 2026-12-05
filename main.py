import matplotlib.pyplot as plt
import numpy as np

from grid import GridEnvironment
from astar import astar, get_action
from qlearning import QLearningAgent


MAX_STEPS = 200

def create_environment():
    env = GridEnvironment(size=10, hazard_interval=5)

    obstacles = [
        (2, 1), (2, 2), (2, 3),
        (4, 5), (5, 5), (6, 5),
        (7, 7), (7, 8)
    ]

    for row, col in obstacles:
        env.add_obstacle(row, col)

    env.set_hazards(
        config_a=[(5, 3), (6, 3), (3, 7)],
        config_b=[(7, 2), (2, 6), (4, 9)]
    )

    return env

def run_qlearning():
    env = create_environment()

    agent = QLearningAgent(env)

    # Train without rendering
    rewards, successes = agent.train(
        episodes=20000,
        max_steps=200
    )

    # Save the trained Q-table
    agent.save()

    # Plot the learning progress
    window = 500

    success_rates = [
        np.mean(successes[i:i + window])
        for i in range(0, len(successes), window)
    ]

    plt.figure()
    plt.plot(
        np.arange(len(success_rates)) * window,
        success_rates
    )
    plt.xlabel("Training episode")
    plt.ylabel("Success rate")
    plt.title("Q-Learning Training Progress")
    plt.ylim(0, 1)
    plt.grid(True)
    plt.show()

    # Reset before demonstrating the learned policy
    env.reset()
    env.render()

    max_steps = 100

    for _ in range(max_steps):
        if not plt.fignum_exists(env.fig.number):
            break

        state = agent.get_state()
        action = agent.choose_action(state, training=False)

        _, reward, done = env.move_agent(action)

        env.update_render()
        plt.pause(0.3)

        if done:
            if env.agent_pos == env.goal:
                print("Q-learning reached the goal!")
            else:
                print("Q-learning hit a hazard!")
            break
    else:
        print("Q-learning exceeded maximum steps.")

    if plt.fignum_exists(env.fig.number):
        plt.show(block=True)

def run_astar(max_steps=MAX_STEPS, delay=0.3):
    env = create_environment()
    env.reset()
    env.render()

    outcome = "step limit reached"
    replans = 0

    # Calculate the initial path
    path = astar(env)
    env.planned_path = path if path is not None else []
    env.update_render()

    for step in range(max_steps):
        # Stop if the visualization window was closed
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

def main():
    #run_qlearning()
    run_astar()
    

if __name__ == "__main__":
    main()