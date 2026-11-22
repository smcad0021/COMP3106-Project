from grid import GridEnvironment
from astar import astar, get_action
import matplotlib.pyplot as plt


def main():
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

    # Opens the interactive window
    env.render()

    max_steps = 100

    for _ in range(max_steps):
        # Stop if the visualization window was closed
        if not plt.fignum_exists(env.fig.number):
            break

        # Calculate a path using the current grid
        path = astar(env)

        if path is None:
            print("No path available!")
            break

        if len(path) == 1:
            print("Goal reached!")
            break

        # Determine the next movement
        next_pos = path[1]
        action = get_action(env.agent_pos, next_pos)

        # Move the agent
        state, reward, done = env.move_agent(action)

        print(
            f"Step {env.step_count}: "
            f"Position {env.agent_pos}"
        )

        # Refresh the visualization
        env.update_render()
        plt.pause(0.3)

        if done:
            if env.agent_pos == env.goal:
                print("Goal reached!")
            else:
                print("Agent hit a hazard!")
            break
    else:
        print("Maximum step count reached.")

    # Keep the window open after the simulation
    if plt.fignum_exists(env.fig.number):
        plt.show(block=True)


if __name__ == "__main__":
    main()