from grid import GridEnvironment
import matplotlib.pyplot as plt


if __name__ == "__main__":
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
        config_b=[(7, 2), (2, 6), (5, 7)]
    )

    # Opens the interactive window
    env.render()
