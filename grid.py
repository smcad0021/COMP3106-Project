import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


class GridEnvironment:
    EMPTY = 0
    OBSTACLE = 1
    HAZARD = 2
    START = 3
    GOAL = 4
    AGENT = 5

    ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}

    def __init__(self, size=10, hazard_interval=5):
        if size < 2:
            raise ValueError("size must be at least 2")
        if hazard_interval < 1:
            raise ValueError("hazard_interval must be positive")

        self.size = size
        self.hazard_interval = hazard_interval
        self.step_count = 0

        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self.agent_pos = self.start
        self.episode_done = False

        # Coordinates use (row, column)
        self.obstacles = set()

        # Two configurations of hazardous cells
        self.hazard_configs = [set(), set()]
        self.active_hazard_config = 0

        self.planned_path = []
        self.travelled_path = [self.start]

        # For visualization
        self.planned_line = None
        self.travelled_line = None

        self.fig = None
        self.ax = None
        self.img = None
        self._key_connection = None

    def add_obstacle(self, row, col):
        position = (row, col)
        if not self.in_bounds(row, col):
            raise ValueError(f"Obstacle outside grid: {position}")
        if position in (self.start, self.goal):
            raise ValueError("Cannot put an obstacle at the start or goal")
        if any(position in config for config in self.hazard_configs):
            raise ValueError("Cannot put an obstacle on a hazard")
        self.obstacles.add(position)

    def set_hazards(self, config_a, config_b):
        configs = []
        for config in (config_a, config_b):
            cells = set(config)
            for row, col in cells:
                if not self.in_bounds(row, col):
                    raise ValueError(f"Hazard outside grid: {(row, col)}")
                if (row, col) in self.obstacles or (row, col) in (self.start, self.goal):
                    raise ValueError(f"Hazard overlaps obstacle/start/goal: {(row, col)}")
            configs.append(cells)
        self.hazard_configs = configs

    def in_bounds(self, row, col):
        return 0 <= row < self.size and 0 <= col < self.size

    def get_hazards(self):
        return self.hazard_configs[self.active_hazard_config]

    def is_valid_move(self, row, col):
        return (
            self.in_bounds(row, col)
            and (row, col) not in self.obstacles
            and (row, col) not in self.get_hazards()
        )

    def reset(self):
        self.agent_pos = self.start
        self.step_count = 0
        self.active_hazard_config = 0
        self.episode_done = False
        self.planned_path = []
        self.travelled_path = [self.start]
        return self.get_state()

    def get_state(self):
        row, col = self.agent_pos
        return row, col, self.active_hazard_config

    def move_agent(self, action):
        # Attempt one action and advance time, even if the move is blocked.
        # A hazard active at the destination blocks entry. If hazards switch on top of the agent after a move, that ends the episode with -100.

        if self.episode_done:
            raise RuntimeError("Episode ended; call reset() before moving again")
        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}")

        dr, dc = self.ACTIONS[action]
        row, col = self.agent_pos
        next_pos = (row + dr, col + dc)
        if self.is_valid_move(*next_pos):
            self.agent_pos = next_pos
            self.travelled_path.append(self.agent_pos)

        self.step_count += 1

        # Switch hazard configuration periodically
        if self.step_count % self.hazard_interval == 0:
            self.active_hazard_config = 1 - self.active_hazard_config

        # Agent loses if a hazard activates on its cell
        collided = self.agent_pos in self.get_hazards()
        reached_goal = self.agent_pos == self.goal
        self.episode_done = collided or reached_goal
        reward = -100 if collided else 100 if reached_goal else -1

        return self.get_state(), reward, self.episode_done

    def get_grid(self):
        grid = np.full((self.size, self.size), self.EMPTY, dtype=int)
        for row, col in self.obstacles:
            grid[row, col] = self.OBSTACLE

        for row, col in self.get_hazards():
            grid[row, col] = self.HAZARD

        grid[self.start] = self.START
        grid[self.goal] = self.GOAL
        grid[self.agent_pos] = self.AGENT

        return grid

    def render(self):
        # Open the matplotlib window
        if self.fig is not None and plt.fignum_exists(self.fig.number):
            return self.fig

        cmap = ListedColormap(["white", "black", "red", "green", "gold", "royalblue"])
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.img = self.ax.imshow(self.get_grid(), cmap=cmap, vmin=0, vmax=5)
        self.ax.set_xticks(np.arange(self.size))
        self.ax.set_yticks(np.arange(self.size))
        self.ax.set_xticks(np.arange(-0.5, self.size, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.size, 1), minor=True)
        self.ax.grid(which="minor", color="gray", linewidth=0.6)
        self.ax.tick_params(which="minor", bottom=False, left=False)
        (self.planned_line,) = self.ax.plot([], [], "b--", lw=2, label="Planned A* path")
        (self.travelled_line,) = self.ax.plot([], [], color="limegreen", lw=2.5, label="Travelled path")
        self.ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
        self.fig.tight_layout()

        self.update_render()

        plt.show(block=False)
        plt.pause(0.01)

        return self.fig

    def update_render(self):
        # Update the grid
        if self.fig is None or not plt.fignum_exists(self.fig.number):
            return
        self.img.set_data(self.get_grid())

        for line, path in (
            (self.planned_line, self.planned_path),
            (self.travelled_line, self.travelled_path),
        ):
            if path:
                line.set_data([p[1] for p in path], [p[0] for p in path])
            else:
                line.set_data([], [])
        self.ax.set_title(
            f"Step: {self.step_count} | Hazard configuration: {self.active_hazard_config}"
            + (" | Finished" if self.episode_done else "")
        )

        # Redraw the figure
        self.fig.canvas.draw_idle()

