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

    def __init__(self, size=10, hazard_interval=5):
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

    def add_obstacle(self, row, col):
        if self.in_bounds(row, col):
            if (row, col) not in (self.start, self.goal):
                self.obstacles.add((row, col))

    def set_hazards(self, config_a, config_b):
        def valid_cells(cells):
            return {
                (row, col)
                for row, col in cells
                if self.in_bounds(row, col)
                and (row, col) not in self.obstacles
                and (row, col) not in (self.start, self.goal)
            }

        self.hazard_configs = [
            valid_cells(config_a),
            valid_cells(config_b)
        ]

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
        return (
            self.agent_pos[0],
            self.agent_pos[1],
            self.active_hazard_config
        )

    def move_agent(self, action):
        if self.episode_done:
            return self.get_state(), 0, True

        # Actions: 0=up, 1=down, 2=left, 3=right
        directions = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1)
        }

        dr, dc = directions[action]
        row, col = self.agent_pos
        new_row, new_col = row + dr, col + dc

        if self.is_valid_move(new_row, new_col):
            self.agent_pos = (new_row, new_col)
            self.travelled_path.append(self.agent_pos)

        self.step_count += 1

        # Switch hazard configuration periodically
        if self.step_count % self.hazard_interval == 0:
            self.active_hazard_config = (
                1 - self.active_hazard_config
            )

        # Agent loses if a hazard activates on its cell
        collided = self.agent_pos in self.get_hazards()
        reached_goal = self.agent_pos == self.goal
        done = collided or reached_goal

        reward = -1
        if collided:
            reward = -100
        elif reached_goal:
            reward = 100

        self.episode_done = done
        return self.get_state(), reward, done

    
    def on_key_press(self, event):
        if event.key == "r":
            state = self.reset()
            self.update_render()
            print(f"Simulation restarted: {state}")
            return

        if self.episode_done:
            return
        # Map arrow keys to movement actions
        key_to_action = {
            "up": 0,
            "down": 1,
            "left": 2,
            "right": 3
        }

        if event.key in key_to_action:
            action = key_to_action[event.key]

            state, reward, done = self.move_agent(action)

            print(f"Position: {self.agent_pos}")
            print(f"Step: {self.step_count}")
            print(f"Reward: {reward}")

            # Refresh the grid visualization
            self.update_render()

            if done:
                if self.agent_pos == self.goal:
                    print("Goal reached!")
                    return
                else:
                    print("Agent hit a hazard!")
                    return


    def get_grid(self):
        grid = np.zeros((self.size, self.size), dtype=int)

        for row, col in self.obstacles:
            grid[row, col] = self.OBSTACLE

        for row, col in self.get_hazards():
            grid[row, col] = self.HAZARD

        grid[self.start] = self.START
        grid[self.goal] = self.GOAL
        grid[self.agent_pos] = self.AGENT

        return grid

    
    def render(self):
        colors = [
            "white",  # Empty
            "black",  # Obstacle
            "red",    # Hazard
            "green",  # Start
            "gold",   # Goal
            "blue"    # Agent
        ]

        cmap = ListedColormap(colors)

        self.fig, self.ax = plt.subplots()

        self.img = self.ax.imshow(
            self.get_grid(),
            cmap=cmap,
            vmin=0,
            vmax=5
        )

        # Planned A* path
        self.planned_line, = self.ax.plot(
            [], [],
            color="blue",
            linewidth=2.5,
            linestyle="--",
            label="Planned path"
        )

        # Path already travelled by the agent
        self.travelled_line, = self.ax.plot(
            [], [],
            color="limegreen",
            linewidth=3,
            label="Travelled path"
        )

        self.ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))

        self.ax.set_xticks(
            np.arange(-0.5, self.size, 1), minor=True
        )
        self.ax.set_yticks(
            np.arange(-0.5, self.size, 1), minor=True
        )

        self.ax.grid(
            which="minor",
            color="gray",
            linewidth=0.5
        )

        self.ax.tick_params(
            which="minor",
            bottom=False,
            left=False
        )

        # Register the keyboard event handler
        self.fig.canvas.mpl_connect(
            "key_press_event",
            self.on_key_press
        )

        self.update_render()

        plt.show(block=False)


    def update_render(self):
        # Update the grid
        self.img.set_data(self.get_grid())

        # Draw current planned path
        if self.planned_path:
            rows = [pos[0] for pos in self.planned_path]
            cols = [pos[1] for pos in self.planned_path]

            self.planned_line.set_data(cols, rows)
        else:
            self.planned_line.set_data([], [])

        # Draw the path already travelled
        if self.travelled_path:
            rows = [pos[0] for pos in self.travelled_path]
            cols = [pos[1] for pos in self.travelled_path]

            self.travelled_line.set_data(cols, rows)
        else:
            self.travelled_line.set_data([], [])

        self.ax.set_title(
            f"Step: {self.step_count} | "
            f"Hazard configuration: {self.active_hazard_config}"
        )

        # Redraw the figure
        self.fig.canvas.draw_idle()

