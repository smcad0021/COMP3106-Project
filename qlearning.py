import numpy as np
import matplotlib.pyplot as plt


class QLearningAgent:
    def __init__(
        self,
        env,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.9995,
        min_epsilon=0.05
    ):
        self.env = env
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        # (row, column, hazard configuration, step % hazard_interval, action)
        self.q_table = np.zeros((env.size, env.size, 2, env.hazard_interval, 4))

    def get_state(self):
        row, col = self.env.agent_pos

        return (
            row,
            col,
            self.env.active_hazard_config,
            self.env.step_count % self.env.hazard_interval
        )

    # Choose an action using epsilon-greedy selection
    def choose_action(self, state, training=True):
        if training and np.random.random() < self.epsilon:
            # Explore: choose a random action
            return np.random.randint(4)

        # Exploit: choose an action with the highest Q-value
        values = self.q_table[state]
        best_actions = np.flatnonzero(values == np.max(values))

        # Break ties randomly
        return int(np.random.choice(best_actions))

    def update(self, state, action, reward, next_state, done):

        current_q = self.q_table[state][action]

        if done:
            # Terminal states have no future reward
            target = reward
        else:
            max_next_q = np.max(self.q_table[next_state])
            target = reward + self.gamma * max_next_q

        self.q_table[state][action] += (
            self.alpha * (target - current_q)
        )

    def train(self, episodes=20000, max_steps=200):
        rewards = []
        successes = []

        for episode in range(episodes):
            self.env.reset()

            total_reward = 0
            reached_goal = False

            for step in range(max_steps):
                state = self.get_state()

                # Select an action
                action = self.choose_action(state, training=True)

                # Execute the action
                _, reward, done = self.env.move_agent(action)

                next_state = self.get_state()

                # Update Q-table
                self.update(
                    state, action, reward, next_state, done
                )

                total_reward += reward

                if done:
                    reached_goal = self.env.agent_pos == self.env.goal
                    break

            rewards.append(total_reward)
            successes.append(int(reached_goal))

            # Gradually reduce exploration
            self.epsilon = max(
                self.min_epsilon,
                self.epsilon * self.epsilon_decay
            )

            if (episode + 1) % 1000 == 0:
                recent_success = np.mean(successes[-1000:])

                print(
                    f"Episode {episode + 1}/{episodes} | "
                    f"Success rate: {recent_success:.1%} | "
                    f"Epsilon: {self.epsilon:.3f}"
                )

        return rewards, successes

    # Save Q-table
    def save(self, filename="qtable.npy"):
        np.save(filename, self.q_table)

    # Load Q-table
    def load(self, filename="qtable.npy"):
        loaded = np.load(filename)

        if loaded.shape != self.q_table.shape:
            raise ValueError("Q-table dimensions do not match environment")

        self.q_table = loaded
