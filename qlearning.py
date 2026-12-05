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
        min_epsilon=0.05,
        seed=None,
    ):
        self.env = env
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.rng = np.random.default_rng(seed)
        # (row, column, hazard configuration, step % hazard_interval, action)
        self.q_table = np.zeros((env.size, env.size, 2, env.hazard_interval, 4))

    def get_state(self):
        row, col = self.env.agent_pos
        return (row, col, self.env.active_hazard_config, self.env.step_count % self.env.hazard_interval)

    # Choose an action using epsilon-greedy selection
    def choose_action(self, state, training=True):
        if training and self.rng.random() < self.epsilon:
            # Explore: choose a random action
            return int(self.rng.integers(4))
        
        # Exploit: choose an action with the highest Q-value
        values = self.q_table[state]
        best_actions = np.flatnonzero(np.isclose(values, values.max()))

        return int(self.rng.choice(best_actions))

    def update(self, state, action, reward, next_state, done):
        current_q = self.q_table[state][action]
        target = reward if done else reward + self.gamma * np.max(self.q_table[next_state])
        self.q_table[state][action] += self.alpha * (target - current_q)

    def train(self, episodes=20000, max_steps=200):
        rewards = []
        successes = []

        for episode in range(episodes):
            self.env.reset()

            total_reward = 0
            reached_goal = False

            for _ in range(max_steps):
                state = self.get_state()

                # Select an action
                action = self.choose_action(state, training=True)

                # Execute the action
                _, reward, done = self.env.move_agent(action)
                next_state = self.get_state()

                # Update Q-table
                self.update(state, action, reward, next_state, done)
                total_reward += reward

                if done:
                    reached_goal = self.env.agent_pos == self.env.goal
                    break

            rewards.append(total_reward)
            successes.append(int(reached_goal))

            # Gradually reduce exploration
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

            if (episode + 1) % 1000 == 0:
                recent_success = np.mean(successes[-1000:])
                print(f"Episode {episode + 1}/{episodes} | Success rate: {recent_success:.1%} | Epsilon: {self.epsilon:.3f}")

        return rewards, successes

    def save(self, filename="qtable.npy"):
        np.save(filename, self.q_table)

    def load(self, filename="qtable.npy"):
        loaded = np.load(filename)

        if loaded.shape != self.q_table.shape:
            raise ValueError("Q-table dimensions do not match environment")

        self.q_table = loaded


def plot_training(rewards, successes, window=500, save_path=None, show=True):
    # Plot rolling training success rates and rewards.
    if len(rewards) != len(successes) or not rewards:
        raise ValueError("rewards and successes must be nonempty and equal length")
    
    window = min(window, len(rewards))

    if window < 1:
        raise ValueError("window must be >= 1")

    kernel = np.ones(window) / window
    smooth_success = np.convolve(successes, kernel, mode="valid")
    smooth_reward = np.convolve(rewards, kernel, mode="valid")
    episode_numbers = np.arange(window, len(rewards) + 1)

    fig, (ax_success, ax_reward) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax_success.plot(episode_numbers, smooth_success)
    ax_success.set_ylabel("Success rate")
    ax_success.set_ylim(0, 1.02)
    ax_success.set_title(f"Q-learning training (rolling window = {window} episodes)")
    ax_success.grid(alpha=0.3)

    ax_reward.plot(episode_numbers, smooth_reward)
    ax_reward.set_xlabel("Training episode")
    ax_reward.set_ylabel("Average total reward")
    ax_reward.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=160, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def visualize_agent(agent, max_steps=100, delay=0.3, show=True):
    # Animate the learned greedy policy.
    env = agent.env
    env.reset()
    env.render()

    outcome = "step limit reached"

    for step in range(max_steps):
        if not plt.fignum_exists(env.fig.number):
            outcome = "window closed"
            break

        state = agent.get_state()
        action = agent.choose_action(state, training=False)
        _, reward, done = env.move_agent(action)
        env.update_render()

        plt.pause(delay)
        print(f"Step {step+1}: position={env.agent_pos}, action={action}, reward={reward}")

        if done:
            outcome = "goal reached" if env.agent_pos == env.goal else "hazard collision"
            break

    print(f"Q-learning result: {outcome}")

    if show and plt.fignum_exists(env.fig.number):
        plt.show(block=True)

    return outcome
