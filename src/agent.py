"""
Q-Learning Agent for Taxi-v3 Environment
=========================================
An autonomous agent that learns to navigate, pick up passengers,
and drop them off at the correct location using Q-Learning.

Author: Palkin Suneja
"""

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import json
import os


class QLearningAgent:
    """
    A Q-Learning based autonomous agent.
    
    The agent maintains a Q-table mapping (state, action) pairs to
    expected future rewards, and updates it using the Bellman equation.
    """

    def __init__(self, state_size: int, action_size: int,
                 learning_rate: float = 0.1,
                 discount_factor: float = 0.99,
                 epsilon: float = 1.0,
                 epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.01):
        """
        Initialize the Q-Learning Agent.

        Args:
            state_size: Number of possible states in the environment
            action_size: Number of possible actions
            learning_rate (alpha): How fast the agent learns from new info
            discount_factor (gamma): How much future rewards are valued
            epsilon: Initial exploration rate (1.0 = fully random)
            epsilon_decay: Rate at which exploration decreases
            epsilon_min: Minimum exploration rate
        """
        self.state_size = state_size
        self.action_size = action_size
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Q-table: rows = states, cols = actions
        self.q_table = np.zeros((state_size, action_size))

        # Tracking
        self.training_rewards = []
        self.training_steps = []
        self.epsilon_history = []

    def choose_action(self, state: int) -> int:
        """
        Epsilon-greedy action selection.
        
        - With probability epsilon: explore (random action)
        - With probability 1-epsilon: exploit (best known action)
        """
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)  # Explore
        return np.argmax(self.q_table[state])            # Exploit

    def learn(self, state: int, action: int, reward: float,
              next_state: int, done: bool):
        """
        Update Q-table using the Bellman Equation:
        
        Q(s,a) ← Q(s,a) + α * [r + γ * max Q(s',a') - Q(s,a)]
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: State after action
            done: Whether episode ended
        """
        current_q = self.q_table[state, action]

        if done:
            target_q = reward
        else:
            target_q = reward + self.gamma * np.max(self.q_table[next_state])

        # Bellman update
        self.q_table[state, action] += self.lr * (target_q - current_q)

    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        """Save Q-table and config to disk."""
        np.save(f"{path}/q_table.npy", self.q_table)
        config = {
            "state_size": int(self.state_size),
            "action_size": int(self.action_size),
            "learning_rate": float(self.lr),
            "discount_factor": float(self.gamma),
            "epsilon_min": float(self.epsilon_min),
        }
        with open(f"{path}/config.json", "w") as f:
            json.dump(config, f, indent=2)
        print(f"✅ Agent saved to {path}/")

    def load(self, path: str):
        """Load Q-table from disk."""
        self.q_table = np.load(f"{path}/q_table.npy")
        print(f"✅ Agent loaded from {path}/")


def train(episodes: int = 2000, max_steps: int = 200,
          save_path: str = "results") -> QLearningAgent:
    """
    Train the Q-Learning agent on Taxi-v3.

    The Taxi environment:
    - 5x5 grid world
    - 4 possible passenger locations, 4 destinations
    - Agent must: navigate → pick up passenger → drop off correctly
    - Rewards: +20 (correct dropoff), -10 (wrong pickup/dropoff), -1 (each step)
    - Total states: 500, Total actions: 6

    Args:
        episodes: Number of training episodes
        max_steps: Max steps per episode
        save_path: Directory to save results

    Returns:
        Trained QLearningAgent
    """
    env = gym.make("Taxi-v3")
    state_size = env.observation_space.n   # 500
    action_size = env.action_space.n       # 6

    agent = QLearningAgent(
        state_size=state_size,
        action_size=action_size,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )

    print("🚖 Training Q-Learning Agent on Taxi-v3...")
    print(f"   States: {state_size} | Actions: {action_size} | Episodes: {episodes}\n")

    rewards_window = []

    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        steps = 0

        for step in range(max_steps):
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.learn(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            steps += 1

            if done:
                break

        agent.decay_epsilon()
        agent.training_rewards.append(total_reward)
        agent.training_steps.append(steps)
        agent.epsilon_history.append(agent.epsilon)
        rewards_window.append(total_reward)

        if len(rewards_window) > 100:
            rewards_window.pop(0)

        if episode % 200 == 0:
            avg = np.mean(rewards_window)
            print(f"   Episode {episode:>4} | Avg Reward (last 100): {avg:>7.2f} | ε: {agent.epsilon:.3f}")

    env.close()
    os.makedirs(save_path, exist_ok=True)
    agent.save(save_path)
    return agent


def evaluate(agent: QLearningAgent, episodes: int = 100) -> dict:
    """
    Evaluate trained agent (no exploration).

    Args:
        agent: Trained QLearningAgent
        episodes: Number of evaluation episodes

    Returns:
        Dictionary with evaluation metrics
    """
    env = gym.make("Taxi-v3")
    agent.epsilon = 0  # Pure exploitation

    rewards, steps_list, successes = [], [], []

    for _ in range(episodes):
        state, _ = env.reset()
        total_reward, steps, success = 0, 0, False

        for step in range(200):
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            state = next_state
            total_reward += reward
            steps += 1

            if terminated and reward == 20:
                success = True

            if done:
                break

        rewards.append(total_reward)
        steps_list.append(steps)
        successes.append(success)

    env.close()

    metrics = {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_steps": float(np.mean(steps_list)),
        "success_rate": float(np.mean(successes) * 100),
    }

    print("\n📊 Evaluation Results (100 episodes):")
    print(f"   Mean Reward  : {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"   Mean Steps   : {metrics['mean_steps']:.1f}")
    print(f"   Success Rate : {metrics['success_rate']:.1f}%")

    return metrics


def plot_training(agent: QLearningAgent, save_path: str = "results"):
    """Generate and save training visualization plots."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.patch.set_facecolor('#0f0f1a')

    for ax in axes:
        ax.set_facecolor('#1a1a2e')
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#444')

    # Smoothed rewards
    rewards = np.array(agent.training_rewards)
    window = 50
    smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
    axes[0].plot(rewards, alpha=0.2, color='#4fc3f7', linewidth=0.5)
    axes[0].plot(range(window-1, len(rewards)), smoothed, color='#4fc3f7', linewidth=2)
    axes[0].set_title("Training Rewards", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total Reward")

    # Steps per episode
    steps = np.array(agent.training_steps)
    smoothed_steps = np.convolve(steps, np.ones(window)/window, mode='valid')
    axes[1].plot(steps, alpha=0.2, color='#81c784', linewidth=0.5)
    axes[1].plot(range(window-1, len(steps)), smoothed_steps, color='#81c784', linewidth=2)
    axes[1].set_title("Steps per Episode", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Steps")

    # Epsilon decay
    axes[2].plot(agent.epsilon_history, color='#ffb74d', linewidth=2)
    axes[2].set_title("Exploration Rate (ε)", fontsize=13, fontweight='bold')
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Epsilon")

    plt.suptitle("Q-Learning Agent — Taxi-v3 Training", color='white',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f"{save_path}/training_plots.png", dpi=150,
                bbox_inches='tight', facecolor='#0f0f1a')
    print(f"📈 Plot saved to {save_path}/training_plots.png")
    plt.close()


if __name__ == "__main__":
    # Train
    agent = train(episodes=2000, save_path="results")

    # Evaluate
    metrics = evaluate(agent, episodes=100)

    # Plot
    plot_training(agent, save_path="results")

    # Save metrics
    with open("results/eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n✅ All done! Check the results/ folder.")
