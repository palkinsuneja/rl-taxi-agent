# 🚖 Autonomous Q-Learning Agent — Taxi-v3

> A reinforcement learning agent that autonomously learns to navigate, pick up passengers, and drop them off — trained entirely through trial and error using Q-Learning.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29+-green.svg)](https://gymnasium.farama.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 About

This project implements a **Q-Learning based autonomous agent** on the [Taxi-v3](https://gymnasium.farama.org/environments/toy_text/taxi/) environment from OpenAI Gymnasium.

The agent starts with **zero knowledge** and learns purely through interaction:
- 🗺️ Navigate a 5×5 grid world
- 🧍 Pick up a passenger from the correct location
- 📍 Drop off at the correct destination

This directly demonstrates core concepts behind **Agentic AI** — autonomous decision-making, planning, and environment interaction.

---

## 🧠 How It Works

### The Environment
| Property | Value |
|----------|-------|
| State Space | 500 discrete states |
| Action Space | 6 actions (N, S, E, W, Pickup, Dropoff) |
| Reward: Correct dropoff | +20 |
| Reward: Wrong pickup/dropoff | -10 |
| Reward: Each timestep | -1 |

### Q-Learning Algorithm

The agent uses the **Bellman Equation** to update its Q-table:

```
Q(s,a) ← Q(s,a) + α * [r + γ * max Q(s',a') - Q(s,a)]
```

Where:
- `α` (learning rate) = 0.1 — how fast we update from new info
- `γ` (discount factor) = 0.99 — how much we value future rewards
- `ε` (epsilon) = starts at 1.0, decays to 0.01 — exploration vs exploitation

### Epsilon-Greedy Strategy
```
if random() < ε:  → Explore  (random action)
else:             → Exploit  (best known action from Q-table)
```

---

## 📊 Results

After 2000 training episodes:

| Metric | Value |
|--------|-------|
| Mean Reward | 7.32 (last 100 training episodes) |
| Success Rate | 85% (evaluation) |
| Reward Improvement | -420 → +7.32 over 2000 episodes |

![Training Plots](results/training_plots.png)

---

## 🚀 Getting Started

### Installation
```bash
git clone https://github.com/yourusername/rl-taxi-agent
cd rl-taxi-agent
pip install -r requirements.txt
```

### Train the Agent
```bash
python src/agent.py
```

### What happens:
1. Agent trains for 2000 episodes
2. Q-table saved to `results/`
3. Training plots generated
4. Evaluation metrics printed

---

## 📁 Project Structure

```
rl-taxi-agent/
├── src/
│   └── agent.py          # Q-Learning agent + training + evaluation
├── results/
│   ├── q_table.npy       # Saved Q-table (trained weights)
│   ├── config.json       # Hyperparameters
│   ├── eval_metrics.json # Evaluation results
│   └── training_plots.png
├── requirements.txt
└── README.md
```

---

## 🔬 Key Concepts Demonstrated

- **Reinforcement Learning**: Agent learns from rewards/penalties with no supervision
- **Autonomous Decision-Making**: Agent plans multi-step sequences independently
- **Exploration vs Exploitation**: ε-greedy balances learning new things vs using known knowledge
- **Bellman Optimality**: Q-table converges to optimal policy over time
- **Agentic Behavior**: Agent reasons about environment state and selects actions to achieve goals

---

## 🔗 Related Work & Extensions

- [ ] Deep Q-Network (DQN) with neural network instead of Q-table
- [ ] Multi-agent version (multiple taxis)
- [ ] Visualization of agent navigating in real-time

---

## 📜 Certificate

Built as part of the [Machine Learning Specialization](https://coursera.org/verify/specialization/X6NUTD3ENE9P) by Andrew Ng (DeepLearning.AI × Stanford University).

---

## 👩‍💻 Author

**Palkin Suneja** — [GitHub](https://github.com/palkinsuneja) · [LinkedIn](https://www.linkedin.com/in/palkin-suneja-bb172628b/)
