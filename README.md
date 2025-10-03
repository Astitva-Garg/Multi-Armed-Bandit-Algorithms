# Multi-Armed Bandit Algorithms

This repository contains Python implementations of several algorithms for solving the **Multi-Armed Bandit (MAB)** problem.  
The MAB problem is a classic reinforcement learning setup where an agent must choose between multiple actions (arms) to maximize cumulative rewards while balancing exploration and exploitation.

## 📂 Project Structure

- **main.py** – Contains the core classes:
  - `MultiArmedBandit`: Environment simulating arms with different reward probabilities, tracking cumulative regret.
  - `Agent`: Base class for agents, with plotting utilities for rewards vs. time.

- **epsilon_greedy.py** – Implements the **Epsilon-Greedy** algorithm, where the agent explores randomly with probability ε and exploits the best-known arm otherwise.

- **ucb.py** – Implements the **Upper Confidence Bound (UCB1)** algorithm, balancing exploration and exploitation using confidence bounds.

- **klucb.py** – Implements the **KL-UCB** algorithm, a tighter confidence-bound method using Kullback–Leibler divergence.

- **thompson.py** – Implements **Thompson Sampling**, a Bayesian approach that samples from posterior distributions to select arms.

## 🚀 How to Run

1. Clone the repository and install required dependencies:
   ```bash
   git clone <repo_url>
   cd multi-armed-bandit
   pip install -r requirements.txt
   ```

2. Run any algorithm script directly, e.g.:
   ```bash
   python epsilon_greedy.py
   ```

3. The script will:
   - Simulate bandit pulls over a time horizon (default: 10,000 steps).  
   - Plot **average reward vs. time**.  
   - Plot **arm selection counts**.  
   - Plot **cumulative regret**.

## 📊 Example Output

- **Average Reward Curve**: Shows convergence of the algorithm’s average reward toward the optimal.  
- **Arm Selection Histogram**: Shows how often each arm was pulled.  
- **Cumulative Regret Curve**: Tracks regret growth over time.

## 🧠 Algorithms Implemented

1. **Epsilon-Greedy** – Simple method, random exploration with probability ε.  
2. **UCB1** – Optimistic approach using statistical confidence bounds.  
3. **KL-UCB** – Refined UCB using KL divergence for tighter bounds.  
4. **Thompson Sampling** – Bayesian method with posterior sampling.

## 📈 Visualization

Each algorithm includes plots for:
- Rewards vs. time  
- Arm selection frequencies  
- Cumulative regret over timesteps  

These help compare exploration-exploitation efficiency.

## 🛠️ Dependencies

- numpy  
- matplotlib  
- scipy (for Thompson Sampling)  

Install via:
```bash
pip install numpy matplotlib scipy
```

## ✍️ Author

Developed as an educational project to explore reinforcement learning strategies for the Multi-Armed Bandit problem.
