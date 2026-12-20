<img width="700" height="380" alt="Bright toy car on ToyCycle banner" src="https://github.com/user-attachments/assets/241b3c23-5f7b-4dff-9bdb-0f225abfe669" />

**ToyCycle RL** is a reinforcement learning project about choosing which toy to offer next to a kid in a virtual playroom.\
Toys become less interesting with repeated play and can become more interesting again after a break.\
**The goal** is to keep the kid engaged across multiple play sessions.

### Research question
Can tabular Q-learning achieve more simulated playtime over X days than a fixed rotation or random toy-pair selection?

### Project Structure
- `toy_env.py`: Gymnasium `ToyRotationEnv` simulator (28-day default episode, 5 toys, 10 unordered toy pairs).
- `baseline_agents.py`: `RandomAgent` and `FixedRotationAgent` baselines.
- `q_learning_agent.py`: Tabular Q-learning agent implemented from scratch with NumPy (`gamma=1.0`, zero init, epsilon-greedy with seeded tie-breaking, non-bootstrapping terminal update, `.npz` save/load, read-only `GreedyQPolicy` for evaluation).
- `evaluation.py`: Evaluation helpers, step-by-step rotation trace CSV export, and summary CSV/JSON export.
- `plotting.py`: Training curve and RL-vs-baselines comparison plots (500 / 1,000 / 2,000 episodes).
- `experiments.py`: Multi-seed, multi-budget training and comparison runner.
- `main.py`: Quick CLI runner comparing `FixedRotationAgent`, `RandomAgent`, and `QLearningAgent`.
- `tests/test_q_learning_integration.py`: Unit and integration tests for Q-learning, evaluation immutability, save/load round trips, and `ToyRotationEnv` integration.

### Usage

**Install dependencies**
```bash
python3 -m pip install -r requirements.txt
```

**Run baselines and Tabular Q-learning with an X-day episode (default 28)**
```bash
python3 main.py --episode-days 28
```

**Run only the baselines**
```bash
python3 main.py --episode-days 28 --baselines-only
```

**Generate 500 / 1,000 / 2,000-episode comparison graphs (Q-learning vs Random & Fixed Rotation)**
```bash
python3 experiments.py --episode-days 28 --budgets 500 1000 2000 --seeds 0 1 2 3 4 --output-dir outputs/budget_comparison
```

**Run automated tests**
```bash
python3 -m pytest -v
```
