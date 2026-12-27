<img width="700" height="380" alt="Bright toy car on ToyCycle banner" src="https://github.com/user-attachments/assets/241b3c23-5f7b-4dff-9bdb-0f225abfe669" />

**ToyCycle RL** is a reinforcement learning project about choosing which toys to offer a kid each day.
Toys become less interesting with repeated play and interesting again after a break.
**The goal** is to keep the kid engaged across many days.

Parents enter their own toys (2–30), how many toys to offer each day (2, 3 or 4), the number of days
and the number of training episodes, and a local website shows the best day-by-day rotation and graphs
comparing the agents.

### Research question
Can tabular Q-learning achieve more simulated playtime over X days than a fixed rotation or random toy-pair selection?
And does linear function approximation (one small table per toy) help when there are many toys?

### The model
- Each toy has a **playtime** (minutes when it feels new) and **renewal days** (days until it feels new again).
- Each day the agent offers **k toys** (2 by default; 3 or 4 also allowed), the same k for the whole episode.
  A toy earns its playtime only if it is new or has renewed.
- The score is the total minutes over the X days.

### Agents
None of the agents knows the toy settings.

| Agent | How it chooses |
|---|---|
| **Tabular Q-learning** | Learns by trial and error during training, then always picks its best-known group. |
| **Linear Q-learning (per toy)** | Learns one score per toy for each "days since last played" and adds the scores of the toys offered. What it learns about a toy is shared across all situations. |
| **Fixed rotation** | Goes through the toys k at a time in order (1+2, 3+4, … for pairs) and starts over. |
| **Random** | A random group of k toys each day. |

As a reference ceiling (not an agent), the results also show the **theoretical optimum**: exact for small
toy sets (455 minutes for the 5 default toys over 28 days), an upper bound for large ones.

### Website for parents
```bash
python3 app.py            # then open http://127.0.0.1:8000
```
- **Toys per day:** 2 (up to 30 toys), 3 (up to 20) or 4 (up to 12). The number of daily choices grows
  very fast with k (30 toys: 435 pairs, 4,060 groups of 3), so larger groups get a lower toy limit.
- **Days:** from ⌈toys / toys per day⌉ (so every toy can be offered once) up to 40.
- **Episodes:** capped for large inputs to keep memory under ~800 MB; the site shows the cap.
- **Advanced settings:** learning rate α (tabular agent) and discount factor γ (linear agent only, default 1; the tabular agent always uses 1).
- **Results:** the best rotation as a calendar, playtime charts for all agents, and the training curves of both learning agents.

### Project structure
- `toy_env.py`: Gymnasium environment (`ToyRotationEnv`), with the 5 default toys or your own.
- `baseline_agents.py`: Fixed rotation and Random agents.
- `q_learning_agent.py`: Tabular Q-learning agent, written from scratch with NumPy.
- `per_toy_agent.py`: Linear Q-learning agent (one small table per toy).
- `planner.py`: Runs all agents on a parent's toys and computes the theoretical optimum.
- `app.py`, `static/`: The website.
- `evaluation.py`, `plotting.py`, `experiments.py`, `main.py`: Evaluation, plots and command-line runners.
- `toys_per_day_experiment.py`: Compares all agents for 2, 3 and 4 toys per day and saves a CSV in `results/`.
- `tests/`: Automated tests.

### Usage
```bash
python3 -m pip install -r requirements.txt   # install dependencies
python3 app.py                               # run the website
python3 main.py --episode-days 28            # compare the agents in the terminal
python3 experiments.py --episode-days 28 --budgets 500 1000 2000 3000 --seeds 0 1 2 3 4 --output-dir outputs/budget_comparison
python3 toys_per_day_experiment.py --episodes 10000 --gamma 1.0   # toys-per-day comparison → CSV
python3 -m pytest -v                         # run the tests
```
