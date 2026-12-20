<img width="700" height="380" alt="Bright toy car on ToyCycle banner" src="https://github.com/user-attachments/assets/241b3c23-5f7b-4dff-9bdb-0f225abfe669" />

**ToyCycle RL** is a reinforcement learning project about choosing which toy to offer next to a kid in a virtual playroom.\
Toys become less interesting with repeated play and can become more interesting again after a break.\
**The goal** is to keep the kid engaged across multiple play sessions.

The project started with a fixed set of 5 toys and is now generalized: parents can enter **their own toys**
(2–30 toys, as many kids have 20+), choose the **number of days** and the **number of training episodes**, and
get the **best day-by-day rotation** together with **graphs comparing all the agents**, through a local website.

### Research question
Can tabular Q-learning achieve more simulated playtime over X days than a fixed rotation or random toy-pair selection?

### The model
- Each toy has a **name**, a **playtime** (minutes of play when the toy feels new) and **renewal days**
  (days before it feels new again).
- Every day the agent offers **two toys**. A toy earns its playtime only if it is new or has renewed;
  otherwise it earns 0 minutes that day.
- An episode is X days. The total minutes over the episode is the score.
- With *n* toys there are *n·(n−1)/2* possible pairs (10 for 5 toys, 190 for 20 toys, 435 for 30 toys).

### Agents
| Agent | How it chooses | Knows the toy settings? |
|---|---|---|
| **Tabular Q-learning** | Learns from trial and error during training, then plays greedily (ε = 0). | No |
| **Greedy** | Each day offers the two ready toys with the most playtime; ties go to the toy that rested longest. | Yes |
| **Fixed rotation** | Ring of neighbouring pairs (1+2, 2+3, …, n+1), so each toy appears twice per cycle. For the 5 default toys this is the original fixed schedule. | No |
| **Random** | A random pair each day. | No |

### Website for parents
```bash
python3 app.py            # then open http://127.0.0.1:8000
```
Use `python3 app.py --port 8080` if port 8000 is busy. Stop the server with Ctrl+C.

1. **Your toys:** set the number of toys (2–30), then each toy's name, playtime and renewal days.
   The table starts with the 5 example toys.
2. **Plan settings:**
   - **Number of days:** from the minimum to 40. The minimum is ⌈toys / 2⌉, the fewest days in which
     every toy can be offered at least once (for example 11 days for 22 toys).
   - **Training episodes:** how long Q-learning trains.
3. **Results:**
   - the best strategy, its total playtime and its average per day;
   - the rotation as a day-by-day calendar, with tabs to view every agent's plan;
   - a bar chart of total playtime per agent and a line chart of playtime added up by day;
   - the Q-learning training curve, with the other agents as reference lines;
   - a table with the numbers.

Q-learning is trained 3 times with different seeds. Its score is the average of the 3 runs, and its
rotation comes from the best run. Random is the average of 100 runs.

**Limits:** the Q-table grows with toys² × days × episodes. To keep it under about 800 MB, the number of
episodes is capped for large inputs, and the site shows the cap (for example 2,873 episodes for
30 toys over 40 days, and 7,215 for 22 toys over 30 days). The absolute maximum is 10,000 episodes.

**What to expect:** with many toys almost every state Q-learning sees is new, so tabular Q-learning
learns slowly and the Greedy agent usually gives the best rotation. For example, with 22 toys over 30 days
and 2,000 episodes: Greedy 616 min, Q-learning 560, Random 529, Fixed rotation 304.

### Project structure
- `toy_env.py`: Gymnasium `ToyRotationEnv` simulator. 28-day default episode with the 5 default toys
  (10 unordered pairs), or any custom toy list via `toys=[(name, playtime, renewal_days), ...]`.
  Also `min_episode_days()` and `validate_toys()`.
- `baseline_agents.py`: `RandomAgent`, `FixedRotationAgent` (ring rotation for any number of toys) and `GreedyAgent`.
- `q_learning_agent.py`: Tabular Q-learning agent implemented from scratch with NumPy (`gamma=1.0`, zero init,
  epsilon-greedy with seeded tie-breaking, non-bootstrapping terminal update, `.npz` save/load, read-only
  `GreedyQPolicy` for evaluation).
- `planner.py`: Runs every agent on a parent's toys and returns the best rotation, the comparison and the
  training curve. Holds the website limits (toys, episodes, memory cap).
- `app.py`: Flask server for the website (`/api/defaults`, `/api/episode-cap`, `/api/plan`).
- `static/index.html`: The website page (form, rotation calendar and charts, no external libraries).
- `static/ToyCyclerRL_banner.png`: Banner shown at the top of the website.
- `evaluation.py`: Evaluation helpers, step-by-step rotation trace CSV export, and summary CSV/JSON export.
- `plotting.py`: Training curve and RL-vs-baselines comparison plots (500 / 1,000 / 2,000 episodes).
- `experiments.py`: Multi-seed, multi-budget training and comparison runner.
- `main.py`: Quick CLI runner comparing `FixedRotationAgent`, `RandomAgent`, and `QLearningAgent`.
- `tests/test_q_learning_integration.py`: Unit and integration tests for Q-learning, evaluation immutability,
  save/load round trips, and `ToyRotationEnv` integration.
- `tests/test_planner.py`: Tests for custom toy lists, the generalized baselines, the planner and the web API.

### Usage

**Install dependencies** (gymnasium, numpy, matplotlib, pytest, flask)
```bash
python3 -m pip install -r requirements.txt
```

**Run the website**
```bash
python3 app.py
```

**Run baselines and Tabular Q-learning with an X-day episode (default 28, default 5 toys)**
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

**Use your own toys from Python**
```python
from planner import plan_rotation

toys = [("Lego", 15, 3), ("Doll", 10, 2), ("Ball", 5, 1)]  # (name, playtime minutes, renewal days)
result = plan_rotation(toys, days=14, episodes=1000)
print(result["best"], [(a["name"], a["mean_minutes"]) for a in result["agents"]])
```

**Run automated tests**
```bash
python3 -m pytest -v
```
