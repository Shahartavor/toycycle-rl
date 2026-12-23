<img width="700" height="380" alt="Bright toy car on ToyCycle banner" src="https://github.com/user-attachments/assets/241b3c23-5f7b-4dff-9bdb-0f225abfe669" />

**ToyCycle RL** is a reinforcement learning project about choosing which toy to offer next to a kid in a virtual playroom.\
Toys become less interesting with repeated play and can become more interesting again after a break.\
**The goal** is to keep the kid engaged across multiple play sessions.

The project started with a fixed set of 5 toys and is now generalized: parents can enter **their own toys**
(2–30 toys, as many kids have 20+), choose **how many toys to offer each day** (2, 3 or 4), the **number of days**
and the **number of training episodes**, and
get the **best day-by-day rotation** together with **graphs comparing the agents**, through a local website.

### Research question
Can tabular Q-learning achieve more simulated playtime over X days than a fixed rotation or random toy-pair selection?

### The model
- Each toy has a **name**, a **playtime** (minutes of play when ready) and **renewal days**
  (days before it feels new again; minimum 1 day).
- Every day the agent offers **k toys** (`toys_per_day`, 2 by default; the website allows 2, 3 or 4). k stays the same for the whole episode. A toy earns its playtime only if its elapsed-day counter has reached its renewal period (or it has not yet been played this episode); otherwise it earns 0 minutes that day.
- **State representation (no hidden upper bound):** `(c_0, ..., c_{n-1}, decisions_remaining)`. A value of `0` in a toy's position means it has never produced play this episode (ready); after positive play its counter becomes `1` on the next day and increments by `1` each day without a hidden renewal cap. Zero-minute play does not reset the counter.
- An episode is X days. The total minutes over the episode is the score.
- With *n* toys there are C(*n*, *k*) possible daily choices, and this grows very fast with *k*:

  | Toys | 2 per day | 3 per day | 4 per day |
  |---|---|---|---|
  | 5 | 10 | 10 | 5 |
  | 12 | 66 | 220 | 495 |
  | 20 | 190 | 1,140 | 4,845 |
  | 30 | 435 | 4,060 | 27,405 |

### Competing Agents (All Blind to Hidden Toy Parameters)
| Agent | How it chooses | Knows the toy settings? |
|---|---|---|
| **Tabular Q-learning** | Learns from trial and error during training (no renewal cap assumed), then plays greedily (ε = 0). | No |
| **Fixed rotation** | Goes through the toys k at a time in order and then starts over, so every toy appears equally often and, with at least 2k toys, no toy is offered two days in a row. With 2 a day: even number of toys → 1+2, 3+4, … (each toy once per cycle); odd number → wraps around, e.g. 5 toys → 1+2, 3+4, 5+1, 2+3, 4+5 (each toy twice per 5-day cycle). With 3 a day: 1+2+3, 4+5+6, … | No |
| **Random** | A random group of k toys each day. | No |

### Separate Reference Ceiling (Fully-Informed Oracle)
To contextualize how close the blind agents get to the theoretical maximum, the planner and experiment reports separately display the **Theoretical Optimum** achievable by a fully-informed algorithm that knows all hidden toy parameters in advance:
- For small toy sets (such as the 5 default toys), computed exactly via **Dynamic Programming** (e.g., **455 minutes** over 28 days, **648 minutes** over 40 days).
- For large toy sets where exact DP is computationally intractable due to exponential state-space growth, reported as a guaranteed mathematical upper bound.

This reference ceiling is shown separately and is **not** a competing agent.

### Website for parents
```bash
python3 app.py            # then open http://127.0.0.1:8000
```
Use `python3 app.py --port 8080` if port 8000 is busy. Stop the server with Ctrl+C.

1. **Your toys:**
   - **Toys offered each day:** 2, 3 or 4. This sets how many toys you can enter:

     | Toys per day | Most toys |
     |---|---|
     | 2 | 30 |
     | 3 | 20 |
     | 4 | 12 |

     The number of daily choices grows very fast with each extra toy per day (see the table above), and
     Q-learning stores a value for every choice, so larger groups get a lower toy limit. The site
     explains this next to the picker. If you lower the limit after entering more toys, the extra toys
     are kept but not used, and the site says so; choosing 2 a day brings them back.
   - **Number of toys**, then each toy's name, playtime and renewal days. The table starts with the 5
     example toys.
2. **Plan settings:**
   - **Number of days:** from the minimum to 40. The minimum is ⌈toys / toys per day⌉, the fewest days in
     which every toy can be offered at least once (for example 11 days for 22 toys at 2 a day, 7 days for
     20 toys at 3 a day).
   - **Training episodes:** how long Q-learning trains.
3. **Results:**
   - the best blind strategy, its total playtime, its average per day, and a separate reference box showing the fully-informed theoretical optimum;
   - the rotation as a day-by-day calendar, with tabs to view every agent's plan;
   - a bar chart of total playtime per agent and a line chart of playtime added up by day;
   - the Q-learning training curve, with the baselines and theoretical ceiling as reference lines;
   - a table with the numbers.

Q-learning is trained 3 times with different seeds. Its score is the average of the 3 runs, and its
rotation comes from the best run. Random is the average of 100 runs.

**Limits:** the Q-table grows with C(toys, toys per day) × days × episodes. To keep it under about 800 MB,
the number of episodes is capped for large inputs, and the site shows the cap. Over 40 days, for example:
2,873 episodes for 30 toys at 2 a day, 1,096 for 20 toys at 3 a day, and 2,525 for 12 toys at 4 a day.
The absolute maximum is 10,000 episodes. The largest allowed runs take about 1–3 seconds.

### Project structure
- `toy_env.py`: Gymnasium `ToyRotationEnv` simulator (28-day default episode, custom toy lists via `toys=[(name, playtime, renewal_days), ...]`, and `toys_per_day=k` toys offered each day, 2 by default).
- `baseline_agents.py`: `RandomAgent` and `FixedRotationAgent` (in-order pairs without back-to-back repeats, for any number of toys).
- `q_learning_agent.py`: Tabular Q-learning agent implemented from scratch with NumPy (`gamma=1.0`, zero init, no hidden renewal cap, epsilon-greedy with seeded tie-breaking, non-bootstrapping terminal update, `.npz` save/load, read-only `GreedyQPolicy` for evaluation).
- `planner.py`: Holds the toys-per-day limits (`MAX_TOYS_BY_TOYS_PER_DAY`). Runs the blind agents on a parent's toys, computes the separate fully-informed theoretical optimum, and returns the comparison and training curve.
- `app.py`: Flask server for the website (`/api/defaults`, `/api/episode-cap`, `/api/plan`).
- `static/index.html`: The website page (form, rotation calendar, optimum reference callout, and charts).
- `evaluation.py`: Evaluation helpers, step-by-step rotation trace CSV export, and summary CSV/JSON export.
- `plotting.py`: Training curve and RL-vs-baselines comparison plots (500 / 1,000 / 2,000 / 3,000 episodes).
- `experiments.py`: Multi-seed, multi-budget training and comparison runner.
- `main.py`: Quick CLI runner comparing `FixedRotationAgent`, `RandomAgent`, and `QLearningAgent` alongside the theoretical optimum reference.
- `tests/test_q_learning_integration.py`, `tests/test_planner.py` & `tests/test_toys_per_day.py`: Automated tests.

### Usage

**Install dependencies** (gymnasium, numpy, matplotlib, pytest, flask)
```bash
python3 -m pip install -r requirements.txt
```

**Run the website**
```bash
python3 app.py
```

**Run baselines, Tabular Q-learning, and theoretical optimum reference**
```bash
python3 main.py --episode-days 28
```

**Generate 500 / 1,000 / 2,000 / 3,000-episode comparison graphs**
```bash
python3 experiments.py --episode-days 28 --budgets 500 1000 2000 3000 --seeds 0 1 2 3 4 --output-dir outputs/budget_comparison
```

**Run automated tests**
```bash
python3 -m pytest -v
```
