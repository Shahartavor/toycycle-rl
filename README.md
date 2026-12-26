<img width="700" height="380" alt="Bright toy car on ToyCycle banner" src="https://github.com/user-attachments/assets/241b3c23-5f7b-4dff-9bdb-0f225abfe669" />

**ToyCycle RL** is a reinforcement learning project about choosing which toys to offer a kid each day.
Toys become less interesting with repeated play and interesting again after a break.
**The goal** is to keep the kid engaged across many days.

Parents enter their own toys (2–30), the number of days and the number of training episodes, and a
local website shows the best day-by-day rotation and graphs comparing the agents.

### Research question
Can tabular Q-learning achieve more simulated playtime over X days than a fixed rotation or random toy-pair selection?

### The model
- Each toy has a **playtime** (minutes when it feels new) and **renewal days** (days until it feels new again).
- Each day the agent offers **two toys**. A toy earns its playtime only if it is new or has renewed.
- The score is the total minutes over the X days.

### Agents
None of the agents knows the toy settings.

| Agent | How it chooses |
|---|---|
| **Tabular Q-learning** | Learns by trial and error during training, then always picks its best-known pair. |
| **Fixed rotation** | Goes through the toys two at a time in order (1+2, 3+4, …) and starts over. |
| **Random** | A random pair each day. |

As a reference ceiling (not an agent), the results also show the **theoretical optimum**: exact for small
toy sets (455 minutes for the 5 default toys over 28 days), an upper bound for large ones.

### Website for parents
```bash
python3 app.py            # then open http://127.0.0.1:8000
```
- **Days:** from ⌈toys / 2⌉ (so every toy can be offered once) up to 40.
- **Episodes:** capped for large inputs to keep memory under ~800 MB; the site shows the cap.
- **Results:** the best rotation as a calendar, playtime charts for all agents, and the Q-learning training curve.

### Project structure
- `toy_env.py`: Gymnasium environment (`ToyRotationEnv`), with the 5 default toys or your own.
- `baseline_agents.py`: Fixed rotation and Random agents.
- `q_learning_agent.py`: Tabular Q-learning agent, written from scratch with NumPy.
- `planner.py`: Runs all agents on a parent's toys and computes the theoretical optimum.
- `app.py`, `static/`: The website.
- `evaluation.py`, `plotting.py`, `experiments.py`, `main.py`: Evaluation, plots and command-line runners.
- `tests/`: Automated tests.

### Usage
```bash
python3 -m pip install -r requirements.txt   # install dependencies
python3 app.py                               # run the website
python3 main.py --episode-days 28            # compare the agents in the terminal
python3 experiments.py --episode-days 28 --budgets 500 1000 2000 3000 --seeds 0 1 2 3 4 --output-dir outputs/budget_comparison
python3 -m pytest -v                         # run the tests
```
