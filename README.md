<img width="700" height="380" alt="Bright toy car on ToyCycle banner" src="https://github.com/user-attachments/assets/241b3c23-5f7b-4dff-9bdb-0f225abfe669" />

**ToyCycle RL** is a reinforcement learning project about choosing which toy to offer next to a kid in a virtual playroom.\
Toys become less interesting with repeated play and can become more interesting again after a break.\
**The goal** is to keep the kid engaged across multiple play sessions.
### Research question
Can tabular Q-learning achieve more simulated playtime over X days than a fixed rotation or random toy-pair selection?
### Usage:
**Install dependencies** \
`python3 -m pip install -r requirements.txt`

**Run both baselines with a x-day episode** \
`python3 main.py --episode-days x (default is 28)`
