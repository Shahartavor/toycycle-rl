"""Run the fixed and random ToyCycle baselines."""

from argparse import ArgumentParser
from statistics import mean

from baseline_agents import FixedRotationAgent, RandomAgent
from toy_env import ToyRotationEnv


def run_episode(env, agent):
    """Run one episode and return the total minutes of play."""
    state, _ = env.reset()
    total_minutes = 0
    finished = False

    while not finished:
        action = agent.select_action(state)
        state, reward, terminated, truncated, _ = env.step(action)
        total_minutes += reward
        finished = terminated or truncated

    return total_minutes


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episode-days",
        type=int,
        default=28,
        help="Number of days in each episode (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    if args.episode_days < 1:
        parser.error("--episode-days must be at least 1")

    env = ToyRotationEnv(episode_days=args.episode_days)
    fixed_agent = FixedRotationAgent(env)
    random_agent = RandomAgent(env, seed=42)
    random_episodes = 100

    fixed_minutes = run_episode(env, fixed_agent)
    random_minutes = mean(
        run_episode(env, random_agent) for _ in range(random_episodes)
    )

    print(f"ToyCycle baselines over {env.episode_days} days")
    print(f"Fixed rotation: {fixed_minutes} minutes")
    print(
        f"Random selection: {random_minutes:.2f} minutes on average "
        f"({random_episodes} episodes)"
    )

if __name__ == "__main__":
    main()
