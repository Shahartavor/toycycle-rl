"""Run the ToyCycle baselines and tabular Q-learning agent."""

from argparse import ArgumentParser
from statistics import mean

from baseline_agents import FixedRotationAgent, RandomAgent
from planner import compute_fully_informed_optimum
from q_learning_agent import QLearningConfig, train_q_learning
from toy_env import TOYS, ToyRotationEnv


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
    parser.add_argument(
        "--q-episodes",
        type=int,
        default=1000,
        help="Training episodes per seed for Tabular Q-learning (default: %(default)s)",
    )
    parser.add_argument(
        "--q-seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Independent training seeds for Tabular Q-learning (default: 0 1 2 3 4)",
    )
    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help="Run only FixedRotationAgent and RandomAgent without Q-learning.",
    )
    args = parser.parse_args(argv)
    if args.episode_days < 1:
        parser.error("--episode-days must be at least 1")
    if args.q_episodes < 1:
        parser.error("--q-episodes must be at least 1")

    env = ToyRotationEnv(episode_days=args.episode_days)
    fixed_agent = FixedRotationAgent(env)
    random_agent = RandomAgent(env, seed=42)
    random_episodes = 100

    fixed_minutes = run_episode(env, fixed_agent)
    random_minutes = mean(
        run_episode(env, random_agent) for _ in range(random_episodes)
    )

    print(f"ToyCycle results over {env.episode_days} days")
    print(f"Fixed rotation: {fixed_minutes} minutes")
    print(
        f"Random selection: {random_minutes:.2f} minutes on average "
        f"({random_episodes} episodes)"
    )

    if not args.baselines_only:
        q_scores = []
        for seed in args.q_seeds:
            cfg = QLearningConfig(episodes=args.q_episodes, seed=seed)
            train_result = train_q_learning(
                lambda: ToyRotationEnv(episode_days=args.episode_days),
                config=cfg,
            )
            greedy_agent = train_result.agent.as_greedy_policy(tie_break_seed=42)
            q_scores.append(run_episode(env, greedy_agent))

        print(
            f"Tabular Q-learning ({args.q_episodes} training episodes, "
            f"epsilon=0 eval across {len(q_scores)} seeds): "
            f"{mean(q_scores):.2f} minutes on average "
            f"(min={min(q_scores)}, max={max(q_scores)})"
        )

    opt = compute_fully_informed_optimum(TOYS, env.episode_days)
    print(
        f"Reference only — {opt['label']} (fully informed): "
        f"{opt['minutes']:g} minutes"
    )


if __name__ == "__main__":
    main()
