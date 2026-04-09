"""
Blackjack with Monte Carlo Control and TD(0)/SARSA
====================================================
State: (player_sum, dealer_showing_card, usable_ace)
  - player_sum: 12..21
  - dealer_showing_card: 1..10
  - usable_ace: True/False
Actions: 0 = hit, 1 = stick
"""

import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Tuple, List, Dict, Optional
from collections import defaultdict
import warnings
import os

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_random_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class BlackjackEnvironment:
    """
    Blackjack environment.

    State: (player_sum, dealer_up_card, usable_ace)
    Actions: 0 = hit, 1 = stick
    Rewards: win=+1, draw=0, loss=-1
    """

    def __init__(self, dealer_stick_threshold: int = 17):
        self.dealer_stick_threshold = dealer_stick_threshold

    def draw_card(self) -> int:
        """Draw a card; J/Q/K count as 10, Ace as 1 (handled separately)."""
        return min(np.random.randint(1, 14), 10)

    def hand_value(self, hand: List[int]) -> Tuple[int, bool]:
        """Return (hand_value, usable_ace) tuple."""
        total = sum(hand)
        usable_ace = False
        if 1 in hand and total + 10 <= 21:
            total += 10
            usable_ace = True
        return total, usable_ace


    def reset(self) -> Tuple[int, int, bool]:
        """
        Deal initial cards.  Keep drawing for the player until sum >= 12
        so the state space starts at 12 (no trivially forced hits below 12).
        Returns initial state (player_sum, dealer_up_card, usable_ace).
        """
        self.player = [self.draw_card(), self.draw_card()]
        self.dealer = [self.draw_card(), self.draw_card()]

        player_sum, player_usable_ace = self.hand_value(self.player)

        # Ensure player starts with a meaningful decision (sum >= 12)
        # It is always safe to hit below 12.
        while player_sum < 12:
            self.player.append(self.draw_card())
            player_sum, player_usable_ace = self.hand_value(self.player)

        return (
            player_sum,
            self.dealer[0],  # dealer's face-up card
            player_usable_ace,
        )

    def step(self, action: int) -> Tuple[Tuple, float, bool]:
        """
        Take action.
        Returns (next_state, reward, done).
        """
        if action == 0:  # hit
            self.player.append(self.draw_card())
            player_sum, player_usable_ace = self.hand_value(self.player)

            if player_sum > 21:  # player busts
                return (
                    (
                        player_sum,
                        self.dealer[0],
                        player_usable_ace,
                    ),
                    -1,
                    True,
                )

            return (
                (
                    player_sum,
                    self.dealer[0],
                    player_usable_ace,
                ),
                0,
                False,
            )

        else:  # stick — dealer plays out
            while self.hand_value(self.dealer)[0] < self.dealer_stick_threshold:
                self.dealer.append(self.draw_card())

            player_score, player_usable_ace = self.hand_value(self.player)
            dealer_score, dealer_usable_ace = self.hand_value(self.dealer)

            if dealer_score > 21 or player_score > dealer_score:
                reward = 1
            elif player_score < dealer_score:
                reward = -1
            else:
                reward = 0

            return (
                (player_score, self.dealer[0], player_usable_ace),
                reward,
                True,
            )


# ---------------------------------------------------------------------------
# Policy helpers
# ---------------------------------------------------------------------------


def epsilon_greedy_action(Q: Dict, state: Tuple, epsilon: float) -> int:
    """Select action using epsilon-greedy policy over Q[state]."""
    if np.random.random() < epsilon:
        return np.random.randint(2)        # random: 0 or 1
    q_vals = Q[state]
    return int(np.argmax(q_vals))


def greedy_action(Q: Dict, state: Tuple) -> int:
    """Select the greedy action (epsilon=0)."""
    return int(np.argmax(Q[state]))


# ---------------------------------------------------------------------------
# Algorithm 1: Monte Carlo Control (on-policy, first-visit, epsilon-greedy)
# ---------------------------------------------------------------------------


def monte_carlo_control(
    env: BlackjackEnvironment,
    num_episodes: int = 500000,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    gamma: float = 1.0,
) -> Tuple[Dict, List[float]]:
    """
    On-policy first-visit Monte Carlo control.

    Returns:
        Q: action-value dictionary  Q[(state)] -> [q_hit, q_stick]
        episode_rewards: list of reward per episode (for learning curves)
    """
    # Q[(player_sum, dealer_card, usable_ace)] = [q_hit, q_stick]
    Q = defaultdict(lambda: np.zeros(2))

    episode_rewards = []

    for ep in range(num_episodes):
        # --- generate an episode ---
        state = env.reset()
        trajectory = []  # list of (state, action, reward)

        done = False
        while not done:
            action = epsilon_greedy_action(Q, state, epsilon)
            next_state, reward, done = env.step(action)
            trajectory.append((state, action, reward))
            state = next_state

        # --- first-visit MC update ---
        G = 0.0
        visited = set()
        for s, a, r in reversed(trajectory):
            G = gamma * G + r
            if (s, a) not in visited:
                visited.add((s, a))
                Q[s][a] += alpha * (G - Q[s][a])

        # Record total reward for this episode
        ep_reward = sum(r for _, _, r in trajectory)
        episode_rewards.append(ep_reward)

        # Log progress every 100k episodes
        if (ep + 1) % 100000 == 0:
            avg = np.mean(episode_rewards[max(0, ep-9999):ep+1])
            print(f'  MC Episode {ep+1:>7}/{num_episodes} | Avg reward (last 10k): {avg:+.4f}')



    return dict(Q), episode_rewards





# ---------------------------------------------------------------------------
# Algorithm 2: TD(0) Control — SARSA
# ---------------------------------------------------------------------------


def sarsa_control(
    env: BlackjackEnvironment,
    num_episodes: int = 500000,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    gamma: float = 1.0,
) -> Tuple[Dict, List[float]]:
    """
    On-policy TD(0) control (SARSA).

    Returns:
        Q: action-value dictionary
        episode_rewards: list of reward per episode (for learning curves)
    """
    Q = defaultdict(lambda: np.zeros(2))
    episode_rewards = []

    for ep in range(num_episodes):
        state = env.reset()
        action = epsilon_greedy_action(Q, state, epsilon)

        ep_reward = 0.0
        done = False
        while not done:
            next_state, reward, done = env.step(action)
            ep_reward += reward

            if done:
                # Terminal: no next action needed
                Q[state][action] += alpha * (reward - Q[state][action])
            else:
                next_action = epsilon_greedy_action(Q, next_state, epsilon)
                # SARSA update: Q(s,a) <- Q(s,a) + alpha*(r + gamma*Q(s',a') - Q(s,a))
                Q[state][action] += alpha * (
                    reward + gamma * Q[next_state][next_action] - Q[state][action]
                )
                state = next_state
                action = next_action

        episode_rewards.append(ep_reward)

        # Log progress every 100k episodes
        if (ep + 1) % 100000 == 0:
            avg = np.mean(episode_rewards[max(0, ep-9999):ep+1])
            print(f'  SARSA Episode {ep+1:>7}/{num_episodes} | Avg reward (last 10k): {avg:+.4f}')

    return dict(Q), episode_rewards


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_policy(
    env: BlackjackEnvironment,
    Q: Optional[Dict],
    num_episodes: int = 10_000,
    random_policy: bool = False,
) -> Tuple[float, float]:
    """
    Evaluate a learned Q policy (greedy, epsilon=0) or a random policy.

    Returns:
        total_reward, avg_reward_per_episode
    """
    total_reward = 0.0

    for _ in range(num_episodes):
        state = env.reset()
        done = False
        while not done:
            if random_policy or Q is None:
                if Q is not None:
                    print("Warning: Q provided but random_policy=True, ignoring Q and acting randomly.")
                action = np.random.randint(2)
            else:
                # Greedy: use Q if state known, else default to stick
                if state in Q:
                    action = greedy_action(Q, state)
                else:
                    # Actually, we should never see an unseen state during evaluation if the training was comprehensive.
                    print(f"Oh no, state {state} not in Q, defaulting to stick")
                    action = 1  # default: stick on unseen states
            state, reward, done = env.step(action)
        total_reward += reward

    avg_reward = total_reward / num_episodes
    return total_reward, avg_reward

# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def smooth(rewards: List[float], window: int = 100) -> np.ndarray:
    """Smooth a reward sequence using a sliding window average."""
    smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
    return smoothed


def plot_learning_curves(
    mc_rewards: List[float],
    td_rewards: List[float],
    dealer_threshold: int,
    window: int = 100,
    save_path: Optional[str] = None,
):
    """Plot smoothed learning curves for MC and SARSA on the same axes."""
    mc_smooth = smooth(mc_rewards, window)
    td_smooth = smooth(td_rewards, window)

    fig, ax = plt.subplots(figsize=(10, 5))
    episodes = np.arange(window - 1, len(mc_rewards))
    ax.plot(episodes, mc_smooth, label="Monte Carlo", alpha=0.9, color="blue")
    ax.plot(episodes, td_smooth, label="TD(0)/SARSA", alpha=0.9, color="orange")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, label="Zero baseline")
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Avg Reward (window={window})")
    ax.set_title(f"Learning Curves — Dealer sticks at ≥ {dealer_threshold}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"  Saved: {save_path}")
    plt.close()

def plot_learning_curves_sommother(
    mc_rewards: List[float],
    td_rewards: List[float],
    dealer_threshold: int,
    window_small: int = 100,
    window_large: int = 5000,
    save_path: Optional[str] = None,
):
    """Plot two versions of smoothed learning curves for MC and SARSA."""
    mc_smooth_small = smooth(mc_rewards, window_small)
    td_smooth_small = smooth(td_rewards, window_small)
    mc_smooth_large = smooth(mc_rewards, window_large)
    td_smooth_large = smooth(td_rewards, window_large)

    fig, ax = plt.subplots(figsize=(10, 5))

    # Light small-ep window lines
    ax.plot(
        np.arange(window_small - 1, len(mc_rewards)),
        mc_smooth_small,
        label=f"MC (window={window_small})",
        color="blue",
        alpha=0.3,
    )
    ax.plot(
        np.arange(window_small - 1, len(td_rewards)),
        td_smooth_small,
        label=f"SARSA (window={window_small})",
        color="orange",
        alpha=0.3,
    )
    # Bold large-ep window lines
    ax.plot(
        np.arange(window_large - 1, len(mc_rewards)),
        mc_smooth_large,
        label=f"MC (window={window_large})",
        color = "blue",
        alpha=0.9,
    )
    ax.plot(
        np.arange(window_large - 1, len(td_rewards)),
        td_smooth_large,
        label=f"SARSA (window={window_large})",
        color = "orange",
        alpha=0.9,
    )
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, label="Zero baseline")
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Avg Reward")
    ax.set_title(f"Learning Curves — Dealer sticks at ≥ {dealer_threshold}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"  Saved: {save_path}")
    plt.close()


def plot_policy(
    Q: Dict,
    title: str,
    save_path: Optional[str] = None,
):
    """
    Visualise the greedy policy as a heatmap:
      rows = player sum (12-21), cols = dealer up card (1-10)
      Two grids: without usable ace / with usable ace
      Cell value: 0=hit, 1=stick
    """
    player_sums = list(range(12, 22))  # 12..21
    dealer_cards = list(range(1, 11))  # 1(Ace)..10

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax_idx, usable in enumerate([False, True]):
        grid = np.zeros((len(player_sums), len(dealer_cards)))
        for i, ps in enumerate(player_sums):
            for j, dc in enumerate(dealer_cards):
                state = (ps, dc, usable)
                if state in Q:
                    grid[i, j] = greedy_action(Q, state)
                else:
                    grid[i, j] = 1  # default stick

        ax = axes[ax_idx]
        im = ax.imshow(
            grid, cmap="RdYlGn", vmin=0, vmax=1, origin="lower", aspect="auto"
        )
        ax.set_xticks(range(len(dealer_cards)))
        ax.set_xticklabels(["A"] + list(range(2, 11)))
        ax.set_yticks(range(len(player_sums)))
        ax.set_yticklabels(player_sums)
        ax.set_xlabel("Dealer up card")
        ax.set_ylabel("Player sum")
        ace_label = "With usable ace" if usable else "No usable ace"
        ax.set_title(f"{ace_label}")

        # Annotate cells
        for i in range(len(player_sums)):
            for j in range(len(dealer_cards)):
                val = "S" if grid[i, j] == 1 else "H"
                ax.text(
                    j,
                    i,
                    val,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black",
                    fontweight="bold",
                )

    hit_patch = mpatches.Patch(color="red", label="Hit (H)")
    stick_patch = mpatches.Patch(color="green", label="Stick (S)")
    fig.legend(
        handles=[hit_patch, stick_patch],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout(rect=(0, 0.04, 1, 1))

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved: {save_path}")
    plt.close()

def describe_policy(Q: Dict, name: str):
    """
    Print a textual description of the learned policy.
    Identifies the threshold player_sum at which the policy switches
    from Hit to Stick for each dealer card.
    """
    print(f'\n{"="*60}')
    print(f'Policy Description: {name}')
    print(f'{"="*60}')
    
    dealer_labels = ['A'] + [str(i) for i in range(2, 11)] # 1..10 with Ace as 'A'
    
    for ace_idx, ace_label in enumerate(['No Usable Ace', 'Usable Ace']):
        print(f'\n  --- {ace_label} ---')
        for dealer_card in range(1,11):  # dealer showing 1..10 (1 is Ace)
            stick_sums = []
            hit_sums = []
            for player_sum in range(12, 22):  # player sum 12..21
                temp_state = (player_sum, dealer_card, bool(ace_idx))
                action = np.argmax(Q[temp_state])
                if action == 1:  # Stick
                    stick_sums.append(player_sum)
                else:            # Hit
                    hit_sums.append(player_sum)
            
            dealer_card = dealer_labels[dealer_card - 1]
            if stick_sums:
                threshold = min(stick_sums)
                print(f'    Dealer shows {dealer_card:>2}: Stick at {threshold}+ '
                      f'(Hit: {hit_sums if hit_sums else "never"})')
            else:
                print(f'    Dealer shows {dealer_card:>2}: Always Hit')
# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------


def main():
    set_random_seed(42)

    DEALER_THRESHOLDS = [15, 17, 19]
    NUM_TRAIN_EPISODES = 500_000
    NUM_EVAL_EPISODES = 10_000
    ALPHA = 0.1
    EPSILON = 0.1

    # Store results for the table
    results = []  # list of dicts

    # Store learning curves for plotting
    all_mc_rewards = {}
    all_td_rewards = {}

    # Store learned Q tables for policy plots
    all_mc_Q = {}
    all_td_Q = {}

    for threshold in DEALER_THRESHOLDS:
        print(f"\n{'=' * 60}")
        print(f"Dealer sticks at >= {threshold}")
        print(f"{'=' * 60}")

        env = BlackjackEnvironment(dealer_stick_threshold=threshold)

        # --- Train MC ---
        print(f"  Training Monte Carlo ({NUM_TRAIN_EPISODES:,} episodes)...")
        set_random_seed(42)
        mc_Q, mc_rewards = monte_carlo_control(
            env, num_episodes=NUM_TRAIN_EPISODES, alpha= ALPHA, epsilon=EPSILON
        )

        print(f"  Training Monte Carlo new ({NUM_TRAIN_EPISODES:,} episodes)...")

        # --- Train SARSA ---
        print(f"  Training SARSA/TD(0) ({NUM_TRAIN_EPISODES:,} episodes)...")
        set_random_seed(42)
        td_Q, td_rewards = sarsa_control(
            env, num_episodes=NUM_TRAIN_EPISODES, alpha=ALPHA, epsilon=EPSILON
        )

        all_mc_rewards[threshold] = mc_rewards
        all_td_rewards[threshold] = td_rewards
        all_mc_Q[threshold] = mc_Q
        all_td_Q[threshold] = td_Q

        # --- Evaluate ---
        print(f"  Evaluating ({NUM_EVAL_EPISODES:,} episodes each)...")

        set_random_seed(0)
        mc_total, mc_avg = evaluate_policy(env, mc_Q, NUM_EVAL_EPISODES)

        set_random_seed(1)
        td_total, td_avg = evaluate_policy(env, td_Q, NUM_EVAL_EPISODES)

        set_random_seed(2)
        rnd_total, rnd_avg = evaluate_policy(
            env, None, NUM_EVAL_EPISODES, random_policy=True
        )

        print(f"    MC     — total: {mc_total:+.0f},  avg: {mc_avg:+.4f}")
        print(f"    SARSA  — total: {td_total:+.0f},  avg: {td_avg:+.4f}")
        print(f"    Random — total: {rnd_total:+.0f},  avg: {rnd_avg:+.4f}")

        for algo, tot, avg in [
            ("MC", mc_total, mc_avg),
            ("TD(0)", td_total, td_avg),
            ("Random", rnd_total, rnd_avg),
        ]:
            better = "Yes" if avg > rnd_avg else ("—" if algo == "Random" else "No")
            results.append(
                {
                    "dealer": threshold,
                    "algo": algo,
                    "total": tot,
                    "avg": avg,
                    "better_than_random": better,
                }
            )

    # --- Print results table ---
    print("\n" + "=" * 75)
    print("RESULTS TABLE")
    print("=" * 75)
    print(
        f"{'Dealer Policy':<15} {'Algorithm':<10} {'Total Reward':>13} {'Avg Reward':>12} {'Better than Random?'}"
    )
    print("-" * 75)
    for r in results:
        dealer_label = f"Stick >= {r['dealer']}"
        print(
            f"{dealer_label:<15} {r['algo']:<10} {r['total']:>+13.0f} {r['avg']:>+12.4f} {r['better_than_random']}"
        )
    print("=" * 75)

    # --- Learning curve plots ---
    print("\nGenerating learning curve plots...")
    for threshold in DEALER_THRESHOLDS:
        save_path = f"learning_curves_dealer_{threshold}.png"
        plot_learning_curves(
            all_mc_rewards[threshold],
            all_td_rewards[threshold],
            dealer_threshold=threshold,
            window=100,
            save_path=save_path,
        )
        plot_learning_curves_sommother(
            all_mc_rewards[threshold],
            all_td_rewards[threshold],
            dealer_threshold=threshold,
            window_small=100,
            window_large=5000,
            save_path=f"learning_curves_smoothed_dealer_{threshold}.png",
        )

    # --- Policy plots ---
    print("\nGenerating policy plots...")
    for threshold in DEALER_THRESHOLDS:
        for algo_name, Q in [
            ("MC", all_mc_Q[threshold]),
            ("SARSA", all_td_Q[threshold]),
        ]:
            save_path = f"policy_{algo_name.lower()}_dealer_{threshold}.png"
            plot_policy(
                Q,
                title=f"{algo_name} Policy — Dealer sticks at >= {threshold}",
                save_path=save_path,
            )
            describe_policy(Q, name=f"{algo_name} Policy — Dealer sticks at >= {threshold}")

    # --- Return structured results for report ---
    return results, all_mc_Q, all_td_Q, all_mc_rewards, all_td_rewards


if __name__ == "__main__":
    from contextlib import redirect_stdout
    with open("experiment_log.txt", "w") as f:
        with redirect_stdout(f):
            main()
    #results, mc_Q_all, td_Q_all, mc_rewards_all, td_rewards_all = main()
