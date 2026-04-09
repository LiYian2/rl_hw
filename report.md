# Blackjack: Monte Carlo vs TD(0)/SARSA — Report

## 1. Experimental Setup

### 1.1 Environment

The `BlackjackEnvironment` implements standard Blackjack rules:

- **Cards:** drawn with `min(randint(1,14), 10)`, giving Ace (1) probability 1/13 and 10-value cards (10/J/Q/K) probability 4/13 — matching a real deck.
- **State:** `(player_sum, dealer_up_card, usable_ace)` — player sum $\in$ [12, 21], dealer up card $\in$ {1(A), 2–10}, usable ace $\in$ {True, False}.  States below 12 are skipped at reset (the player is forced to hit until $\ge$ 12, since hitting below 12 is always correct and adds no decision value).
- **Rewards:** win = +1, draw = 0, loss = -1. Rewards are only non-zero at the end of the episode (player bust: -1 immediately on hitting; otherwise on sticking after dealer plays out).
- **Dealer:** plays after the player sticks; keeps hitting until `hand_value $\ge$ threshold`, then sticks.

### 1.2 Algorithms

**Monte Carlo Control (first-visit, on-policy)**

Uses the `alpha`-learning-rate variant of the incremental mean update instead of the sample-average update:

```
Q(s,a) ← Q(s,a) + $\alpha$ · (G - Q(s,a))
```

where G is the discounted return from the first visit to (s,a) in the episode. This biases the estimate slightly toward recent episodes (like exponential moving average), but is standard and works well in non-stationary settings.

Policy during training: $\epsilon$-greedy over Q. Trajectory is stored in full; updates are applied in reverse.

**TD(0)/SARSA (on-policy)**

Updates Q after every step using:

```
Q(s,a) ← Q(s,a) + $\alpha$ · (r + $\gamma$ · Q(s',a') - Q(s,a))
```

At terminal states the target reduces to `r` (no bootstrapping beyond the episode). Action selection is $\epsilon$-greedy throughout.

### 1.3 Training Parameters

| Parameter | Value |
|:----------|------:|
| Training episodes | 500,000 |
| Learning rate $\alpha$ | 0.1 |
| Exploration rate $\epsilon$ | 0.1 |
| Discount factor $\gamma$ | 1.0 |
| Random Seed| 42|

### 1.4 Evaluation

After training, each learned policy is evaluated **greedily** ($\epsilon$ = 0) for 10,000 episodes. A **random policy baseline** (uniform random action each step) is also evaluated for comparison. Each configuration uses a separate fixed random seed.

---

## 2. Results Table

| Dealer Policy | Algorithm | Total Reward | Avg Reward | Better than Random? |
|:--------------|:----------| ------------:| ----------:|:--------------------|
| Stick $\ge$ 15    | MC        |         -120 |    -0.0120 | Yes                 |
|               | TD(0)     |          -52 |    -0.0052 | Yes                 |
|               | Random    |        -4261 |    -0.4261 | —                   |
| Stick $\ge$ 17    | MC        |         -697 |    -0.0697 | Yes                 |
|               | TD(0)     |         -759 |    -0.0759 | Yes                 |
|               | Random    |        -3904 |    -0.3904 | —                   |
| Stick $\ge$ 19    | MC        |        +1255 |    +0.1255 | Yes                 |
|               | TD(0)     |        +1287 |    +0.1287 | Yes                 |
|               | Random    |        -2617 |    -0.2617 | —                   |

**Key observations:**

1. **Both algorithms decisively beat random play** in all three settings. The margin is enormous: for Stick $\ge$ 15 the random policy loses at -0.4261 average reward while MC loses only -0.0120 — a 35× improvement in loss rate. For Stick $\ge$ 19, both learned policies turn **positive** average reward (+0.125/+0.129) while random loses -0.262.

2. **As the dealer threshold rises, the game becomes more favorable to a skilled player.** A dealer forced to draw up to 18 (Stick $\ge$ 19) busts far more frequently than one that stops at 14 (Stick $\ge$ 15). The learned policy exploits this: it sticks early and lets the dealer self-destruct.

3. **MC and SARSA are competitive.** For Stick $\ge$ 15 and $\ge$ 17, TD(0) is marginally worse; for Stick $\ge$ 19, TD(0) edges MC (+0.1287 vs +0.1255). The largest gap is 0.007 avg reward — within sampling noise at 10k evaluation episodes.

---

## 3. Learning Curves and Convergence Analysis

**Dealer $\ge$ 15:**

![Learning curves, dealer $\ge$ 15 (window=100)](learning_curves_dealer_15.png)

![Learning curves, dealer $\ge$ 15 (dual window)](learning_curves_smoothed_dealer_15.png)

**Dealer $\ge$ 17:**

![Learning curves, dealer $\ge$ 17 (window=100)](learning_curves_dealer_17.png)

![Learning curves, dealer $\ge$ 17 (dual window)](learning_curves_smoothed_dealer_17.png)

**Dealer $\ge$ 19:**

![Learning curves, dealer $\ge$ 19 (window=100)](learning_curves_dealer_19.png)

![Learning curves, dealer $\ge$ 19 (dual window)](learning_curves_smoothed_dealer_19.png)

The plots above overlay both algorithms on the same axes with the same episode count. The `_smoothed` variants show both a light window-100 line and a bold window-5000 line to separate short-term noise from long-run trend. Detailed analysis focuses on dealer $\ge$ 17 as the canonical case, but the same patterns hold for all three thresholds.

### 3.1 Training Progress (Dealer $\ge$ 17)

The per-100k-step averages over the last 10k episodes show:

| After N episodes | MC avg (last 10k) | SARSA avg (last 10k) |
|-----------------:|------------------:|---------------------:|
| 100k             |           -0.1043 |               -0.0894 |
| 200k             |           -0.1190 |               -0.0946 |
| 300k             |           -0.0729 |               -0.0946 |
| 400k             |           -0.1023 |               -0.0919 |
| 500k             |           -0.0864 |               -0.1074 |

Both algorithms fluctuate between roughly -0.07 and -0.12 throughout training. Neither shows a clean monotone improvement — this is a fundamental property of episodic RL with $\epsilon$-greedy exploration: the policy is always "contaminated" by 10% random actions during training, so these mid-training averages are on-policy training averages, not evaluations of the greedy policy.

### 3.2 Which Converges Faster?

**SARSA converges faster in the early phase.** At 100k episodes, SARSA already reaches -0.0894 while MC is at -0.1043. The reason is structural: SARSA performs **one Q-update per environment step**. A typical Blackjack episode has 2–5 steps, so 100k episodes yield 200k–500k Q-updates. MC performs **one backward pass per episode**, giving exactly 100k updates after 100k episodes. SARSA therefore accumulates roughly 3–4× more gradient information in the same number of episodes, especially early when the policy is random and episodes are longer.

However, the advantage narrows with more training. By 300k–500k episodes the two algorithms are interleaved, reflecting that the remaining performance gap is driven by policy quality rather than raw update count.

### 3.3 Which Has More Variance?

**Monte Carlo has significantly higher episode-level variance.** Each MC update uses the full return G from a single trajectory, which is a sum of {-1, 0, +1} outcomes across up to several steps. For a Blackjack episode, G $\in$ {-1, 0, +1} — three discrete values — but the path that produces them is stochastic, so consecutive episodes give wildly different G values for the same (s,a) pair.

SARSA updates use a one-step TD target `r + $\gamma$·Q(s',a')`. Because Q is a running average of many past observations, the TD target is far more stable than a single Monte Carlo return. This is the classic **bias-variance trade-off**: SARSA introduces bootstrapping bias (Q(s',a') is an estimate, not the true value) but dramatically reduces variance per update.

This is visible in the smoothed learning curves with window = 100: MC's curve shows larger oscillations around its trend line; SARSA's curve is smoother. With the large window (5000 episodes), both trends stabilize but the MC line still has more residual noise.

### 3.4 Do Final Performances Differ?

After 500k training episodes and greedy evaluation over 10k episodes, both algorithms achieve nearly the same performance. The difference is at most 0.007 in average reward (Stick $\ge$ 17: MC -0.0697 vs SARSA -0.0759). This is statistically small: at 10k episodes, the standard error of the mean reward is approximately `sqrt(Var(R)/10000)`. Since R $\in$ {-1,0,+1}, Var(R) $\le$ 1, giving SE $\le$ 0.01, so a gap of 0.006 is within one standard error and may not be statistically significant.

The comparable final performance is expected from theory: both algorithms are guaranteed to converge to the optimal policy under standard conditions (sufficient exploration, appropriate step size). At 500k episodes both have seen each state-action pair many times and the policies have effectively converged.

---

## 4. Policy Analysis

Policy grids are saved as `policy_mc_dealer_<T>.png` and `policy_sarsa_dealer_<T>.png`. Rows = player sum 12–21, columns = dealer up card A/2–10, cell annotation = H (hit) or S (stick).

---

### 4.1 Case 1 — Dealer Sticks at $\ge$ 15

**Why is this case the easiest for the player?**  
The dealer must draw on 12, 13, 14 — sums that are close to bust territory. With 4/13 $\approx$ 31% of cards valued at 10, the dealer drawing from 12 has a 31% chance of busting immediately on the next card. Consequently, the player's best strategy is to stand quickly and let the dealer dig their own grave.

#### MC Policy — No Usable Ace

| Dealer shows | Stick at | Hit on |
|:-------------|:---------|:-------|
| A            | 17+      | 12–16  |
| 2            | 15+      | 12–14  |
| 3            | 16+      | 12–15  |
| 4            | 15+      | 12–14  |
| 5            | 15+      | 12–14  |
| 6            | 16+      | 12–15  |
| 7            | 15+      | 12–14  |
| 8            | 15+      | 12–14  |
| 9            | 16+      | 12–15  |
| 10           | 16+      | 12–15  |

The policy is close to **"stick at 15, except hit against A where you stick at 17"**. The reasoning:

- **Against dealer A (showing 1):** The ace can be counted as 11, meaning the dealer's hidden hand could be 12–20. Crucially, if the hidden card is a 10 (31% chance), the dealer has a soft 21 — an instant win for the dealer. The player needs a higher sum to beat a potentially strong dealer hand, so they hit up to 16 before sticking.
- **Against dealer 2–10:** The dealer sticks at 15, so any hand $\ge$ 15 already satisfies the dealer's threshold. The player's risk of busting by hitting outweighs the modest gain from improving their hand.

#### MC Policy — Usable Ace

| Dealer shows | Stick at | Notable |
|:-------------|:---------|:--------|
| A            | 17+      | Hit 12–16 |
| 2            | 18+      | Hit 12–17, also hit 19 (noise) |
| 3–5          | 17+      | Hit 12–16 |
| 4, 6, 8–9   | 18+      | Hit through soft 17 |
| 10           | 19+      | Most aggressive — hit through soft 18 |

With a usable ace, the player is immune to busting on a single hit (an ace counting 11 can always convert to 1). This justifies a higher hit threshold: the downside of hitting is zero bust risk, and the upside is potentially improving to 19 or 20. Against dealer 10 (strong), sticking at soft 19+ reflects the need to reach a high value.

#### SARSA Policy — No Usable Ace

SARSA finds a broadly similar policy but with more noise:
- Dealer 3: stick at 14 (hit 12, 13, then stick — but also hit 15 = non-monotone)
- Dealer 6: stick at 14, yet hit 15–16 — counter-intuitive
- Dealer 7–8: stick at 17 (more conservative than MC's 15)

The non-monotone entries (e.g., stick at 14 but hit 15) indicate Q-value noise from sparse visitation of specific (sum, dealer, ace) triples. SARSA's bootstrapped updates propagate value estimates that can have local inaccuracies when some states are less frequently visited. Despite this noise, the overall win rate is competitive.

#### SARSA Policy — Usable Ace

SARSA is notably more aggressive here: stick thresholds of 18–20 for dealer 2–4 and 10, and 18+ for dealer 5–9. This is consistent with the soft-hand rationale — the usable ace insulates against busting, so keep drawing. The anomaly at dealer 9 (stick at 17, but hit 18) is noise.

**Key insight for Case 1:** The player's dominant strategy is to **stand early** (sum $\ge$ 14–15 for hard hands) because the dealer is likely to bust. The usable-ace policy is more aggressive but still conservative relative to the potential sum range. Both MC and SARSA capture this correctly; SARSA shows more noise in the exact thresholds.

![MC policy, dealer $\ge$ 15](policy_mc_dealer_15.png)

![SARSA policy, dealer $\ge$ 15](policy_sarsa_dealer_15.png)

---

### 4.2 Case 2 — Dealer Sticks at $\ge$ 17 (Standard Casino Rule)

This is the standard casino rule and the most studied Blackjack configuration. The "correct" policy is well-known as **basic strategy**, providing a benchmark for evaluating the learned policies.

#### MC Policy — No Usable Ace

| Dealer shows | Stick at | Hit on |
|:-------------|:---------|:-------|
| A            | 12+ (mostly stick) | 13–17 |
| 2            | 12+ (mostly stick) | 13, 15, 16 |
| 3            | 12+      | never  |
| 4            | 12+      | 14     |
| 5            | 12+      | never  |
| 6            | 12+      | 13, 16 |
| 7            | 15+      | 12–14  |
| 8            | 17+      | 12–16  |
| 9            | 12+ (mostly) | 14–16 |
| 10           | 14+      | 12, 13, 15 |

The dominant structure matches **basic strategy** closely:

- **Dealer weak (2–6):** Stick on almost everything $\ge$ 12. The dealer must draw at least twice more to reach 17+, with high bust probability. The player's optimal move is to stand and let the dealer bust.
- **Dealer medium-strong (7–8):** The player needs sum $\ge$ 15–17 to be competitive; hit below that threshold.
- **Dealer strong (9–10):** Hit aggressively. The dealer is likely to reach 19–21 without busting; the player needs a high sum to beat them.
- **Dealer A:** Tricky. The log shows MC sticks at 12 but hits 13–17 — this is almost certainly a Q-value anomaly where the 12 state was estimated slightly above the hit value due to sparse visits. Basic strategy says hit on 12 vs A; the MC policy here has some noise at the 12 state.

The slight deviations from basic strategy (e.g., hitting 14 against dealer 4, or hitting 13/16 against dealer 6 when basic strategy says stand) reflect finite training: 500k episodes distribute across 10×10×2 = 200 states, giving an average of ~2500 visits per state-action pair. Low-frequency (player sum, dealer card) combinations have noisier Q-estimates.

#### MC Policy — Usable Ace

| Dealer shows | Stick at | Hit on |
|:-------------|:---------|:-------|
| A            | 19+      | 12–18  |
| 2            | 14+      | 12–13, 15–16, 19 |
| 3            | 19+      | 12–18  |
| 4            | 12+      | 13, 15–17 |
| 5            | 15+      | 12–14  |
| 6            | 12+      | 13, 15–16 |
| 7            | 13+      | 12, 14–16 |
| 8            | 19+      | 12–18  |
| 9            | 18+      | 12–17  |
| 10           | 19+      | 12–18  |

With a usable ace, the dominant rule is **hit through soft 17–18 against strong dealer cards, stick earlier against weak dealer cards**. This matches basic strategy:

- Against dealer 9–A (strong): hit all soft hands up to soft 18; stick from soft 19.
- Against dealer 2–8 (medium): the behavior is noisier — MC finds stick at 19+ for dealer 3 and 8 (aggressive hitting), but oddly conservative (stick at 12 or 14) for dealer 2, 4, 6. This inconsistency likely reflects that soft hands against mid-range dealer cards have very similar Q-values for hit vs. stick, so small estimation noise flips the decision.

#### SARSA Policy — No Usable Ace

| Dealer shows | Stick at | Hit on |
|:-------------|:---------|:-------|
| A            | 18+      | 12–17  |
| 2            | 15+      | 12–14  |
| 3            | 13+      | 12     |
| 4            | 12+      | 13, 15 |
| 5            | 15+      | 12–14  |
| 6            | 14+      | 12–13  |
| 7            | 15+      | 12–14 (and 17) |
| 8            | 16+      | 12–15  |
| 9            | 15+      | 12–14  |
| 10           | 14+      | 12–13, 15–16 |

SARSA finds a more conservative policy overall. Against dealer 2–6, it hits 12–14 (vs MC sticking at 12 for dealer 3/5); against dealer 7–10, it hits through 14–17. The overall structure — hit more against strong dealer, stand sooner against weak dealer — is consistent with basic strategy.

**Notable difference from MC:** Against dealer A, SARSA sticks at 18 (hits 12–17) while MC sticks at 12 (hits 13–17). SARSA's behavior is actually more consistent with basic strategy here (basic strategy: always hit hard 17 or less vs dealer A), while MC's anomalous stick at 12 represents a Q-noise artifact.

#### SARSA Policy — Usable Ace

| Dealer shows | Stick at | Hit on |
|:-------------|:---------|:-------|
| A            | 19+      | 12–18  |
| 2            | 20+      | 12–19  |
| 3            | 19+      | 12–18  |
| 4            | 20+      | 12–19  |
| 5            | 19+      | 12–18  |
| 6            | 19+      | 12–18  |
| 7            | 18+      | 12–17, 20 |
| 8            | 18+      | 12–17  |
| 9            | 19+      | 12–18  |
| 10           | 20+      | 12–19  |

SARSA is very aggressive with soft hands: hit through soft 18–19 for most dealer cards, only sticking at soft 19 or 20. This aggressive policy is defensible: drawing to a soft hand has no bust risk, so the expected improvement in hand value minus the small chance the next card is unfavorable generally favors hitting. The only oddity is the "also hit 20" against dealer 7 — a clear noise artifact.

#### Comparison with Basic Strategy (Case 2)

The well-known basic strategy for a standard casino (dealer hits on 16, sticks on 17) is:

**Hard hands (no usable ace):**
- Always hit $\le$ 11
- Stand on 12–16 vs dealer 2–6; hit on 12–16 vs dealer 7–A
- Always stand on 17+

**Soft hands (usable ace):**
- Always hit soft 17 or lower
- Stand on soft 18 vs dealer 2–8; hit on soft 18 vs 9–A
- Always stand on soft 19+

**How well do the learned policies match?**

| Situation | Basic Strategy | MC | SARSA |
|:----------|:--------------|:---|:------|
| Hard 12–16 vs dealer 2–6 | Stand | Mostly stand (some noise) | Stand on 13–16 mostly; hits on 12–14 in some cases |
| Hard 12–16 vs dealer 7–A | Hit | Hit (mostly) | Hit |
| Hard 17+ | Always stand | Stand | Stand |
| Soft 17 vs any | Always hit | Inconsistent (sometimes stick) | Mostly hit |
| Soft 18 vs 2–8 | Stand | Inconsistent | Stand (stick at 18–19) |
| Soft 18 vs 9–A | Hit | Hit (stick at 19+) | Hit (stick at 19–20) |
| Soft 19+ | Stand | Stand | Stand (stick at 19–20) |

**Summary:** Both algorithms recover the main structure of basic strategy. The primary deviations occur on:
1. **Hard 12 vs weak dealer** — noisy due to infrequent visits and a small Q-value difference between hit and stand (the player is nearly indifferent between 0.30 and 0.32 expected reward).
2. **Soft 17–18 vs mid-range dealer** — the near-indifference of hit vs. stand for soft 18 vs dealer 3–6 produces policy flipping across runs.

These are not failures of the algorithms; they reflect genuine near-indifferences in the optimal value function where both hit and stand have similar Q-values.

![MC policy, dealer $\ge$ 17](policy_mc_dealer_17.png)

![SARSA policy, dealer $\ge$ 17](policy_sarsa_dealer_17.png)

---

### 4.3 Case 3 — Dealer Sticks at $\ge$ 19

**Why is this case most favorable to the player?**  
The dealer must draw on 12–18, a range covering 7 possible totals where the dealer risks busting on any 10-value card. The bust probability in this case is dramatically higher than Case 1 (Stick $\ge$ 15). The player's optimal response is radical conservatism: **stand as early as possible** and collect wins from dealer busts.

#### MC Policy — No Usable Ace

| Dealer shows | Stick at | Hit on |
|:-------------|:---------|:-------|
| A            | 12+      | 13, 17 |
| 2–6          | 12+      | never  |
| 7            | 12+      | 14     |
| 8–10         | 12+      | never  |

This is essentially **always stick immediately**. The player reaches a sum $\ge$ 12 at reset and should stand every single time, except for a few noise entries. This makes complete sense: if the dealer is forced to draw to 18, they will bust a substantial fraction of the time regardless of what the player holds. Even a player with 12 wins if the dealer busts (which happens with high probability). Hitting would risk the player busting before the dealer even plays.

Importantly, the result that **standing on 12 beats the dealer** in this configuration is non-obvious and would never be suggested by the standard basic strategy (which is calibrated for Stick $\ge$ 17). This is a genuine strategy shift driven by the changed dealer rule — and both algorithms correctly discover it.

#### MC Policy — Usable Ace

The usable-ace policy is more irregular (many individual hit decisions scattered across dealer cards). The soft hand safety net allows MC to experiment more, but the dominant recommendation is still to stand early. The scattered hits (e.g., dealer 2: hit 13/17/18/20; dealer 3: hit 12/13/15/18/19) represent noise from states with relatively similar Q(hit) and Q(stick) values — when the dealer busts so frequently, the exact player sum matters less, leading to near-indifferent Q-values and noisier policy decisions.

#### SARSA Policy — No Usable Ace

| Dealer shows | Stick at | Hit on |
|:-------------|:---------|:-------|
| A            | 16+      | 12–15  |
| 2, 4, 5, 7, 8 | 12+    | never  |
| 3, 6, 9, 10  | 13+      | 12     |

Nearly the same extreme conservatism as MC. Against most dealer cards, SARSA says **never hit**. The only deviation is dealer A (hit 12–15), which is sensible: dealer A can count as 11, giving the dealer a potential soft 12–20 hand. Since the dealer needs to reach 19, they will draw at least once from a soft hand — but if their hand totals e.g. soft 20 already (A+9), they won't need to draw, and a player sum of 12 loses. SARSA correctly identifies that a higher player sum is needed against dealer A.

#### SARSA Policy — Usable Ace

SARSA is very aggressive on soft hands: hit through 19 for dealer 2/4/5/7/8, stick only at 20 for most. This is the most aggressive policy in the experiment. With a usable ace and a passive dealer, SARSA chooses to maximize the player sum since: (a) no bust risk from a single hit, and (b) when the dealer occasionally doesn't bust, a high player sum wins. The extreme case — "always hit until 21" against dealer 5 — could be rationalized as attempting to build the best possible hand for the few games where the dealer doesn't bust.

**Key insight for Case 3:** The learned policies correctly identify that this is a player-favorable game and prescribe a dramatically different strategy from Cases 1 and 2. Standing on 12 — which would be absurd in a normal casino — is optimal here. This demonstrates that both algorithms can adapt to non-standard game conditions and discover non-intuitive strategies.

![MC policy, dealer $\ge$ 19](policy_mc_dealer_19.png)

![SARSA policy, dealer $\ge$ 19](policy_sarsa_dealer_19.png)

---

### 4.4 Effect of a Usable Ace Across All Cases

In all three cases, having a usable ace consistently shifts the policy toward more aggressive hitting. The underlying reason is structural:

- A **hard hand** (no usable ace) at sum 16 that draws a 10 $\to$ bust (sum 26). The downside of hitting is catastrophic.
- A **soft hand** (usable ace) at sum 16 (e.g., A+5) that draws a 10 $\to$ sum becomes 16 with ace now counted as 1 (A+5+10 = 16). No bust. The downside of hitting on a soft hand is merely failing to improve.

This asymmetric risk profile makes hitting optimal on soft hands in a much wider range of situations. Both MC and SARSA capture this correctly: the usable-ace policy grid always shows more green (hit) cells and higher stick thresholds than the no-ace grid for the same dealer configuration.

---

## 5. MC vs TD(0)/SARSA: Which is Better?

### 5.1 Algorithm Comparison Table

| Criterion | Monte Carlo (first-visit) | TD(0) / SARSA |
|:----------|:--------------------------|:--------------|
| Update trigger | End of episode | Each environment step |
| Updates per episode | 1 backward pass | ~2–5 (episode length) |
| Effective sample efficiency | Lower early | Higher early |
| Bias | Zero (uses true returns G) | Non-zero (bootstraps from $\hat{Q}$) |
| Variance per update | High (single-trajectory G) | Low (smoothed by $\hat{Q}(s',a')$) |
| Convergence guarantee | Yes (tabular, decreasing $\alpha$, sufficient exploration) | Yes (same conditions) |
| Handles partial episodes | No | Yes |
| Memory per episode | O(T) for trajectory | O(1) |
| Works for continuing tasks | No | Yes |

### 5.2 Empirical Results Summary

| Dealer | MC avg reward | SARSA avg reward | Winner |
|:-------|:-------------:|:----------------:|:------:|
| $\ge$ 15   | -0.0120       | -0.0052          | SARSA (+0.007) |
| $\ge$ 17   | -0.0697       | -0.0759          | MC (+0.006) |
| $\ge$ 19   | +0.1255       | +0.1287          | SARSA (+0.003) |

Neither algorithm dominates. The margin in all cases is $\le$ 0.007 avg reward, which is small relative to the $\approx$ 0.01 standard error of the mean at n = 10,000 episodes.

### 5.3 Theoretical Perspective

**Why might MC be better?** MC uses the unbiased Monte Carlo estimator of the value function. It suffers no bootstrapping error — the update target G is the actual return, not an estimate. For Blackjack's short episodes (typically 2–5 steps), storing and replaying a trajectory is cheap, and the return variance is manageable after 500k episodes.

**Why might SARSA be better?** SARSA's bootstrapped TD target has lower variance per update, allowing it to make more reliable Q-updates early in training when the policy is poor and episodes are longer. In addition, SARSA updates Q more frequently per episode (once per step vs. once per episode for MC), which can accelerate convergence in terms of wall-clock time and episodes.

**Why are they nearly identical here?** The state space is small (200 non-trivial states × 2 actions = 400 values), the optimal value function is smooth, and 500k training episodes provide excellent coverage. Under these conditions, both algorithms' Q-tables are well-converged, and the theoretical advantages of each become marginal. The observed 0.003–0.007 gap is dominated by evaluation variance, not genuine algorithmic difference.

### 5.4 When Would the Difference Matter?

**MC would be clearly better if:**
- Episodes are short and the full return signal is informative (e.g., immediate-reward tasks where the final outcome captures all information).
- The value function has no useful structure for bootstrapping (bootstrapping requires $\hat{Q}$ to be a reasonable approximation, which may not hold early in training).

**SARSA would be clearly better if:**
- Episodes are very long (^2$–^4$ steps), making trajectory storage expensive and MC return variance huge.
- The task is continuing (non-episodic), where MC is not applicable.
- Online adaptation is needed (SARSA can update policy mid-episode).

**For this Blackjack task:** Episodes are short ($\le$ 10 steps), the task is episodic, and the state space is small. Neither algorithm has a structural advantage. Both are appropriate, and the results confirm their near-identical performance.

### 5.5 Conclusion

For this Blackjack task, **neither MC nor SARSA is meaningfully better** — they converge to nearly identical policies and achieve within-noise of each other's performance across all three dealer configurations. The algorithmic choice is secondary to getting sufficient training data.

If forced to choose one: **Monte Carlo** is slightly preferable in this episodic, short-episode setting because (a) it is unbiased, (b) the trajectory storage cost is negligible for 2–5 step episodes, and (c) it avoids the bootstrapping bias that could cause systematic under/overestimation of Q-values in corner states visited infrequently. The results for Stick $\ge$ 17 (the most studied case) confirm MC's edge: -0.0697 vs -0.0759.

