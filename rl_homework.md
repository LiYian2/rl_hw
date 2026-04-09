# Exercise: Blackjack with Monte Carlo and TD(0)

Implement a Blackjack environment and use **Monte Carlo (MC)** and **TD(0) (SARSA)** to learn optimal policies against a dealer with different strategies. Compare the learning behavior and final performance of both algorithms.

---

## 1. Game Rules

* **Cards**

  * 2–10 = face value
  * J / Q / K = 10
  * Ace = 1 or 11

* **Player**

  * Can **hit** (take a card) or **stick** (stop)
  * Busting (sum > 21) loses immediately

* **Dealer**

  * After the player sticks, the dealer reveals the hidden card
  * Then keeps hitting until reaching a fixed threshold, and sticks

* **Reward**

  * Win = `+1`
  * Loss = `-1`
  * Draw = `0`

* **Actions**

  * `0` = hit
  * `1` = stick

* **State representation**

  * `player_sum: 12`

---

## 2. Dealer Policies (3 Cases)

Test against the following dealer strategies:

* **Case 1:** Dealer sticks at sum **≥ 15**
* **Case 2:** Dealer sticks at sum **≥ 17**
* **Case 3:** Dealer sticks at sum **≥ 19**

---

## 3. Algorithms

### Algorithm 1: Monte Carlo Control

### Algorithm 2: TD(0) Control (SARSA)

**Training parameters**

* `α = 0.1`
* `ε = 0.1` for the epsilon-greedy policy

---

## 4. Evaluation

After training, for **each dealer case** and **each algorithm**:

* Run **10,000 episodes** using the **greedy policy** (`ε = 0`)
* Record:

  * **total reward**
  * **average reward per episode**
* Compare with a **random policy baseline**

### Results Table Template

Fill in the following table in your report:

| Dealer Policy | Algorithm | Total Reward | Avg Reward | Better than Random? |
| ------------- | --------- | -----------: | ---------: | ------------------- |
| Stick ≥ 15    | MC        |              |            |                     |
|               | TD(0)     |              |            |                     |
|               | Random    |              |            |                     |
| Stick ≥ 17    | MC        |              |            |                     |
|               | TD(0)     |              |            |                     |
|               | Random    |              |            |                     |
| Stick ≥ 19    | MC        |              |            |                     |
|               | TD(0)     |              |            |                     |
|               | Random    |              |            |                     |

Also, mention **what policies were learned**.

---

## 5. Learning Comparison

For each dealer policy (for example, **stick ≥ 17**):

* Plot **average reward per episode**, smoothed over **100-episode windows**, for both **MC** and **TD(0)**
* Use the **same axes** and the **same number of episodes**

Discuss:

* Which converges faster?
* Which has more variance?
* Do final performances differ?

---

## 6. Policy Analysis

For each dealer case, describe the optimal policy found:

* When to **hit** vs. **stick** for different player sums and dealer cards
* How a **usable ace** affects decisions
* Compare with **basic Blackjack strategy** for **Case 2 (dealer sticks at ≥ 17)**

---

## 7. Deliverables

### 1. Code

* Python with NumPy
* Well commented

### 2. Report (brief)

Include the following:

* Results table for all 3 dealer cases
* Learning curve plot for one case
* Description of the optimal policies found
* Discussion: compare **MC** vs **TD(0)** — which is better, and why?
