# Literature Review: Open Source Cricket Prediction Models & Ideas

*Compiled 2026-04-11*

This review surveys the landscape of open-source cricket prediction models,
academic research, rating systems, and analytics approaches relevant to
building a pre-match T20 prediction model. The focus is on ideas that could
improve our current pipeline (LightGBM, AUC=0.628, tied with Elo).

---

## Table of Contents

1. [Team Rating Systems](#1-team-rating-systems)
2. [Player Rating Systems](#2-player-rating-systems)
3. [Player-to-Team Aggregation](#3-player-to-team-aggregation)
4. [Expected Value Models (Ball-by-Ball)](#4-expected-value-models-ball-by-ball)
5. [Match Prediction Models (ML/DL)](#5-match-prediction-models-mldl)
6. [Venue, Toss & Conditions](#6-venue-toss--conditions)
7. [Calibration & Evaluation](#7-calibration--evaluation)
8. [Betting Market Baselines](#8-betting-market-baselines)
9. [Key Open Source Repos & Tools](#9-key-open-source-repos--tools)
10. [Synthesis: What Should We Try](#10-synthesis-what-should-we-try)

---

## 1. Team Rating Systems

### 1.1 Elo

The standard approach. Team ratings update after each match based on expected
vs actual outcome.

**Our implementation:** K=20, 70% season carry, home advantage not modelled.

**Other implementations:**
- [thespacetimelord's Cricket Elo](https://sites.google.com/view/cricketeloratings/home):
  K=22.2, home ground advantage (HGA) of 64 points, determined via least
  squares optimisation. Test cricket only (1946-2019). Key finding: HGA is
  massive for prediction accuracy.
- [outside-edge/elo_cricket](https://github.com/outside-edge/elo_cricket):
  Monthly Elo ratings by format for all international teams.
- [chinmay-choudhary/cricket-elo-rating](https://github.com/chinmay-choudhary/cricket-elo-rating):
  Elo for Tests, ODIs, T20Is, and IPL.

**Key limitation for franchise leagues:** Elo is near coinflip (~0.56 AUC) for
IPL/BBL/PSL because rosters completely reshuffle via auction/draft each season.
Team identity is weak when 60-80% of the squad changes. This is the core
problem our model needs to solve.

### 1.2 Bradley-Terry

The Bradley-Terry (BT) model estimates team strength parameters by maximum
likelihood from pairwise match outcomes. Mathematically:
`P(team_i beats team_j) = α_i / (α_i + α_j)`.

This is equivalent to Elo at convergence but BT fits all parameters
simultaneously rather than updating sequentially. Research by [Allsopp & Moffatt
(2003)](https://jds-online.org/journal/JDS/article/292/file/pdf) applied BT to
ODI cricket with home ground effect, finding Australia had the highest ability
coefficient (1.18) among 10 teams.

A [Cardiff paper](https://orca.cardiff.ac.uk/id/eprint/107993/1/BT.pdf) applied
BT models to Test cricket with time-varying parameters and margin of victory.

**Relevance:** BT is clean for international cricket but has the same roster
problem as Elo for franchise leagues. Useful as an alternative baseline but
won't solve the IPL problem.

### 1.3 Glicko / Glicko-2

Glicko extends Elo by tracking **rating deviation** (uncertainty) alongside
the rating itself. Players/teams who haven't played recently have higher
uncertainty, so their ratings move more when they do play.

A [March 2025 arXiv paper](https://arxiv.org/abs/2603.02574) adapts Glicko
for Test cricket, incorporating:
- Margin of victory
- Home ground advantage
- Toss impact
- Scheduling imbalances

The optimal scaling factor was d=85 (vs chess default d=400). Results showed
improved predictive accuracy and stability via bootstrap resampling.

**Relevance:** Glicko's uncertainty parameter is particularly useful for
franchise leagues where teams are "new" each season — their rating deviation
should be high after auction, reflecting genuine uncertainty. Worth
implementing as an upgrade from plain Elo.

### 1.4 TrueSkill

Microsoft's TrueSkill extends Glicko to team games using Bayesian inference
with Gaussian distributions. Each player has a skill (μ) and uncertainty (σ).
Team strength is the sum of player skills. Designed for N:N team games.

**Relevance:** TrueSkill's team = sum(player skills) model is exactly the
paradigm we need for franchise cricket. If we build good player-level ratings,
TrueSkill provides a principled way to aggregate them into team predictions.
Python implementation: [trueskill.org](https://trueskill.org/).

---

## 2. Player Rating Systems

This is the key area. Our model ties Elo precisely because team-level features
carry no signal in franchise leagues. Player-level signal is the only path to
edge.

### 2.1 ICC Rankings

The ICC system uses a points-based moving average (0-1000 scale). Batting
performance ratings factor in runs scored, opposition bowler ratings, match
result, and comparison to overall scores. Bowling ratings factor in wickets
taken, runs conceded, and match result, with more points for dismissing
highly-rated batters.

**Limitation:** Proprietary methodology, not fully disclosed. Optimised for
ranking (ordinal) not prediction (probabilistic). Designed for international
cricket; doesn't cover domestic franchise leagues.

### 2.2 EWMA Ratings (Current Implementation)

Our current approach: Exponentially Weighted Moving Average on batting strike
rate (halflife=80 innings) and bowling economy (halflife=40 innings).

**Known problems:**
- Halflife too long — many T20 players play only 10-20 innings/year
- Only two metrics (batting SR, bowling economy)
- No role-awareness (bowler's batting = batting default)
- All XI weighted equally (top-order and #11 contribute the same)

### 2.3 Ball-by-Ball Elo (DLS-Based)

The [Swing Doctor approach](https://swingdoctor.substack.com/p/cricket-data-science-101-elo-ratings)
uses DLS par scores as expected values for ball-by-ball player Elo ratings.

**Methodology:**
1. Use DLS resource tables to compute expected runs per delivery given the
   match state (overs remaining, wickets lost, par score)
2. Compare actual runs scored to expected runs
3. If batter scores above expected → batter "wins", rating goes up; bowler
   rating goes down. If below or wicket falls → bowler "wins".
4. Standard Elo update formula applied per delivery

**Example:** If expected runs for a delivery = 1.6 (par score 180), a single
(1 run) is a bowler "win" by 0.6 runs.

Code: [github.com/aab1871/cricket-elo-ratings](https://github.com/aab1871/cricket-elo-ratings)

**Relevance:** This is extremely promising. Ball-by-ball Elo gives much richer
signal than match-level or innings-level stats. It naturally handles context
(powerplay vs death overs) through the DLS expected value. With ~150 balls
per match vs 1 match-level outcome, the information gain is massive.

### 2.4 Cricket Rating System (skemp15)

[github.com/skemp15/Cricket-Rating-System](https://github.com/skemp15/Cricket-Rating-System):
Ball-by-ball T20 data (1M+ entries, 89 features) with a weighted average
rating system. Metrics: total runs + run rate for batters; wickets + economy
for bowlers.

**Identified flaws:**
- Overweights experienced players, overlooks emerging talent
- High-rated players resist rating decline (sticky ratings)
- Bowlers with few games can appear top-ranked

These are exactly the problems we need to avoid.

### 2.5 cricWAR (Wins Above Replacement)

[Hassan Rafique, Sloan Sports Conference 2022](https://www.sloansportsconference.com/research-papers/cricwar-a-reproducible-system-for-evaluating-player-performance-in-limited-overs-cricket).

Adapts baseball's sabermetrics for cricket:
- **Run Value:** Average runs remaining in innings at start of each over
  given wickets lost. Each ball outcome gets a run value by comparing the
  change in expected runs.
- **RAA (Runs Above Average):** How many runs above/below a league-average
  player would produce in the same situations.
- **VORP (Value Over Replacement Player):** How many runs above a
  replacement-level player.
- **WAR (Wins Above Replacement):** VORP converted to wins.

Uses ball-by-ball data from the R package `cricketdata`. Fully open source
and reproducible.

**Relevance:** The run-value framework is the gold standard for player
evaluation. We could implement this in Python using Cricsheet data. The RAA
concept is directly useful — it gives us context-adjusted player ratings that
account for match situation.

### 2.6 Deep Player Performance Index (DPPI)

[Dey et al., 2022](https://www.sciencedirect.com/science/article/pii/S2772662222000029):
Uses K-Means clustering + Random Forest to evaluate T20 players by batting
and bowling capability, with explicit role-based evaluation.

Key finding: aggregated DPPI values across positions give approximate team
strength. Tested on IPL 2019 data, outperformed other evaluation indices.

**Relevance:** The role-based aggregation is important. A team's batting
strength depends heavily on who bats 1-4 and who bats 8-11. Simple mean
of all XI is a poor aggregation.

### 2.7 CricViz Expected Value Models

CricViz (commercial, enterprise pricing) builds:
- **Expected Runs (xR):** Using ball tracking data, assess expected runs from
  similar historic deliveries (speed, swing, line, length). Built with
  KNeighborsRegressor — find k nearest balls in feature space, return average
  outcome.
- **Expected Wickets (xW):** Same approach for wicket probability.
- **Match Impact:** Per-ball value (in runs) assigned to batter, bowler, and
  fielder based on change in expected total.
- **Threat & Control ratings:** ML-optimised blend of xR/xW, player
  projections, and traditional stats. Output 0-100 scale.

**Relevance:** The xR/xW methodology is the same as DLS-based Elo but much
richer if you have ball tracking data. We don't have tracking data (Cricsheet
is outcomes only), but we can approximate with DLS tables. The Match Impact
concept is essentially cricWAR's run value at the ball level.

### 2.8 Bayesian Shrinkage Approaches

Several papers apply Bayesian methods to cricket player ratings:

- [Rafique (arxiv 2022)](https://arxiv.org/pdf/2203.10706): Predicting
  cricket outcomes using Bayesian priors. Bayesian paradigm balances past
  performance with covariates (age, position), using mixture distributions
  to control shrinkage.
- Semi-parametric Bayesian estimation for T20I bowling uses Dirichlet
  process to borrow information across players, handling sparse data natural
  in T20 cricket.
- Empirical Bayes shrinkage (as in [baseball](http://varianceexplained.org/r/empirical_bayes_baseball/)):
  players with few innings get shrunk toward the league average.

**Relevance:** Critical for T20 franchise leagues. Many players have <20
innings per season. Raw stats are noisy; Bayesian shrinkage pulls extreme
values toward the mean proportional to sample size. This would directly
improve our player EWMA ratings.

### 2.9 Systematic Review: Impact Ranking Methodologies

[Chathurangi et al. (2025)](https://journals.sagepub.com/doi/10.1177/17479541251321477):
Systematic review of performance metrics in limited-overs cricket. Methods
surveyed include DEA (Data Envelopment Analysis), Generalised Geometric
Distributions, Bayesian methods, copula functions, and ML algorithms.

Key finding: modern approaches incorporate **contextual factors** like
opposition quality, pitch conditions, and match situations. Raw stats are
insufficient.

---

## 3. Player-to-Team Aggregation

The critical question: given player ratings, how do you predict team outcomes?

### 3.1 Simple Sum/Mean

Sum player ratings to get team strength. TrueSkill does this. Simple and
often effective, but ignores synergies, role balance, and batting order.

### 3.2 Role-Weighted Aggregation

Weight contributions by role importance:
- Top-order batters (1-4) contribute more to batting strength
- Death bowlers contribute more than part-time bowlers
- Wicket-keepers valued for batting + keeping
- All-rounders provide flexibility value

The DPPI paper showed role-based aggregation outperforms simple averaging.

### 3.3 FIFA-Style Aggregation (from Soccer)

Soccer prediction models aggregate FIFA player ratings into team features by
position group (attack, midfield, defence, goalkeeper). Similar approach for
cricket: batting unit (top 7), bowling unit (top 5), all-rounder index.

### 3.4 Player Embeddings + Deep Learning

[Sapienza et al. (2021)](https://arxiv.org/pdf/1805.03285): Deep Neural
Networks for Optimal Team Composition. Learn player embeddings from
co-occurrence and performance, then predict team outcomes from lineup
composition. Applied to soccer/basketball.

[NBA2Vec](https://arxiv.org/pdf/2302.13386): Dense feature representations
of NBA players using neural embeddings. Enables player similarity search,
team composition optimisation.

**Relevance:** Cricket has enough data for embeddings (2M+ deliveries,
thousands of players). Player embeddings could capture latent properties
like "fast-scoring opener" or "death overs specialist" that raw stats miss.
But this is a bigger investment for uncertain payoff.

---

## 4. Expected Value Models (Ball-by-Ball)

### 4.1 WASP (Winning And Score Predictor)

Developed by [Dr Scott Brooker at University of Canterbury, NZ](https://en.wikipedia.org/wiki/WASP_(cricket_calculation_tool)).
First used by Sky Sport NZ in 2012.

**Methodology:** Dynamic programming. Uses database of past matches to
estimate probability of runs and wickets in each game situation. Works
backward to calculate expected total or win probability.

**Factors:** Pitch conditions, weather, boundary size, match situation.
Now owned by NV Play, extended with "pressure" concept and player
contribution metrics.

GitHub reimplementation: [sodhanipranav/WASP](https://github.com/sodhanipranav/WASP)

### 4.2 DLS as Expected Value Baseline

The Duckworth-Lewis-Stern method was designed for rain-adjusted targets but
its resource tables encode a strong prior about expected scoring at any match
state (overs remaining × wickets lost). This makes it a free, battle-tested
expected value model.

**Usage for player ratings:** Compare actual vs DLS-expected outcomes per
ball to get player-level value-added. This is what the Swing Doctor approach
does.

### 4.3 KNN-Based Expected Runs/Wickets

CricViz's approach: for any delivery, find k nearest neighbours in a feature
space of ball attributes and return the average runs scored / wicket
probability. If you don't have ball tracking data, you can still build a
simpler version using over number, wickets fallen, batting team SR, bowling
team economy as features.

---

## 5. Match Prediction Models (ML/DL)

### 5.1 Pre-Match Models (Our Target)

**Gradient Boosting (LightGBM/XGBoost):**
Most popular approach. The systematic review (arxiv:2410.21484) reports
XGBoost achieving 94% accuracy on IPL — but beware: most published accuracy
numbers have severe leakage issues. Our leakage-free number (AUC 0.628) is
realistic.

**Key insight from the literature:** On small/noisy datasets (which T20
prediction is), logistic regression often matches or beats gradient boosting
due to less overfitting. LightGBM with 300 trees and 44 features on
low-signal data is likely overfitting. Fewer, stronger features with
more regularisation is the standard recommendation.

**Logistic regression advantages for our case:**
- Fewer parameters → less overfitting
- Naturally produces calibrated probabilities
- Coefficients are interpretable
- L1 regularisation performs implicit feature selection
- Faster to iterate

### 5.2 In-Play Models

Not our target, but worth noting: in-play models predict during the match
using ball-by-ball data, runs scored, wickets fallen, required rate.
These achieve much higher accuracy (70-85% AUC) because the game state
carries strong signal. The WASP system, CricViz live probabilities, and
various research papers focus here.

### 5.3 Deep Learning Approaches

FNN, MLP, LSTM, and RNN have been applied to cricket score prediction
using 10 IPL seasons of ball-by-ball data. For pre-match prediction, deep
learning has not shown meaningful improvement over gradient boosting due
to insufficient training data. The systematic review found MLP barely
outperformed decision trees (57.4% vs 55.1%) for ODI match prediction.

**Recommendation:** Stick with logistic regression or light GBM for
pre-match prediction. Deep learning is only worthwhile for in-play
models with ball-by-ball input or for learning player embeddings.

### 5.4 Feature Engineering Consensus

Across papers, the most important features for pre-match prediction are:
1. **Team/player strength ratings** (Elo, player aggregates)
2. **Recent form** (last 5-10 matches)
3. **Venue characteristics** (avg score, bat-first win%)
4. **Home/away/neutral status** (~14 run advantage in ODIs, ~57-58% home
   win rate in cricket)
5. **Toss outcome** (2-5% advantage at specific venues)
6. **Head-to-head record** (weak signal, high noise)
7. **Opposition-adjusted statistics** (stats normalised by opposition
   quality outperform raw stats)

Features that add noise: weather (unreliable at prediction time), detailed
rolling stats across many windows (5/10/20 games × 4 metrics = redundant
noise).

---

## 6. Venue, Toss & Conditions

### 6.1 Toss Advantage

Research quantifies the toss advantage as modest overall but **highly
venue-specific**:
- Across 1000+ IPL matches: teams choosing to chase win ~53%, bat first ~48%
- At Wankhede (Mumbai): chase wins ~57%
- At Barsapara (NE India): bowling first wins ~65% in night fixtures (toss
  worth ~18 runs due to extreme dew)
- T20 World Cup grounds: closer to neutral

**Modelling implication:** Toss×venue interaction is a genuine feature. A
single `toss_bat_first` flag is too crude. Need venue-specific chase/defend
win rates.

### 6.2 Dew Factor

Dew is the dominant condition factor in subcontinental T20 cricket:
- Ball becomes slippery → spinners ineffective in 2nd innings
- Outfield speeds up → easier run scoring
- Teams batting second at dew-prone venues gain 5-15% win probability

**Quantification challenge:** We don't have dew data directly. Proxy
features: day/night flag, venue × innings interaction, seasonal/monthly
indicators for subcontinental venues.

### 6.3 Home Advantage

ODI research: home advantage worth ~14 runs (~57.9% win rate at home).
Even at neutral venues, the more-familiar team has ~6 run advantage.

**Feature encoding:** Home=1, away=0, neutral=0.5 is the standard approach.
For franchise leagues, "home" is the team's designated home ground, but
many IPL teams play across multiple venues, diluting the effect.

### 6.4 Phase-Specific Analysis

T20 matches break into three phases with different dynamics:
- **Powerplay (1-6):** Fielding restrictions, opening partnerships set
  the tone
- **Middle overs (7-15):** Consolidation, spin bowling dominant
- **Death overs (16-20):** High-scoring, specialist death bowlers critical

CricViz found death overs bowling economy has 28% influence on match
outcomes. Phase-specific player ratings (e.g., death bowling economy) are
stronger features than overall figures.

---

## 7. Calibration & Evaluation

### 7.1 Metrics

- **Log Loss:** Our primary metric. Penalises confident wrong predictions
  heavily. For sports, log loss outperforms Brier score because the penalty
  for extreme miscalibration matters more.
- **Brier Score:** Mean squared error of probabilities. Less sensitive to
  extreme predictions than log loss.
- **AUC:** Discrimination metric (does the model rank winners above losers?).
  Our target, but less informative than log loss for betting applications.

### 7.2 Calibration vs Accuracy

Critical finding from [Walsh & Joshi (2024)](https://arxiv.org/html/2410.21484v1):
optimising for calibration rather than accuracy produces 69.86% higher
betting returns. A model that says "60% chance" should win 60% of the
time, not 65% or 55%.

**Implication:** We should optimise for log loss (which rewards calibration),
not accuracy. LightGBM probabilities are often poorly calibrated; Platt
scaling or isotonic regression may help, but logistic regression is natively
calibrated.

### 7.3 Walk-Forward Evaluation

Our current approach (train on <Y, predict Y) is correct. Most published
cricket prediction accuracies (84%, 94%) are train/test split without
temporal ordering, which leaks future information. Honest walk-forward
numbers are always lower.

---

## 8. Betting Market Baselines

### 8.1 Betfair Exchange

Betfair exchange odds are the sharpest available baseline:
- Exchange probabilities are more accurate than bookmaker odds (empirical
  evidence across multiple sports)
- Free basic tier: 1-minute interval historical data since 2016, JSON
  format, includes cricket
- Advanced tier: 1-second intervals with volume data (paid)
- API available for automated downloads

**Access:** [historicdata.betfair.com](https://historicdata.betfair.com/)

### 8.2 Market Efficiency

Research on cricket betting markets:
- [Bailey & Clarke (2006)](https://www.sciencedirect.com/science/article/abs/pii/S0378426615002538):
  Found overreaction in first innings of ODIs. Betting on batting team
  after wicket fall produced significant profit (~20%).
- Pre-match markets are generally efficient for high-profile matches but
  less so for minor T20 leagues with lower liquidity.

### 8.3 Using Odds as a Feature or Baseline

Pre-match Betfair odds encode vast information (team news, conditions,
market intelligence). If we can't beat the market, we should at least
benchmark against it. Market-implied probabilities are the true standard
to beat, not Elo.

---

## 9. Key Open Source Repos & Tools

### Prediction Models
| Repo | Description |
|------|-------------|
| [cricket-prediction (GitHub topic)](https://github.com/topics/cricket-prediction) | 100+ repos, mostly IPL-focused |
| [rajatrawal/ipl-win-predictor](https://github.com/rajatrawal/ipl-win-predictor) | Logistic regression IPL in-play predictor |
| [codophobia/CricketScorePredictor](https://github.com/codophobia/CricketScorePredictor) | First innings score prediction |
| [sodhanipranav/WASP](https://github.com/sodhanipranav/WASP) | WASP reimplementation |

### Rating Systems
| Repo | Description |
|------|-------------|
| [outside-edge/elo_cricket](https://github.com/outside-edge/elo_cricket) | International team Elo by format |
| [chinmay-choudhary/cricket-elo-rating](https://github.com/chinmay-choudhary/cricket-elo-rating) | Elo for Tests, ODIs, T20Is, IPL |
| [skemp15/Cricket-Rating-System](https://github.com/skemp15/Cricket-Rating-System) | Ball-by-ball player rating system |
| [aab1871/cricket-elo-ratings](https://github.com/aab1871/cricket-elo-ratings) | DLS-based ball-by-ball player Elo |
| [stevejburr/cricket_elo](https://github.com/stevejburr/cricket_elo) | Test cricket Elo with home advantage |

### Data & Tools
| Tool | Description |
|------|-------------|
| [Cricsheet.org](https://cricsheet.org/) | Ball-by-ball data, 21K+ matches, free |
| [cricketstats (PyPI)](https://pypi.org/project/cricketstats/) | Python package for Cricsheet data |
| [cricketdata (R/CRAN)](https://cran.r-project.org/web/packages/cricketdata/) | R package for ESPNCricinfo + Cricsheet |
| [Betfair Historical](https://historicdata.betfair.com/) | Exchange odds data, free basic tier |
| [The Odds API](https://the-odds-api.com/) | Multi-bookmaker odds aggregation |

---

## 10. Synthesis: What Should We Try

Based on this review, here's a prioritised list of improvements ordered by
expected impact vs effort:

### High Impact, Moderate Effort

1. **Ball-by-ball player Elo using DLS expected values**
   - Implement the Swing Doctor approach with Cricsheet data
   - Separate batting and bowling ratings
   - Much richer signal than innings-level EWMA
   - Each match provides ~150 rating updates instead of 1
   - Source: [swingdoctor.substack.com](https://swingdoctor.substack.com/p/cricket-data-science-101-elo-ratings)

2. **Bayesian shrinkage on player ratings**
   - Players with <20 innings get pulled toward league average
   - Prevents extreme ratings from small samples
   - Empirical Bayes is simple to implement (scipy)
   - Source: [varianceexplained.org](http://varianceexplained.org/r/empirical_bayes_baseball/)

3. **Role-weighted team aggregation**
   - Weight top-order batters more than lower order
   - Weight specialist bowlers more than part-timers
   - Separate batting strength and bowling strength features
   - Source: DPPI paper

4. **Switch to logistic regression (or heavily regularised LightGBM)**
   - Fewer, stronger features with L1 regularisation
   - Natively calibrated probabilities
   - Reduce from 44 features to ~10-15
   - Source: systematic review finding that LR matches GBM on small datasets

### Medium Impact, Low Effort

5. **Add home advantage to Elo**
   - +64 points for home team (from the literature)
   - Simple to implement, clear improvement for international matches
   - For franchise leagues, encode home ground vs neutral

6. **Venue × toss interaction**
   - Replace single `toss_bat_first` with venue-specific chase/defend
     win rates
   - Dew proxy: day/night indicator × subcontinental venue

7. **Glicko-2 instead of Elo**
   - Track rating uncertainty
   - New-season franchise teams start with high uncertainty
   - Ratings move more when evidence is thin
   - Python: [elote package](https://elote.mcginniscommawill.com/rating_systems/glicko.html)

### Medium Impact, Higher Effort

8. **cricWAR-style run values**
   - Compute per-ball run values from Cricsheet data
   - Player RAA (runs above average) is context-adjusted
   - More principled than Elo for player evaluation
   - Source: Hassan Rafique, CMU/Sloan

9. **Phase-specific player ratings**
   - Powerplay batting/bowling ratings
   - Death overs bowling economy
   - Middle overs spin bowling rating
   - Source: CricViz research

10. **Betfair odds as baseline/feature**
    - Download historical exchange odds from free tier
    - Benchmark model against market-implied probabilities
    - Use closing odds as a feature (ensemble with model)
    - Source: [historicdata.betfair.com](https://historicdata.betfair.com/)

### Lower Priority / Speculative

11. **Player embeddings** via neural network on co-occurrence data
12. **TrueSkill** for player→team aggregation
13. **Opposition-adjusted statistics** (normalise player stats by opponent
    quality)
14. **Multiple player metrics**: batting average, boundary%, dot ball%,
    bowling strike rate beyond just SR and economy

---

## Key Takeaways

1. **The literature confirms our diagnosis:** team-level Elo is near coinflip
   for franchise leagues. Player-level features are the consensus path forward.

2. **Ball-by-ball player Elo (DLS-based) is the single highest-impact idea.**
   It's been implemented, it's open source, and it provides ~150× more rating
   updates per match than innings-level metrics.

3. **Bayesian shrinkage is essential** for T20 player ratings where sample
   sizes are small and player turnover is high.

4. **Simpler models beat complex ones** on this problem. Logistic regression
   with 10-15 strong features will likely match or beat LightGBM with 44.

5. **Calibration matters more than accuracy** for this application.
   Optimise for log loss, not classification accuracy.

6. **Betfair exchange odds are the real benchmark**, not Elo. If we can't
   approach market efficiency, we should at least measure the gap.

---

## References

- Allsopp, P.E. & Moffatt, S.R. (2003). Bradley-Terry Model for Assessing ODI Cricket Teams. *Journal of Data Science*.
- Bailey, M. & Clarke, S.R. (2006). Predicting the match outcome in one day international cricket. *Journal of Banking & Finance*.
- Brooker, S. & Hogan, S. (2012). WASP: Winning And Score Predictor. University of Canterbury.
- Chakraborty, S. et al. (2024). Cricket data analytics: Forecasting T20 match winners through machine learning. *Knowledge-Based Systems*.
- Chathurangi, A.K.D.K. et al. (2025). Impact ranking methodologies in limited-overs cricket: A systematic review. *International Journal of Sports Science & Coaching*.
- Dey, L. et al. (2022). A new in-form and role-based Deep Player Performance Index for T20 Cricket. *Decision Analytics Journal*.
- Glickman, M.E. (1995). The Glicko Rating System. *Boston University*.
- Herbrich, R. et al. (2007). TrueSkill: A Bayesian Skill Rating System. *Microsoft Research*.
- Rafique, H. (2022). cricWAR: A reproducible system for evaluating player performance in limited-overs cricket. *CMU/Sloan Sports Analytics Conference*.
- Sapienza, A. et al. (2021). Deep Neural Networks for Optimal Team Composition. *Frontiers in Big Data*.
- Swartz, T.B. et al. (2006). Player Evaluation in Twenty20 Cricket. *Simon Fraser University*.
- Walsh, T. & Joshi, A. (2024). Systematic Review of ML in Sports Betting. *arXiv:2410.21484*.
