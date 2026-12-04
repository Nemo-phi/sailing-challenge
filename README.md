# The Sailing Challenge

![A red sailboat rounding an island, towards a lighthouse](docs/banner.jpg)

Steer a sailboat from the bottom to the top of a 128 x 128 sea, around four islands, as fast as possible,
in a wind that changes during the race. Train your agent on races you draw yourself, then submit it:
it is ranked on hidden races, on Codabench.

<p align="center"><img src="docs/race.jpg" width="560" alt="A race at step 80: two boats and their tracks, on either side of the central island, in the wind"></p>

*A race of the training regime (seed 18) at step 80: two agents of the notebooks, on either side of the central
island, the naive agent (orange) and Q0 (green). Arrows: where the wind blows to; white water: stronger wind.
Watch races move, or sail yourself, on the [replay page](https://trahier.github.io/sailing-challenge/replay/).*

## Quick start

Python 3.12 (the version of Codabench) or 3.13.

```bash
git clone https://github.com/trahier/sailing-challenge
cd sailing-challenge
python3.12 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt     # the libraries of Codabench in its versions, Jupyter and pytest
pip install -e .                    # the package sailing_challenge
python -m pytest                    # a few minutes (the notebooks included)
```

```python
from sailing_challenge import SailingEnv, evaluate
from submission_template.agent import MyAgent

env = SailingEnv()                       # the training regime
obs, info = env.reset(seed=1)            # a seed draws a whole race (wind included)
obs, reward, terminated, truncated, info = env.step(0)   # 0 = north

results, summary = evaluate(MyAgent())   # the 20 fixed training races, exactly as on Codabench
print(summary["score"])
```

Then open the notebooks, in order, with Jupyter (`jupyter notebook`) or your editor:
`notebooks/01_discover.ipynb` (the race), `02_first_agents.ipynb` (agents that do not learn), `03_q_learning.ipynb`
(a first learning agent), `04_submit.ipynb` (submit it). They are saved with their outputs: you can also read them here.

## The race

- **The map** is fixed and public: start at the bottom, goal at the top (a circle of radius 2), four islands in between.
  Islands are sets of forbidden cells: a move that would enter one stops the boat (a crash; the race goes on).
- **Actions**: 8 compass headings (0 = N, 1 = NE, ..., 7 = NW) and 8 = stay.
- **The boat** is continuous (position, velocity), and its speed depends on the angle between its heading and the wind:
  it barely moves straight into the wind (the no-go zone), and it is about three times faster on a reach than when
  beating upwind. The physics is public and exact (`sailing_challenge.physics`).
- **The wind** is a field over the whole map, observed at every step. It varies across the map and evolves during the
  race: it turns, sometimes one side of the map turns against the other, and gusts and lulls drift across the sea.
  Each race draws its own hidden parameters (how fast the wind turns, how much...): the current wind does not tell how
  it will evolve. Your state should contain what the history of the wind teaches you.
- **The score** of a race is `100 * 0.995 ** t`, where `t` is the (fractional) arrival time in steps; 0 if the boat does
  not arrive within 500 steps. The score of an agent is the mean over the races.
- **Training and ranking races**: the training regime is public (`sailing_challenge/regimes/train.json`), and you can
  draw as many races as you like. The races of Codabench use the same mechanisms, with hidden settings and hidden seeds:
  an agent that only memorizes training races will do worse there.

## Your agent

Copy `submission_template/`, and write your agent in `MyAgent`:

```python
from sailing_challenge import BaseAgent

class MyAgent(BaseAgent):
    def __init__(self):            # called once: load your weights here (paths relative to __file__)
        ...
    def reset(self, env_info):     # start of a race: the map, the goal, the physics
        ...
    def act(self, obs):            # one decision per step: an int in 0..8
        return 0
```

Rules of the evaluation (identical locally and on Codabench):
- your agent is a **frozen policy**: it is loaded once, and every race plays a fresh copy of it. It may keep a memory
  within a race (the history of the wind, for instance), but nothing is learned during the evaluation and nothing passes
  from one race to the next;
- it runs in its own process, which only receives the observations: it may read the files of its submission, nothing
  else; no subprocess; the network is cut;
- an invalid action is played as "stay" and counted; an exception ends the race (score 0);
- allowed libraries: numpy, scipy, scikit-learn, gymnasium, matplotlib, in the versions of `requirements.txt` (no PyTorch).

**Time budget.** A submission has 1 740 s on the reference machine of the budget
(<!--set:reference-->an Intel Xeon E5-2650 v4 (2016) of the public queue of Codabench<!--/set:reference-->), loading included,
for the <!--set:seeds-->40<!--/set:seeds--> races of a phase. The machines of Codabench do not all run at the same speed:
before your agent starts, the evaluation times two fixed pieces of work: a machine twice as slow gives twice the time,
and no machine gives less than 1 740 s. `check` runs the same calibration on your computer, and tells you which share of the budget your
agent would use: aim for less than half.

Build, check and evaluate your submission:

```bash
python -m sailing_challenge.submission zip my_agent/ -o submission.zip     # build the zip, then check it
python -m sailing_challenge.submission check submission.zip                # the share of the time budget, among others
python -m sailing_challenge.submission evaluate submission.zip             # the 20 training races, as on Codabench
```

## Tools in the package

| Tool | What it does |
|---|---|
| `is_safe(obs, action, env_info)`, `safe_actions`, `next_step` | the exact next step of an action: avoid crashes |
| `distance_to_goal(env_info)` | the distance to the goal around the islands, for every cell (computed once) |
| `evaluate(agent, seeds=...)` | the local evaluation, the same code as Codabench |
| `export_replays(agents, seeds=...)`, `python -m sailing_challenge.make_replays` | replay files of your agents' races |
| `replay/index.html` | watch the replays in your browser (several boats, the wind), or sail yourself with the keyboard or the mouse; also online at [trahier.github.io/sailing-challenge/replay](https://trahier.github.io/sailing-challenge/replay/), with three example races (`replay/examples/`) |
| `sailing_challenge.render` | plots of the map, the wind and trajectories (needs matplotlib and scipy) |

## On Codabench

- **Validation**: <!--set:seeds-->40<!--/set:seeds--> hidden races and a public leaderboard;
  <!--set:per_day-->5<!--/set:per_day--> submissions per day and <!--set:total-->50<!--/set:total--> in all, until
  **<!--set:deadline-->10 January 2027, 23:59<!--/set:deadline--> (Paris time)**: the deadline of the challenge.
- **Test**: <!--set:seeds-->40<!--/set:seeds--> other hidden races, which decide the final ranking. You do not submit to
  the test: when the validation closes, your submission on the validation leaderboard (your best score) is evaluated
  automatically on the hidden races of the test; you may designate up to <!--set:designated-->3<!--/set:designated-->
  other validation submissions, by their ID, with <!--set:form-->the form announced in class<!--/set:form-->: the
  organizer evaluates them on the test. Your test score is the best of these runs.
- **Baseline agents** of increasing strength are listed on the Evaluation page of the competition, without names;
  your grade depends on the ones you beat on the test, with a bonus for the top of the ranking. Baseline agent 4 is not
  the ceiling: the page also gives the score of an agent that would know the future wind.
- Each submission shows its score and a debug report (errors, invalid actions, the time budget and the share used);
  the races stay hidden, and what your agent prints is not shown. The link to the competition is given in class.

## License

MIT (see `LICENSE`).
