# Submission template

A submission is a zip file with `agent.py` at its root. `agent.py` defines a class `MyAgent(BaseAgent)`.
This example is the naive agent of notebook 2 (the shortest path around the islands, whatever the wind): it needs no file.
Add any file your agent needs (weights in `.npz`, a scikit-learn model in a pickle, helper modules):
open them in `__init__` with a path relative to `__file__` (`HERE` in `agent.py`).

```bash
# build the zip from this folder, and check it as Codabench will run it (with the share of the time budget)
python -m sailing_challenge.submission zip submission_template/ -o submission.zip
# evaluate it on the 20 fixed seeds of the training regime, with the exact code of Codabench
python -m sailing_challenge.submission evaluate submission.zip
```

What the evaluation does, locally and on Codabench:
- `MyAgent()` is created once; every race plays a fresh copy of it (`copy.deepcopy`),
  so nothing is remembered from one race to the next;
- `reset(env_info)` is called at the start of every race, then `act(obs)` at every step;
- an invalid action (`None`, not an integer, outside `0..8`) is played as STAY and counted;
- an exception ends the race (score 0); the next races are still played;
- the agent runs in its own process, which only receives the observations: it may read the files of the submission,
  nothing else; no subprocess; no network;
- the whole evaluation has a time budget: 1 740 s on the reference machine of the budget for the
  <!--set:seeds-->40<!--/set:seeds--> races of a phase, loading included; more on a slower machine, never less.
  When it runs out, the race in progress and the remaining ones score 0. `check` tells you which share of the budget
  your agent would use: aim for less than half.

Only `numpy`, `scipy`, `scikit-learn`, `gymnasium` and `matplotlib` are available on Codabench, in the versions of
`requirements.txt` (use the same versions locally: a pickled scikit-learn model depends on them).
