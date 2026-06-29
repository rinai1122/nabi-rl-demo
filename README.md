# nabi-RL

A hands-on experiment session on **dopamine reward prediction error (RPE)** and
**temporal-difference (TD) learning**.

The demo reproduces the classic result of Schultz, Dayan & Montague (1997):
the phasic firing of midbrain dopamine neurons behaves like the TD reward
prediction error, `delta_t = r_t + gamma * V(t+1) - V(t)`.

## The three signatures

Running a plain TD(0) learner on a simple cue->reward conditioning task recovers
the three hallmark dopamine responses:

| # | Condition | Dopamine / RPE signature |
|---|-----------|--------------------------|
| 1 | Naive cue->reward pairing | RPE spikes at **reward** time |
| 2 | After learning | RPE spikes at **cue** time, ~0 at reward |
| 3 | Reward omitted | RPE dips **negative** at the expected reward time |

The agent uses the *complete serial compound* (CSC) representation: every
timestep after the cue is its own state, so value is learned as a function of
time-since-cue and the prediction error can migrate backwards in time.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook td_dopamine.ipynb
```

Then run all cells. The notebook prints the summary and renders two figures inline:

- the three canonical RPE traces side by side, and
- a trial x timestep heatmap showing the RPE peak migrating from reward to cue
  over the course of training.

## Files

- `td_dopamine.ipynb` — the full hands-on experiment (task, TD(0) learner, plots).
- `requirements.txt` — `numpy`, `matplotlib`, `jupyter`.

## References

- Schultz, Dayan & Montague (1997), *A neural substrate of prediction and
  reward*, Science 275:1593-1599.
- Sutton & Barto, *Reinforcement Learning: An Introduction* (TD learning).
