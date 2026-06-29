"""
Hands-on demo: Dopamine reward prediction error (RPE) and TD learning.

Reproduces the classic Schultz / Montague / Dayan (1997) result that the
phasic firing of midbrain dopamine neurons behaves like the temporal-difference
(TD) reward prediction error delta_t.

Three signatures of the dopamine RPE are recovered from a plain TD(0) learner:

  1. Naive cue->reward pairing: the RPE spikes at REWARD time.
  2. After learning:            the RPE spikes at CUE time, and is ~0 at reward.
  3. Reward omission:           the RPE goes NEGATIVE at the expected reward time.

The agent uses the "complete serial compound" (CSC) stimulus representation:
every timestep following the cue is its own state, so value can be learned as a
function of time-since-cue.

Run:
    python td_dopamine.py            # prints a summary, saves figures/

Author: rinai1122 -- nabi-RL hands-on session.
"""

from __future__ import annotations

import os
import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")  # headless: just save files
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except Exception:  # pragma: no cover - plotting is optional
    HAVE_MPL = False


# --------------------------------------------------------------------------- #
# Task definition
# --------------------------------------------------------------------------- #
N_STEPS = 16        # timesteps in one trial
CUE_T = 4           # timestep at which the conditioned stimulus appears
REWARD_T = 10       # timestep at which reward is delivered
REWARD_SIZE = 1.0


def make_trial(rewarded: bool = True) -> np.ndarray:
    """Return the reward vector r_t for a single trial."""
    r = np.zeros(N_STEPS)
    if rewarded:
        r[REWARD_T] = REWARD_SIZE
    return r


# --------------------------------------------------------------------------- #
# TD(0) learner with a complete-serial-compound representation
# --------------------------------------------------------------------------- #
class TDLearner:
    """Tabular TD(0) over time-since-cue states.

    State s = timestep index (0..N_STEPS-1). Before the cue the agent is in a
    null state whose value is pinned to 0, so prediction only rides on the cue.
    """

    def __init__(self, alpha: float = 0.3, gamma: float = 0.98) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.V = np.zeros(N_STEPS)

    def value(self, t: int) -> float:
        if t < CUE_T or t >= N_STEPS:
            return 0.0  # null state outside the cue->reward window
        return float(self.V[t])

    def run_trial(self, r: np.ndarray, learn: bool = True) -> np.ndarray:
        """Play one trial, return the per-timestep RPE delta_t."""
        deltas = np.zeros(N_STEPS)
        for t in range(N_STEPS):
            v_t = self.value(t)
            v_next = self.value(t + 1)
            delta = r[t] + self.gamma * v_next - v_t
            deltas[t] = delta
            if learn and CUE_T <= t < N_STEPS:
                self.V[t] += self.alpha * delta
        return deltas


# --------------------------------------------------------------------------- #
# Experiment
# --------------------------------------------------------------------------- #
def run_experiment(n_train: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    agent = TDLearner()

    # Snapshot of the RPE trace on the very first (naive) trial.
    naive_delta = agent.run_trial(make_trial(rewarded=True), learn=True).copy()

    # Train to convergence on rewarded trials.
    delta_history = [naive_delta]
    for _ in range(n_train - 1):
        d = agent.run_trial(make_trial(rewarded=True), learn=True)
        delta_history.append(d.copy())
    trained_delta = delta_history[-1]

    # Probe trial 1: normal reward, no learning -> RPE has moved to the cue.
    probe_reward = agent.run_trial(make_trial(rewarded=True), learn=False)

    # Probe trial 2: reward OMITTED -> dip below zero at expected reward time.
    probe_omit = agent.run_trial(make_trial(rewarded=False), learn=False)

    return {
        "agent": agent,
        "naive_delta": naive_delta,
        "trained_delta": trained_delta,
        "delta_history": np.array(delta_history),
        "probe_reward": probe_reward,
        "probe_omit": probe_omit,
    }


def summarize(res: dict) -> None:
    naive = res["naive_delta"]
    probe = res["probe_reward"]
    omit = res["probe_omit"]

    print("=" * 60)
    print("Dopamine RPE / TD-learning demo  (nabi-RL)")
    print("=" * 60)
    print(f"cue at t={CUE_T}, reward at t={REWARD_T}\n")

    print("1) Naive trial   -> RPE peaks at REWARD time")
    print(f"   argmax delta  = t={int(np.argmax(naive))}  "
          f"(delta={naive.max():+.3f})")

    # Cue onset shows up at the null->cue transition, i.e. CUE_T - 1, since
    # delta_t = r_t + gamma*V(t+1) - V(t) charges the step *into* the cue state.
    cue_onset = CUE_T - 1
    print("\n2) After learning (rewarded probe) -> RPE peaks at CUE onset")
    print(f"   delta at cue onset (t={cue_onset})  = {probe[cue_onset]:+.3f}")
    print(f"   delta at reward    (t={REWARD_T}) = {probe[REWARD_T]:+.3f}")

    print("\n3) Reward omission probe -> RPE dips NEGATIVE at expected reward")
    print(f"   delta at reward (t={REWARD_T}) = {omit[REWARD_T]:+.3f}")
    print("=" * 60)


def make_figures(res: dict, outdir: str = "figures") -> None:
    if not HAVE_MPL:
        print("(matplotlib not available -- skipping figures)")
        return
    os.makedirs(outdir, exist_ok=True)
    t = np.arange(N_STEPS)

    # Figure 1: the three canonical RPE traces.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    panels = [
        ("Naive: RPE at reward", res["naive_delta"], "tab:blue"),
        ("Learned: RPE at cue", res["probe_reward"], "tab:green"),
        ("Omission: negative dip", res["probe_omit"], "tab:red"),
    ]
    for ax, (title, delta, color) in zip(axes, panels):
        ax.axhline(0, color="0.7", lw=0.8)
        ax.bar(t, delta, color=color, width=0.8)
        ax.axvline(CUE_T, color="0.5", ls=":", lw=1)
        ax.axvline(REWARD_T, color="0.5", ls="--", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("timestep")
    axes[0].set_ylabel("RPE  delta_t")
    fig.suptitle("Dopamine reward prediction error reproduced by TD(0)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    f1 = os.path.join(outdir, "rpe_traces.png")
    fig.savefig(f1, dpi=130)
    plt.close(fig)

    # Figure 2: the RPE peak migrating from reward to cue over training.
    hist = res["delta_history"]
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(hist, aspect="auto", origin="lower",
                   cmap="RdBu_r", vmin=-1, vmax=1,
                   extent=(0, N_STEPS, 0, hist.shape[0]))
    ax.axvline(CUE_T, color="k", ls=":", lw=1, label="cue")
    ax.axvline(REWARD_T, color="k", ls="--", lw=1, label="reward")
    ax.set_xlabel("timestep")
    ax.set_ylabel("trial")
    ax.set_title("RPE peak migrates from reward -> cue")
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax, label="delta_t")
    fig.tight_layout()
    f2 = os.path.join(outdir, "rpe_migration.png")
    fig.savefig(f2, dpi=130)
    plt.close(fig)

    print(f"saved {f1}")
    print(f"saved {f2}")


if __name__ == "__main__":
    res = run_experiment()
    summarize(res)
    make_figures(res)
