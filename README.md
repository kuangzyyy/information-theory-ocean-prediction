# Does an ocean world model use action information?

Reproducible CPU-only experiment for an information theory course. **This is a
synthetic 10×10 grid simulator, not ocean observations.** Generated trajectories
and all predictions/figures are results of the committed Python program.

## Reproduce

Tested with CPython 3.9.6 on Windows. In a clean environment:

```sh
python -m pip install -r requirements.txt
python experiment.py
python -m unittest -v test_experiment.py
```

The seed is 50; independent fixed streams use 51 (trajectory split), 52
(conditional action permutation), 53 (trajectory bootstrap), and 54
(permutation diagnostic). The 200 trajectories have 40 transitions each.
There are 140/30/30 trajectories for train/validation/test; trajectory IDs are
disjoint. Only training transition counts are fitted; validation cross-entropy
selects smoothing; all three test models predict exactly the same test targets.

## Simulator

State is grid coordinate (x,y), encoded as 10y+x. Actions 0,1,2,3 are
east, north, west, south, chosen independently and uniformly. Each command is
executed with probability 0.85; otherwise its commanded displacement is zero.
Independent conditional on current position, drift is stationary with
probability 0.30, dominant clockwise direction with 0.50, opposite with 0.05,
and each transverse direction with 0.075. The dominant direction changes by
quadrant. The two displacements are added, and coordinates are clipped to the
grid. The simulated execution flag and drift are recorded for checking the
generator but are not prediction inputs.

## Three models and controls

* State only: smoothed conditional transition frequency q(S'|S), with a common
  uniform prior over physically reachable next positions.
* Correct action: q(S'|S,A), with hierarchical smoothing toward the state-only
  estimator.
* Shuffled action: same action-conditioned estimator, but actions permuted
  separately inside each current-state stratum and each data split. This preserves
  P(A|S) in each split but breaks the action/next-state alignment. Smoothing
  for both action-conditioned variants is selected by validation only.

We report top-1 accuracy and cross-entropy in bit/step (log base 2). Confidence
intervals are percentile bootstraps of complete held-out trajectories, not
independent individual transitions. The plug-in conditional mutual information
is compared with 499 within-state permutations; the permutation rank is a
diagnostic, not a formal independent-sample causal test, because transitions
within a trajectory are serially related. A separate exact calculation by
enumerating simulator transitions is weighted by the test-state frequency and
used only as an interpretive reference, never as the fitted predictor.

## Files

* `experiment.py`: simulation, model fitting, validation, held-out metrics,
  conditional mutual information, permutation diagnostics, oracle, trajectory
  bootstrap, Python figures and run summary.
* `test_experiment.py`: basic unit tests for transition probabilities, seed
  reproducibility, trajectory split, information identities, and shuffling.
* `data/trajectories.csv`: generated transitions including grouping/partition and
  diagnostic simulator fields. It is recreated on every run.
* `results/summary.json`: exact numerical results and environment, including
  SHA-256 of the CSV.
* `results/model_metrics.csv`, `test_predictions.csv`: aggregate metrics and
  test-level losses/accuracy, paired by transition.
* `results/validation_smoothing.csv`: validation-only smoothing search.
* `results/permutation_null.csv`, `state_information.csv`,
  `oracle_sensitivity.csv`: raw numerical evidence behind diagnostics.
* `results/shuffle_labels.npz`: action labels used in each shuffled split.
* `results/figures/`: Matplotlib PDF/PNG figures with black-and-white styling.
* `run.log`: successful run output, including checks.

The simulator's physics are deliberately simplified. The experiment supports
an action-information claim **within the specified simulator only**, not a
validated real-world autonomous vessel model.
