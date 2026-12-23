# What can an application do with the existing CFFG engine?

This protocol precedes data collection for cn-9y6j. The starting revision is
`bc4868af`. Public examples from [hybrid-aif](https://github.com/noumenal-labs/hybrid-aif/tree/1ec05fb890b0b1f2cba1d930908d88d4cc9e22e7/examples)
supply the Boat and Rover references. Adaptive Robot comes from `examples/adaptive_robot.py`.

The [North Star](../../docs/NORTH_STAR.md) asks how much cognition can run under a
faithful free-energy regime. Keep sensors, environments, policy proposals and
history management in a downstream research package under `experiments/`.
Treat every correction to an engine score as a separate, inspectable quantity.
Classify each limitation as mathematical, engine, public interface or application.
Changes to the installed package are outside this experiment.

## Questions and controls

| Task | Hidden state and observation | Decision and baseline | Evidence that matters |
|---|---|---|---|
| A. Beacon identification | Gate identity and noisy camera features. Training fraction for east is 90%, deployment 10%. Also test a continuous noisy position sensor. | Report a belief. Compare naive posterior reuse, training-prior removal and a model with known noise. | Held-out log loss, calibration, Gaussian moments and agreement with independent Bayes updates under changed priors. Include missing readings and exact zeros. |
| C. Sudden current reversal | Position, east/west tide, position fix with SD 0.3. Two forced flips, unknown to the filter. | Fixed 12-tick script from the earlier comparison. No control credit. | All total capacities 2 through 16 against every switching history, seeds 20–35. Separate compilation from synchronized warm timing. Check float32, impossible evidence and a bound counterexample. |
| B. Boat | Noisy position and unknown persistent current. | Compare the 27 three-step anchor/drift/run sequences. Extend with bounded thrust. | Control for the original objective. Test mixed actions against restricted commands on matched conditions. |
| B. Solar Rover | 256 possible cells, eight battery bands and three terrain classes. | Four sectors or three chargers, 343 plans at 12 scheduler snapshots. Add a continuous approach command. | Score and first-option agreement with the original scheduler. Evaluate approach error separately from map value. |
| B. Adaptive Robot | Position and velocity, uncertain calibration, missing sensor, applied drives. | Two bounded motor commands. Compare the shipped rolling demo with independent integration. Then add gear choice. | Command and log evidence error, feasible controls and held-out target error. Keep learned and initial dynamics distinct. |
| Joint rescue | A drifting target disappears near two visually similar gates. A camera cue arrives before a noisy range fix. | Dispatch to one gate with bounded continuous trim. Compare removing prior correction, merging histories early and fixing trim. | Paired miss distance and capture rate on unseen sensor draws. Report ties and adverse results. |

## Decision rules

* Split training, calibration and evaluation before fitting. Use fixed, distinct random streams.
  Use the same held-out draw for every competitor in a comparison. Hidden truth
  and future readings may enter evaluation only. Keep reference tasks separate
  from mission extensions. Avoid extrapolating from simulated trials to field reliability.
* Report numerical tolerances, units, timing boundaries and work budgets. Show
  disagreement with independent small cases. Fail on a non-finite score or an
  uncertified solve. Keep a model's free energy separate from task utility,
  parameter penalties, information terms and unknown observation constants.
* A downstream prototype earns a draft promotion ticket only with a reproducible
  benefit beyond roundoff, a clear failure mode and a credible path to a reusable
  primitive. A local compression bound alone cannot justify a global ledger claim.
  Even a positive result leaves production changes for a separate decision.
