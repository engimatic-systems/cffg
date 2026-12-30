# Decision replay after an incident edit

Run `uv run pytest -s -q tests/test_edit_replay.py -m "slow or not slow"`
to repeat all eight cases. The short suite includes the two small cases
covering both precisions and both topologies. All scenarios live in tests.

Each run fits a shared prior, adds one plate member with impossible support
for reading 1 and splits a hidden category. The controller requests one action
every three ticks. A cue followed by its declared copy changes the next
request only on the informative link. Exhaustive state histories check the
belief. The local reading tests the prediction without deciding the action.

| Model | Held-out loss, nats | Joint FE, nats |
| --- | ---: | ---: |
| Original | 2.03548 | — |
| Changed emission | 0.66262 | 1.40741 |
| Weaker emission and strong habit | 1.05762 | 1.10812 |

The one-copy connected f64 values above use the same applied action and reading.
The joint energy includes the learned habit. Subtracting this signed term
restores the forecast difference for the two edits. The exact check uses
normalized predictions from the plug-in expected-log parameters of the tree.

## Rebuild cost

A new isolated interpreter reads the two bundles, checks package and kernel
identities and restores the same tick-3 checkpoint twice. It repeats the
ordinary observation and the contradiction on independent branches.
The elapsed measurements include process startup and both branches.
They are samples on the development host, with no cache flush or speed gate.
Bytes describe a single tight filter state including its parameters.

| Link | Precision | 1 initial copy + 1 | 10 initial copies + 1 |
| --- | --- | ---: | ---: |
| Disconnected | f32 | 472 B / 2.57 s | 1,336 B / 2.63 s |
| Disconnected | f64 | 840 B / 2.82 s | 2,388 B / 2.96 s |
| Informative | f32 | 528 B / 3.06 s | 1,392 B / 3.13 s |
| Informative | f64 | 936 B / 3.00 s | 2,484 B / 3.13 s |
