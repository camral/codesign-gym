# Optional example: policy search on a fixed embodiment

This directory illustrates one possible external learning algorithm. It searches
for output weights of a small reservoir policy using the cross-entropy method,
with a fixed embodiment and an optional recurrent state. It does not perform
joint morphology–policy optimization. Successful grasp learning with this
trainer has not been established.

Co-design algorithms may use their own policy representation, training
procedure and objective. Start with the
[public rollout example](../rollout.py) to connect one to the environment.

- `policy.py` implements the example policy and its checkpoint format.
- `train.py` performs fixed-embodiment policy search and writes checkpoints and
  evaluation reports.
- `evaluate.py` evaluates that example's checkpoints. Without `--checkpoint`, it
  runs the untrained initialization; this is only an interface smoke check.

From the repository root, with the continuum dependencies installed:

```bash
JAX_PLATFORMS=cpu python examples/continuum_manipulation/policy_search/train.py \
  --population 16 --iterations 20 --output continuum-policy.npz

JAX_PLATFORMS=cpu python examples/continuum_manipulation/policy_search/evaluate.py \
  --checkpoint continuum-policy.npz --output continuum-evaluation.json
```

Use matching benchmark configurations for training and evaluation (`--config`).
Use `--recurrent` to enable memory during training; the checkpoint preserves
those recurrent weights. Keep interface capacities consistent and use held-out
evaluation seeds. Both CLIs accept `--device`; evaluation can record an RTX
image with `--image` when the optional rendering dependencies and GPU are available.

The hand-tuned controller used in the recorded grasp videos is separate, under
[`tests/continuum_manipulation/fixtures/`](../../../tests/continuum_manipulation/fixtures/README.md).
These training scripts did not produce those controllers. The regression fixture
checks specific simulator scenarios and does not define the policy used by a
co-design algorithm.

The previous top-level `examples/continuum_manipulation/{train,evaluate,policy}.py`
files now live here. Use these explicit paths for the optional example. The
public environment and generic evaluator interfaces are unchanged.
