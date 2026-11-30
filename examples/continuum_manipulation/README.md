# Continuum manipulation examples

Start with [`rollout.py`](rollout.py). The co-design algorithm chooses the
embodiment and supplies the policy and training procedure. This example shows
how to reset different designs in one heterogeneous batch, read observations,
and submit actions:

```bash
JAX_PLATFORMS=cpu python examples/continuum_manipulation/rollout.py --steps 10
```

Replace its constant tendon commands with your `policy(obs)`. They demonstrate
the action interface; they are not a grasp controller. Pass `--config` to select
the task and observation settings. The
[environment documentation](../../src/envs/continuum_manipulation/README.md)
describes the design schema, action masks, task rules, and reset behavior.

| Location | Purpose |
|---|---|
| [`rollout.py`](rollout.py) | Primary example for integrating an external co-design algorithm and controller |
| [`policy_search/`](policy_search/README.md) | Optional, explicitly scoped example of training/evaluating a policy on a fixed embodiment |
| [`tests/continuum_manipulation/fixtures/`](../../tests/continuum_manipulation/fixtures/README.md) | Hand-tuned grasp controller, scenes and recorded videos used for simulator regression checks |

The environment does not import either supporting controller. Its standard
reset/step API accepts the external algorithm's actions. For reporting, the
generic `envs.continuum_manipulation.evaluation.evaluate(env, policy, ...)`
helper accepts a callable policy with `reset(mask=None)`; it is independent of
the optional example's checkpoint format.
