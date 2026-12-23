# Verifiable-reward gate and matched control

## Cahokia IV

Assembly uses [one bounded supervised phase](iv/BUILD.md#evaluation-and-delivery) after viable pretraining. Any use of generated answers needs strict verification and sufficient successful diversity inside the existing allocation. No general reinforcement-learning sweep is authorized. The methods below are historical.

## Cahokia II

The [single trajectory](cahokia-ii.md#training-protocol-and-later-stages) has not reached reward learning. Require a verified outcome, observed reward variation within problems and a measured compute allowance before considering this stage. No separate SFT control or comparison claim is planned.

The first 32-case development check used one greedy answer per prompt and depth. One exact answer across prompts supplies no estimate of within-prompt reward variation. Zero generated calls also leaves the execution reward untested. Continue the current supervised event stream. [Observed results](research-report.md#prediction-and-autonomous-behavior)

## Cahokia I and shared infrastructure

The branch point is a pinned common instruction-tuned checkpoint. The reward probe uses training generator families and the fixed tokenizer. It keeps the development and final capability panels outside the training distribution.

```sh
uv run cahokia probe-reward COMMON_CHECKPOINT PROBE_NAME
uv run cahokia prepare-reward-control PROBE_RECEIPT COMMON_CHECKPOINT
uv run cahokia launch-reward-control SUPERVISED_RUN COMMON_CHECKPOINT
uv run cahokia launch-policy POLICY_RUN COMMON_CHECKPOINT PROBE_RECEIPT
```

The probe samples four unaided answers on each of 24 prompts at both Fast and Standard depth. It records exact success, invalid output, mixed success/failure groups, sampled lengths and log probabilities, rollout time, grading time, and mixed groups per minute. It requires at least five mixed groups and a 20% mixed-group share. The mixed-group rate must support at least 20 updates while reserving half of a six-hour allocation for reference scoring and optimization. The faster qualifying depth is selected. If neither depth qualifies, the probe tries shorter decision-only prompts once. A second failure records a negative feasibility result and selects the verified-gold supervised path.

The supervised control starts from the same common checkpoint and uses the selected training distribution with gold strings. The policy receives only a binary exact-verifier score. The finite corpus or update target may finish inside the six-hour ceiling. Use matched elapsed-time snapshots for a final recipe comparison, record the actual branch hours, and preserve both branch starting conditions.

The policy branch generates fresh groups at the selected depth. It skips groups without reward variation and records the sampled tokens, sampling temperature, and behavior log probabilities. Teacher-forced ratios use the same depth and allowed outputs as generation. Only sampled assistant tokens, including an emitted end marker, contribute to the gradient. The frozen common checkpoint supplies a reference pass through the same model object with mapped weights. Each run tracks rollout and grading costs, reference scoring, optimizer time, response lengths, an entropy proxy, clipping, and reference divergence. It pauses on nonfinite gradients, invalid-output streaks, or excessive replay or reference divergence. Recovery binds the accepted update and next task cursor.

The design applies clipped group-relative gains and a reference penalty. A fixed token denominator per group avoids weighting short failures more than long ones. This is a small local comparison, with generated training-only tasks and a separate held-out panel. No policy branch has been run yet. A depth transfer result needs all three depths evaluated from both trained branches. [DeepSeekMath v3](https://arxiv.org/abs/2402.03300v3) · [GRPO length bias analysis](https://arxiv.org/abs/2503.20783v2)
