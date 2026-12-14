# Cahokia III operating procedure

**Development only.** No campaign window is open. The following commands describe future operator decisions. Use the approved, clean checkout on the Mac. Keep the existing campaign home outside Git. Never point it at a new empty directory to obtain time or storage. No historical run name is accepted.

## Read-only commands

```sh
uv run --frozen python -m cahokia.iii inventory
uv run --frozen python -m cahokia.iii status
uv run --frozen python -m cahokia.iii run-report
uv run --frozen cahokia campaign-report
uv run --frozen python -m cahokia.iii storage
```

Status shows run and global lock ownership, progress age, heartbeat age when available, last published update, upcoming cursor and time left. A free worker lock with stale active status means interruption. The ledger records attempts, including startup failures. An open row with released ownership requires investigation. The inherited lock spans the qualification restart. The campaign lock covers each charged attempt. Do not start another workload in the gap.

The report traces the durable chain through the per-attempt applied journals, including separate opening rehearsals. An uncovered tail can include work that will be replayed on explicit recovery. Count every attempt against elapsed budget. Use `uv run --frozen python -m cahokia.iii inspect` with released compute. It reports an empty inventory before initialization. After publication it checks generation files, optimizer counters, tensor identities, corpus and receipts on CPU. Missing registration with existing artifacts or missing rolls after an applied journal entry requires investigation. `--recover` cannot initialize over that evidence. Do not run heavy inspections alongside a worker.

## Before qualification

Review [data admission](DATA.md), stage only approved local inputs and obtain separate approval for the exact data plan before the build. Use `inspect-data NAME` and `audit-events NAME` on the immutable output. Preserve group exclusions and attribution. Require at least 24 independent development groups per domain, an approved inflation ratio and enough integral 4,096-target updates for every stage. Choose the **whole** planned natural target count when registering the lineage. No part of that plan is an authorization to train.

### Proposed first release

No III input has been staged. Under the remaining time ceiling, consider a plan of **201,326,592 natural targets** (49,152 text updates). A 600-second opening leaves about 85,099 shared broad seconds. Finishing this plan inside them requires roughly 2,366 charged targets/s before any additional interruptions. Previous II measurements of 2,448–2,909/s are planning references. III throughput is unknown. The earlier 1.128B projection would require over 13,250/s or a separate time decision. Decide before registration because the target count controls stage boundaries and decay. No ordinary training is included here.

1. Seek approval to acquire and stage up to 2 GiB of [rights-reviewed local inputs](../data.md#candidate-data-for-a-clean-start). Start with educational, encyclopedic, Python and math target shares of 55/20/15/10 after the ramp, 8 MiB of tokenizer training material per domain, 24 independent development groups each and disjoint exclusions. Preserve all previous lineages. Obtain the independent commitment before preparation if the protected final tier will be used.
2. Review the exact catalog, hashes, attribution, sufficiency and `data-plan` digest. Propose up to 1.5 GiB build peak and 1,800 charged seconds for the CPU build. These are ceilings. Source yield and actual build duration are unmeasured. Require a new decision on a shortfall. Do not substitute domains or reduce the target count automatically.
3. Require a completed build receipt, acceptable inflation and a successful procedural audit. Review a **separate** opening digest for at most 600 seconds and 64 applications across both processes. Stop on proof or at the first limit. Include checkpoint, restore and calibration time. The initial request does not cover broad updates or review jobs.

Run the following in order only after the corresponding approvals. Each shell variable must contain the exact independently approved digest.

```sh
uv run --frozen python -m cahokia.iii capacity --input-mib 2048 --build-mib 1536 --evidence-mib 1024
uv run --frozen python -m cahokia.iii data-plan opening --seconds 1800
uv run --frozen python -m cahokia.iii build-data opening --seconds 1800 --approve "$APPROVED_DATA_DIGEST"
uv run --frozen python -m cahokia.iii inspect-data opening
uv run --frozen python -m cahokia.iii audit-events opening
```

With a reviewed release, generate the separate Metal proposal.

```sh
uv run --frozen python -m cahokia.iii propose-qualify --data opening --targets 201326592 --seconds 600 --updates 64
```

Proposals check the exact source, environment, data, configuration, current head, prior attempt, ledger and storage. A proposal alone neither initializes weights nor opens a ledger row. Review its `approval_required` digest, limits and parent before deciding. Any changed input or another ledger attempt invalidates it. An operation consumes that exact authorization once.

```sh
uv run --frozen python -m cahokia.iii start --approve "$APPROVED_DIGEST"
uv run --frozen python -m cahokia.iii status
```

The optional `--foreground` on start waits for the managed worker. Logs are private. Only for an intended stop, use `uv run --frozen python -m cahokia.iii pause`. Wait for both locks to clear. SIGTERM, SIGINT or SIGHUP request a boundary stop. Never edit status, admission, receipts, ledger or tensors. An operator pause spends the authorization. Subsequent windows always require a fresh digest. After failure or interruption, inspect the latest generation and uncovered tail and acknowledge with `--recover` on a new proposal. Omit `--data` and `--targets` once the run is registered. The worker refuses a silent rollback. Preserve a damaged or orphaned generation for investigation.

## Hardware proof

Qualification is a bounded opening on the **one real trajectory**. It charges both campaign and shared broad time. It tests initialized inventory and optimizer, causal and cached forward paths, irregular resets and local-window rollover, all-depth natural and event differentiation, finite gradients and active specialized pathways. The 16 fixed verified opening rows repeat separately from fresh events. Neither broad cursor moves. Initialization and the first applied update each get a durable checkpoint. A fresh interpreter under the same run lock verifies exact model and optimizer state, rates, next batch, learning-rate fraction, depth and loss. A first continuation save covers the next update. The two ledger rows share one absolute deadline and one update ceiling.

After at least four steps require loss on those same rows at most 1.0 and at most 20% of the pre-update value. Verify both rolls and retain the opening pin. No further opening steps beyond 64. The predicate is only an engineering check for trainability. Failure or exhaustion grants no continuation. Each decision stops at the earliest update, stage, resource, pause or time limit. Time checks reserve an exit margin between bounded operations. A synchronous Apple kernel or filesystem operation cannot be preempted mid-call. Charge actual elapsed time, including failures and any overrun.

Restore replaces the MLX optimizer dictionaries. The worker resolves the complete initialized state before capturing any update kernel. A stale binding fails before gradient calculation. Each passing opening checkpoint binds its earlier restore identity, proof leg and measured loss. The opening pin and closed ledger outcome must agree before `qualified.json` can appear. Status separates `opening_passed`, `confirmation_pending` and `qualified`.

If publication stops after a verified passing roll but before completion, preserve both rolls, inspect the attempt and release both locks. A new operator decision on `propose-confirm --recover --seconds N` allows **zero** updates. It verifies the original proof and earlier fresh restore, independently restores the same head, reproduces its next batch and loss as well as the fixed opening loss, checks both rolls and creates or verifies the same pin. It cannot rescue a failed opening criterion or extend the 64-step ceiling. This read-only action consumes campaign time. Broad training still requires a separate decision.

## Later decisions

Every command below is a separate future proposal or private local action. They cannot inherit qualification approval.

- `propose-train --seconds N --updates U` needs verified opening evidence and a healthy parent. `--promotion REPORT` additionally requires the current Standard development report and the applicable stage predicates and natural exposure band. Without that evidence training stops at its stage ceiling. Rolling publication occurs at the first continuation step, then at least every 20 active minutes and at a normal exit. Periodic Standard health checks include routing and writer retention after 30 minutes of accumulated optimizer work. They cannot qualify a stage.
- `propose-review --seconds N --tier science --depth 2 --split development --message native` uses [the registered review](EVALUATION.md). Use `results REPORT` and `compare BEFORE AFTER` after completion. Use `--tier health`, `--tier early` or `--tier intermediate` for fixed smaller tiers. Smaller panels, transfer, support, other depths and message controls are diagnostic. Reports contain private information and remain outside Git.
- `propose-export --seconds N --export NAME` requires successful opening evidence and an unused name. The export contains independently copied FP32 weights, tokenizer, configuration, program source and an identity manifest. The exact runtime implementation is also required. The optimizer stays in recovery storage.
- After a further operator decision, `demo NAME --approve-bundle SHA256 --seconds N --depth 2 --limit 64` reads one local request on stdin. Optional `--elapsed`, `--utc` and `--event` supply causal clock inputs. Missing time stays missing. Uses the exclusive ledger and native Metal with unrestricted generation. The verification status, generated text and program are private. A sealed bundle does not establish learned capability.

Power and thermal telemetry never change machine settings. The 11 GiB MLX allocation guard, sustained memory and swap gates, 41,843,545,600-byte III project cap, 2 GiB temporary room and 15 GiB system reserve still apply. The historical budget remains 168 total and 86 shared broad hours. No command resets either ceiling.

## Interrupted publication and milestone retention

With both locks released, `repair` produces a digest-bound plan. A lost or stale pointer can be advanced to a fully verified roll. Only a physical file checksum error with an independent publication receipt can select the preceding roll. That roll must be the exact parent and its full journal prefix and tensor state must verify. The plan reports uncovered attempted rows. A corrupt milestone, an untraceable parent, incompatible source, duplicate steps or malformed pointer requires independent investigation. Do not edit files. On explicit approval, `repair --approve DIGEST` publishes the verified pointer and moves any damaged child to private quarantine without deleting it. The quarantine still counts against storage. Keep all attempt charges. Repair grants no training window.

`pin NAME` plans one immutable research pin for the latest authenticated generation. Check the storage projection after both recovery rolls rotate. Only after approval use `pin NAME --approve DIGEST`. The reserved `opening` pin is managed inside qualification. Both maintenance commands exclude competing compute and write an immutable record before applying a change.

The [protected final tier](EVALUATION.md#protected-final-tier) has no ordinary review switch. It requires a precommitted catalog, a separately held release and its own final-stage authorization. Its one-use receipt also covers failed startup.

## Before staging inputs

On December 14 the operator approved an increase of 15 GB (15,000,000,000 bytes) over the historical 25 GiB. III enforces the resulting 38.96984 GiB ceiling across the entire campaign home. The archival CLI keeps its original 25 GiB default. No automatic space allocation occurs. Use `storage --additional-mib N` for live dry runs with a nonzero exit on insufficient space. The independent temporary reserve is always included.

For the [capacity estimate](#proposed-first-release), supply only growth **above current allocation**. Use zero for already staged input. This read-only estimate for the first release charges the entire build peak as if it persisted, three complete tensor inventories with 1 MiB each for headers and receipts, and 64 × 8 KiB for opening steps. It keeps the independent 2 GiB temporary allowance and 15 GiB physical floor. The evidence figure is a scenario for subsequent journals and reviews. A later full export or additional retained milestone needs its own measured space. Recheck immediately before any decision.

A new, empty run reserves two rolling generations plus the opening pin. Later decisions count actual tensor hard links. An unlinked live roll is replaceable. A roll still sharing a milestone inode is not reclaimable when it rotates. Already separate retained files are in the physical project total. The oldest roll survives through logical verification of its replacement.

## Initial calibration identity

The worker hashes the initialized model and complete optimizer before and after the read-only preflight. Production requires compiled BF16 Metal observations from both streams, registered microbatch shapes and all three depths. The initial decision, ledger row, geometry, pre-update opening loss, checks and tensor digests are bound in a private calibration receipt. Its digest travels through every managed boundary. Recheck it before continuing, inspecting or certifying. An interrupted preflight cannot qualify an opening. A CPU rehearsal has no authority over this path.
