# III.3 · Initial conditions and training

[Status and custody](COMPOSITIONAL.md) · [Sealed material](COMPOSITIONAL_DATA.md) · [Protocol](COMPOSITIONAL_PROTOCOL.md) · [Reproduction](OPERATIONS.md#iii3-evidence)

## Three identities at 49,161

The last Binding state, the migrated Deliberation state and the III.3 fork have the same application count. The first has a different parameter inventory. The last two have identical weights, optimizer state, learning rates, cursor, next batch and loss. They have distinct provenance. The fork uses the original tensor inodes. No optimizer application was used to create it.

| State | Parameters | Checkpoint |
| --- | ---: | --- |
| Binding | 79,968,063 | `65e14774a1ab1053bb1b5f008d6b0cf15d283a39007796e0b8843d077535943f` |
| Migrated III.2 | 82,051,792 | `a0c8e6d44ce74cb34ecae304a453dce55f525791c9cb27d6a92ca8d540d569c2` |
| III.3 fork | 82,051,792 | `17764255832ebb57bbe5694a1d73199b7111e2f8d751e4a847e39c83431f4b48` |

### Native verification

Row 468 checked the original 136 model tensors and 194 optimizer leaves on Metal. Text index 18,823 at recurrent depth one reproduced a next loss of 3.5240988731384277. Cached and complete prompts agreed within the registered tolerances. Depths one, two and three wrote at passes one, two and two.

A real batch containing a full program produced eighth-slot gradient norms of 0.375355 for the opcode, 0.744840 for the left address and 0.697548 for the right address. The original model selected one write on the supplied-marker check for the eight-write example. These gradients establish that supervision reaches the final slot. They give no accuracy guarantee.

## Origin assessment

Row 469 evaluated the [migrated model](../figures/iii-compositional-origin.json) before any successor application. The [earlier measurement](../figures/iii-deliberation-baseline.json) used the Binding model. Both models saw the same 768 Standard scenarios and the same 768 separate transfer scenarios. Each column retains the original definitions for its panel.

| Panel and checkpoint | Clean numerical /896 | Current /128 | Unneeded calls /1,216 | Supported /1,408 | Verified /1,472 | Pooled BPB | Python BPB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard · Binding | 686 | 68 | 2 | 871 | 1,472 | 1.402536 | 1.264767 |
| Standard · Migrated | 685 | 68 | 2 | 876 | 1,472 | 1.402536 | 1.264767 |
| Transfer · Binding | 567 | 71 | 164 | 914 | 1,472 | 1.402536 | 1.264767 |
| Transfer · Migrated | 567 | 69 | 164 | 911 | 1,472 | 1.402536 | 1.264767 |

### Paired change at migration

A gain is a request that first succeeds after migration. A loss is the reverse. The changes and intervals are in percentage points. Intervals use 2,000 resamples of whole scenarios in the registered strata. Each retrieval contrast covers 336 roots and each calculation contrast covers 64.

| Panel and request | Gains | Losses | Ties | Change | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard · Retrieval | 0 | 1 | 895 | -0.11 | [-0.33, +0.00] |
| Standard · Current calculation | 1 | 1 | 126 | +0.00 | [-2.34, +2.34] |
| Transfer · Retrieval | 0 | 0 | 896 | +0.00 | [+0.00, +0.00] |
| Transfer · Current calculation | 1 | 3 | 124 | -1.56 | [-4.69, +1.56] |

This measurement combines every change present at the III.2 migration, including the writer commitment point. Comparing III.3 with [frozen III.2](DELIBERATION_RESULTS.md) at 76,369 holds that migration fixed. The two origin models have similar scores here. The much larger Standard retrieval deficit observed at the III.2 endpoint developed over the subsequent trajectory. These data cannot isolate its cause.
