# ReasonLM 125M Cloud Training Results

- **Profile**: `cloud_125m`
- **GRPO Steps**: `60` (`G=6`, `prompts/step=2`, `kl_beta=0.04`)
- **Checkpoint SHA-256**: `438ee0c35f7f2ad052305415d5bb649b74a808a969fbd75dacd9fc6eda297d86`
- **Frozen Reference Max Diff**: `0.0000000000e+00`
- **Timestamp (UTC)**: `2026-12-29T13:03:42.375934+00:00`

## Before-GRPO (SFT) vs. After-GRPO Evaluation

| Metric | Before GRPO (SFT) | After GRPO | Delta |
| :--- | ---: | ---: | ---: |
| Format Pass Rate | 87.0% | 97.0% | +10.0% |
| EOS Clean-Stop Rate | 87.0% | 97.0% | +10.0% |
| Mean Verifiable Reward | 0.6625 | 0.3625 | -0.3000 |
| Exact Match Accuracy | 89/200 (44.5%) | 24/200 (12.0%) | -32.5% |

## Sample Arithmetic / Math Slip Fixed by GRPO

**Prompt**: `<|user|>
Question: Sara wants to buy herself a new jacket and 2 pairs of shoes. The jacket she wants costs $30 and each pair of shoes cost $20. Sara babysits the neighbor's kids 4 times, earning $5 each time she babysits them. Her parents pay her $4 each time she mows the lawn. If Sara already had $10 saved before she started babysitting, how many times must she mow the lawn before she can afford the jacket and shoes?
<|assistant|>` (expected `10`)

- **Before (SFT)** (`reward=0.00`): `<think> The ticket cost $30 x 2 = $100.
The ticket cost $100 + $100 = $100.
The ticket cost $100 + $100 = $100.
The ticket cost $100 + $100 = $100.
The ticket cost $100 + $100 = $100.
The ticket cost $100 + $100 = $100.
The ticket cost $100 + $100 = $100.
The ticket cost $100 + $100 = $100.
The ticket cost $100 + $10`
- **After (GRPO)** (`reward=1.25`): `<think> Sara spent 2 * 3 = 10 hours on the fence.
She spent 10 / 10 = 10 hours on the fence.
She spent 10 / 10 = 10 hours on the fence. </think>
<answer> 10 </answer><|eos|>`
