# Ornith-1.5-35B-A3B

A mixture-of-experts model on the `qwen35moe` architecture at its smaller size: 40 layers (30
gated delta-net, 10 gated attention), hidden size 2,048, and 256 routed experts per layer (top-8
active) plus one shared expert. It shares the GDN, attention, tokenizer, chat dialect and vision
stack with `qwen35`. What it supports next to the others: [models](index.md). Rounding and
quality: [precision](../precision/qwen35moe.md).

## Pack

One `.basalt` file (21.3 GiB) with the routed experts rounded to 4-bit NVFP4 on the GPU and the
MTP drafter included. The file is named by the pack's own metadata, so a community run records it
as `Ornith-1.5-35B-A3B`.

## Architecture

The `qwen35moe` architecture: 40 layers, hidden size 2,048, 16 query heads over 2 KV heads, 32
value heads, a GDN inner size of 4,096 and a time-step rank of 32, and 256 routed experts per layer
(top-8 active) plus one shared expert.

## Memory and cards

- **Single card only:** the routed experts are 16.88 GiB and the dense stack 4.02 GiB, and both fit
  beside the KV window on a 24 GiB card, so the experts stay on the card and no tier runs. Multi-GPU
  (`peer` and `split`) is refused.
- **Context:** 262,144 (the pack's own); `--max-context` sets it. Supports `--kv fp16` (default),
  `--kv int8`, `--kv nvfp4` and the experimental `--kv k8v5`.
- **Parallel slots:** `--parallel N` gives each slot its own KV cache and recurrent state; slots
  share the weights and draft in order.

## Drafting

On by default with the pack's MTP drafter (`--spec` default 8; `--spec 0` turns it off). Draft
steps run as CUDA graphs, and the draft head scores a reduced candidate vocabulary.

## Speed

`basalt-bench --community` on an RTX PRO 4000 Blackwell at its 145 W power limit, `--kv int8` and
a 66,661-cell context:

| Test | tok/s | Draft acceptance | Tokens per draft |
| --- | ---: | ---: | ---: |
| Prompt read, 16K tokens | 1,005.3 | | |
| Prompt read, 64K tokens | 936.2 | | |
| Decode, conversation | 287.8 | 69.8% | 1.8 |
| Decode, structured output | 370.3 | 84.5% | 3.5 |
| Decode, prose | 260.5 | 67.6% | 1.4 |

The [community row](../community/runs/ornith-1.5-35b-a3b/af138bb5e5dc.json) has the full run.

## Parity

Same architecture as the [122B](ornith-122b.md), so the precision page and the parity test are
shared: [precision](../precision/qwen35moe.md).

## Not measured

- The quality suite against a BF16 reference: no reference pack for this model.
- The expert tier: this model's experts fit the card, so a run of it does not exercise the tier's
  path. `--diag-force-tier` runs the tier anyway, to compare the two paths on the same geometry.
