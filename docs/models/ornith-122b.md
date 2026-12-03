# Ornith-1.5-122B

A mixture-of-experts model on the `qwen35moe` architecture at its largest size: 48 layers (36
gated delta-net, 12 gated attention), hidden size 3,072, and 256 routed experts per layer (top-8
active) plus one shared expert. It shares the GDN, attention, tokenizer, chat dialect and vision
stack with `qwen35`. What it supports next to the others: [models](index.md). Rounding and
quality: [precision](../precision/qwen35moe.md).

## Pack

One `.basalt` file (68.1 GiB) with the routed experts rounded to 4-bit NVFP4 on the GPU and the
MTP drafter included. The file is named by the pack's own metadata, so a community run records it
as `Ornith-1.5-122B`.

## Architecture

The `qwen35moe` architecture: 48 layers, hidden size 3,072, 32 query heads over 2 KV heads, 64
value heads, a GDN inner size of 8,192 and a time-step rank of 64, and 256 routed experts per layer
(top-8 active) plus one shared expert.

## Memory and cards

- **Single card only:** the routed experts are 60.75 GiB, 38.6 GiB more than the card holds, so
  engine runs the expert tier (46 experts a layer stay on the
  card and the remaining 210 a layer in host RAM (49.8 GiB), and the [memory floors](../running.md#memory-floors)
  set what it leaves the machine. Multi-GPU (`peer` and `split`) is refused.
- **Host RAM:** the tier's host tier takes 49.8 GiB, and the token embedding takes a further
  1.42 GiB in page-locked host RAM.
- **Context:** 262,144 (the pack's own); `--max-context` sets it. Supports `--kv fp16` (default),
  `--kv int8`, `--kv nvfp4` and the experimental `--kv k8v5`.
- **Parallel slots:** `--parallel N` gives each slot its own KV cache and recurrent state; slots
  share the weights and draft in order.

The tier's placement follows the free memory, so a run whose pack is not yet in the page cache can
leave experts on the SSD. A community run needs every expert in VRAM, the peer GPU or RAM, and
the run is refused otherwise.

## Drafting

On by default with the pack's MTP drafter (`--spec` default 8; `--spec 0` turns it off). Draft
steps run as CUDA graphs, and the draft head scores a reduced candidate vocabulary.

## Speed

`basalt-bench --community` on an RTX PRO 4000 Blackwell at its 145 W power limit, `--kv int8` and
a 66,661-cell context:

| Test | tok/s | Draft acceptance | Tokens per draft |
| --- | ---: | ---: | ---: |
| Prompt read, 16K tokens | 79.8 | | |
| Prompt read, 64K tokens | 76.3 | | |
| Decode, conversation | 39.9 | 72.1% | 1.5 |
| Decode, structured output | 41.8 | 75.9% | 2.5 |
| Decode, prose | 37.9 | 67.2% | 1.2 |

The [community row](../community/runs/ornith-1.5-122b/ff37c35351ba.json) has the full run.

## Parity

The experts run on the CPU pool as well as the card, so the tier's placement must not change the
answer: the same prompt gives the same tokens with the experts on the card, in RAM, and read from
the file. What the pool's NVFP4 path computes against a double-precision reference is on the
[precision page](../precision/qwen35moe.md).

## Not measured

- The quality suite against a BF16 reference: no reference pack for this model.
- A second card: the peer mode is refused for this architecture, so the tier's peer path is
  untested here.
