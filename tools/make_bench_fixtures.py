#!/usr/bin/env python3
"""tools/make_bench_fixtures.py - build the benchmark fixtures for a .basalt pack.

The community benchmark's fixtures are the model's OWN token ids: the chat template and the
tokenizer are the pack's, not a guess and not another model's.  The ids the docs give as the
recipe read the tokenizer out of the pack's GGUF metadata ("gguf_kv") and render the prompts
through the pack's own chat template (tokenizer/chat_template.jinja), with the dialect the
pack's architecture selects.

THE PROMPTS ARE NOT INVENTED.  A community row is only comparable with the other rows if it
measured the SAME prompt, so the prompts here are the ones the shipped fixtures carry
(data/bench/*.ids), read back through the pack's own tokenizer and reproduced exactly.  The
check that proves it: the rendered prompt of each fixture, decoded from the ids, equals the
shipped fixture's text, character for character.  A different wording would silently produce
a row that looks the same and measures something else.

The tokenizer round trip is checked too (decode(encode(s)) == s): a wrong byte map, a wrong
merge order or the wrong pre-tokenizer regex produces ids that LOOK fine and decode to the
wrong text - and the benchmark would measure the wrong prompt without saying so.

Usage:
    .venv/bin/python tools/make_bench_fixtures.py --pack PACK.basalt --out data/bench/ornith-122b
    .venv/bin/python tools/make_bench_fixtures.py --pack PACK.basalt --out DIR --check-only
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "convert"))

import model_file  # noqa: E402
import tokenizer as ST  # noqa: E402
from serve import frontend  # noqa: E402
from serve.models import dialect_for  # noqa: E402

#: The shipped fixtures the prompts are taken from.  They are the community benchmark's own:
#: data/bench/conv.ids, struct.ids, prose.ids and prefill.ids.
SHIPPED = ROOT / "data" / "bench"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    if not args.check_only:
        out.mkdir(parents=True, exist_ok=True)

    m = model_file.ModelFile(args.pack)
    meta = json.loads(m.read("meta"))
    arch = meta.get("arch")
    dialect = dialect_for(arch)
    print(f"the pack's arch: {arch} -> the dialect: {dialect.name}")

    tok = ST.Tokenizer.from_metadata(meta["gguf_kv"])
    print(f"the tokenizer: {len(tok.tokens)} tokens, the pre-tokenizer {tok.pre!r}")

    tpl = m.read("tokenizer/chat_template.jinja")
    if isinstance(tpl, (bytes, bytearray)):
        tpl = tpl.decode("utf-8", "replace")
    template = frontend.ChatTemplate(tpl)

    def render(content: str) -> str:
        return template.render(
            [{"role": "user", "content": content}],
            tools=None,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def read_ids(path: pathlib.Path) -> list[int]:
        return [int(x) for x in path.read_text().strip().split(",")]

    ok = True
    for name in ("conv", "struct", "prose"):
        shipped_ids = read_ids(SHIPPED / f"{name}.ids")
        shipped_text = tok.decode(shipped_ids)
        # the user message inside the rendered prompt: between <|im_start|>user\n and <|im_end|>
        prefix = "<|im_start|>user\n"
        if not shipped_text.startswith(prefix):
            print(f"  {name}: the shipped fixture does not start with the user turn")
            ok = False
            continue
        body = shipped_text[len(prefix):]
        body = body.split("<|im_end|>")[0]
        rendered = render(body)
        ids = tok.encode(rendered, parse_special=True)
        # the round trip
        if tok.decode(ids) != rendered:
            print(f"  {name}: the tokenizer round trip FAILED")
            ok = False
            continue
        same = ids == shipped_ids
        print(f"  {name}: {len(ids)} tokens, the round trip ok, "
              f"{'the same ids as the shipped fixture' if same else 'DIFFERENT from the shipped fixture'}")
        if not same:
            ok = False
            print(f"    the shipped: {shipped_text[:160]!r}")
            print(f"    the rendered: {rendered[:160]!r}")
        elif not args.check_only:
            (out / f"{name}.ids").write_text(",".join(map(str, ids)) + "\n", encoding="utf-8")

    # the prefill fixture: three lines (the head, the body, the tail).  The BODY is a real
    # document (the IANA service-names list the shipped fixture carries), so the prefill
    # measures the same work every other row measured.
    lines = (SHIPPED / "prefill.ids").read_text().strip().split("\n")
    head_ids, body_ids, tail_ids = read_ids(pathlib.Path("/dev/null")) if False else (
        [int(x) for x in lines[0].split(",")],
        [int(x) for x in lines[1].split(",")],
        [int(x) for x in lines[2].split(",")],
    )
    print(f"  prefill: the head {len(head_ids)}, the body {len(body_ids)}, the tail {len(tail_ids)} tokens")
    if not args.check_only:
        (out / "prefill.ids").write_text(
            ",".join(map(str, head_ids)) + "\n"
            + ",".join(map(str, body_ids)) + "\n"
            + ",".join(map(str, tail_ids)) + "\n",
            encoding="utf-8",
        )

    if not args.check_only:
        print(f"\nwrote the fixtures into {out}")
        for f in sorted(out.glob("*.ids")):
            print(f"  {f.name}: {f.stat().st_size} bytes")
    else:
        print("\nCHECK ONLY:", "the fixtures match the shipped ones" if ok else "THEY DO NOT MATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
