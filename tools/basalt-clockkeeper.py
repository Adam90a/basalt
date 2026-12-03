#!/usr/bin/env python3
"""basalt-clockkeeper - keep the card at clock for a tail after real requests.

The card drops to its idle clock ~15-20 s after the last activity, and the
engine lets its expert SSD tier sleep ~60 s after the last request. The first tokens of
the next request then pay the ramp. A single short burst re-boosts the clock for another
~15-20 s, so this unit re-fires whenever the SM clock has fallen, for as long as real
traffic happened within the last TAIL_S seconds. Past that it stops and lets the card
cool. It never fires while a request is active or queued, and does nothing if the server
is not answering.

Real traffic vs its own pings: a warm is tiny (few prompt tokens, <= WARM_TOKENS out),
so a request only refreshes the tail if it looks like genuine work (a real prompt or a
longer generation). The keeper's own pings therefore keep the clock up but do not extend
the tail.

Env: BASALT_URL, BASALT_MODEL, KEEPER_GPU_UUID, TAIL_S, POLL_S, WARM_MHZ, WARM_TOKENS.
"""
import json, os, subprocess, sys, time, urllib.request

BASE = os.environ.get("BASALT_URL", "http://127.0.0.1:8090")
# The model name the engine knows; the server's own list is the fallback.
MODEL = os.environ.get("BASALT_MODEL", "")
TAIL_S = float(os.environ.get("TAIL_S", "600"))          # keep warm this long after real traffic
POLL_S = float(os.environ.get("POLL_S", "6"))            # < the ~15 s decay, so the clock never dips far
WARM_MHZ = float(os.environ.get("WARM_MHZ", "1500"))     # below this SM clock, the card is cold
WARM_TOKENS = int(os.environ.get("WARM_TOKENS", "48"))   # ~0.4 s of decode; re-boosts ~15-20 s
GPU = os.environ.get("KEEPER_GPU_UUID", "")   # empty: the first card nvidia-smi reports


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def metrics():
    try:
        with urllib.request.urlopen(BASE + "/metrics", timeout=4) as r:
            return json.load(r)
    except Exception:
        return None


def sm_clock():
    """The SM clock of the card the keeper watches, in MHz."""
    cmd = ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"]
    if GPU:
        cmd += ["-i", GPU]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
        return float(out.split("\n")[0]) if out else None
    except Exception:
        return None


_seen_real = 0.0       # newest real-request timestamp we have observed
_stamped = 0.0         # wall time we last saw one (the requests list only keeps ~4 min)


def since_real(d):
    """Seconds since genuine work. The server's request list is short-lived, so we
    stamp the time we first *see* a new real request and age that stamp."""
    global _seen_real, _stamped
    newest = 0.0
    for r in d.get("requests") or []:
        pt = r.get("prompt_tokens") or 0
        ot = r.get("output_tokens") or 0
        if (pt > 200 or ot > WARM_TOKENS + 8) and (r.get("time") or 0.0) > newest:
            newest = r["time"]                          # a real prompt or a real generation
    if newest > _seen_real:
        _seen_real, _stamped = newest, time.time()
    if _stamped == 0.0:
        return 1e18                                     # never seen traffic yet
    return time.time() - _stamped


def warm():
    payload = {"model": MODEL,
               "messages": [{"role": "user", "content": "[clockkeeper] Reply with the single word: ok"}],
               "max_tokens": WARM_TOKENS, "temperature": 0.0, "stream": False,
               "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        r.read()


def main():
    log(f"clockkeeper: base={BASE} tail={TAIL_S}s poll={POLL_S}s floor={WARM_MHZ}MHz tokens={WARM_TOKENS}")
    warmed = 0
    while True:
        time.sleep(POLL_S)
        d = metrics()
        if d is None:
            continue                                   # server down/loading: stay out of the way
        live = d.get("live") or {}
        if live.get("state") != "idle" or (live.get("slots") or {}).get("active") or live.get("queued"):
            continue                                   # real work running: never warm over it
        real_age = since_real(d)
        if real_age > TAIL_S:
            continue                                   # quiet long enough: let the card cool
        hz = sm_clock()
        if hz is None or hz >= WARM_MHZ:
            continue                                   # already at clock
        try:
            t0 = time.time()
            warm()
            warmed += 1
            if warmed <= 3 or warmed % 20 == 0:
                log(f"warmed ({hz:.0f} MHz, {real_age:.0f}s after real traffic) [{warmed} total, {time.time()-t0:.1f}s]")
        except Exception as e:
            log(f"warm failed: {e}")


if __name__ == "__main__":
    sys.exit(main())
