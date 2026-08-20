"""Ensure every rollout dump a window needs is actually cached, with retries.

`modal volume get` fails silently under concurrency -- it returns non-zero but
compression.py's load() just sees a missing file and skips that step, which
quietly shrinks a window from 512 completions to 64 without saying so. Windows
of different n are not comparable, so fill the gaps before analysing.

Usage: python3 prefetch.py <run> [<run> ...] [--every=200] [--nwin=8] [--tries=4]
"""
import os, sys, time

from compression import CACHE, load
from s15mon import fetch, steps_for


def needed(run, nwin, every):
    st = steps_for(run)
    out = []
    for start in range(st[0] if st else 1, (st[-1] if st else 0) + 1, every):
        out += [s for s in st if start <= s < start + nwin]
    return out


def main(runs, nwin=8, every=200, tries=4):
    for run in runs:
        want = needed(run, nwin, every)
        d = os.path.join(CACHE, run)
        os.makedirs(d, exist_ok=True)
        missing = [s for s in want
                   if not os.path.exists(os.path.join(d, f"{s}.jsonl"))]
        print(f"{run}: {len(want)} needed, {len(missing)} missing", flush=True)
        for attempt in range(tries):
            if not missing:
                break
            for s in list(missing):
                p = os.path.join(d, f"{s}.jsonl")
                fetch(run, s, p)
                # A truncated/empty file is worse than none: it silently
                # contributes zero rows. Treat it as still missing.
                if os.path.exists(p) and os.path.getsize(p) > 0:
                    missing.remove(s)
            if missing:
                print(f"  attempt {attempt+1}: {len(missing)} still missing",
                      flush=True)
                time.sleep(5)
        print(f"{run}: {'COMPLETE' if not missing else f'GAVE UP on {missing}'}",
              flush=True)


if __name__ == "__main__":
    kw, runs = {}, []
    for a in sys.argv[1:]:
        if a.startswith("--"):
            k, v = a[2:].split("=")
            kw[k] = int(v)
        else:
            runs.append(a)
    main(runs, **kw)
