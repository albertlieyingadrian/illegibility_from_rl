#!/usr/bin/env python3
"""Derive an arm's health from its training log. Reads the log on stdin, prints
one `key=value` line per field for the watcher to compare against thresholds.

Split out of watch_arms.sh because three successive monitoring bugs all lived in
ad-hoc greps that could not be tested: a failed fetch silently skipped an arm, a
60-line tail hid alarms between polls, and a seq-agg-specific rule fired on five
healthy arms. Everything here is checked by tests/test_arm_status.py against the
real main-5k logs, where the answers are known.

    python run.py logs <arm> --tail 0 | arm_status.py
"""

from __future__ import annotations

import re
import statistics as st
import sys

STEP = re.compile(r"step:(\d+) - ")
# verl and vLLM both stamp lines; any of these means the container is ALIVE,
# even when it is booting and has emitted no metrics yet.
TIMESTAMP = re.compile(r"(\d{4}-)?(\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})")
# Interesting because it is the ONLY leading indicator for the off-policy
# runaway, which is invisible in reward and entropy until it is over.
ALARM = re.compile(r"\[alarm\]")
FATAL = re.compile(r"Traceback|CUDA out of memory|Invalid loss_agg_mode|"
                   r"verl exited with code \d+")
DONE = re.compile(r"Training completed or interrupted")


def parse(text: str) -> dict[int, dict[str, float]]:
    """{param_version -> metrics}. One `step:N - k:v - k:v` line per version,
    emitted by both the trainer and the rollouter, so entries merge."""
    rows: dict[int, dict[str, float]] = {}
    for line in text.splitlines():
        m = STEP.search(line)
        if not m:
            continue
        row = rows.setdefault(int(m.group(1)), {})
        for kv in line[m.end():].split(" - "):
            if ":" not in kv:
                continue
            k, v = kv.rsplit(":", 1)
            try:
                row[k.strip()] = float(v)
            except ValueError:
                pass
    return rows


def series(rows, key) -> list[tuple[int, float]]:
    """(optimizer update, value). An update is 2 param versions at trigger 2;
    the watcher reports updates because that is the unit everything else uses."""
    return sorted((2 * s, r[key]) for s, r in rows.items() if key in r)


def _minutes_since_last_log(text: str) -> float | None:
    """How long since the container last wrote ANYTHING.

    Update count alone cannot tell a booting arm from a wedged one: both sit at
    the same number. A booting arm is still emitting vLLM and Ray lines, a
    wedged or descheduled one is silent. Six arms resuming after a capacity
    stall all reported STALLED because only the update count was consulted.
    """
    import datetime as dt

    stamps = TIMESTAMP.findall(text[-200_000:]) or TIMESTAMP.findall(text)
    if not stamps:
        return None
    last = stamps[-1][1].replace("T", " ")
    now = dt.datetime.utcnow()
    try:
        when = dt.datetime.strptime(f"{now.year}-{last}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    if when > now + dt.timedelta(hours=1):     # log wrote late last year
        when = when.replace(year=now.year - 1)
    return (now - when).total_seconds() / 60.0


def status(text: str) -> dict[str, object]:
    rows = parse(text)
    out: dict[str, object] = {
        "alarm": int(bool(ALARM.search(text))),
        "fatal": (FATAL.search(text) or [""])[0] if FATAL.search(text) else "",
        "done": int(bool(DONE.search(text))),
        "seqagg": int("loss_agg_mode=seq-mean-token-mean" in text),
        # NOT inferable from the log: the reward spec is written to a separate
        # JSON file, so "max_penalty" never appears in train.log and this read 0
        # for every capped arm -- silently disabling the cap assertion, which is
        # the exact configured-but-never-reached failure that assertion exists
        # to catch. The watcher reads the arm's config.yaml and passes --capped.
        "capped": int("--capped" in sys.argv),
    }
    # The LAST value written, in file order -- not the maximum. After a resume
    # the newest lines carry LOWER numbers than the pre-restart peak, so a max
    # reads frozen at the old high-water mark for however long re-covering the
    # lost ground takes. tv-lam11e5-s3 sat at 2428 for an hour while its current
    # attempt climbed from ~2000 to 2374.
    tail = re.findall(r"training/global_step:(\d+)", text)
    out["upd"] = int(tail[-1]) if tail else 0
    out["upd_max"] = max((int(x) for x in tail), default=0)
    q = _minutes_since_last_log(text)
    out["quiet_min"] = "" if q is None else round(q, 1)
    if not rows:
        return out

    def recent(key, n, fn):
        v = [x for _, x in series(rows, key)][-n:]
        return fn(v) if v else None

    out["grad"] = recent("actor/grad_norm", 40, max)
    out["smin"] = recent("critic/score/min", 60, min)
    out["lmean"] = recent("response_length/mean", 5, lambda v: sum(v) / len(v))
    out["lmin"] = recent("response_length/min", 10, min)
    # Fraction of rollouts that hit max_response_length and were cut off. Under
    # an 8,192 budget this is a curiosity; under runs/hard_budget it is the
    # failure mode the sweep is most likely to hit, and nothing else detects it.
    # A capped arm that never learns to finish sits at clip ~1.0 with score ~0
    # and a response_length pinned AT the cap -- which reads as a perfectly
    # healthy long-CoT arm to every other rule here, since length is high and
    # grad_norm is fine. It is only the score that is wrong, and the degradation
    # rule needs a peak to fall from, so an arm that is never good in the first
    # place never trips it.
    out["clip"] = recent("response_length/clip_ratio", 20,
                         lambda v: sum(v) / len(v))

    # Whole-history extremes, which is what the watcher actually thresholds on.
    # Two reasons a recent window is not enough. A spike between two 10-minute
    # polls would never be seen at all. And an arm that has ALREADY died sits in
    # an absorbing state that looks calm: lam1e4-s1 blew grad_norm to 288 at
    # update 940, then ran to 1756 with grad_norm identically 0.000 and score
    # pinned at -0.8199. Recent-window numbers call that healthy.
    out["grad_max"] = recent("actor/grad_norm", 10 ** 9, max)
    out["smin_all"] = recent("critic/score/min", 10 ** 9, min)
    out["grad_max_at"] = next(
        (u for u, v in series(rows, "actor/grad_norm") if v == out["grad_max"]), "")

    # The ABSORBING STATE. A run that has finished dying has grad_norm
    # identically 0 and entropy ~0.01: the policy is a deterministic loop, so
    # there is nothing left to learn from. lam1e4-s1 read 2.0e-06 and
    # lam15e5-s2 1.7e-09, against 0.36-0.47 for live arms.
    #
    # This needs its OWN signal because every other check latches. lam0-s1
    # fired DIVERGING at update 2704, recovered enough to look survivable, then
    # entered this state at ~2780 -- and because DIVERGING and DEGRADED had
    # already fired and been dismissed, nothing reported the actual death. It
    # burned 8 GPUs for ~520 updates unnoticed.
    # `(out["grad"] or 1.0)` was the obvious way to write this and it is wrong:
    # 0.0 is falsy, so an arm whose grad_norm is EXACTLY zero -- the absorbing
    # state, which is the whole point of this check -- fell back to 1.0 and read
    # as alive. lam0-s1 sat at exactly 0.0 for 1,300 updates without tripping.
    _g = out["grad"]
    out["dead"] = int(out["upd"] > 100 and _g is not None and _g < 0.05)

    # Degradation relative to the arm's OWN best, not an absolute threshold:
    # score is structurally lower at higher lambda, so an absolute cut flagged
    # lam15e5-s1 at update 502 when it ran healthily to 2528. Rolling 10-point
    # mean below 35% of the running max, past update 500, is silent on all four
    # healthy main-5k arms and fires on all four broken ones.
    sc = series(rows, "critic/score/mean")
    out["degraded_at"] = ""
    if len(sc) >= 10:
        run = -9e9
        for i in range(len(sc) - 9):
            window = [x for _, x in sc[i:i + 10]]
            u, r = sc[i + 9][0], st.mean(window)
            run = max(run, r)
            if u > 500 and run > 0.1 and r < 0.35 * run:
                # Report the score AT the trip, not the current one. These
                # excursions partially recover -- mini8x8-s1 tripped at 0.03 and
                # was back to 0.38 by the time the watcher next polled -- so
                # quoting the current value made the message contradict its own
                # threshold.
                out["degraded_at"], out["degraded_score"] = u, round(r, 3)
                out["degraded_peak"] = round(run, 3)
                break
        out["score"] = st.mean(x for _, x in sc[-10:])
        out["score_max"] = run
    return out


def main() -> None:
    text = sys.stdin.read()
    if not text.strip():
        print("empty=1")
        return
    for k, v in status(text).items():
        print(f"{k}={'' if v is None else v}")


if __name__ == "__main__":
    main()
