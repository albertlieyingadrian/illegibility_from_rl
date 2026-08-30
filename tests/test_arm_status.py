"""arm_status against the real main-5k logs, where the outcome is known.

The point of these is that every previous monitoring bug was untestable: it
lived in a grep inside a bash loop. Each case below is an arm whose fate is
recorded in runs/main-5k/POSTMORTEM.md, so a rule change that would have missed
a real divergence, or fired on a healthy arm, fails here instead of at 3am.

Skipped when the cached logs are absent (they are ~100MB and not in git);
refresh with `modal volume get illegibility runs/<arm>/train.log`.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from modal_infra.scripts import arm_status  # noqa: E402

LOGS = "/tmp/m5k"
# arm -> update at which it broke, or None for arms that stayed healthy.
FATE = {"lam1e4-s2": None, "mini8x8-s1": None, "lam0-s1": None, "lam0-s2": None,
        "lam1e4-s1": 924, "mini8x8-s2": 744, "lam15e5-s1": 2528, "lam15e5-s2": 2362}


def load(arm):
    path = f"{LOGS}/{arm}.log"
    if not os.path.exists(path):
        pytest.skip(f"{path} not cached")
    with open(path, errors="ignore") as f:
        return f.read()


@pytest.fixture(scope="module")
def stat():
    cache = {}
    return lambda arm: cache.setdefault(arm, arm_status.status(load(arm)))


@pytest.mark.parametrize("arm", [a for a, b in FATE.items() if b is None])
def test_healthy_arms_trip_nothing(stat, arm):
    """The failure that matters most: a rule that cries wolf gets ignored, and
    then a real alarm is ignored too."""
    s = stat(arm)
    assert s["degraded_at"] == "", f"{arm} degradation false positive"
    assert s["lmean"] > 400, f"{arm} length false positive ({s['lmean']})"
    assert not s["fatal"], f"{arm} fatal false positive: {s['fatal']}"


@pytest.mark.parametrize("arm,broke", [(a, b) for a, b in FATE.items() if b])
def test_broken_arms_are_caught_at_or_before_the_break(stat, arm, broke):
    s = stat(arm)
    assert s["degraded_at"] != "", f"{arm} MISSED (broke at {broke})"
    assert s["degraded_at"] <= broke + 20, (
        f"{arm} flagged at {s['degraded_at']}, too late for a break at {broke}")


def test_len_min_alone_is_not_a_signal_under_token_mean(stat):
    """response_length/min < 30 happened 38 times in lam1e4-s2 across 3,500+
    healthy updates, because a 5-token completion is 5 tokens out of ~366,000.
    Only under seq-mean-token-mean's 1/T weighting does it matter -- so the
    field is reported, and the watcher gates on `seqagg`."""
    s = stat("lam1e4-s2")
    assert s["lmin"] is not None
    assert s["seqagg"] == 0


def test_grad_norm_separates_the_two_failure_shapes(stat):
    """Explosion arms blow grad_norm past 5; the collapse arm does not, which is
    why length and degradation checks exist alongside it."""
    assert stat("lam1e4-s1")["grad_max"] > 5
    assert stat("mini8x8-s2")["grad_max"] > 5
    for arm in ("lam1e4-s2", "lam0-s2"):
        assert stat(arm)["grad_max"] < 5, arm


def test_capped_is_not_guessed_from_the_log(stat, monkeypatch):
    """`max_penalty` never appears in train.log -- the reward spec goes to a
    separate JSON file -- so inferring it from the text read 0 for every capped
    arm and silently disabled the cap assertion. It now comes from a flag the
    watcher sets after reading the arm's config."""
    text = load("lam1e4-s2")
    monkeypatch.setattr(arm_status.sys, "argv", ["arm_status.py"])
    assert arm_status.status(text)["capped"] == 0
    monkeypatch.setattr(arm_status.sys, "argv", ["arm_status.py", "--capped"])
    assert arm_status.status(text)["capped"] == 1


def test_uncapped_breach_is_unmistakable(stat):
    """The threshold must sit far below the capped floor. A capped arm can
    legitimately reach ~-1.85, because the length term scales with ACTUAL
    tokens and those exceed max_response_length (11,810 measured once); the
    uncapped arms reached -16 to -17.6. -3.0 separates them with room."""
    for arm in ("lam1e4-s1", "mini8x8-s2", "lam0-s1"):
        assert stat(arm)["smin_all"] < -3.0, arm


def test_update_count_is_read_from_an_unambiguous_field(stat):
    """`grep -o "step:[0-9]*"` matched inside other keys and rendered blank in
    the hourly heartbeat for the two furthest-along arms."""
    assert stat("lam15e5-s2")["upd"] == pytest.approx(5000, abs=4)
    assert stat("lam1e4-s1")["upd"] > 1700


def test_a_dead_arm_does_not_look_calm(stat):
    """lam1e4-s1 blew up at 924 and then ran to 1756 in an absorbing state where
    grad_norm is identically 0.000 and score/min is pinned at -0.8199. A
    recent-window view calls that healthy, so the watcher must threshold on the
    whole-history extremes."""
    s = stat("lam1e4-s1")
    assert s["grad"] < 1          # the recent window really does look calm
    assert s["grad_max"] > 200    # and the whole history really does not
    assert s["grad_max_at"] == pytest.approx(940, abs=20)


def test_degradation_reports_the_score_at_the_trip_not_now(stat):
    """These excursions partially recover, so quoting the CURRENT score made the
    message contradict its own threshold: mini8x8-s1 tripped at 0.03 and read
    0.38 by the next poll."""
    s = stat("lam1e4-s1")
    assert s["degraded_score"] < 0.35 * s["degraded_peak"]
    assert s["degraded_peak"] > s["degraded_score"]


def test_exact_zero_grad_is_dead(monkeypatch):
    """`x or 1.0` swallows 0.0. lam0-s1's absorbing state reported grad_norm of
    exactly 0.0 -- not 2e-06 like the other dead arms -- so the fallback made it
    read as alive for 1,300 updates."""
    log = "\n".join(
        f"step:{s} - training/global_step:{2*s}.0 - actor/grad_norm:0.0 - "
        f"critic/score/mean:0.0 - response_length/mean:8192.0"
        for s in range(1, 120))
    monkeypatch.setattr(arm_status.sys, "argv", ["arm_status.py"])
    st_ = arm_status.status(log)
    assert st_["grad"] == 0.0
    assert st_["dead"] == 1, "exact-zero grad_norm must count as dead"


def test_absorbing_state_is_detected(stat):
    """The gap that let lam0-s1 burn ~520 updates after it died: every other
    check had already latched and been dismissed, so the actual death was
    silent. grad_norm goes identically to 0 in the absorbing state."""
    for arm in ("lam1e4-s1", "lam15e5-s2"):
        assert stat(arm)["dead"] == 1, arm
    for arm in ("lam1e4-s2", "lam0-s1", "lam0-s2", "mini8x8-s1"):
        assert stat(arm)["dead"] == 0, f"{arm} was healthy at its cached snapshot"


def test_upd_is_the_latest_value_not_the_maximum(monkeypatch):
    """After a resume the newest lines carry LOWER step numbers than the peak
    reached before the restart. Taking the max makes a recovering arm look
    frozen -- tv-lam11e5-s3 read 2428 for an hour while actually at 2374."""
    monkeypatch.setattr(arm_status.sys, "argv", ["arm_status.py"])
    log = "\n".join([
        "step:1200 - training/global_step:2400.0 - actor/grad_norm:0.3",
        "step:1214 - training/global_step:2428.0 - actor/grad_norm:0.3",
        "[FullyAsyncTrainer] Setting global step to 2000",      # <- restart
        "step:1150 - training/global_step:2300.0 - actor/grad_norm:0.3",
        "step:1187 - training/global_step:2374.0 - actor/grad_norm:0.3",
    ])
    s = arm_status.status(log)
    assert s["upd"] == 2374, "must report where the arm IS"
    assert s["upd_max"] == 2428, "the peak is still available separately"


def test_booting_is_distinguished_from_wedged(monkeypatch):
    """Six arms resuming after a capacity stall all reported STALLED, because
    only the update count was consulted and a resuming arm sits at the same
    number for the whole ~8min vLLM boot. A booting container is still WRITING;
    a descheduled one is silent. quiet_min is what separates them."""
    import datetime as dt
    now = dt.datetime.utcnow()
    fresh = (now - dt.timedelta(minutes=2)).strftime("%m-%d %H:%M:%S")
    stale = (now - dt.timedelta(minutes=90)).strftime("%m-%d %H:%M:%S")
    monkeypatch.setattr(arm_status.sys, "argv", ["arm_status.py"])

    # booting: no metrics lines at all, but writing vLLM output right now
    boot = f"INFO:{fresh}:EngineCore starting\nINFO:{fresh}:Aborted 0 requests"
    s = arm_status.status(boot)
    assert s["upd"] == 0
    assert s["quiet_min"] < 10, "a booting arm must not look silent"

    # wedged: same lack of progress, but nothing written for 90 minutes
    s = arm_status.status(f"INFO:{stale}:EngineCore starting")
    assert s["quiet_min"] > 60, "a silent arm must look silent"


def test_empty_log_does_not_look_healthy():
    s = arm_status.status("")
    assert s["upd"] == 0 and s["done"] == 0 and s["alarm"] == 0
    assert s["quiet_min"] == "", "no timestamps -> unknown, not zero"


def test_clip_ratio_is_reported(stat, monkeypatch):
    """runs/hard_budget's failure mode: an arm that never finishes inside its
    cap sits at clip ~1.0 with score ~0 and a response_length pinned AT the cap.
    Every other rule reads that as a healthy long-CoT arm -- length is high,
    grad_norm is fine -- and the degradation rule needs a peak to fall from, so
    an arm that was never good does not trip it."""
    assert stat("lam0-s2")["clip"] is not None
    monkeypatch.setattr(arm_status.sys, "argv", ["arm_status.py"])
    stuck = "\n".join(
        f"step:{s} - training/global_step:{2*s}.0 - actor/grad_norm:0.4 - "
        f"critic/score/mean:0.02 - response_length/mean:1020.0 - "
        f"response_length/clip_ratio:0.99"
        for s in range(1, 700))
    st_ = arm_status.status(stuck)
    assert st_["clip"] > 0.95
    assert st_["dead"] == 0, "grad_norm is healthy; only clip identifies this"
    assert st_["degraded_at"] == "", "never had a peak to fall from"
