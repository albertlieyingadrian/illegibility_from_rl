"""Pull the latest rollout dumps for a set of runs off the Modal volume and
report accuracy plus the entropy-collapse proxies, averaged over a window of
recent steps (single steps are 16 prompts -> +/-0.2 noise, too noisy to read)."""
import collections, json, subprocess, sys, tempfile, os, re

VOL = "grpo-checkpoints"

def steps_for(run):
    out = subprocess.run(["modal", "volume", "ls", VOL, f"{run}/rollouts"],
                         capture_output=True, text=True, timeout=180).stdout
    return sorted(int(m) for m in re.findall(r"(\d+)\.jsonl", out))

def fetch(run, step, dst):
    subprocess.run(["modal", "volume", "get", "--force", VOL,
                    f"{run}/rollouts/{step}.jsonl", dst],
                   capture_output=True, text=True, timeout=300)

def think(t):
    return t.split("</think>")[0] if "</think>" in t else t

def max_gram_run(t, k=12):
    w = t.split()
    if len(w) < k:
        return 0
    c = collections.Counter(" ".join(w[i:i + k]) for i in range(len(w) - k))
    return c.most_common(1)[0][1] if c else 0

def stats(rows):
    n = len(rows)
    th = [think(r["output"]) for r in rows]
    return dict(
        n=n,
        acc=sum(r["correctness"] for r in rows) / n,
        length=sum(r["response_tokens"] for r in rows) / n,
        loop=sum(max_gram_run(t) >= 5 for t in th) / n,
        opener_div=len(collections.Counter(" ".join(t.split()[:8]) for t in th)) / n,
        # At lam=0 nothing bounds length, so the 8192 cap is the expected
        # failure mode: a truncated response has no \boxed{} and scores wrong.
        trunc=sum(r["response_tokens"] >= 8192 for r in rows) / n,
    )

def window(run, nsteps=6):
    """Average the proxies over the last `nsteps` dumped steps."""
    st = steps_for(run)
    if not st:
        return None, None
    use = st[-nsteps:]
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for s in use:
            p = os.path.join(d, f"{s}.jsonl")
            fetch(run, s, p)
            if not os.path.exists(p):
                continue
            for line in open(p):
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return (use, stats(rows)) if rows else (use, None)

if __name__ == "__main__":
    for run in sys.argv[1:]:
        use, s = window(run)
        if not s:
            print(f"{run:24s} no rollouts yet")
            continue
        print(f"{run:24s} steps {use[0]:>3d}-{use[-1]:<3d} n={s['n']:5d} "
              f"acc={s['acc']:.3f} len={s['length']:5.0f} trunc={s['trunc']:.3f} "
              f"loop={s['loop']:.3f} div={s['opener_div']:.3f}")
