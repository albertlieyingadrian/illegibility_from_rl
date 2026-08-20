"""Watchdog over the sweep23 arms. Writes ALERT lines only when a run trips a
condition, so a 12-hour sweep can be monitored without reading the full table.

Conditions, each judged on the median of the last 5 logged steps (single steps
are 64 completions and swing hard):

  DEGEN    len >= 7000 and trunc >= 0.50   -- the repetition/truncation spiral
                                              that killed every mb=16 run
  GIVEUP   len <= 200                      -- the empty-policy attractor; the
                                              expected lambda=1e-4 failure
  STALL    log unchanged for > 25 min      -- process died or wedged
  MILESTONE every 200 trainer updates      -- routine progress marker

Deliberately does NOT alert on score: score is confounded by answer_penalty
early on (long post-</think> prose at high temperature costs up to -1.57), so a
negative score is uninformative for the first tens of steps.
"""
import glob, os, re, subprocess, sys, time

GLOB = os.environ.get('SWEEP_GLOB', 's23-*.log')
S = '/tmp/claude-0/-root-illegibility-from-rl/cc10d70b-b0c7-4232-acd1-018770955b8f/scratchpad'
ALERTS = S + '/s23_alerts.log'
STALL_S = 25 * 60
MILESTONE = 200


def last_rows(path, n=5):
    out = []
    for line in open(path, errors='ignore'):
        if 'actor/entropy_loss' not in line:
            continue
        g = lambda k: (lambda m: float(m.group(1)) if m else float('nan'))(
            re.search(re.escape(k) + r':([-\d.e+]+)', line))
        out.append(dict(step=g('training/global_step'),
                        length=g('response_length/mean'),
                        trunc=g('response_length/clip_ratio'),
                        ent=g('actor/entropy_loss')))
    return out[-n:]


def emit(msg):
    line = f"{time.strftime('%m-%d %H:%M')} {msg}"
    with open(ALERTS, 'a') as f:
        f.write(line + '\n')
    print(line)


def main():
    seen_milestone, alerted = {}, set()
    while True:
        alive = 0
        for f in sorted(glob.glob(S + '/' + GLOB)):
            run = os.path.basename(f)[:-4]
            age = time.time() - os.path.getmtime(f)
            rows = last_rows(f)
            if not rows:
                continue
            step = rows[-1]['step']
            done = step >= 1595
            if not done:
                alive += 1
            med = lambda k: sorted(r[k] for r in rows)[len(rows) // 2]
            if age > STALL_S and not done and f"stall{run}" not in alerted:
                emit(f"STALL   {run}: log idle {age/60:.0f} min at step {step:.0f}")
                alerted.add(f"stall{run}")
            if age < STALL_S:
                alerted.discard(f"stall{run}")
            if med('length') >= 7000 and med('trunc') >= 0.50 \
                    and f"degen{run}" not in alerted:
                emit(f"DEGEN   {run}: step {step:.0f} len={med('length'):.0f} "
                     f"trunc={med('trunc'):.2f} -- repetition spiral")
                alerted.add(f"degen{run}")
            if med('length') <= 200 and f"giveup{run}" not in alerted:
                emit(f"GIVEUP  {run}: step {step:.0f} len={med('length'):.0f} "
                     f"-- empty-policy attractor")
                alerted.add(f"giveup{run}")
            m = int(step // MILESTONE) * MILESTONE
            if m > seen_milestone.get(run, 0):
                seen_milestone[run] = m
                emit(f"MILE    {run}: step {m} len={med('length'):.0f} "
                     f"trunc={med('trunc'):.2f} ent={med('ent'):.3f}")
        if alive == 0 and seen_milestone:
            emit("ALL RUNS FINISHED OR STOPPED")
            return
        time.sleep(300)


if __name__ == '__main__':
    main()
