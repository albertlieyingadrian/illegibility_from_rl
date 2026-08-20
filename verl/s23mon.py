"""Parse the six sweep23 modal logs into one compact progress table.

Reads the driver logs (not the rollout dumps) so it works before the first
checkpoint lands. Append-only: run on a timer, read the tail.
"""
import glob, os, re, sys, time

GLOB = os.environ.get('SWEEP_GLOB', 's23-*.log')
S = '/tmp/claude-0/-root-illegibility-from-rl/cc10d70b-b0c7-4232-acd1-018770955b8f/scratchpad'
KEYS = {'step': 'training/global_step', 'ent': 'actor/entropy_loss',
        'len': 'response_length/mean', 'trunc': r'response_length/clip_ratio',
        'score': 'critic/score/mean', 'clipf': 'actor/pg_clipfrac',
        'kl': 'actor/ppo_kl', 'gnorm': 'actor/grad_norm'}


def rows(path):
    out = []
    for line in open(path, errors='ignore'):
        if 'actor/entropy_loss' not in line:
            continue
        d = {}
        for name, k in KEYS.items():
            m = re.search(re.escape(k) + r':([-\d.e+]+)', line)
            d[name] = float(m.group(1)) if m else float('nan')
        out.append(d)
    return out


def main():
    print(f"===== {time.strftime('%H:%M:%S')}")
    print(f"{'run':<16}{'step':>6}{'ent':>7}{'len':>7}{'trunc':>7}"
          f"{'score':>8}{'clipf':>8}{'kl':>8}{'gnorm':>7}")
    for f in sorted(glob.glob(S + '/' + GLOB)):
        r = rows(f)
        name = os.path.basename(f)[:-4]
        if not r:
            print(f"{name:<16}{'--- no steps yet ---':>50}")
            continue
        # median of the last 5 steps: single steps swing hard at n=64.
        tail = r[-5:]
        med = lambda k: sorted(x[k] for x in tail)[len(tail) // 2]
        print(f"{name:<16}{r[-1]['step']:>6.0f}{med('ent'):>7.3f}"
              f"{med('len'):>7.0f}{med('trunc'):>7.3f}{med('score'):>+8.3f}"
              f"{med('clipf'):>8.4f}{med('kl'):>8.4f}{med('gnorm'):>7.3f}")


if __name__ == '__main__':
    main()
