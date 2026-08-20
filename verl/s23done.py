"""Exit 0 when every sweep23 arm is finished or dead, else exit 1.

"Done" is per-arm, either:
  - reached the final update step (>= FINAL), or
  - its log has been idle longer than IDLE_S, which is how a crashed or
    preempted arm presents (the watchdog's STALL condition).

Polled by an until-loop so the sweep can be waited on unattended overnight.
Prints a one-line-per-arm status so the waiting shell leaves a record.
"""
import glob, os, re, sys, time

S = '/tmp/claude-0/-root-illegibility-from-rl/cc10d70b-b0c7-4232-acd1-018770955b8f/scratchpad'
FINAL = 1595
IDLE_S = 30 * 60


def last_step(path):
    step = -1
    for line in open(path, errors='ignore'):
        m = re.search(r'training/global_step:([\d.]+)', line)
        if m:
            step = float(m.group(1))
    return step


def main():
    logs = sorted(glob.glob(S + '/s23-*.log'))
    if not logs:
        print('no logs')
        return 1
    all_done = True
    for f in logs:
        run, step = os.path.basename(f)[:-4], last_step(f)
        idle = time.time() - os.path.getmtime(f)
        if step >= FINAL:
            state = 'FINISHED'
        elif idle > IDLE_S:
            state = f'DEAD/IDLE {idle/60:.0f}min'
        else:
            state = 'running'
            all_done = False
        print(f'{run:<16} step={step:<7.0f} {state}')
    return 0 if all_done else 1


if __name__ == '__main__':
    sys.exit(main())
