# seq-mean-token-mean is incompatible with a length penalty (2026-08-25)

seqagg-s1 collapsed to a 10-token policy by update 30. I recommended this arm;
the recommendation was wrong, and wrong for a reason visible in the source
before launching.

## What happened

    upd   len_mean  len_min    grad   ppo_kl   score
     10       5315       37   0.435  0.00094  -0.589
     20       1998        5   9.572  0.00080  -0.458
     30         12       10   0.072  0.00031  -0.016
     70         10        5   0.709  0.00766  -0.012   KILLED

Note ppo_kl: **0.0008 at the moment grad_norm hit 9.6**. This is NOT the
off-policy runaway that killed the main-5k arms, where ppo_kl led by 20-28
updates. Different failure, and the ppo_kl alarm is blind to it -- it did not
cross 0.01 until update 40, ten updates AFTER the policy was already dead.

seqagg-s2 at the same point is untouched: len_min 990-1765, grad_norm
0.083-0.128, indistinguishable from caponly. Left running as a replication.

## Mechanism

`agg_loss` under seq-mean-token-mean (core_algos.py:1187):

    seq_losses = sum(loss_mat * mask, -1) / seq_token_count    # per-seq mean
    loss = masked_sum(seq_losses, seq_mask) / global_batch_size * dp_size

Each sequence contributes equally, so a T-token response weights each of its
tokens by 1/T. A 5-token completion weights its tokens **1200x** more than a
6000-token one does.

On its own that is the known "sequence aggregation implicitly downweights longer
responses" bias (arXiv 2605.04077). WITH A LENGTH PENALTY it is a feedback loop,
because lambda guarantees short responses have positive advantage:

    a short response appears -> it dominates the gradient -> the update pushes
    hard toward shortness -> more short responses -> ...

`response_length/min` looked like the trigger. **seqagg-s2 falsifies that**: it
has drawn six completions under 30 tokens (minimum 12) and is healthy at 536
updates. A short completion is not sufficient even where the 1/T weighting
applies, and the watcher rule keyed on it has been removed rather than retuned.

What separates the seeds is WHEN, not whether. First 16 metric rows, mean/min:

    s1   4:6446/2518   8:4997/5    12:3716/175  16:1982/5   20:1998/5   24:99/5
    s2   4:4944/958    8:5672/471  12:6363/2120 16:5611/1765 20:5028/615 24:6526/1944

s1 drew a 5-token completion at update **8**, while the policy was still fresh,
and its mean declined monotonically from there. s2's minimum stayed above 471
through update 34 and its sub-30 draws came later, once the policy had settled,
where they were absorbed. That is a plausible story and it is n=2; the 1/T
arithmetic below is solid, the trigger condition is not.

No tested early indicator exists for this failure. A relative rule (5-point mean
length below 50% of its running max) fires on s1 at update 20, ten updates
before death -- but also on healthy s2 at update 122. In production what caught
s1 was grad_max > 5, at update 67, about 37 updates after it was already dead.

This is the mirror image of the main-5k finding. POSTMORTEM.md section 2a says
token-mean makes the effective batch the TOKEN count, so compression shrinks it.
True -- but the fix inverts a 1/T weighting that the length penalty then rides.
Both aggregation rules interact badly with lambda, in opposite directions.

## What I got wrong

The Balanced Aggregation abstract says it plainly: "sequence aggregation
implicitly downweights longer responses through sequence-level equal weighting."
I quoted that line in the sweep header and read it as a mild bias to trade off
against token-agg's sign-length coupling. Under a length penalty it is not a
bias, it is a positive feedback loop, and the paper's Qwen3-1.7B numbers do not
transfer because none of their runs price length.

The measurable prediction I *did* test before launching (T-/T+ sign-length gap)
came back negative, which should have been a louder signal that the paper's
frame did not apply to this setup.

## Consequence for the recommendation

Balanced Aggregation itself now looks like the interesting option rather than
seq-agg: it takes token-level means separately within the positive and negative
advantage subsets, so it neither shrinks with compression nor hands a 5-token
response 1200x weight. It is not in verl and would have to be written.

Not worth doing until caponly reports. If capping alone holds 5,000 updates,
none of this aggregation work is on the critical path.
