#!/bin/bash
# Persistent watch over running arms. Reads the FULL log (--tail 0), not the
# 60-line default: at ~284 upd/h a 60-line tail covers 1-2 minutes of a 10
# minute poll, so an [alarm] line would scroll past unseen. log_text fetches
# the whole log either way, so this costs nothing but local grep.
#
# Emits ONLY actionable events, so silence means healthy -- which is only true
# if every failure path emits something. The previous
# version had `[ -z "$L" ] && continue`, so a failed log fetch silently dropped
# the arm from monitoring entirely; that is the same shape as the failure that
# let two arms burn 8 GPUs each for ~7h unnoticed.
cd /root/illegibility_from_rl
ARMS="${*:-lam1e4-s2 lam0-s1 lam0-s2 mini8x8-s1}"
declare -A SEEN LAST STALL FAIL
tick=0
while true; do
  tick=$((tick+1)); alive=0; beat=""
  for a in $ARMS; do
    L=""
    for try in 1 2; do
      L=$(python run.py logs "$a" --tail 0 2>/dev/null); [ -n "$L" ] && break; sleep 20
    done

    # A fetch failure is an EVENT, not a reason to skip the arm.
    if [ -z "$L" ]; then
      FAIL[$a]=$(( ${FAIL[$a]:-0} + 1 ))
      if [ "${FAIL[$a]}" -ge 2 ] && [ -z "${SEEN[$a.fetch]}" ]; then
        echo "[FETCH-FAIL] $a: log unreadable for ${FAIL[$a]} consecutive polls -- arm is UNMONITORED, check by hand"
        SEEN[$a.fetch]=1
      fi
      alive=$((alive+1)); beat="$beat $a=?"; continue
    fi
    FAIL[$a]=0

    # Anchored: `step:N - training/global_step:M`. The old monitor read
    # `[digest]` lines, which were simply absent on two arms -> blank field.
    upd=$(echo "$L" | grep -oE "training/global_step:[0-9]+" | tail -1 | cut -d: -f2)
    upd=${upd:-0}
    gn=$(echo "$L" | grep -oE "actor/grad_norm:[0-9.e+-]+" | tail -40 | cut -d: -f2 \
         | python3 -c "import sys;v=[float(x) for x in sys.stdin if x.strip()];print(f'{max(v):.2f}' if v else 0)")
    al=$(echo "$L" | grep -c "\[alarm\]")
    fin=$(echo "$L" | grep -c "Training completed or interrupted")
    err=$(echo "$L" | grep -m1 -oE "Traceback|CUDA out of memory|verl exited with code [0-9]+")

    if [ "$fin" -ge 1 ]; then
      [ -z "${SEEN[$a.done]}" ] && { echo "[DONE] $a finished at upd=$upd"; SEEN[$a.done]=1; }
      continue
    fi
    alive=$((alive+1)); beat="$beat $a=$upd"

    [ -n "$err" ] && [ -z "${SEEN[$a.err]}" ] && \
      { echo "[ERROR] $a: $err (upd=$upd)"; SEEN[$a.err]=1; }

    # The cap, asserted in production rather than only in tests. With
    # answer_length.max_penalty=1.0 the reward floor is -1.819, so any score
    # below that means the cap is NOT live on the real reward path -- which is
    # exactly the shape of the inert-TIS-arm bug (config set, code path never
    # taken). Only meaningful for arms launched after commit db6292b.
    smin=$(echo "$L" | grep -oE "critic/score/min:-?[0-9.e+-]+" | tail -60 | cut -d: -f2 \
           | python3 -c "import sys;v=[float(x) for x in sys.stdin if x.strip()];print(f'{min(v):.3f}' if v else 0)")
    python3 -c "import sys;sys.exit(0 if $smin < -1.9 else 1)" 2>/dev/null && [ -z "${SEEN[$a.cap]}" ] && \
      { echo "[CAP-BREACH] $a critic/score/min=$smin, below the -1.819 floor -- answer_length cap is not live (upd=$upd)"; SEEN[$a.cap]=1; }
    [ "$al" -gt 0 ] && [ -z "${SEEN[$a.alarm]}" ] && \
      { echo "[ALARM] $a ppo_kl crossed 0.01 at upd=$upd -- led both 5k divergences by 20-28 updates"; SEEN[$a.alarm]=1; }
    python3 -c "import sys;sys.exit(0 if $gn>5.0 else 1)" 2>/dev/null && [ -z "${SEEN[$a.gn]}" ] && \
      { echo "[DIVERGING] $a grad_norm $gn (healthy tops out near 0.8) at upd=$upd"; SEEN[$a.gn]=1; }

    # Length collapse, which grad_norm catches only after the fact. seqagg-s1
    # went response_length/min 37 -> 5 at update 20 and mean 1998 -> 12 by
    # update 30, while grad_norm did not cross 5 until update 67. Under
    # seq-mean-token-mean a T-token response weights each of its tokens 1/T, so
    # one 5-token completion outweighs a 6000-token one per token by 1200x --
    # and with a length penalty short responses have positive advantage, so it
    # is self-reinforcing. len_min is the leading indicator.
    # len_min ONLY applies under seq-agg, where the 1/T weighting exists. Under
    # token-mean a 5-token completion is 5 tokens out of ~366,000 and is
    # entirely normal: response_length/min went below 30 thirty-eight times in
    # lam1e4-s2, which was healthy for 3,500+ updates. Gating this wrong turned
    # the watcher into a false-alarm generator across five healthy arms, which
    # is its own failure -- a monitor that cries wolf gets ignored.
    lmean=$(echo "$L" | grep -oE "response_length/mean:[0-9.e+-]+" | tail -5 | cut -d: -f2 \
           | python3 -c "import sys;v=[float(x) for x in sys.stdin if x.strip()];print(f'{sum(v)/len(v):.0f}' if v else 99999)")
    trip="$lmean < 400"
    if echo "$L" | grep -q "loss_agg_mode=seq-mean-token-mean"; then
      lmin=$(echo "$L" | grep -oE "response_length/min:[0-9.e+-]+" | tail -10 | cut -d: -f2 \
             | python3 -c "import sys;v=[float(x) for x in sys.stdin if x.strip()];print(f'{min(v):.0f}' if v else 99999)")
      trip="$trip or $lmin < 30"
    fi
    python3 -c "import sys;sys.exit(0 if ($trip) else 1)" 2>/dev/null && [ -z "${SEEN[$a.len]}" ] && \
      { echo "[LEN-COLLAPSE] $a response_length mean=$lmean at upd=$upd (healthy is 2000-6500; seqagg-s1 died at 12)"; SEEN[$a.len]=1; }

    # No forward progress. Two polls (~20min) to ride out a container restart,
    # whose vLLM boot alone is ~8min.
    if [ "$upd" = "${LAST[$a]}" ]; then
      STALL[$a]=$(( ${STALL[$a]:-0} + 1 ))
      [ "${STALL[$a]}" -ge 2 ] && [ -z "${SEEN[$a.stall]}" ] && \
        { echo "[STALLED] $a stuck at upd=$upd for ${STALL[$a]} polls"; SEEN[$a.stall]=1; }
    else
      STALL[$a]=0; unset SEEN[$a.stall]
    fi
    LAST[$a]=$upd
  done
  [ "$alive" -eq 0 ] && { echo "[DONE] all arms terminal"; exit 0; }
  [ $((tick % 6)) -eq 0 ] && echo "[hourly] $alive running:$beat"
  sleep 600
done
