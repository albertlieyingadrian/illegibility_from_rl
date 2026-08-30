#!/bin/bash
# Persistent watch over running arms. Emits ONLY actionable events, so silence
# means healthy -- which holds only if every failure path emits something AND
# nothing healthy emits. Both halves have failed here before:
#
#   `[ -z "$L" ] && continue`     a failed fetch silently dropped an arm
#   --tail 60 (the default)       alarms between 10-minute polls scrolled past
#   len_min < 30 for every arm    fired on five healthy arms at once
#   cap assertion for every arm   fired on main-5k, which predates the cap
#
# All four lived in ad-hoc greps that could not be tested. The extraction now
# lives in arm_status.py, checked by tests/test_arm_status.py against the real
# main-5k logs where every outcome is known. Change thresholds THERE and run the
# tests; do not add a bare grep here.
cd /root/illegibility_from_rl
ARMS="${*:-lam1e4-s2 lam0-s1 lam0-s2 mini8x8-s1}"
STATUS=modal_infra/scripts/arm_status.py
declare -A SEEN LAST STALL FAIL CAPPED
SEEN_FILE="${WATCH_SEEN_FILE:-/tmp/watch_arms.seen}"
[ -f "$SEEN_FILE" ] && while read -r k; do SEEN[$k]=1; done < "$SEEN_FILE"
tick=0

while true; do
  tick=$((tick+1)); alive=0; beat=""
  for a in $ARMS; do
    # Whether this arm configures answer_length.max_penalty, read ONCE from the
    # config on the volume. It is not in train.log.
    if [ -z "${CAPPED[$a]+x}" ]; then
      cfg=/tmp/watch_cfg_$a.yaml
      [ -f "$cfg" ] || timeout 120 modal volume get --force illegibility \
        "runs/$a/config.yaml" "$cfg" >/dev/null 2>&1
      if grep -q "max_penalty" "$cfg" 2>/dev/null; then CAPPED[$a]="--capped"
      elif [ -s "$cfg" ]; then CAPPED[$a]=""
      fi                      # unreadable config -> retry next poll
    fi
    S=""
    for try in 1 2; do
      # --all-attempts: without it `run.py logs` shows only the CURRENT attempt,
      # so a restarted arm reads upd=0 and looks stalled-then-reset rather than
      # resumed. Progress is cumulative across attempts; the log is appended.
      S=$(python run.py logs "$a" --tail 0 --all-attempts 2>/dev/null | python3 "$STATUS" ${CAPPED[$a]} 2>/dev/null)
      [ -n "$S" ] && [ "$S" != "empty=1" ] && break
      S=""; sleep 20
    done

    # A fetch failure is an EVENT, not a reason to skip the arm.
    if [ -z "$S" ]; then
      FAIL[$a]=$(( ${FAIL[$a]:-0} + 1 ))
      if [ "${FAIL[$a]}" -ge 2 ] && [ -z "${SEEN[$a.fetch]}" ]; then
        echo "[FETCH-FAIL] $a: log unreadable for ${FAIL[$a]} polls -- arm is UNMONITORED, check by hand"
        SEEN[$a.fetch]=1
      fi
      alive=$((alive+1)); beat="$beat $a=?"; continue
    fi
    FAIL[$a]=0

    eval "$(echo "$S" | sed 's/^/f_/')"      # f_upd, f_grad_max, f_alarm, ...

    if [ "${f_done:-0}" = "1" ]; then
      [ -z "${SEEN[$a.done]}" ] && { echo "[DONE] $a finished at upd=$f_upd"; SEEN[$a.done]=1; }
      continue
    fi
    alive=$((alive+1)); beat="$beat $a=$f_upd"

    fire () {   # fire <key> <message>
      [ -z "${SEEN[$a.$1]}" ] && { echo "$2"; SEEN[$a.$1]=1; echo "$a.$1" >> "$SEEN_FILE"; }
    }
    # MISSING DATA IS NOT ZERO. This was `${1:-0}`, so an empty value compared
    # as 0 and every "< threshold" check fired. A booting container has no
    # metrics lines yet, so a routine restart reported LEN-COLLAPSE on six arms
    # at once -- the loudest alert in the set, for the most normal event.
    gt () { [ -n "$1" ] || return 1; python3 -c "import sys;sys.exit(0 if $1 $2 else 1)" 2>/dev/null; }

    [ -n "$f_fatal" ] && fire err "[ERROR] $a: $f_fatal (upd=$f_upd)"
    [ "${f_alarm:-0}" = "1" ] && \
      fire alarm "[ALARM] $a ppo_kl crossed 0.01 (upd=$f_upd) -- led both 5k divergences by 20-28 updates"
    gt "$f_grad_max" "> 5.0" && \
      fire gn "[DIVERGING] $a grad_norm peaked at $f_grad_max around upd $f_grad_max_at (healthy tops out near 0.8)"
    # Checked BEFORE the latching signals, because it is the one that means
    # "stop paying for this arm now".
    [ "${f_dead:-0}" = "1" ] && \
      fire dead "[DEAD] $a in the absorbing state at upd=$f_upd: grad_norm $f_grad (recent) ~ 0, len=$f_lmean. Producing nothing -- stop it."
    [ -n "$f_degraded_at" ] && \
      fire deg "[DEGRADED] $a score hit $f_degraded_score at upd $f_degraded_at, vs its own best $f_degraded_peak (now $f_score at upd $f_upd)"
    gt "$f_lmean" "< 400" && \
      fire len "[LEN-COLLAPSE] $a response_length mean=$f_lmean at upd=$f_upd (healthy 2000-6500; seqagg-s1 died at 12)"
    # NO len_min rule, for seq-agg or otherwise. seqagg-s2 has drawn six
    # completions under 30 tokens (min 12) and is healthy at 536 updates, so a
    # short completion is not sufficient even where the 1/T weighting applies.
    # A relative rule (5-pt mean < 50% of running max) fires on s2 at update
    # 122. seq-agg collapse is caught by grad_max instead, ~37 updates late.
    # Never finishing inside the budget. Gated at update 1000 because early
    # clipping is EXPECTED in runs/hard_budget -- b1024 starts from a policy
    # whose completions average 4,600 tokens, so clip ~1.0 for the first few
    # hundred updates is the arm doing its job, not failing at it.
    gt "$f_upd" "> 1000" && gt "$f_clip" "> 0.95" && \
      fire clip "[CAP-STUCK] $a clips $f_clip of rollouts at upd=$f_upd (score $f_score) -- the budget is too tight, it never finishes"
    # Only meaningful where the cap is actually configured.
    [ "${f_capped:-0}" = "1" ] && gt "$f_smin_all" "< -3.0" && \
      fire cap "[CAP-BREACH] $a critic/score/min=$f_smin_all -- answer_length cap is not live (capped floor is ~-1.85; uncapped arms reached -17.4)"

    # On the FIRST poll after a restart there is no prior observation, so
    # neither branch may run: taking the "advancing" branch would delete a
    # persisted stall latch for an arm that is still stuck, and re-alert on it
    # every restart. (Observed: dppotv-s2 re-fired STALLED despite the latch
    # being present in the file.)
    if [ -z "${LAST[$a]+x}" ]; then
      :
    elif [ "$f_upd" = "${LAST[$a]}" ]; then
      STALL[$a]=$(( ${STALL[$a]:-0} + 1 ))
      # A static update count is NOT enough. An arm resuming from a checkpoint
      # sits at the same number for the whole ~8min vLLM boot while writing
      # plenty of log; a descheduled one writes nothing. Require both.
      if [ "${STALL[$a]}" -ge 2 ] && gt "$f_quiet_min" "> 15"; then
        fire stall "[STALLED] $a stuck at upd=$f_upd for ${STALL[$a]} polls AND silent for ${f_quiet_min}min"
      fi
    else
      STALL[$a]=0; unset SEEN[$a.stall]
      sed -i "/^${a}\.stall$/d" "$SEEN_FILE" 2>/dev/null
    fi
    LAST[$a]=$f_upd
    unset f_upd f_grad_max f_grad_max_at f_alarm f_fatal f_done f_degraded_at \
          f_score f_score_max f_lmean f_lmin f_smin_all f_seqagg f_capped \
          f_degraded_score f_degraded_peak f_dead f_quiet_min f_clip
  done
  [ "$alive" -eq 0 ] && { echo "[DONE] all arms terminal"; exit 0; }
  [ $((tick % 6)) -eq 0 ] && echo "[hourly] $alive running:$beat"
  sleep 600
done
