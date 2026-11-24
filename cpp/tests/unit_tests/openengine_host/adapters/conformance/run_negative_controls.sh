#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Negative controls of the adapter conformance suite: runs the suite against libbroken_oeh_adapter.so (the null
# adapter with one deliberate defect, brokenAdapter.cpp) and checks that the test guarding each rule fails, while the
# same test passes with defect "none" (the wrapper itself is sound). Exit status 0 only when every control behaves.
#
# usage: run_negative_controls.sh CONFORMANCE_BINARY BROKEN_SO [LOG_DIR]
set -uo pipefail
BIN=${1:?conformance binary}
SO=${2:?libbroken_oeh_adapter.so}
LOG=${3:-$(mktemp -d)}
mkdir -p "$LOG"
NULLCFG='{"step_us":1000,"threads":2}'
# defect  test that must fail (gtest filter)
CONTROLS=(
  "double_terminal AdapterTest.EachSubmittedHandleEndsExactlyOnce"
  "unknown_handle AdapterTest.EachSubmittedHandleEndsExactlyOnce"
  "dead_twice AdapterTest.EachSubmittedHandleEndsExactlyOnce"
  "events_after_dead AdapterTest.EachSubmittedHandleEndsExactlyOnce"
  "unregistered_thread AdapterTest.CallbacksComeFromRegisteredThreads"
  "cancel_deadlock AdapterTest.ReentrantCancelFromOnEvents"
  "cancel_deadlock CoreDirectionTest.OverloadCancelsFromInsideOnEvents"
  "blocking_cancel AdapterTest.RequestPathDoesNotBlock"
  "blocking_submit AdapterTest.BlockedSinkDoesNotBlockTheRequestPath"
  "after_stop AdapterTest.StartServeQuiesceStop"
  "health_always AdapterTest.OlderSinkWithoutHealthAndGone"
  "prepare_garbage_ok AdapterTest.PrepareRejectsMalformedRequest"
  "abi_any AdapterTest.RejectsAnotherAbiMajor"
  "control_done_twice AdapterTest.ControlCallsCompleteExactlyOnce"
  "control_done_twice CoreDirectionTest.SteadyTrafficInlineDispatch"
  "none AdapterTest.ExportsOnlyTheCreateSymbol"
)
bad=0
run() { # defect filter -> rc, log
  local defect=$1 filter=$2 out=$LOG/$1--$2.log
  timeout 300 "$BIN" --adapter "$SO" --adapter-config "{\"defect\":\"$defect\",\"null\":$NULLCFG}" \
    --terminal-timeout-ms 5000 --gtest_filter="$filter" > "$out" 2>&1
  echo $?
}
for c in "${CONTROLS[@]}"; do
  set -- $c
  defect=$1 filter=$2
  rc=$(run "$defect" "$filter")
  out=$LOG/$defect--$filter.log
  if [ "$rc" != 0 ] && grep -qE "^\[  FAILED  \] $filter|^\[ DEADLOCK \]" "$out"; then
    verdict=DETECTED
  else
    verdict=MISSED; bad=1
  fi
  # Positive control: the same test with no defect passes (ExportsOnly is a property of the library: no control).
  pos=-
  if [ "$filter" != AdapterTest.ExportsOnlyTheCreateSymbol ]; then
    prc=$(run none "$filter")
    if [ "$prc" = 0 ] && grep -qE "^\[       OK \] $filter" "$LOG/none--$filter.log"; then pos=PASS; else pos=FAIL; bad=1; fi
  fi
  printf 'NEGCTL defect=%-20s test=%-55s rc=%-3s %s none=%s\n' "$defect" "$filter" "$rc" "$verdict" "$pos"
done
echo "NEGCTL_SUMMARY $([ $bad = 0 ] && echo ALL_DETECTED || echo SOME_MISSED) log=$LOG"
exit $bad
