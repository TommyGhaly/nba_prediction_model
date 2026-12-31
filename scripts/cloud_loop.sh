#!/bin/bash
# Update the picks again and again until the day's games are over. Run by .github/workflows/update-picks.yml.
# GitHub starts scheduled jobs hours late, so one job has to stay up through the games.
# A job may last 6 hours: with games left near the end, it reports more=yes and the workflow starts another.
set -u
LAST=$((SECONDS + ${LOOP_SECONDS:-19200}))  # 5 hours 20 minutes
all_added=0 quiet=0 more=no

publish() {
  mkdir -p ../cloud/results
  cp predictions/*.csv ../cloud/predictions/ && cp results/live_record.txt ../cloud/results/ || return 1
  (cd ../cloud && git add -A && { git diff --cached --quiet || git commit -qm "Update predictions"; } && git push -q origin cloud) || return 1
  (cd ../page && git add page.json state.json && git commit -q --amend --reset-author -m "Newest picks" && git push -q --force origin page)
}

while true; do
  out=$(mktemp) added=0 failed=no wait=300
  if GITHUB_OUTPUT=$out timeout 600 python src/cloud.py ../page; then
    while IFS='=' read -r name value; do
      case $name in added) added=$value ;; failed) failed=$value ;; wait) wait=$value ;; esac
    done < "$out"
    publish || { echo "could not save this update"; failed=yes; }
  else
    failed=yes
  fi
  all_added=$((all_added + added))
  [ "$wait" = none ] && break  # no games today
  # The box score of the last game can come after its final score, so look once more before stopping.
  if [ "$wait" = 0 ]; then
    quiet=$((quiet + 1)) wait=300
    [ $quiet -ge 2 ] && break
  else
    quiet=0
  fi
  if [ $((SECONDS + wait)) -ge $LAST ]; then
    [ $failed = no ] && more=yes  # after repeated problems, leave it to the schedule
    break
  fi
  echo "next update in $wait seconds"
  sleep "$wait"
done
printf 'added=%s\nfailed=%s\nmore=%s\n' "$all_added" "$failed" "$more" >> "$GITHUB_OUTPUT"
