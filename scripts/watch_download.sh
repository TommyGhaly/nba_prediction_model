#!/bin/zsh
# Show play-by-play download progress every 5 seconds. Reads local files only, so it adds no traffic.
cd "${0:A:h}/.." || exit 1
total=${1:-4093}
count() { ls data/play_by_play | grep -c 'json.gz$'; }
counts=($(count)); times=($(date +%s))
echo "time       saved / total    %    new in 5s   per min (last minute)   time left"
while true; do
  sleep 5
  counts+=($(count)); times+=($(date +%s))
  (( ${#counts} > 13 )) && { shift counts; shift times; }  # keep one minute of history
  now=$counts[-1]
  rate=$(( ((now - counts[1]) * 60 + (times[-1] - times[1]) / 2) / (times[-1] - times[1]) ))
  left="-"; (( rate > 0 )) && left="$(( (total - now + rate - 1) / rate )) min"
  printf "%s   %4d / %d   %3d%%   +%-3d        %-3d                     %s\n" \
    "$(date +%T)" $now $total $(( now * 100 / total )) $(( now - counts[-2] )) $rate "$left"
  if tail -1 data/pbp_fast.log | grep -q "OVER"; then echo "download over"; tail -3 data/pbp_fast.log; break; fi
done
