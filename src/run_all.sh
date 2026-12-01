#!/bin/bash
# your path: set LOFI_ROOT to your data folder (default: repository root)
ROOT=${LOFI_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
SRC=$(cd "$(dirname "$0")" && pwd)
mkdir -p $ROOT/boundary
for mode in sunset transition night; do
  python3 $SRC/make_tod.py $mode $ROOT/frames_$mode 30 2 2.2 > $ROOT/log_$mode.txt 2>&1
  n=$(ls $ROOT/frames_$mode/f*.png | wc -l)
  last=$((n-1)); prev=$((n-2))
  for i in 0 1 600 1320 $prev $last; do
    f=$(printf "%s/frames_%s/f%05d.png" $ROOT $mode $i)
    [ -f "$f" ] && cp "$f" $ROOT/boundary/${mode}_$(printf %05d $i).png
  done
  rm -f $ROOT/frames_$mode/f*.png
  echo "$mode finished" >> $ROOT/log_all.txt
done
