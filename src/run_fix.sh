#!/bin/bash
# Re-render sunset + transition with the glint-free passes (after run_all.sh finishes).
# your path: set LOFI_ROOT to your data folder (default: repository root)
while pgrep -f run_all.sh > /dev/null; do sleep 20; done
ROOT=${LOFI_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
SRC=$(cd "$(dirname "$0")" && pwd)
for mode in sunset transition; do
  out=$ROOT/frames_${mode}_v3
  rm -rf $out; mkdir -p $out
  python3 $SRC/make_tod.py $mode $out 30 2 2.2 > $ROOT/log_${mode}_v3.txt 2>&1
  n=$(ls $out/f*.png | wc -l)
  last=$((n-1)); prev=$((n-2))
  for i in 0 1 600 1320 $prev $last; do
    f=$(printf "%s/f%05d.png" $out $i)
    [ -f "$f" ] && cp "$f" $ROOT/boundary/${mode}_$(printf %05d $i).png
  done
  rm -f $out/f*.png
  echo "$mode v3 finished" >> $ROOT/log_all.txt
done
