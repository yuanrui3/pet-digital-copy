#!/bin/bash
# Downloads for "Kirin's cat walk, skeleton only" (work/pets/PROTOCOL_CAT.md), approved by the user on 2026-11-30:
#   Kirin's code (MIT), github.com/briannlongzhao/kirin at 252a5eca, without its submodules
#   kirin_text/ (MIT), huggingface.co/briannlongzhao/kirin at c3a9114a: model.pt, Mean.npy, Std.npy, args.json
#   DistilBERT base uncased (Apache 2.0), huggingface.co/distilbert/distilbert-base-uncased at 12040acc
# Run on a login node; the log ends with DL_DONE or DL_FAIL.
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
set -u
mkdir -p $D/code $D/models/kirin/kirin_text $D/models/distilbert-base-uncased $D/logs
cd $D/code || exit 1
[ -d kirin/.git ] || git clone -q https://github.com/briannlongzhao/kirin.git || { echo "DL_FAIL clone"; exit 1; }
(cd kirin && git checkout -q 252a5ecae27383fb18757ac18da643cc809bbcd2 && git log -1 --format='kirin %H %ad') \
  || { echo "DL_FAIL checkout"; exit 1; }
get() {  # url dest
  [ -s "$2" ] || { curl -sSfL --retry 3 -o "$2.part" "$1" && mv -f "$2.part" "$2"; }
  [ -s "$2" ] || { echo "DL_FAIL $2"; exit 1; }
}
# KIRIN_MODELS: which model folders (default kirin_text; kirin_text_image approved by the user on 2026-11-30)
K=https://huggingface.co/briannlongzhao/kirin/resolve/c3a9114a1604e2fd5f1203df0dfc610137962a6c
for m in ${KIRIN_MODELS:-kirin_text}; do
  mkdir -p $D/models/kirin/$m
  for f in model.pt Mean.npy Std.npy args.json; do get $K/$m/$f $D/models/kirin/$m/$f; done
done
B=https://huggingface.co/distilbert/distilbert-base-uncased/resolve/12040accade4e8a0f71eabdb258fecc2e7e948be
for f in config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt; do
  get $B/$f $D/models/distilbert-base-uncased/$f
done
ls -l $D/models/kirin/* $D/models/distilbert-base-uncased
sha256sum $D/models/kirin/*/model.pt $D/models/distilbert-base-uncased/model.safetensors
echo DL_DONE
