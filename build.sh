#!/bin/sh
set -eu
emcc -std=c11 -O3 -msimd128 -flto -fno-exceptions \
  -s WASM=1 -s SINGLE_FILE=1 -s ALLOW_MEMORY_GROWTH=1 \
  -s INITIAL_MEMORY=33554432 -s MAXIMUM_MEMORY=134217728 -s STACK_SIZE=1048576 \
  -s EXPORTED_RUNTIME_METHODS='["HEAPU8","HEAPU16","HEAPU32","HEAPF32"]' \
  klein_core.c s4_exotic.c -o klein_core.js
python3 -c '
import pathlib
tpl = pathlib.Path("shell.html").read_text(encoding="utf-8")
js = pathlib.Path("klein_core.js").read_text(encoding="utf-8")
tag = "<script>" + js + "<" + "/script>"
pathlib.Path("index.html").write_text(tpl.replace("{{{ SCRIPT }}}", tag, 1), encoding="utf-8")
'
rm -f klein_core.js
ls -lh index.html
