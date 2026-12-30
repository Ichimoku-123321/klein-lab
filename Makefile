CC      := gcc
EMCC    := emcc
OPT     ?= -O3 -march=native
CFLAGS  := -std=c11 $(OPT) -Wall -Wextra -Werror -pedantic
WFLAGS  := -std=c11 -O3 -msimd128 -flto -fno-exceptions \
           -s WASM=1 -s ALLOW_MEMORY_GROWTH=1 -s INITIAL_MEMORY=33554432 -s MAXIMUM_MEMORY=134217728 -s STACK_SIZE=1048576 \
           -s EXPORTED_RUNTIME_METHODS='["HEAPU8","HEAPU16","HEAPU32","HEAPF32"]'

.PHONY: all test test1 test2 test5 test6a test6b test9 wasm html clean

all: test

test: test1 test2 test5 test6a test6b test9

test1: klein_core.c klein_core.h test_stage1.c
	$(CC) $(CFLAGS) klein_core.c test_stage1.c -lm -o test_stage1
	./test_stage1

test2: klein_core.c klein_core.h test_stage2.c
	$(CC) $(CFLAGS) klein_core.c test_stage2.c -lm -o test_stage2
	./test_stage2

test5: klein_core.c klein_core.h test_stage5.c
	$(CC) $(CFLAGS) klein_core.c test_stage5.c -lm -o test_stage5
	./test_stage5

test6a: klein_core.c klein_core.h test_stage6a.c
	$(CC) $(CFLAGS) klein_core.c test_stage6a.c -lm -o test_stage6a
	./test_stage6a

test6b: klein_core.c klein_core.h test_stage6b.c
	$(CC) $(CFLAGS) klein_core.c test_stage6b.c -lm -o test_stage6b
	./test_stage6b

test9: s4_exotic.c s4_exotic.h k83_data.h test_stage9.c
	$(CC) $(CFLAGS) s4_exotic.c test_stage9.c -lm -o test_stage9
	./test_stage9

wasm: klein_core.c klein_core.h s4_exotic.c s4_exotic.h k83_data.h
	$(EMCC) $(WFLAGS) klein_core.c s4_exotic.c -o klein_core.js

html: klein_core.c klein_core.h s4_exotic.c s4_exotic.h k83_data.h shell.html build.sh
	sh build.sh

clean:
	rm -f test_stage1 test_stage2 test_stage5 test_stage6a test_stage6b test_stage9 klein_core.js klein_core.wasm index.html
