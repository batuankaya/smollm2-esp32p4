# PC referans derlemesi (w64devkit gcc ile test edildi: C:/Users/user/tools/w64devkit/bin)
# OpenMP yalnizca matmul satirlarini paralel yapar; sonuclari degistirmez.
CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -fopenmp
# Komut satirindan CFLAGS verilse bile FMA birlestirme kapali kalir (kart ile bit-bit ayni sonuc)
override CFLAGS += -ffp-contract=off
EXE := $(if $(filter Windows_NT,$(OS)),.exe,)

all: run$(EXE) runq$(EXE) runt$(EXE) runt_lut$(EXE) test_ternary_kernel$(EXE)

run$(EXE): run.c common.h constrained.c constrained.h
	$(CC) $(CFLAGS) -o $@ run.c constrained.c -lm

runq$(EXE): runq.c common.h constrained.c constrained.h
	$(CC) $(CFLAGS) -o $@ runq.c constrained.c -lm

runt$(EXE): runt.c ../../firmware/llm_p4/main/llm_math.h common.h constrained.c constrained.h
	$(CC) $(CFLAGS) -o $@ runt.c constrained.c -lm

# runt'un basit LUT ic dongulu varyanti (RUNT_MATMUL=0), hiz karsilastirmasi icin
runt_lut$(EXE): runt.c ../../firmware/llm_p4/main/llm_math.h common.h constrained.c constrained.h
	$(CC) $(CFLAGS) -DRUNT_MATMUL=0 -o $@ runt.c constrained.c -lm

test_ternary_kernel$(EXE): test_ternary_kernel.c runt.c ../../firmware/llm_p4/main/llm_math.h common.h constrained.c constrained.h
	$(CC) $(CFLAGS) -Wno-unused-function -o $@ test_ternary_kernel.c constrained.c -lm

clean:
	rm -f run$(EXE) runq$(EXE) runt$(EXE) runt_lut$(EXE) test_ternary_kernel$(EXE)
