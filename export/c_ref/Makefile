# PC referans derlemesi (w64devkit gcc ile test edildi: C:/Users/user/tools/w64devkit/bin)
# OpenMP yalnizca matmul satirlarini paralel yapar; sonuclari degistirmez.
CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -fopenmp
EXE := $(if $(filter Windows_NT,$(OS)),.exe,)

all: run$(EXE) runq$(EXE)

run$(EXE): run.c common.h
	$(CC) $(CFLAGS) -o $@ run.c -lm

runq$(EXE): runq.c common.h
	$(CC) $(CFLAGS) -o $@ runq.c -lm

clean:
	rm -f run$(EXE) runq$(EXE)
