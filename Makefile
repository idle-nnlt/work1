# Makefile for GA-TSP Parallel Programming Assignment
# Target: Windows MinGW-w64 GCC
# Requirements: gcc with pthreads and OpenMP support
#
# Directory structure:
#   src/      - C source files
#   include/  - Header files
#   bin/      - Compiled executables
#   data/     - TSP dataset files
#   tools/    - Python scripts
#   results/  - Test output

CC = gcc
CFLAGS = -O2 -Wall -std=c99 -Iinclude
AVX2FLAGS = -mavx2 -mfma
OMPFLAGS = -fopenmp
PTHREADLIBS = -lpthread
LM = -lm

SRCDIR = src
BINDIR = bin

# 默认目标：编译所有版本
all: dataset serial island_pthread island_omp ms_pthread ms_omp \
     island_pthread_simd island_omp_simd ms_pthread_simd ms_omp_simd \
     ms_pthread_classic ms_omp_dynamic ms_omp_guided ms_pthread_simd_aligned

# ---------- 数据集生成器 ----------
dataset: $(SRCDIR)/dataset_gen.c
	$(CC) $(CFLAGS) $< -o $(BINDIR)/dataset_gen.exe $(LM)

# ---------- 串行基准 ----------
serial: $(SRCDIR)/serial.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(SRCDIR)/serial.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/serial.exe $(LM)

# ---------- 岛屿模型（基础） ----------
island_pthread: $(SRCDIR)/island_pthread.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(SRCDIR)/island_pthread.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/island_pthread.exe $(PTHREADLIBS) $(LM)

island_omp: $(SRCDIR)/island_omp.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(OMPFLAGS) $(SRCDIR)/island_omp.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/island_omp.exe $(LM)

# ---------- 岛屿模型（+ AVX2 SIMD） ----------
island_pthread_simd: $(SRCDIR)/island_pthread.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(AVX2FLAGS) -DUSE_AVX2 $(SRCDIR)/island_pthread.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/island_pthread_simd.exe $(PTHREADLIBS) $(LM)

island_omp_simd: $(SRCDIR)/island_omp.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(OMPFLAGS) $(AVX2FLAGS) -DUSE_AVX2 $(SRCDIR)/island_omp.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/island_omp_simd.exe $(LM)

# ---------- 主从模型（基础） ----------
ms_pthread: $(SRCDIR)/ms_pthread.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(SRCDIR)/ms_pthread.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/ms_pthread.exe $(PTHREADLIBS) $(LM)

ms_omp: $(SRCDIR)/ms_omp.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(OMPFLAGS) $(SRCDIR)/ms_omp.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/ms_omp.exe $(LM)

# ---------- 主从模型（+ AVX2 SIMD） ----------
ms_pthread_simd: $(SRCDIR)/ms_pthread.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(AVX2FLAGS) -DUSE_AVX2 $(SRCDIR)/ms_pthread.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/ms_pthread_simd.exe $(PTHREADLIBS) $(LM)

ms_omp_simd: $(SRCDIR)/ms_omp.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(OMPFLAGS) $(AVX2FLAGS) -DUSE_AVX2 $(SRCDIR)/ms_omp.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/ms_omp_simd.exe $(LM)

# ---------- 标准主从模型（串行遗传操作，用于 Amdahl 分析） ----------
ms_pthread_classic: $(SRCDIR)/ms_pthread_classic.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(SRCDIR)/ms_pthread_classic.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/ms_pthread_classic.exe $(PTHREADLIBS) $(LM)

# ---------- OpenMP schedule 对比（dynamic / guided） ----------
ms_omp_dynamic: $(SRCDIR)/ms_omp.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -DSCHEDULE_DYNAMIC $(SRCDIR)/ms_omp.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/ms_omp_dynamic.exe $(LM)

ms_omp_guided: $(SRCDIR)/ms_omp.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -DSCHEDULE_GUIDED $(SRCDIR)/ms_omp.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/ms_omp_guided.exe $(LM)

# ---------- AVX2 aligned load 对比版本 ----------
ms_pthread_simd_aligned: $(SRCDIR)/ms_pthread.c $(SRCDIR)/ga_ops.c include/common.h
	$(CC) $(CFLAGS) $(AVX2FLAGS) -DUSE_AVX2 -DUSE_AVX2_ALIGNED $(SRCDIR)/ms_pthread.c $(SRCDIR)/ga_ops.c -o $(BINDIR)/ms_pthread_simd_aligned.exe $(PTHREADLIBS) $(LM)

# ---------- 清理 ----------
clean:
	rm -f $(BINDIR)/*.exe

.PHONY: all clean dataset serial island_pthread island_omp ms_pthread ms_omp \
        island_pthread_simd island_omp_simd ms_pthread_simd ms_omp_simd \
        ms_pthread_classic ms_omp_dynamic ms_omp_guided ms_pthread_simd_aligned
