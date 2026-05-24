

#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __AVX2__
#include <immintrin.h>
#endif

#define MAX_CITIES        2048   
#define MAX_POP_PER_ISLAND 1024  
#define MAX_ISLANDS        32    
#define MAX_MIGRATE        8     
#define POP_SIZE_TOTAL     4096  

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    int   path[MAX_CITIES];   
    float fitness;            
} Individual;

typedef struct {
    float x, y;
} City;

int load_dataset(const char* filename, City* cities, float* dist_matrix, int* N);

double get_time(void);

unsigned int lcg_rand(unsigned int* seed);

float lcg_randf(unsigned int* seed);

void shuffle_array(int* arr, int n, unsigned int* seed);

void init_individual(Individual* ind, int N, unsigned int* seed);

void evaluate_individual(Individual* ind, int N, const float* dist_matrix);
void evaluate_individual_prefetch(Individual* ind, int N, const float* dist_matrix);

#ifdef __AVX2__

void evaluate_individual_avx2(Individual* ind, int N, const float* dist_matrix);

void evaluate_individual_avx2_aligned(Individual* ind, int N, const float* dist_matrix);
#endif

void ox_crossover(const Individual* p1, const Individual* p2, Individual* child, int N, unsigned int* seed);

void swap_mutation(Individual* ind, int N, float pm, unsigned int* seed);

void tournament_select(const Individual* pop, int pop_size, int* p1_idx, int* p2_idx, int tour_size, unsigned int* seed);

int find_best(const Individual* pop, int pop_size);

int find_worst(const Individual* pop, int pop_size);

#endif 
