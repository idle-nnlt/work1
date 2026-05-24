

#include "common.h"

unsigned int lcg_rand(unsigned int* seed) {
    *seed = (*seed * 1103515245u + 12345u) & 0x7fffffffu;
    return *seed;
}

float lcg_randf(unsigned int* seed) {
    
    return (float)(lcg_rand(seed) >> 7) / 16777216.0f;
}

void shuffle_array(int* arr, int n, unsigned int* seed) {
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(lcg_randf(seed) * (i + 1));
        int tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

int load_dataset(const char* filename, City* cities, float* dist_matrix, int* N) {
    FILE* fp = fopen(filename, "r");
    if (!fp) {
        fprintf(stderr, "Error: cannot open %s\n", filename);
        return -1;
    }
    if (fscanf(fp, "%d", N) != 1) {
        fclose(fp);
        return -1;
    }
    if (*N > MAX_CITIES) {
        fprintf(stderr, "Error: N=%d exceeds MAX_CITIES=%d\n", *N, MAX_CITIES);
        fclose(fp);
        return -1;
    }
    for (int i = 0; i < *N; i++) {
        if (fscanf(fp, "%f %f", &cities[i].x, &cities[i].y) != 2) {
            fclose(fp);
            return -1;
        }
    }
    for (int i = 0; i < *N; i++) {
        for (int j = 0; j < *N; j++) {
            if (fscanf(fp, "%f", &dist_matrix[i * (*N) + j]) != 1) {
                fclose(fp);
                return -1;
            }
        }
    }
    fclose(fp);
    return 0;
}

#ifdef _WIN32
#include <windows.h>
double get_time(void) {
    LARGE_INTEGER freq, count;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return (double)count.QuadPart / (double)freq.QuadPart;
}
#else
#include <sys/time.h>
double get_time(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}
#endif

void init_individual(Individual* ind, int N, unsigned int* seed) {
    for (int i = 0; i < N; i++) ind->path[i] = i;
    shuffle_array(ind->path, N, seed);
    ind->fitness = 1e30f;
}

void evaluate_individual(Individual* ind, int N, const float* dist_matrix) {
    float sum = 0.0f;
    const int* p = ind->path;
    for (int i = 0; i < N - 1; i++) {
        sum += dist_matrix[p[i] * N + p[i + 1]];
    }
    sum += dist_matrix[p[N - 1] * N + p[0]];
    ind->fitness = sum;
}

void evaluate_individual_prefetch(Individual* ind, int N, const float* dist_matrix) {
    float sum = 0.0f;
    const int* p = ind->path;
    int i = 0;
    
    for (; i + 4 <= N - 1; i += 4) {
        sum += dist_matrix[p[i]     * N + p[i + 1]];
        sum += dist_matrix[p[i + 1] * N + p[i + 2]];
        sum += dist_matrix[p[i + 2] * N + p[i + 3]];
        sum += dist_matrix[p[i + 3] * N + p[i + 4]];
        
        if (i + 16 < N - 1) {
            int a = p[i + 16];
            int b = p[i + 17];
            __builtin_prefetch(&dist_matrix[a * N + b], 0, 3);
        }
    }
    
    for (; i < N - 1; i++) {
        sum += dist_matrix[p[i] * N + p[i + 1]];
    }
    sum += dist_matrix[p[N - 1] * N + p[0]];
    ind->fitness = sum;
}

#ifdef __AVX2__

static inline void evaluate_individual_avx2_core(Individual* ind, int N, const float* dist_matrix,
                                                  __m256i (*load_idx)(const __m256i*)) {
    int path_ext[MAX_CITIES + 8];
    memcpy(path_ext, ind->path, N * sizeof(int));
    path_ext[N] = ind->path[0];

    __m256 vsum = _mm256_setzero_ps();
    int i = 0;

    for (; i + 8 <= N; i += 8) {
        int idx[8];
        for (int j = 0; j < 8; j++) {
            int a = path_ext[i + j];
            int b = path_ext[i + j + 1];
            idx[j] = a * N + b;
        }
        __m256i vidx = load_idx((__m256i*)idx);
        __m256 vd  = _mm256_i32gather_ps(dist_matrix, vidx, 4);
        vsum = _mm256_add_ps(vsum, vd);
    }

    float sum = 0.0f;
    for (; i < N; i++) {
        int a = path_ext[i];
        int b = path_ext[i + 1];
        sum += dist_matrix[a * N + b];
    }

    __m128 lo = _mm256_castps256_ps128(vsum);
    __m128 hi = _mm256_extractf128_ps(vsum, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    sum += _mm_cvtss_f32(lo);

    ind->fitness = sum;
}

void evaluate_individual_avx2(Individual* ind, int N, const float* dist_matrix) {
    
    evaluate_individual_avx2_core(ind, N, dist_matrix, _mm256_loadu_si256);
}

void evaluate_individual_avx2_aligned(Individual* ind, int N, const float* dist_matrix) {
    
    int path_ext[MAX_CITIES + 8] __attribute__((aligned(32)));
    memcpy(path_ext, ind->path, N * sizeof(int));
    path_ext[N] = ind->path[0];

    __m256 vsum = _mm256_setzero_ps();
    int i = 0;

    for (; i + 8 <= N; i += 8) {
        int idx[8] __attribute__((aligned(32)));
        for (int j = 0; j < 8; j++) {
            int a = path_ext[i + j];
            int b = path_ext[i + j + 1];
            idx[j] = a * N + b;
        }
        __m256i vidx = _mm256_load_si256((__m256i*)idx);
        __m256 vd  = _mm256_i32gather_ps(dist_matrix, vidx, 4);
        vsum = _mm256_add_ps(vsum, vd);
    }

    float sum = 0.0f;
    for (; i < N; i++) {
        int a = path_ext[i];
        int b = path_ext[i + 1];
        sum += dist_matrix[a * N + b];
    }

    __m128 lo = _mm256_castps256_ps128(vsum);
    __m128 hi = _mm256_extractf128_ps(vsum, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    sum += _mm_cvtss_f32(lo);

    ind->fitness = sum;
}

#endif 

void ox_crossover(const Individual* p1, const Individual* p2, Individual* child, int N, unsigned int* seed) {
    
    int cut1 = (int)(lcg_randf(seed) * N);
    int cut2 = (int)(lcg_randf(seed) * N);
    if (cut1 > cut2) { int t = cut1; cut1 = cut2; cut2 = t; }

    char used[MAX_CITIES] = {0};
    for (int i = cut1; i <= cut2; i++) {
        child->path[i] = p1->path[i];
        used[p1->path[i]] = 1;
    }

    int idx = (cut2 + 1) % N;
    for (int i = 0; i < N; i++) {
        int city = p2->path[(cut2 + 1 + i) % N];
        if (!used[city]) {
            child->path[idx] = city;
            used[city] = 1;
            idx = (idx + 1) % N;
        }
    }
    child->fitness = 1e30f;
}

void swap_mutation(Individual* ind, int N, float pm, unsigned int* seed) {
    if (lcg_randf(seed) < pm) {
        int i = (int)(lcg_randf(seed) * N);
        int j = (int)(lcg_randf(seed) * N);
        int tmp = ind->path[i];
        ind->path[i] = ind->path[j];
        ind->path[j] = tmp;
    }
}

void tournament_select(const Individual* pop, int pop_size, int* p1_idx, int* p2_idx, int tour_size, unsigned int* seed) {
    int best = (int)(lcg_randf(seed) * pop_size);
    for (int i = 1; i < tour_size; i++) {
        int idx = (int)(lcg_randf(seed) * pop_size);
        if (pop[idx].fitness < pop[best].fitness) best = idx;
    }
    *p1_idx = best;

    best = (int)(lcg_randf(seed) * pop_size);
    for (int i = 1; i < tour_size; i++) {
        int idx = (int)(lcg_randf(seed) * pop_size);
        if (pop[idx].fitness < pop[best].fitness) best = idx;
    }
    *p2_idx = best;
}

int find_best(const Individual* pop, int pop_size) {
    int best = 0;
    for (int i = 1; i < pop_size; i++) {
        if (pop[i].fitness < pop[best].fitness) best = i;
    }
    return best;
}

int find_worst(const Individual* pop, int pop_size) {
    int worst = 0;
    for (int i = 1; i < pop_size; i++) {
        if (pop[i].fitness > pop[worst].fitness) worst = i;
    }
    return worst;
}
