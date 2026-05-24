

#include "common.h"
#include <pthread.h>

#define POP_PER_ISLAND 512
#define POP_SIZE  (POP_PER_ISLAND * MAX_ISLANDS)  
#define TOUR_SIZE 3
#define PC        0.9f
#define PM        0.2f

#ifdef USE_AVX2
#ifdef USE_AVX2_ALIGNED
#define EVAL(ind, N, dist) evaluate_individual_avx2_aligned(ind, N, dist)
#else
#define EVAL(ind, N, dist) evaluate_individual_avx2(ind, N, dist)
#endif
#else
#define EVAL(ind, N, dist) evaluate_individual(ind, N, dist)
#endif

typedef struct {
    Individual* volatile cur;   
    Individual* volatile next;  
} PopPair;

typedef struct {
    int tid;
    int N;
    int num_threads;
    int generations;
    const float* dist_matrix;
    PopPair* pp;          
    pthread_barrier_t* barrier;
    float* global_best;   
} ThreadArg;

static void* ms_worker(void* arg) {
    ThreadArg* a = (ThreadArg*)arg;
    int tid = a->tid;
    int N = a->N;
    int pop_size = POP_SIZE_TOTAL;  
    int start = tid * pop_size / a->num_threads;
    int end   = (tid + 1) * pop_size / a->num_threads;
    unsigned int seed = (unsigned int)(time(NULL) ^ (tid * 12345));

    if (tid == 0) {
        for (int i = 0; i < pop_size; i++) {
            init_individual(&a->pp->cur[i], N, &seed);
            EVAL(&a->pp->cur[i], N, a->dist_matrix);
        }
        *a->global_best = a->pp->cur[find_best(a->pp->cur, pop_size)].fitness;
    }
    pthread_barrier_wait(a->barrier);

    for (int gen = 0; gen < a->generations; gen++) {
        
        Individual* pop = a->pp->cur;
        Individual* new_pop = a->pp->next;

        if (tid == 0) {
            int best_idx = find_best(pop, pop_size);
            new_pop[0] = pop[best_idx];
        }
        pthread_barrier_wait(a->barrier);

        int i_start = (start == 0) ? 1 : start;
        for (int i = i_start; i < end; i++) {
            int p1, p2;
            tournament_select(pop, pop_size, &p1, &p2, TOUR_SIZE, &seed);
            if (lcg_randf(&seed) < PC) {
                ox_crossover(&pop[p1], &pop[p2], &new_pop[i], N, &seed);
            } else {
                new_pop[i] = pop[p1];
            }
            swap_mutation(&new_pop[i], N, PM, &seed);
        }
        pthread_barrier_wait(a->barrier);

        for (int i = start; i < end; i++) {
            EVAL(&new_pop[i], N, a->dist_matrix);
        }
        pthread_barrier_wait(a->barrier);

        if (tid == 0) {
            Individual* tmp = a->pp->cur;
            a->pp->cur = a->pp->next;
            a->pp->next = tmp;

            pop = a->pp->cur;  
            int best_idx = find_best(pop, pop_size);
            if (pop[best_idx].fitness < *a->global_best) {
                *a->global_best = pop[best_idx].fitness;
            }

            if ((gen + 1) % 100 == 0) {
                printf("  Gen %d: Best Fitness = %.4f\n", gen + 1, *a->global_best);
            }
        }
        pthread_barrier_wait(a->barrier);
    }
    return NULL;
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <datafile> <threads> <generations>\n", argv[0]);
        return 1;
    }
    const char* datafile = argv[1];
    int num_threads = atoi(argv[2]);
    int generations = atoi(argv[3]);
    if (num_threads > MAX_ISLANDS) num_threads = MAX_ISLANDS;

    City* cities = (City*)malloc(MAX_CITIES * sizeof(City));
    float* dist_matrix = (float*)malloc(MAX_CITIES * MAX_CITIES * sizeof(float));
    int N = 0;
    if (load_dataset(datafile, cities, dist_matrix, &N) != 0) {
        free(cities); free(dist_matrix);
        return 1;
    }

    int pop_size = POP_SIZE_TOTAL;
    printf("[MasterSlave-Pthread] File=%s N=%d Threads=%d Gen=%d PopSize=%d (Strong Scaling)\n",
           datafile, N, num_threads, generations, pop_size);

    Individual* pop = (Individual*)malloc(pop_size * sizeof(Individual));
    Individual* new_pop = (Individual*)malloc(pop_size * sizeof(Individual));
    pthread_t* threads = (pthread_t*)malloc(num_threads * sizeof(pthread_t));
    ThreadArg* args = (ThreadArg*)malloc(num_threads * sizeof(ThreadArg));
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, num_threads);
    float global_best = 1e30f;
    PopPair pp = { pop, new_pop };  

    double t_start = get_time();

    for (int t = 0; t < num_threads; t++) {
        args[t].tid = t;
        args[t].N = N;
        args[t].num_threads = num_threads;
        args[t].generations = generations;
        args[t].dist_matrix = dist_matrix;
        args[t].pp = &pp;
        args[t].barrier = &barrier;
        args[t].global_best = &global_best;
        pthread_create(&threads[t], NULL, ms_worker, &args[t]);
    }

    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }

    double t_end = get_time();

    printf("[MasterSlave-Pthread] Final Best Fitness = %.4f\n", global_best);
    printf("[MasterSlave-Pthread] Time = %.4f sec\n", t_end - t_start);

    pthread_barrier_destroy(&barrier);
    free(pop);
    free(new_pop);
    free(threads);
    free(args);
    free(cities);
    free(dist_matrix);
    return 0;
}
