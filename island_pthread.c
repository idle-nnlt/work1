

#include "common.h"
#include <pthread.h>

#define POP_PER_ISLAND 512
#define TOUR_SIZE      3
#define PC             0.9f
#define PM             0.2f
#define MIG_SIZE       4   

#ifdef USE_AVX2
#define EVAL(ind, N, dist) evaluate_individual_avx2(ind, N, dist)
#else
#define EVAL(ind, N, dist) evaluate_individual(ind, N, dist)
#endif

typedef struct {
    int tid;
    int N;
    int num_islands;
    int generations;
    int mig_freq;
    const float* dist_matrix;
    Individual* local_pop;        
    Individual* migrate_buf;      
    pthread_barrier_t* barrier;
} ThreadArg;

static void* island_worker(void* arg) {
    ThreadArg* a = (ThreadArg*)arg;
    int tid = a->tid;
    int N = a->N;
    int pop_size = POP_SIZE_TOTAL / a->num_islands;  
    unsigned int seed = (unsigned int)(time(NULL) ^ (tid * 12345));

    Individual* pop = a->local_pop;
    Individual* new_pop = (Individual*)malloc(pop_size * sizeof(Individual));

    for (int i = 0; i < pop_size; i++) {
        init_individual(&pop[i], N, &seed);
        EVAL(&pop[i], N, a->dist_matrix);
    }

    for (int gen = 0; gen < a->generations; gen++) {
        
        int best_local = find_best(pop, pop_size);
        new_pop[0] = pop[best_local];  

        for (int i = 1; i < pop_size; i++) {
            int p1, p2;
            tournament_select(pop, pop_size, &p1, &p2, TOUR_SIZE, &seed);
            if (lcg_randf(&seed) < PC) {
                ox_crossover(&pop[p1], &pop[p2], &new_pop[i], N, &seed);
            } else {
                new_pop[i] = pop[p1];
            }
            swap_mutation(&new_pop[i], N, PM, &seed);
            EVAL(&new_pop[i], N, a->dist_matrix);
        }
        memcpy(pop, new_pop, pop_size * sizeof(Individual));

        if ((gen + 1) % a->mig_freq == 0) {
            
            int selected[MIG_SIZE];
            for (int k = 0; k < MIG_SIZE; k++) {
                float min_fit = 1e30f;
                int min_idx = -1;
                for (int i = 0; i < pop_size; i++) {
                    int already = 0;
                    for (int kk = 0; kk < k; kk++) {
                        if (selected[kk] == i) { already = 1; break; }
                    }
                    if (!already && pop[i].fitness < min_fit) {
                        min_fit = pop[i].fitness;
                        min_idx = i;
                    }
                }
                selected[k] = min_idx;
                a->migrate_buf[tid * MIG_SIZE + k] = pop[min_idx];
            }
            
            pthread_barrier_wait(a->barrier);

            for (int src = 0; src < a->num_islands; src++) {
                if (src == tid) continue;
                for (int k = 0; k < MIG_SIZE; k++) {
                    int worst = find_worst(pop, pop_size);
                    pop[worst] = a->migrate_buf[src * MIG_SIZE + k];
                }
            }
            pthread_barrier_wait(a->barrier);
        }
    }
    free(new_pop);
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

    int pop_per_island = POP_SIZE_TOTAL / num_threads;
    printf("[Island-Pthread] File=%s N=%d Islands=%d Gen=%d PopPerIsland=%d TotalPop=%d (Strong Scaling)\n",
           datafile, N, num_threads, generations, pop_per_island, POP_SIZE_TOTAL);

    Individual* populations = (Individual*)malloc(num_threads * pop_per_island * sizeof(Individual));
    Individual* migrate_buf = (Individual*)malloc(num_threads * MIG_SIZE * sizeof(Individual));
    pthread_t* threads = (pthread_t*)malloc(num_threads * sizeof(pthread_t));
    ThreadArg* args = (ThreadArg*)malloc(num_threads * sizeof(ThreadArg));
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, num_threads);

    double t_start = get_time();

    for (int t = 0; t < num_threads; t++) {
        args[t].tid = t;
        args[t].N = N;
        args[t].num_islands = num_threads;
        args[t].generations = generations;
        args[t].mig_freq = 50;  
        args[t].dist_matrix = dist_matrix;
        args[t].local_pop = &populations[t * pop_per_island];
        args[t].migrate_buf = migrate_buf;
        args[t].barrier = &barrier;
        pthread_create(&threads[t], NULL, island_worker, &args[t]);
    }

    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }

    double t_end = get_time();

    float best_fitness = 1e30f;
    for (int t = 0; t < num_threads; t++) {
        Individual* pop = &populations[t * pop_per_island];
        int b = find_best(pop, pop_per_island);
        if (pop[b].fitness < best_fitness) best_fitness = pop[b].fitness;
    }
    printf("[Island-Pthread] Final Best Fitness = %.4f\n", best_fitness);
    printf("[Island-Pthread] Time = %.4f sec\n", t_end - t_start);

    pthread_barrier_destroy(&barrier);
    free(populations);
    free(migrate_buf);
    free(threads);
    free(args);
    free(cities);
    free(dist_matrix);
    return 0;
}
