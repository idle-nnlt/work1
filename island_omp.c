

#include "common.h"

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
    int N;
    int generations;
    int mig_freq;
    const float* dist_matrix;
    Individual* all_pop;       
    Individual* migrate_buf;   
} SharedData;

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
    printf("[Island-OMP] File=%s N=%d Islands=%d Gen=%d PopPerIsland=%d TotalPop=%d (Strong Scaling)\n",
           datafile, N, num_threads, generations, pop_per_island, POP_SIZE_TOTAL);

    Individual* all_pop = (Individual*)malloc(num_threads * pop_per_island * sizeof(Individual));
    Individual* migrate_buf = (Individual*)malloc(num_threads * MIG_SIZE * sizeof(Individual));
    SharedData sd = { N, generations, 50, dist_matrix, all_pop, migrate_buf };

    double t_start = get_time();

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        int pop_size = pop_per_island;
        Individual* pop = &all_pop[tid * pop_per_island];
        Individual* new_pop = (Individual*)malloc(pop_per_island * sizeof(Individual));
        unsigned int seed = (unsigned int)(time(NULL) ^ (tid * 12345));

        for (int i = 0; i < pop_size; i++) {
            init_individual(&pop[i], N, &seed);
            EVAL(&pop[i], N, dist_matrix);
        }

        for (int gen = 0; gen < generations; gen++) {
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
                EVAL(&new_pop[i], N, dist_matrix);
            }
            memcpy(pop, new_pop, pop_size * sizeof(Individual));

            if ((gen + 1) % sd.mig_freq == 0) {
                
                int selected[MIG_SIZE];
                for (int k = 0; k < MIG_SIZE; k++) {
                    float min_fit = 1e30f;
                    int min_idx = -1;
                    for (int i = 0; i < pop_size; i++) {
                        int already = 0;
                        for (int kk = 0; kk < k; kk++) if (selected[kk] == i) { already = 1; break; }
                        if (!already && pop[i].fitness < min_fit) {
                            min_fit = pop[i].fitness;
                            min_idx = i;
                        }
                    }
                    selected[k] = min_idx;
                    migrate_buf[tid * MIG_SIZE + k] = pop[min_idx];
                }

                #pragma omp barrier

                for (int src = 0; src < num_threads; src++) {
                    if (src == tid) continue;
                    for (int k = 0; k < MIG_SIZE; k++) {
                        int worst = find_worst(pop, pop_size);
                        pop[worst] = migrate_buf[src * MIG_SIZE + k];
                    }
                }
                #pragma omp barrier
            }
        }
        free(new_pop);
    }

    double t_end = get_time();

    float best_fitness = 1e30f;
    for (int t = 0; t < num_threads; t++) {
        Individual* pop = &all_pop[t * pop_per_island];
        int b = find_best(pop, pop_per_island);
        if (pop[b].fitness < best_fitness) best_fitness = pop[b].fitness;
    }
    printf("[Island-OMP] Final Best Fitness = %.4f\n", best_fitness);
    printf("[Island-OMP] Time = %.4f sec\n", t_end - t_start);

    free(all_pop);
    free(migrate_buf);
    free(cities);
    free(dist_matrix);
    return 0;
}
