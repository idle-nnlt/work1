

#include "common.h"

#define POP_PER_ISLAND 512
#define TOUR_SIZE      3
#define PC             0.9f
#define PM             0.2f

#ifdef USE_AVX2
#ifdef USE_AVX2_ALIGNED
#define EVAL(ind, N, dist) evaluate_individual_avx2_aligned(ind, N, dist)
#else
#define EVAL(ind, N, dist) evaluate_individual_avx2(ind, N, dist)
#endif
#elif defined(USE_PREFETCH)
#define EVAL(ind, N, dist) evaluate_individual_prefetch(ind, N, dist)
#else
#define EVAL(ind, N, dist) evaluate_individual(ind, N, dist)
#endif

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
    printf("[MasterSlave-OMP] File=%s N=%d Threads=%d Gen=%d PopSize=%d (Strong Scaling)\n",
           datafile, N, num_threads, generations, pop_size);

    Individual* pop = (Individual*)malloc(pop_size * sizeof(Individual));
    Individual* new_pop = (Individual*)malloc(pop_size * sizeof(Individual));
    float global_best = 1e30f;

    double t_start = get_time();

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        unsigned int seed = (unsigned int)(time(NULL) ^ (tid * 12345));

        #pragma omp master
        {
            for (int i = 0; i < pop_size; i++) {
                init_individual(&pop[i], N, &seed);
                EVAL(&pop[i], N, dist_matrix);
            }
            global_best = pop[find_best(pop, pop_size)].fitness;
        }
        #pragma omp barrier

        for (int gen = 0; gen < generations; gen++) {
            
            #pragma omp master
            {
                int best_idx = find_best(pop, pop_size);
                new_pop[0] = pop[best_idx];
            }
            #pragma omp barrier

#if defined(SCHEDULE_DYNAMIC)
            #pragma omp for schedule(dynamic)
#elif defined(SCHEDULE_GUIDED)
            #pragma omp for schedule(guided)
#else
            #pragma omp for schedule(static)
#endif
            for (int i = 1; i < pop_size; i++) {
                int p1, p2;
                tournament_select(pop, pop_size, &p1, &p2, TOUR_SIZE, &seed);
                if (lcg_randf(&seed) < PC) {
                    ox_crossover(&pop[p1], &pop[p2], &new_pop[i], N, &seed);
                } else {
                    new_pop[i] = pop[p1];
                }
                swap_mutation(&new_pop[i], N, PM, &seed);
            }

#if defined(SCHEDULE_DYNAMIC)
            #pragma omp for schedule(dynamic)
#elif defined(SCHEDULE_GUIDED)
            #pragma omp for schedule(guided)
#else
            #pragma omp for schedule(static)
#endif
            for (int i = 0; i < pop_size; i++) {
                EVAL(&new_pop[i], N, dist_matrix);
            }

            #pragma omp master
            {
                Individual* tmp = pop;
                pop = new_pop;
                new_pop = tmp;

                int best_idx = find_best(pop, pop_size);
                if (pop[best_idx].fitness < global_best) {
                    global_best = pop[best_idx].fitness;
                }
                if ((gen + 1) % 100 == 0) {
                    printf("  Gen %d: Best Fitness = %.4f\n", gen + 1, global_best);
                }
            }
            #pragma omp barrier
        }
    }

    double t_end = get_time();

    printf("[MasterSlave-OMP] Final Best Fitness = %.4f\n", global_best);
    printf("[MasterSlave-OMP] Time = %.4f sec\n", t_end - t_start);

    free(pop);
    free(new_pop);
    free(cities);
    free(dist_matrix);
    return 0;
}
