

#include "common.h"

#define POP_PER_ISLAND 512
#define TOUR_SIZE      3
#define PC             0.9f
#define PM             0.2f

int main(int argc, char* argv[]) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <datafile> <threads> <generations>\n", argv[0]);
        return 1;
    }
    const char* datafile = argv[1];
    int num_threads = atoi(argv[2]);   
    int generations = atoi(argv[3]);
    if (num_threads < 1) num_threads = 1;
    if (num_threads > MAX_ISLANDS) num_threads = MAX_ISLANDS;

    int pop_size = POP_SIZE_TOTAL;  

    City* cities = (City*)malloc(MAX_CITIES * sizeof(City));
    float* dist_matrix = (float*)malloc(MAX_CITIES * MAX_CITIES * sizeof(float));
    int N = 0;

    if (load_dataset(datafile, cities, dist_matrix, &N) != 0) {
        free(cities); free(dist_matrix);
        return 1;
    }
    printf("[Serial] Dataset: %s, N=%d, Generations=%d, PopSize=%d (Strong Scaling)\n",
           datafile, N, generations, pop_size);

    Individual* pop = (Individual*)malloc(pop_size * sizeof(Individual));
    Individual* new_pop = (Individual*)malloc(pop_size * sizeof(Individual));
    unsigned int seed = (unsigned int)time(NULL);

    for (int i = 0; i < pop_size; i++) {
        init_individual(&pop[i], N, &seed);
        evaluate_individual(&pop[i], N, dist_matrix);
    }

    double t_start = get_time();
    int best_idx = find_best(pop, pop_size);
    float best_fitness = pop[best_idx].fitness;

    for (int gen = 0; gen < generations; gen++) {
        
        new_pop[0] = pop[best_idx];

        for (int i = 1; i < pop_size; i++) {
            int p1, p2;
            tournament_select(pop, pop_size, &p1, &p2, TOUR_SIZE, &seed);
            if (lcg_randf(&seed) < PC) {
                ox_crossover(&pop[p1], &pop[p2], &new_pop[i], N, &seed);
            } else {
                new_pop[i] = pop[p1];  
            }
            swap_mutation(&new_pop[i], N, PM, &seed);
            evaluate_individual(&new_pop[i], N, dist_matrix);
        }

        memcpy(pop, new_pop, pop_size * sizeof(Individual));
        best_idx = find_best(pop, pop_size);
        if (pop[best_idx].fitness < best_fitness) {
            best_fitness = pop[best_idx].fitness;
        }

        if ((gen + 1) % 100 == 0) {
            printf("  Gen %d: Best Fitness = %.4f\n", gen + 1, best_fitness);
        }
    }

    double t_end = get_time();
    printf("[Serial] Final Best Fitness = %.4f\n", best_fitness);
    printf("[Serial] Time = %.4f sec\n", t_end - t_start);
    free(pop);
    free(new_pop);
    free(cities);
    free(dist_matrix);
    return 0;
}
