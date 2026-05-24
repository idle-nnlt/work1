

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#include <direct.h>
#define MKDIR(path) _mkdir(path)
#else
#include <sys/stat.h>
#include <sys/types.h>
#define MKDIR(path) mkdir(path, 0755)
#endif

typedef struct {
    float x, y;
} City;

static void generate_instance(int N, const char* filename) {
    City* cities = (City*)malloc(N * sizeof(City));
    float* dist = (float*)malloc(N * N * sizeof(float));

    for (int i = 0; i < N; i++) {
        cities[i].x = (float)(rand() % 10000) / 10.0f;
        cities[i].y = (float)(rand() % 10000) / 10.0f;
    }

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float dx = cities[i].x - cities[j].x;
            float dy = cities[i].y - cities[j].y;
            dist[i * N + j] = sqrtf(dx * dx + dy * dy);
        }
    }
    
    FILE* fp = fopen(filename, "w");
    if (!fp) {
        fprintf(stderr, "Error: cannot write to %s\n", filename);
        free(cities);
        free(dist);
        return;
    }

    fprintf(fp, "%d\n", N);
    for (int i = 0; i < N; i++) {
        fprintf(fp, "%.4f %.4f\n", cities[i].x, cities[i].y);
    }
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            fprintf(fp, "%.4f", dist[i * N + j]);
            if (j < N - 1) fprintf(fp, " ");
        }
        fprintf(fp, "\n");
    }
    fclose(fp);
    printf("Generated: %s (N=%d)\n", filename, N);
    
    free(cities);
    free(dist);
}

int main() {
    int sizes[] = {48, 100, 200, 500, 1000, 2000};
    int num = sizeof(sizes) / sizeof(sizes[0]);
    
    srand((unsigned)time(NULL));
    MKDIR("data");
    
    for (int i = 0; i < num; i++) {
        char fname[64];
        snprintf(fname, sizeof(fname), "data/tsp_%d.txt", sizes[i]);
        generate_instance(sizes[i], fname);
    }
    return 0;
}
