// bench_openmp_ipm_syrk.c
// OpenMP-only implementation (no MPI) with full IPM loop
// - Constructs C = I + X * diag(theta) * X^T via outer-products
// - Uses OpenMP for parallel computation
// - Implements IPM loop: updates w and theta iteratively until convergence
// - Performs Cholesky and solves C * delta = -w
//
// Compile (Windows with MinGW):
//   gcc -O3 -fopenmp bench_openmp_ipm_syrk.c -o bench_openmp_ipm.exe -lm
//
// Compile (Linux):
//   gcc -O3 -fopenmp bench_openmp_ipm_syrk.c -o bench_openmp_ipm -lm
//
// Example runs:
//   ./bench_openmp_ipm 512 100000 20 1e-6
//   (args: m n max_iter tol)

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#if defined(_OPENMP)
  #include <omp.h>
#endif

static double now_sec(void) {
#if defined(_WIN32)
    return (double)clock() / (double)CLOCKS_PER_SEC;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

static void fill_random(float *x, size_t len, unsigned seed) {
    unsigned s = seed ? seed : 1234567u;
    for (size_t i = 0; i < len; ++i) {
        s = 1664525u * s + 1013904223u;
        x[i] = (float)((int)(s >> 8) % 1000) / 1000.0f - 0.5f;
    }
}

/* serial Cholesky inplace on dense matrix C (m x m), stored row-major */
static int cholesky_inplace(double *C, int m) {
    for (int k = 0; k < m; ++k) {
        double sum = C[(size_t)k*m + k];
        for (int p = 0; p < k; ++p) sum -= C[(size_t)k*m + p] * C[(size_t)k*m + p];
        if (sum <= 0.0) return -1;
        double lkk = sqrt(sum);
        C[(size_t)k*m + k] = lkk;
        for (int i = k+1; i < m; ++i) {
            double s = C[(size_t)i*m + k];
            for (int p = 0; p < k; ++p) s -= C[(size_t)i*m + p] * C[(size_t)k*m + p];
            C[(size_t)i*m + k] = s / lkk;
        }
        for (int j = k+1; j < m; ++j) C[(size_t)k*m + j] = 0.0;
    }
    return 0;
}

/* forward and backward substitution using Cholesky factors in-place */
static void cholesky_solve(double *C, int m, double *b) {
    // Forward: solve L y = b
    for (int i = 0; i < m; ++i) {
        double sum = b[i];
        for (int j = 0; j < i; ++j) sum -= C[(size_t)i*m + j] * b[j];
        b[i] = sum / C[(size_t)i*m + i];
    }
    // Backward: solve L^T x = y
    for (int i = m-1; i >= 0; --i) {
        double sum = b[i];
        for (int j = i+1; j < m; ++j) sum -= C[(size_t)j*m + i] * b[j];
        b[i] = sum / C[(size_t)i*m + i];
    }
}

/* GFLOPS estimate */
static double gflops_syrk_estimate(int m, int n) {
    double elems = (double)m * (m + 1) / 2.0;
    double flops = elems * (2.0 * (double)n);
    return flops / 1e9;
}

int main(int argc, char **argv) {
    int m = 512;
    int n = 100000;
    int max_iter = 20;
    double tol = 1e-6;

    if (argc >= 2) m = atoi(argv[1]);
    if (argc >= 3) n = atoi(argv[2]);
    if (argc >= 4) max_iter = atoi(argv[3]);
    if (argc >= 5) tol = atof(argv[4]);

#if defined(_OPENMP)
    int max_threads = omp_get_max_threads();
#else
    int max_threads = 1;
#endif

    printf("=================================================================\n");
    printf(" BENCHMARK IPM COMPLETO: OpenMP-only\n");
    printf(" Constroi C = I + X diag(theta) X^T, resolve Cholesky, atualiza w & theta\n");
    printf("=================================================================\n");
    printf("OpenMP threads: %d\n", max_threads);
    printf("Problem size: m=%d, n=%d, max_iter=%d, tol=%.2e\n", m, n, max_iter, tol);
    printf("=================================================================\n");

    /* memory allocation */
    size_t bytesX = (size_t)m * (size_t)n * sizeof(float);
    size_t bytesC = (size_t)m * (size_t)m * sizeof(double);

    float *X = (float*)malloc(bytesX);
    if (!X) { fprintf(stderr, "malloc X failed\n"); return 1; }
    double *C = (double*)malloc(bytesC);
    if (!C) { fprintf(stderr, "malloc C failed\n"); return 1; }

    /* initialize X */
    fill_random(X, (size_t)m * (size_t)n, 42);

    /* Aloca variáveis IPM */
    double *w = (double*)malloc((size_t)m * sizeof(double));
    if (!w) { fprintf(stderr, "malloc w failed\n"); return 1; }
    // Inicializa w com valores não-zero para forçar iterações IPM
    unsigned seed_w = 777;
    for (int i = 0; i < m; ++i) {
        seed_w = 1664525u * seed_w + 1013904223u;
        w[i] = 0.01 * ((double)((int)(seed_w >> 8) % 100) / 100.0 - 0.5);
    }

    double *theta = (double*)malloc((size_t)n * sizeof(double));
    if (!theta) { fprintf(stderr, "malloc theta failed\n"); return 1; }
    for (int j = 0; j < n; ++j) theta[j] = 1.0;

    double gflops = gflops_syrk_estimate(m, n);

    printf("\nIniciando loop IPM...\n");

    /* Loop IPM */
    double total_build_time = 0.0, total_ch_time = 0.0, total_solve_time = 0.0;
    double global_resnorm = 0.0;
    int iter;

    for (iter = 0; iter < max_iter; ++iter) {
        printf("\n[IPM] iteracao %d iniciando\n", iter);

        /* zero C */
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)m*(size_t)m; ++i) C[i] = 0.0;

        /* Build C with theta: C += theta_j * x_j * x_j^T */
        double t_build0 = now_sec();
        for (int j = 0; j < n; ++j) {
            double th = theta[j];
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < m; ++i) {
                double xi = (double)X[(size_t)i * n + j];
                size_t base = (size_t)i * m;
                for (int p = i; p < m; ++p) {
                    double xp = (double)X[(size_t)p * n + j];
                    C[base + p] += th * xi * xp;
                }
            }
        }
        double t_build1 = now_sec();
        total_build_time += (t_build1 - t_build0);

        /* add identity */
        for (int i = 0; i < m; ++i) C[(size_t)i*m + i] += 1.0;

        /* Solve Newton system C * delta = -w */
        double *C_work = (double*)malloc(bytesC);
        if (!C_work) { fprintf(stderr, "malloc C_work failed\n"); return 1; }
        memcpy(C_work, C, bytesC);

        double *rhs = (double*)malloc((size_t)m * sizeof(double));
        if (!rhs) { fprintf(stderr, "malloc rhs failed\n"); return 1; }
        for (int i = 0; i < m; ++i) rhs[i] = -w[i];

        double t_ch0 = now_sec();
        int ok = cholesky_inplace(C_work, m);
        double t_ch1 = now_sec();
        total_ch_time += (t_ch1 - t_ch0);

        if (ok != 0) {
            printf("Cholesky failed at iter %d\n", iter);
            free(C_work); free(rhs);
            break;
        }

        double t_s0 = now_sec();
        cholesky_solve(C_work, m, rhs);
        double t_s1 = now_sec();
        total_solve_time += (t_s1 - t_s0);

        /* compute residual norm */
        double rnorm = 0.0;
        #pragma omp parallel for reduction(+:rnorm) schedule(static)
        for (int i = 0; i < m; ++i) {
            double sum = 0.0;
            for (int j = 0; j < m; ++j) sum += C[(size_t)i*m + j] * rhs[j];
            double ri = sum + w[i];
            rnorm += ri * ri;
        }
        global_resnorm = sqrt(rnorm);
        printf("[IPM] iter=%d residual_norm=%.6e\n", iter, global_resnorm);

        /* update w with adaptive step */
        double alpha = 1.0;
        double wnorm2 = 0.0;
        for (int i = 0; i < m; ++i) wnorm2 += w[i] * w[i];
        double wnorm = sqrt(wnorm2);

        double delt_norm2 = 0.0;
        for (int i = 0; i < m; ++i) delt_norm2 += rhs[i] * rhs[i];
        double delt_norm = sqrt(delt_norm2);

        if (delt_norm > 0.0 && wnorm + alpha * delt_norm > wnorm) {
            while (alpha > 1e-4) {
                double test_norm2 = 0.0;
                for (int i = 0; i < m; ++i) {
                    double t = w[i] + alpha * rhs[i];
                    test_norm2 += t * t;
                }
                if (sqrt(test_norm2) < wnorm) break;
                alpha *= 0.5;
            }
        }

        for (int i = 0; i < m; ++i) w[i] += alpha * rhs[i];

        free(C_work);
        free(rhs);

        /* Update theta */
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int i = 0; i < m; ++i) s += (double)X[(size_t)i * n + j] * w[i];
            double new_theta = 1.0 / (1.0 + s * s);
            theta[j] = 0.7 * theta[j] + 0.3 * new_theta;
            if (theta[j] < 1e-12) theta[j] = 1e-12;
        }

        /* Check convergence */
        if (global_resnorm < tol) {
            printf("[IPM] Converged (resnorm %.3e < tol %.3e) at iter %d\n", global_resnorm, tol, iter);
            iter++;
            break;
        }
    }

    /* Report timing summary */
    printf("\n=== TIMING SUMMARY ===\n");
    printf("total build time: %.6f s\n", total_build_time);
    printf("total cholesky time: %.6f s\n", total_ch_time);
    printf("total solve time: %.6f s\n", total_solve_time);
    printf("GFLOPS est (single build): %.2f\n", gflops);
    printf("completed iterations: %d\n", iter);
    printf("final residual: %.6e\n", global_resnorm);

    /* cleanup */
    free(X);
    free(C);
    free(w);
    free(theta);

    return 0;
}
