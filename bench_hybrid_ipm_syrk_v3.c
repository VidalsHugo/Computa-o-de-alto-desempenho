// bench_hybrid_ipm_syrk_v3.c
// Implementação híbrida MPI + OpenMP com loop IPM completo
// - Constrói C = I + X * diag(theta) * X^T via produtos externos distribuídos
// - Usa MPI para distribuir colunas de X e reduzir C
// - Implementa loop IPM: atualiza w e theta iterativamente até convergência
// - Realiza fatoração de Cholesky e resolve C * delta = -w no processo mestre (rank 0)
// - OpenMP para paralelismo intra-nó
//
// Compilar (Linux com OpenMPI + OpenMP):
//   mpicc -O3 -fopenmp bench_hybrid_ipm_syrk_v3.c -o bench_hybrid_mpi
//
// Compilar (Windows com MS-MPI + MinGW):
//   gcc -O3 -fopenmp bench_hybrid_ipm_syrk_v3.c -o bench_hybrid_mpi.exe -I"C:\Program Files (x86)\Microsoft SDKs\MPI\Include" -L"C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64" -lmsmpi -lm
//
// Exemplos de execução:
//   mpiexec -n 2 ./bench_hybrid_mpi 512 100000 20 1e-6
//   (argumentos: m n max_iter tol)
//

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#include <mpi.h>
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

/* Fatoração de Cholesky serial in-place em matriz densa C (m x m), armazenada row-major */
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

/* Substituição forward e backward usando fatores de Cholesky in-place (L armazenado no triângulo inferior,
   diagonal contém L_ii). Resolve C x = b, onde C = L L^T. b é sobrescrito com a solução x.
   Usa precisão dupla. */
static void cholesky_solve(double *C, int m, double *b) {
    // Forward: resolve L y = b  (L tem diagonal L_ii em C[i*m+i] e entradas inferiores)
    for (int i = 0; i < m; ++i) {
        double sum = b[i];
        for (int j = 0; j < i; ++j) sum -= C[(size_t)i*m + j] * b[j];
        b[i] = sum / C[(size_t)i*m + i];
    }
    // Backward: resolve L^T x = y
    for (int i = m-1; i >= 0; --i) {
        double sum = b[i];
        for (int j = i+1; j < m; ++j) sum -= C[(size_t)j*m + i] * b[j];
        b[i] = sum / C[(size_t)i*m + i];
    }
}

/* Calcula partição de n colunas entre p processos */
static void compute_partition(int n, int p, int rank, int *local_n, int *offset) {
    int base = n / p;
    int rem = n % p;
    if (rank < rem) {
        *local_n = base + 1;
        *offset = rank * (*local_n);
    } else {
        *local_n = base;
        *offset = rem * (base + 1) + (rank - rem) * base;
    }
}

/* Estimativa de GFLOPS para operação SYRK */
static double gflops_syrk_estimate(int m, int n) {
    double elems = (double)m * (m + 1) / 2.0;
    double flops = elems * (2.0 * (double)n);
    return flops / 1e9;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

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

    if (rank == 0) {
        printf("=================================================================\n");
        printf(" BENCHMARK IPM COMPLETO: Hybrid MPI+OpenMP\n");
        printf(" Constroi C = I + X diag(theta) X^T, resolve Cholesky, atualiza w & theta\n");
        printf("=================================================================\n");
        printf("MPI processes: %d\n", size);
        printf("Max OpenMP threads: %d\n", max_threads);
        printf("Problem size: m=%d, n=%d, max_iter=%d, tol=%.2e\n", m, n, max_iter, tol);
        printf("=================================================================\n");
    }

    /* particiona colunas */
    int local_n, offset;
    compute_partition(n, size, rank, &local_n, &offset);

    /* tamanhos de memória */
    size_t bytesX_local = (size_t)m * (size_t)local_n * sizeof(float);
    size_t bytesC = (size_t)m * (size_t)m * sizeof(double); // usa double para acumulação de C

    /* aloca bloco local X e C_local */
    float *X_local = (float*)malloc(bytesX_local);
    if (!X_local) { fprintf(stderr, "rank %d: malloc X_local failed\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    double *C_local = (double*)malloc(bytesC);
    if (!C_local) { fprintf(stderr, "rank %d: malloc C_local failed\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    double *C_global = NULL;
    if (rank == 0) {
        C_global = (double*)malloc(bytesC);
        if (!C_global) { fprintf(stderr, "rank0: malloc C_global failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    }

    /* rank 0 prepara X completo e distribui blocos empacotados (empacotamento row-major) */
    if (rank == 0) {
        float *X_full = (float*)malloc((size_t)m * (size_t)n * sizeof(float));
        if (!X_full) { fprintf(stderr, "rank0: malloc X_full failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
        fill_random(X_full, (size_t)m * (size_t)n, 42);

        for (int r = 0; r < size; ++r) {
            int ln, off;
            compute_partition(n, size, r, &ln, &off);
            size_t bytes = (size_t)m * (size_t)ln * sizeof(float);
            if (r == 0) {
                for (int i = 0; i < m; ++i) {
                    memcpy(X_local + (size_t)i * ln, X_full + (size_t)i * n + off, (size_t)ln * sizeof(float));
                }
            } else {
                float *buf = (float*)malloc(bytes);
                if (!buf) { fprintf(stderr, "rank0: malloc buf failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
                for (int i = 0; i < m; ++i)
                    memcpy(buf + (size_t)i * ln, X_full + (size_t)i * n + off, (size_t)ln * sizeof(float));
                MPI_Send(buf, (int)(m * ln), MPI_FLOAT, r, 0, MPI_COMM_WORLD);
                free(buf);
            }
        }
        free(X_full);
    } else {
        MPI_Recv(X_local, (int)(m * local_n), MPI_FLOAT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    /* Aloca variáveis IPM: w (primal) e theta_local (pesos por coluna) */
    double *w = (double*)malloc((size_t)m * sizeof(double));
    if (!w) { fprintf(stderr, "rank %d: malloc w failed\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    // Inicializa w com valores não-zero para forçar iterações IPM
    unsigned seed_w = 777 + rank;
    for (int i = 0; i < m; ++i) {
        seed_w = 1664525u * seed_w + 1013904223u;
        w[i] = 0.01 * ((double)((int)(seed_w >> 8) % 100) / 100.0 - 0.5);
    }

    double *theta_local = (double*)malloc((size_t)local_n * sizeof(double));
    if (!theta_local) { fprintf(stderr, "rank %d: malloc theta_local failed\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    for (int j = 0; j < local_n; ++j) theta_local[j] = 1.0; // inicializa theta = 1

    double gflops = gflops_syrk_estimate(m, n);

    if (rank == 0) {
        printf("\nIniciando loop IPM...\n");
    }

    /* Loop IPM: itera até convergência ou max_iter */
    double total_build_time = 0.0, total_reduce_time = 0.0, total_ch_time = 0.0, total_solve_time = 0.0;
    double global_resnorm = 0.0;
    int iter;
    
    for (iter = 0; iter < max_iter; ++iter) {
        if (rank == 0) printf("\n[IPM] iteracao %d iniciando\n", iter);

        /* Zera C_local */
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)m*(size_t)m; ++i) C_local[i] = 0.0;

        /* Constrói C_local com theta: C_local += theta_j * x_j * x_j^T */
        double t_build0 = now_sec();
        for (int j_local = 0; j_local < local_n; ++j_local) {
            double th = theta_local[j_local];
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < m; ++i) {
                double xi = (double)X_local[(size_t)i * local_n + j_local];
                size_t base = (size_t)i * m;
                for (int p = i; p < m; ++p) {
                    double xp = (double)X_local[(size_t)p * local_n + j_local];
                    C_local[base + p] += th * xi * xp;
                }
            }
        }
        double t_build1 = now_sec();
        total_build_time += (t_build1 - t_build0);

        /* Reduz C_local para C_global no rank 0 */
        double t_reduce0 = now_sec();
        MPI_Reduce(C_local, C_global, m*m, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        double t_reduce1 = now_sec();
        total_reduce_time += (t_reduce1 - t_reduce0);

        if (rank == 0) {
            /* Adiciona identidade */
            for (int i = 0; i < m; ++i) C_global[(size_t)i*m + i] += 1.0;
        }

        /* Rank 0: resolve sistema Newton C * delta = -w */
        double resnorm_local = 0.0;
        if (rank == 0) {
            double *C_work = (double*)malloc(bytesC);
            if (!C_work) { fprintf(stderr, "rank0: malloc C_work failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
            memcpy(C_work, C_global, bytesC);

            double *rhs = (double*)malloc((size_t)m * sizeof(double));
            if (!rhs) { fprintf(stderr, "rank0: malloc rhs failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
            for (int i = 0; i < m; ++i) rhs[i] = -w[i];

            double t_ch0 = now_sec();
            int ok = cholesky_inplace(C_work, m);
            double t_ch1 = now_sec();
            total_ch_time += (t_ch1 - t_ch0);

            if (ok != 0) {
                fprintf(stderr, "rank0: Cholesky falhou na iteracao %d\n", iter);
                double failflag = 1.0;
                MPI_Bcast(&failflag, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                free(C_work); free(rhs);
                break;
            } else {
                double t_s0 = now_sec();
                cholesky_solve(C_work, m, rhs);
                double t_s1 = now_sec();
                total_solve_time += (t_s1 - t_s0);

                /* Calcula norma do resíduo */
                double rnorm = 0.0;
                #pragma omp parallel for reduction(+:rnorm) schedule(static)
                for (int i = 0; i < m; ++i) {
                    double sum = 0.0;
                    for (int j = 0; j < m; ++j) sum += C_global[(size_t)i*m + j] * rhs[j];
                    double ri = sum + w[i];
                    rnorm += ri * ri;
                }
                resnorm_local = sqrt(rnorm);
                
                double failflag = 0.0;
                MPI_Bcast(&failflag, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

                /* Atualiza w com step adaptativo (backtracking simples) */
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
            }
        } else {
            double failflag = 999.0;
            MPI_Bcast(&failflag, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            if (failflag != 0.0) break;
        }

        /* Broadcast w atualizado para todos os ranks */
        MPI_Bcast(w, m, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        /* Broadcast resíduo global */
        if (rank == 0) global_resnorm = resnorm_local;
        MPI_Bcast(&global_resnorm, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            printf("[IPM] iter=%d residual_norm=%.6e\n", iter, global_resnorm);
        }

        /* Atualiza theta_local baseado no novo w */
        for (int j_local = 0; j_local < local_n; ++j_local) {
            double s = 0.0;
            for (int i = 0; i < m; ++i) s += (double)X_local[(size_t)i * local_n + j_local] * w[i];
            double new_theta = 1.0 / (1.0 + s * s);
            theta_local[j_local] = 0.7 * theta_local[j_local] + 0.3 * new_theta;
            if (theta_local[j_local] < 1e-12) theta_local[j_local] = 1e-12;
        }

        /* Verifica convergência */
        if (global_resnorm < tol) {
            if (rank == 0) printf("[IPM] Convergiu (resnorm %.3e < tol %.3e) na iteracao %d\n", global_resnorm, tol, iter);
            iter++;
            break;
        }
    }

    /* Relatório final */
    if (rank == 0) {
        printf("\n=== TEMPOS TOTAIS (soma sobre iteracoes) ===\n");
        printf("total build time: %.6f s\n", total_build_time);
        printf("total reduce time: %.6f s\n", total_reduce_time);
        printf("total cholesky time: %.6f s\n", total_ch_time);
        printf("total solve time: %.6f s\n", total_solve_time);
        printf("GFLOPS est (single build): %.2f\n", gflops);
        printf("iteracoes completadas: %d\n", iter);
        printf("residuo final: %.6e\n", global_resnorm);
    }

    /* Finaliza e libera memória */
    free(X_local);
    free(C_local);
    free(w);
    free(theta_local);
    if (rank == 0) free(C_global);

    MPI_Finalize();
    return 0;
}
