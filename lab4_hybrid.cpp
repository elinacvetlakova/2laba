
#include <mpi.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

static const double X0 = -1.0, Y0 = -1.0, Z0 = -1.0;
static const double DX =  2.0, DY =  2.0, DZ =  2.0;
static const double A_PARAM = 1e5;      
static const double EPS = 1e-8;
static const int MAX_ITER = 500000;

static inline double phi_exact(double x, double y, double z) {
    return x*x + y*y + z*z;
}
static inline double rho_func(double x, double y, double z) {
    return 6.0 - A_PARAM * phi_exact(x, y, z);
}

int main(int argc, char** argv) {
    // Инициализация MPI с поддержкой потоков
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int Nx = 300, Ny = 300, Nz = 300;
    if (argc > 1) Nx = atoi(argv[1]);
    if (argc > 2) Ny = atoi(argv[2]);
    if (argc > 3) Nz = atoi(argv[3]);

    const double hx = DX / (Nx - 1);
    const double hy = DY / (Ny - 1);
    const double hz = DZ / (Nz - 1);
    const double cx = 1.0 / (hx*hx);
    const double cy = 1.0 / (hy*hy);
    const double cz = 1.0 / (hz*hz);
    const double cc = 2.0*(cx + cy + cz) + A_PARAM;

    // ---------- 1D-декомпозиция по Z ----------
    int inner_z = Nz - 2;
    int base = inner_z / size;
    int rem  = inner_z % size;
    int local_nz = base + (rank < rem ? 1 : 0);

    if (local_nz < 1) {
        if (rank == 0) fprintf(stderr, "Too many processes for Nz=%d\n", Nz);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int k_start = 1;
    for (int p = 0; p < rank; ++p)
        k_start += base + (p < rem ? 1 : 0);

    const int LX = Nx;
    const int LY = Ny;
    const int LZ = local_nz + 2;

    auto idx = [&](int i, int j, int kl) -> size_t {
        return ((size_t)kl * LY + j) * LX + i;
    };

    std::vector<double> phi(LX * LY * LZ, 0.0);
    std::vector<double> phi_new(LX * LY * LZ, 0.0);

    // ---------- Инициализация ----------
    for (int kl = 0; kl < LZ; ++kl) {
        int kg;
        if (kl == 0)            kg = k_start - 1;
        else if (kl == LZ - 1)  kg = k_start + local_nz;
        else                    kg = k_start + kl - 1;
        double z = Z0 + kg * hz;
        for (int j = 0; j < LY; ++j) {
            double y = Y0 + j * hy;
            for (int i = 0; i < LX; ++i) {
                double x = X0 + i * hx;
                bool boundary = (kg == 0 || kg == Nz - 1 || j == 0 || j == Ny - 1 || i == 0 || i == Nx - 1);
                phi[idx(i,j,kl)]     = boundary ? phi_exact(x,y,z) : 0.0;
                phi_new[idx(i,j,kl)] = phi[idx(i,j,kl)];
            }
        }
    }

    int rank_down = (rank > 0)        ? rank - 1 : MPI_PROC_NULL;
    int rank_up   = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;

    const int plane = LX * LY;
    MPI_Datatype z_plane_type;
    MPI_Type_contiguous(plane, MPI_DOUBLE, &z_plane_type);
    MPI_Type_commit(&z_plane_type);

    double t_start = MPI_Wtime();
    int iter = 0;
    double global_diff = 1.0;

    while (iter < MAX_ITER && global_diff >= EPS) {
        MPI_Request reqs[4];
        int nreq = 0;

        // --- Обмен границами (MPI) ---
        if (rank_down != MPI_PROC_NULL) {
            MPI_Irecv(&phi[idx(0,0,0)], 1, z_plane_type, rank_down, 0, MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(&phi[idx(0,0,1)], 1, z_plane_type, rank_down, 1, MPI_COMM_WORLD, &reqs[nreq++]);
        }
        if (rank_up != MPI_PROC_NULL) {
            MPI_Irecv(&phi[idx(0,0,local_nz+1)], 1, z_plane_type, rank_up, 1, MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(&phi[idx(0,0,local_nz)], 1, z_plane_type, rank_up, 0, MPI_COMM_WORLD, &reqs[nreq++]);
        }

        double max_diff = 0.0;
        #pragma omp parallel for collapse(3) schedule(static) reduction(max:max_diff)
        for (int kl = 3; kl <= local_nz - 2; ++kl) {
            for (int j = 1; j < LY - 1; ++j) {
                for (int i = 1; i < LX - 1; ++i) {
                    int kg = k_start + kl - 1;
                    double z = Z0 + kg * hz;
                    double y = Y0 + j * hy;
                    double x = X0 + i * hx;
                    
                    double val = (cx * (phi[idx(i-1,j,kl)] + phi[idx(i+1,j,kl)])
                                + cy * (phi[idx(i,j-1,kl)] + phi[idx(i,j+1,kl)])
                                + cz * (phi[idx(i,j,kl-1)] + phi[idx(i,j,kl+1)])
                                - rho_func(x,y,z)) / cc;
                    phi_new[idx(i,j,kl)] = val;
                    double d = std::fabs(val - phi[idx(i,j,kl)]);
                    if (d > max_diff) max_diff = d; 
                }
            }
        }
        

        if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
        // Фаза 2: приграничные слои (OpenMP)
        int border_ks[4] = {1, 2, local_nz - 1, local_nz};
        for (int b = 0; b < 4; ++b) {
            int kl = border_ks[b];
            if (kl < 1 || kl > local_nz) continue;
            
            #pragma omp parallel for schedule(static) reduction(max:max_diff)
            for (int j = 1; j < LY - 1; ++j) {
                for (int i = 1; i < LX - 1; ++i) {
                    int kg = k_start + kl - 1;
                    double z = Z0 + kg * hz;
                    double y = Y0 + j * hy;
                    double x = X0 + i * hx;
                    
                    double val = (cx * (phi[idx(i-1,j,kl)] + phi[idx(i+1,j,kl)])
                                + cy * (phi[idx(i,j-1,kl)] + phi[idx(i,j+1,kl)])
                                + cz * (phi[idx(i,j,kl-1)] + phi[idx(i,j,kl+1)])
                                - rho_func(x,y,z)) / cc;
                    phi_new[idx(i,j,kl)] = val;
                    double d = std::fabs(val - phi[idx(i,j,kl)]);
                    if (d > max_diff) max_diff = d;
                }
            }
        }
        // --- Граничные условия (можно оставить последовательными, они быстрые) ---
        for (int kl = 0; kl < LZ; ++kl) {
            int kg = (kl == 0) ? (k_start - 1) : (kl == LZ - 1) ? (k_start + local_nz) : (k_start + kl - 1);
            double z = Z0 + kg * hz;
            for (int j = 0; j < LY; ++j) {
                double y = Y0 + j * hy;
                for (int i = 0; i < LX; ++i) {
                    double x = X0 + i * hx;
                    if (kg == 0 || kg == Nz - 1 || j == 0 || j == Ny - 1 || i == 0 || i == Nx - 1)
                        phi_new[idx(i,j,kl)] = phi_exact(x,y,z);
                }
            }
        }

        std::swap(phi, phi_new);

        // --- Сбор нормы (двухуровневый: OpenMP уже собрал в max_diff) ---
        double local_max = max_diff;
        MPI_Allreduce(&local_max, &global_diff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        ++iter;
        if (rank == 0 && (iter % 1000 == 0 || global_diff < EPS))
            printf("Iter %5d | max_diff = %.3e\n", iter, global_diff);
    }

    double t_end = MPI_Wtime();

         // ---------- Оценка точности ----------
    double local_err = 0.0;
    #pragma omp parallel for collapse(3) schedule(static) reduction(max:local_err)
    for (int kl = 1; kl <= local_nz; ++kl) {
        for (int j = 1; j < LY - 1; ++j) {
            for (int i = 1; i < LX - 1; ++i) {
                int kg = k_start + kl - 1;
                double z = Z0 + kg * hz;
                double y = Y0 + j * hy;
                double x = X0 + i * hx;
                
                double err = std::fabs(phi[idx(i,j,kl)] - phi_exact(x,y,z));
                if (err > local_err) local_err = err;
            }
        }
    }
    double global_err = 0.0;
    MPI_Reduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Grid: %dx%dx%d, procs: %d, threads: %d\n", Nx, Ny, Nz, size, omp_get_max_threads());
        printf("Iterations: %d\n", iter);
        printf("Time: %.3f s\n", t_end - t_start);
        printf("Max error: %.3e\n", global_err);
    }

    MPI_Type_free(&z_plane_type);
    MPI_Finalize();
    return 0;
}