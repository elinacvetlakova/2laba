
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

static const double X0 = -1.0, Y0 = -1.0, Z0 = -1.0;
static const double DX =  2.0, DY =  2.0, DZ =  2.0;
static const double A_PARAM = 1e5;      
static const double EPS = 1e-8;
static const int MAX_ITER = 5000000;

static inline double phi_exact(double x, double y, double z) {
    return x*x + y*y + z*z;
}
static inline double rho_func(double x, double y, double z) {
    return 6.0 - A_PARAM * phi_exact(x, y, z);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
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
    // Внутренние слои по Z: 1..Nz-2. Делим их между процессами.
    int inner_z = Nz - 2;
    int base = inner_z / size;
    int rem  = inner_z % size;
    int local_nz = base + (rank < rem ? 1 : 0);

    if (local_nz < 1) {
        if (rank == 0)
            fprintf(stderr, "Too many processes for Nz=%d\n", Nz);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int k_start = 1;
    for (int p = 0; p < rank; ++p)
        k_start += base + (p < rem ? 1 : 0);

    // Локальный массив с ghost-слоями по Z: kl = 0..local_nz+1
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
                bool boundary = (kg == 0 || kg == Nz - 1 ||
                                 j == 0  || j  == Ny - 1 ||
                                 i == 0  || i  == Nx - 1);
                phi[idx(i,j,kl)]     = boundary ? phi_exact(x,y,z) : 0.0;
                phi_new[idx(i,j,kl)] = phi[idx(i,j,kl)];
            }
        }
    }

    // ---------- Соседи по Z ----------
    int rank_down = (rank > 0)        ? rank - 1 : MPI_PROC_NULL;
    int rank_up   = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;

    // ---------- Производный тип для слоя Nx × Ny ----------
    // Слой при фиксированном kl — это Nx*Ny непрерывных double,
    // начинается с &phi[idx(0,0,kl)]. Тип нужен, чтобы MPI знал
    // размер сообщения; сам буфер непрерывен, поэтому достаточно
    // MPI_Type_contiguous (или даже просто Nx*Ny, MPI_DOUBLE).
    // Оставляем contiguous для наглядности.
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

        // --- Обмен слоями напрямую из phi в phi ---
        // Отправляем kl=1 (нижний внутренний), принимаем в kl=0 (ghost)
        if (rank_down != MPI_PROC_NULL) {
            MPI_Irecv(&phi[idx(0,0,0)], 1, z_plane_type, rank_down, 0,
                      MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(&phi[idx(0,0,1)], 1, z_plane_type, rank_down, 1,
                      MPI_COMM_WORLD, &reqs[nreq++]);
        }
        // Отправляем kl=local_nz (верхний внутренний), принимаем в kl=local_nz+1
        if (rank_up != MPI_PROC_NULL) {
            MPI_Irecv(&phi[idx(0,0,local_nz+1)], 1, z_plane_type, rank_up, 1,
                      MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(&phi[idx(0,0,local_nz)], 1, z_plane_type, rank_up, 0,
                      MPI_COMM_WORLD, &reqs[nreq++]);
        }

        double max_diff = 0.0;

        // --- Фаза 1: глубоко внутренние слои (kl=3..local_nz-2) ---
        // Не зависят от ghost-слоёв, считаются на фоне обменов.
        for (int kl = 3; kl <= local_nz - 2; ++kl) {
            int kg = k_start + kl - 1;
            double z = Z0 + kg * hz;
            for (int j = 1; j < LY - 1; ++j) {
                double y = Y0 + j * hy;
                for (int i = 1; i < LX - 1; ++i) {
                    double x = X0 + i * hx;
                    double val = (cx * (phi[idx(i-1,j,kl)] + phi[idx(i+1,j,kl)])
                                + cy * (phi[idx(i,j-1,kl)] + phi[idx(i,j+1,kl)])
                                + cz * (phi[idx(i,j,kl-1)] + phi[idx(i,j,kl+1)])
                                - rho_func(x,y,z)) / cc;
                    phi_new[idx(i,j,kl)] = val;
                    max_diff = std::max(max_diff,
                                        std::fabs(val - phi[idx(i,j,kl)]));
                }
            }
        }

        if (nreq > 0)
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

        // --- Фаза 2: приграничные слои (kl=1,2,local_nz-1,local_nz) ---
        // Используют свежие ghost-слои, поэтому считаются после Waitall.
        int border_ks[4] = {1, 2, local_nz - 1, local_nz};
        for (int b = 0; b < 4; ++b) {
            int kl = border_ks[b];
            if (kl < 1 || kl > local_nz) continue;
            int kg = k_start + kl - 1;
            double z = Z0 + kg * hz;
            for (int j = 1; j < LY - 1; ++j) {
                double y = Y0 + j * hy;
                for (int i = 1; i < LX - 1; ++i) {
                    double x = X0 + i * hx;
                    double val = (cx * (phi[idx(i-1,j,kl)] + phi[idx(i+1,j,kl)])
                                + cy * (phi[idx(i,j-1,kl)] + phi[idx(i,j+1,kl)])
                                + cz * (phi[idx(i,j,kl-1)] + phi[idx(i,j,kl+1)])
                                - rho_func(x,y,z)) / cc;
                    phi_new[idx(i,j,kl)] = val;
                    max_diff = std::max(max_diff,
                                        std::fabs(val - phi[idx(i,j,kl)]));
                }
            }
        }

        // --- Граничные условия по X, Y и внешним Z ---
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
                    bool boundary = (kg == 0 || kg == Nz - 1 ||
                                     j == 0  || j  == Ny - 1 ||
                                     i == 0  || i  == Nx - 1);
                    if (boundary)
                        phi_new[idx(i,j,kl)] = phi_exact(x,y,z);
                }
            }
        }

        std::swap(phi, phi_new);

        double local_max = max_diff;
        MPI_Allreduce(&local_max, &global_diff, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD);

        ++iter;
        if (rank == 0 && (iter % 1000 == 0 || global_diff < EPS))
            printf("Iter %5d | max_diff = %.3e\n", iter, global_diff);
    }

    double t_end = MPI_Wtime();

    if (iter >= MAX_ITER)
        printf("WARNING: MAX_ITER reached (%d), diff=%.3e\n", MAX_ITER, global_diff);

    // ---------- Оценка точности ----------
    double local_err = 0.0;
    for (int kl = 1; kl <= local_nz; ++kl) {
        int kg = k_start + kl - 1;
        double z = Z0 + kg * hz;
        for (int j = 1; j < LY - 1; ++j) {
            double y = Y0 + j * hy;
            for (int i = 1; i < LX - 1; ++i) {
                double x = X0 + i * hx;
                local_err = std::max(local_err,
                    std::fabs(phi[idx(i,j,kl)] - phi_exact(x,y,z)));
            }
        }
    }
    double global_err = 0.0;
    MPI_Reduce(&local_err, &global_err, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Grid: %dx%dx%d, procs: %d\n", Nx, Ny, Nz, size);
        printf("Iterations: %d\n", iter);
        printf("Time: %.3f s\n", t_end - t_start);
        printf("Max error: %.3e\n", global_err);
    }

    MPI_Type_free(&z_plane_type);
    MPI_Finalize();
    return 0;
}