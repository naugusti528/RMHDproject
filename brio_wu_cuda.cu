// brio_wu_cuda.cu -- GPU (CUDA) version of the relativistic MHD Brio-Wu solver.
//
// brio_wu_physics.cpp stays the untouched CPU reference. This file holds:
//   Phase 1: ONE simulation on the GPU, one thread per grid cell (validate + benchmark)
//   Phase 2: the WHOLE 576-run parameter sweep in ONE kernel launch, one thread block per simulation
//
// Build on Colab (Runtime -> Change runtime type -> T4 GPU):
//   nvcc -O3 -arch=sm_75 -std=c++17 brio_wu_cuda.cu -o solver_gpu                    (fast build)
//   nvcc -O3 -arch=sm_75 -std=c++17 -fmad=false brio_wu_cuda.cu -o solver_gpu_exact  (bit-exact build, see validate)
// Run:
//   ./solver_gpu validate   -> GPU vs CPU on the same simulation, cell by cell
//   ./solver_gpu bench      -> time per step, CPU vs GPU, across grid sizes
//   ./solver_gpu sweep      -> Phase 2: all 576 runs on the GPU, writes a CSV in the same format as the CPU sweep

#include <cstdio>          // printf / fprintf
#include <cstdlib>         // exit, atoi
#include <cstring>         // strcmp for the command-line mode
#include <cmath>           // sqrt, fabs, isnan on the host side
#include <vector>          // host-side arrays
#include <fstream>         // writing the CSV
#include <iostream>        // std::cout (same number formatting as the CPU CSV)
#include <chrono>          // CPU wall-clock timing
#include <cfloat>          // DBL_MAX
#include <cuda_runtime.h>  // the CUDA runtime API: cudaMalloc, cudaMemcpy, kernel launches, events

// HD marks a function as compiled TWICE: once for the CPU (__host__) and once for the GPU (__device__).
// This is the key trick of the port: the physics is written ONCE and the CPU reference and the GPU
// kernels call literally the same code. So any CPU/GPU difference comes from HOW it runs,
// not from two copies of the physics drifting apart.
#define HD __host__ __device__

// Every CUDA API call returns an error code. Kernels and copies fail SILENTLY unless you check,
// so this macro wraps each call, prints the file and line, and stops the program on any error.
#define CUDA_CHECK(call) do {                                                     \
    cudaError_t err_ = (call);                                                     \
    if (err_ != cudaSuccess) {                                                     \
        fprintf(stderr, "CUDA error \"%s\" at %s:%d\n",                            \
                cudaGetErrorString(err_), __FILE__, __LINE__);                     \
        exit(1);                                                                   \
    }                                                                              \
} while (0)

// Threads per block. 256 is a standard choice: a multiple of the 32-thread warp size, and a power
// of two, which the tree reductions below require (they halve the active threads each round).
constexpr int BLOCK = 256;

// =====================================================================================
// Data structures: identical to brio_wu_physics.cpp, with HD added to the member functions
// =====================================================================================

struct Vector3D{
    double vector[3];
    HD double dot_product(const Vector3D& v2) const {
        return vector[0]*v2.vector[0] + vector[1]*v2.vector[1] + vector[2]*v2.vector[2];
    }
    HD double norm_squared() const { return dot_product(*this); }
};

struct GridCell{                 // primitive (physical) variables of one cell
    double rho;  double P;  Vector3D B;  Vector3D v;
    double epsilon;  double h;
};

struct Conserved{                // conserved variables the update equations act on
    double D;  double tau;  Vector3D S;  Vector3D B;
};

struct SweepResult{              // one row of the sweep CSV
    double P_left, P_right, By_left, By_right;
    double vx_left, vx_right;
    double beta_left;
    int floor_count;
    bool completed;
    int max_iterations_seen;
    double min_pressure_seen;
    int step_count;
};

// The CPU code uses std::max({a,b,c}) and std::min({a,b,c}). Those are not callable on the GPU,
// and fmax/fmin treat NaN differently. These helpers copy std::max/std::min's exact behaviour:
// keep the first value, replace it only if a later one compares strictly greater (or less).
// A NaN never compares greater, so it is skipped, exactly as on the CPU. Matching this matters:
// it is what lets the GPU sweep reproduce the CPU CSV.
HD inline double max3(double a, double b, double c){ double r = a; if (r < b) r = b; if (r < c) r = c; return r; }
HD inline double min3(double a, double b, double c){ double r = a; if (b < r) r = b; if (c < r) r = c; return r; }

// =====================================================================================
// Physics: same equations as the CPU class. Changes are mechanical only:
//   HD on every method, std::sqrt -> sqrt, std::abs -> fabs, std::min/max({...}) -> min3/max3,
//   and the lambda inside cons2prim became the member function c2p_residual.
// =====================================================================================

class Brio_Wu_Physics{
    public:
        const double gamma = 2.0;   // adiabatic index (Brio-Wu uses 2)

        HD double get_epsilon(double P, double rho) const { return P/(rho*(gamma-1.0)); }
        HD double get_h(double eps, double P, double rho) const { return 1.0 + eps + P/rho; }

        HD double get_relativistic_sound_squared(double P, double rho) const {
            double eps = get_epsilon(P, rho);
            double h = get_h(eps, P, rho);
            return gamma*P/(rho*h);
        }

        HD double get_lorentz_factor(const Vector3D& v) const { return 1.0/sqrt(1-v.norm_squared()); }

        HD double get_restframe_magnetic_field_squared(const Vector3D& B, const Vector3D& v) const {
            double W = get_lorentz_factor(v);
            double vB = v.dot_product(B);
            return B.norm_squared()/(W*W) + vB*vB;
        }

        HD double get_alfven_speed_squared(double P, double rho, const Vector3D& B, const Vector3D& v) const {
            double eps = get_epsilon(P, rho);
            double h = get_h(eps, P, rho);
            double b2 = get_restframe_magnetic_field_squared(B, v);
            return b2/(rho*h + b2);
        }

        HD double get_magnetosonic_speed_squared(double P, double rho, const Vector3D& B, const Vector3D& v) const {
            double cs2 = get_relativistic_sound_squared(P, rho);
            double va2 = get_alfven_speed_squared(P, rho, B, v);
            return (cs2+va2-cs2*va2)/(1-cs2*va2);
        }

        HD void get_fast_wavespeeds(double P, double rho, const Vector3D& B, const Vector3D& v,
                                    double& lambda_plus, double& lambda_minus) const {
            double a2 = get_magnetosonic_speed_squared(P, rho, B, v);
            double v2 = v.norm_squared();
            double vx = v.vector[0];
            double denom     = 1.0 - v2*a2;
            double bracket   = (1.0 - v2*a2) - (1.0 - a2)*vx*vx;
            double sqrt_term = sqrt(a2*(1.0 - v2)*bracket);
            lambda_plus  = ((1.0 - a2)*vx + sqrt_term) / denom;
            lambda_minus = ((1.0 - a2)*vx - sqrt_term) / denom;
        }   // (the CPU version also computed cs2 and va2 here but never used them; dropped, no effect on results)

        HD Conserved prim2cons(const GridCell& prim) const {
            double v2 = prim.v.norm_squared();
            double Lorentz = 1.0/sqrt(1.0-v2);
            double eps = get_epsilon(prim.P, prim.rho);
            double h = get_h(eps, prim.P, prim.rho);
            double W = prim.rho*h*Lorentz*Lorentz;
            double B2 = prim.B.norm_squared();
            double vdotB = prim.v.dot_product(prim.B);
            double b2 = get_restframe_magnetic_field_squared(prim.B, prim.v);
            Conserved U;
            U.D = prim.rho*Lorentz;
            for(int i=0;i<3;i++)
                U.S.vector[i] = (W+B2)*prim.v.vector[i] - vdotB*prim.B.vector[i];
            U.tau = W + B2 - prim.P - 0.5*b2 - U.D;
            U.B = prim.B;
            return U;
        }

        // The residual function from cons2prim. On the CPU it was a lambda capturing S2, B2, SdotB and U.
        // Here the captured values are passed explicitly; the arithmetic is unchanged, line for line.
        HD double c2p_residual(double Wt, double S2, double B2, double SdotB, double D, double tau,
                               double& P_out, double& v2_out) const {
            double v2 = (S2*Wt*Wt + SdotB*SdotB*(2.0*Wt + B2)) / (Wt*Wt*(Wt+B2)*(Wt+B2));
            if(v2 >= 1.0) v2 = 1.0 - 1e-12;
            double Lorentz = 1.0/sqrt(1.0-v2);
            double rho = D/Lorentz;
            double h = Wt/(rho*Lorentz*Lorentz);
            double P = rho*(h-1.0)*(gamma-1.0)/gamma;
            double b2 = B2*(1.0-v2) + SdotB*SdotB/(Wt*Wt);
            P_out = P; v2_out = v2;
            return Wt + B2 - P - 0.5*b2 - D - tau;
        }

        // Newton-Raphson recovery of primitives. On the GPU each thread runs its OWN Newton loop for its
        // own cell. Cells needing more iterations keep their warp busy longer (see "warp divergence" notes).
        HD bool cons2prim(const Conserved& U, GridCell& out, int& iterations,
                          double tol = 1e-10, int max_iter = 50) const {
            double S2 = U.S.norm_squared();
            double B2 = U.B.norm_squared();
            double SdotB = U.S.dot_product(U.B);
            double W = U.tau + U.D;
            double P_dummy, v2_dummy, delta = 1e-6;
            int iter = 0;
            for(; iter < max_iter; iter++){
                double f    = c2p_residual(W,       S2, B2, SdotB, U.D, U.tau, P_dummy, v2_dummy);
                double f_hi = c2p_residual(W+delta, S2, B2, SdotB, U.D, U.tau, P_dummy, v2_dummy);
                double f_lo = c2p_residual(W-delta, S2, B2, SdotB, U.D, U.tau, P_dummy, v2_dummy);
                double dfdW = (f_hi - f_lo)/(2.0*delta);
                if(fabs(dfdW) < 1e-14) break;
                double W_new = W - f/dfdW;
                if(W_new <= 0) W_new = 0.5*W;
                if(fabs(W_new - W) < tol){ W = W_new; iter++; break; }
                W = W_new;
            }
            iterations = iter;
            double P_final, v2_final;
            double f_final = c2p_residual(W, S2, B2, SdotB, U.D, U.tau, P_final, v2_final);
            // On failure `out` is NOT touched, so the cell keeps its previous primitives (same as CPU).
            if(fabs(f_final) > 1e-6 || P_final <= 0.0 || v2_final >= 1.0) return false;
            double Lorentz = 1.0/sqrt(1.0-v2_final);
            out.rho = U.D/Lorentz;
            out.P = P_final;
            out.B = U.B;
            for(int i=0;i<3;i++)
                out.v.vector[i] = (U.S.vector[i] + (SdotB/W)*U.B.vector[i]) / (W+B2);
            out.epsilon = get_epsilon(out.P, out.rho);
            out.h = get_h(out.epsilon, out.P, out.rho);
            return true;
        }

        HD Conserved physical_flux(const GridCell& s) const {
            double v2 = s.v.norm_squared();
            double Lorentz = 1.0/sqrt(1.0-v2);
            double vdotB = s.v.dot_product(s.B);
            double b0 = Lorentz*vdotB;
            Vector3D b;
            for(int i=0;i<3;i++) b.vector[i] = s.B.vector[i]/Lorentz + b0*s.v.vector[i];
            double b2 = get_restframe_magnetic_field_squared(s.B, s.v);
            double p_tot = s.P + 0.5*b2;
            Conserved U = prim2cons(s);
            double vx = s.v.vector[0];
            double Bx = s.B.vector[0];
            Conserved F;
            F.D = U.D * vx;
            for(int i=0;i<3;i++)
                F.S.vector[i] = U.S.vector[i]*vx + (i==0 ? p_tot : 0.0) - b.vector[i]*Bx/Lorentz;
            F.tau = U.S.vector[0] - U.D*vx;
            F.B.vector[0] = 0.0;
            F.B.vector[1] = vx*s.B.vector[1] - s.v.vector[1]*Bx;
            F.B.vector[2] = vx*s.B.vector[2] - s.v.vector[2]*Bx;
            return F;
        }

        HD Conserved hlle_flux(const GridCell& left, const GridCell& right) const {
            double lp_L, lm_L, lp_R, lm_R;
            get_fast_wavespeeds(left.P, left.rho, left.B, left.v, lp_L, lm_L);
            get_fast_wavespeeds(right.P, right.rho, right.B, right.v, lp_R, lm_R);
            double S_L = min3(lm_L, lm_R, 0.0);
            double S_R = max3(lp_L, lp_R, 0.0);
            Conserved U_L = prim2cons(left);
            Conserved U_R = prim2cons(right);
            Conserved F_L = physical_flux(left);
            Conserved F_R = physical_flux(right);
            if(S_L >= 0.0) return F_L;
            if(S_R <= 0.0) return F_R;
            Conserved F;
            F.D   = (S_R*F_L.D   - S_L*F_R.D   + S_L*S_R*(U_R.D   - U_L.D))   / (S_R - S_L);
            F.tau = (S_R*F_L.tau - S_L*F_R.tau + S_L*S_R*(U_R.tau - U_L.tau)) / (S_R - S_L);
            for(int i=0;i<3;i++)
                F.S.vector[i] = (S_R*F_L.S.vector[i] - S_L*F_R.S.vector[i] + S_L*S_R*(U_R.S.vector[i]-U_L.S.vector[i])) / (S_R - S_L);
            for(int i=0;i<3;i++)
                F.B.vector[i] = (S_R*F_L.B.vector[i] - S_L*F_R.B.vector[i] + S_L*S_R*(U_R.B.vector[i]-U_L.B.vector[i])) / (S_R - S_L);
            return F;
        }
};

// Shared by every version: the conservative finite-volume update of one cell from its two face fluxes.
// Same expression and order as the CPU loop, so the arithmetic matches.
HD inline Conserved fv_update(const Conserved& U, const Conserved& F_lo, const Conserved& F_hi, double dt, double dx){
    Conserved Un;
    Un.D   = U.D   - (dt/dx)*(F_hi.D   - F_lo.D);
    Un.tau = U.tau - (dt/dx)*(F_hi.tau - F_lo.tau);
    for(int k=0;k<3;k++){
        Un.S.vector[k] = U.S.vector[k] - (dt/dx)*(F_hi.S.vector[k] - F_lo.S.vector[k]);
        Un.B.vector[k] = U.B.vector[k] - (dt/dx)*(F_hi.B.vector[k] - F_lo.B.vector[k]);
    }
    return Un;
}

// Initial left/right Brio-Wu states for given parameters, identical to the CPU run_simulation.
HD inline void make_states(double P_left, double P_right, double By_left, double By_right,
                           double vx_left, double vx_right, GridCell& L, GridCell& R){
    L = GridCell{}; R = GridCell{};
    L.rho = 1.0;   L.P = P_left;  L.v = Vector3D{{vx_left,0,0}};  L.B = Vector3D{{0.75, By_left, 0.0}};
    R.rho = 0.125; R.P = P_right; R.v = Vector3D{{vx_right,0,0}}; R.B = Vector3D{{0.75, By_right, 0.0}};
}

// =====================================================================================
// CPU REFERENCE: the original run_simulation loop, calling the same HD physics as the GPU.
// Used to validate the GPU and to time the CPU in the benchmark. (Debug printing removed.)
// =====================================================================================
SweepResult run_simulation_cpu(double P_left, double P_right, double By_left, double By_right,
                               double vx_left, double vx_right, int N, double CFL, double t_end,
                               int max_steps, std::vector<GridCell>* final_grid = nullptr){
    Brio_Wu_Physics physics;
    double x_min = -0.5, x_max = 0.5, dx = (x_max - x_min)/N, t = 0.0;
    GridCell L, R; make_states(P_left, P_right, By_left, By_right, vx_left, vx_right, L, R);
    std::vector<GridCell> W(N); std::vector<Conserved> U(N);
    for(int i=0;i<N;i++){ double x = x_min + (i+0.5)*dx; W[i] = (x < 0.0) ? L : R; U[i] = physics.prim2cons(W[i]); }
    int floor_count = 0, max_it = 0, step_count = 0; bool completed = true;
    double min_P = DBL_MAX;
    std::vector<Conserved> F(N+1);
    while(t < t_end){
        double max_speed = 0.0;
        for(int i=0;i<N;i++){ double lp, lm; physics.get_fast_wavespeeds(W[i].P, W[i].rho, W[i].B, W[i].v, lp, lm);
                              max_speed = max3(max_speed, fabs(lp), fabs(lm)); }
        if(!(max_speed > 0.0) || std::isnan(max_speed)){ completed = false; break; }
        double dt = CFL*dx/max_speed;
        if(t + dt > t_end) dt = t_end - t;
        for(int i=1;i<N;i++) F[i] = physics.hlle_flux(W[i-1], W[i]);
        F[0] = physics.physical_flux(W[0]); F[N] = physics.physical_flux(W[N-1]);
        std::vector<Conserved> U_new(N);
        for(int i=0;i<N;i++) U_new[i] = fv_update(U[i], F[i], F[i+1], dt, dx);
        for(int i=0;i<N;i++){ int it; bool ok = physics.cons2prim(U_new[i], W[i], it);
                              if(!ok) floor_count++; if(it > max_it) max_it = it; if(W[i].P < min_P) min_P = W[i].P; U[i] = U_new[i]; }
        t += dt; step_count++;
        if(step_count > max_steps){ completed = false; break; }
    }
    if(final_grid) *final_grid = W;
    double beta_left = (2.0*P_left)/(L.B.norm_squared());
    return SweepResult{P_left, P_right, By_left, By_right, vx_left, vx_right, beta_left, floor_count, completed, max_it, min_P, step_count};
}

// =====================================================================================
// PHASE 1: one simulation, one GPU thread per cell, three kernels per timestep
// =====================================================================================
//
// Why THREE kernels and not one? Cell i's update needs the flux at face i+1, which depends on
// cell i+1's state. A thread can't safely read its neighbour's state while that neighbour might be
// overwriting it. Threads in different blocks have no cheap way to wait for each other inside a
// kernel, but the END of a kernel is a guaranteed grid-wide finish line: every launch on the same
// stream starts only after the previous one has fully completed. So each stage that needs ALL
// cells from the previous stage becomes its own kernel:
//   1. wavespeeds + max reduction -> dt      (needs every cell before anyone can pick dt)
//   2. fluxes at all N+1 faces               (needs every cell's state)
//   3. update + cons2prim, fused             (cell i only needs F[i], F[i+1] and its own U[i])
// Kernel 3 FUSES two CPU loops (update, then cons2prim). That's legal because each cell's
// U_new only feeds its own cons2prim, and it saves writing U_new to memory and reading it back.

// Atomic max/min for NON-NEGATIVE doubles. CUDA has no atomicMax for double, but for doubles >= 0
// the raw 64-bit patterns sort in the same order as the numbers (sign bit 0, then exponent, then
// mantissa). So we compare them as unsigned 64-bit integers, which CUDA CAN do atomically.
// Valid here because wavespeed magnitudes are >= 0 and pressures stay > 0 (cons2prim only accepts P > 0).
__device__ inline void atomicMaxPosDouble(unsigned long long* addr, double v){
    atomicMax(addr, (unsigned long long)__double_as_longlong(v));
}
__device__ inline void atomicMinPosDouble(unsigned long long* addr, double v){
    atomicMin(addr, (unsigned long long)__double_as_longlong(v));
}

// Kernel 1: each thread computes its cell's fastest wave speed; the block reduces to one max in
// shared memory; one thread per block then merges that into the global max with an atomic.
__global__ void k_max_wavespeed(const GridCell* W, int N, unsigned long long* d_max_bits){
    __shared__ double s[BLOCK];                       // scratch shared by the block's 256 threads (fast, on-chip)
    Brio_Wu_Physics phys;                             // stateless helper object, one per thread, lives in registers
    int tid = threadIdx.x;                            // this thread's index inside its block (0..255)
    int i = blockIdx.x*blockDim.x + threadIdx.x;      // this thread's global cell index
    double local = 0.0;                               // threads past the end (i >= N) contribute 0, a no-op for max
    if(i < N){
        double lp, lm;
        phys.get_fast_wavespeeds(W[i].P, W[i].rho, W[i].B, W[i].v, lp, lm);
        local = max3(0.0, fabs(lp), fabs(lm));         // same NaN-skipping rule as the CPU loop
    }
    s[tid] = local;
    __syncthreads();                                  // all 256 values must be in shared memory before reducing
    // Tree reduction: 128 threads each compare a pair, then 64, 32, ... 1. log2(256) = 8 rounds instead
    // of 255 sequential comparisons. Like a sports bracket: each round halves the field.
    for(int stride = blockDim.x/2; stride > 0; stride >>= 1){
        if(tid < stride && s[tid] < s[tid + stride]) s[tid] = s[tid + stride];
        __syncthreads();                              // finish this round before anyone starts the next
    }
    if(tid == 0) atomicMaxPosDouble(d_max_bits, s[0]);  // one atomic per BLOCK, not per thread: little contention
}

// Kernel 2: one thread per FACE (N+1 faces for N cells). Interior faces use HLLE; the two boundary
// faces use the physical flux of the edge cell (outflow boundaries), same as the CPU.
__global__ void k_flux(const GridCell* W, Conserved* F, int N){
    Brio_Wu_Physics phys;
    int i = blockIdx.x*blockDim.x + threadIdx.x;      // face index 0..N
    if(i > N) return;                                 // extra threads in the last block do nothing
    if(i == 0)      F[0] = phys.physical_flux(W[0]);
    else if(i == N) F[N] = phys.physical_flux(W[N-1]);
    else            F[i] = phys.hlle_flux(W[i-1], W[i]);
}

// Kernel 3: one thread per CELL. Update conserved variables, recover primitives, record stats.
__global__ void k_update_c2p(Conserved* U, GridCell* W, const Conserved* F, int N, double dt, double dx,
                             int* d_floor, int* d_maxit, unsigned long long* d_minP_bits){
    Brio_Wu_Physics phys;
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if(i >= N) return;
    Conserved Un = fv_update(U[i], F[i], F[i+1], dt, dx);   // reads only this cell's two faces: no race
    int it;
    bool ok = phys.cons2prim(Un, W[i], it);                  // writes only W[i]: no race
    if(!ok) atomicAdd(d_floor, 1);                           // the counters ARE shared by all threads, so they
    atomicMax(d_maxit, it);                                  // must be atomic. (At very large N these become a
    atomicMinPosDouble(d_minP_bits, W[i].P);                 // contention hotspot; a block reduction first would fix it.)
    U[i] = Un;
}

// Host driver for Phase 1. Same control flow as the CPU loop; the per-cell work runs on the GPU.
// The grid is copied to the GPU ONCE and stays there for the whole run. The only per-step
// GPU->CPU copy is ONE double (max_speed), because the CPU needs it to choose dt and decide
// whether to keep looping. Copying whole arrays every step would erase the speedup.
SweepResult run_simulation_gpu(double P_left, double P_right, double By_left, double By_right,
                               double vx_left, double vx_right, int N, double CFL, double t_end,
                               int max_steps, std::vector<GridCell>* final_grid = nullptr){
    Brio_Wu_Physics physics;
    double x_min = -0.5, x_max = 0.5, dx = (x_max - x_min)/N, t = 0.0;
    GridCell L, R; make_states(P_left, P_right, By_left, By_right, vx_left, vx_right, L, R);
    std::vector<GridCell> W(N); std::vector<Conserved> U(N);
    for(int i=0;i<N;i++){ double x = x_min + (i+0.5)*dx; W[i] = (x < 0.0) ? L : R; U[i] = physics.prim2cons(W[i]); }

    // Allocate GPU ("device") memory. d_ prefix = pointer into GPU memory; the CPU must not dereference it.
    GridCell* d_W;  Conserved* d_U;  Conserved* d_F;
    int* d_floor;  int* d_maxit;  unsigned long long* d_max_bits;  unsigned long long* d_minP_bits;
    CUDA_CHECK(cudaMalloc(&d_W, N*sizeof(GridCell)));
    CUDA_CHECK(cudaMalloc(&d_U, N*sizeof(Conserved)));
    CUDA_CHECK(cudaMalloc(&d_F, (N+1)*sizeof(Conserved)));
    CUDA_CHECK(cudaMalloc(&d_floor, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_maxit, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_max_bits, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_minP_bits, sizeof(unsigned long long)));

    // Copy the initial grid CPU -> GPU, once.
    CUDA_CHECK(cudaMemcpy(d_W, W.data(), N*sizeof(GridCell), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_U, U.data(), N*sizeof(Conserved), cudaMemcpyHostToDevice));
    // Initialise the statistics: floor count 0, max iterations 0, min pressure = DBL_MAX (as its bit pattern).
    int zero = 0; double big = DBL_MAX; unsigned long long big_bits; memcpy(&big_bits, &big, sizeof big);
    CUDA_CHECK(cudaMemcpy(d_floor, &zero, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_maxit, &zero, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_minP_bits, &big_bits, sizeof big_bits, cudaMemcpyHostToDevice));

    int cell_blocks = (N + BLOCK - 1)/BLOCK;          // enough blocks to cover N cells (rounded up)
    int face_blocks = (N + 1 + BLOCK - 1)/BLOCK;      // enough blocks to cover N+1 faces
    int step_count = 0; bool completed = true;

    while(t < t_end){
        CUDA_CHECK(cudaMemset(d_max_bits, 0, sizeof(unsigned long long)));   // all-zero bits = 0.0
        k_max_wavespeed<<<cell_blocks, BLOCK>>>(d_W, N, d_max_bits);         // <<<blocks, threads per block>>>
        unsigned long long bits;
        // This copy WAITS for kernel 1 to finish (implicit sync). One sync per step is the price of
        // keeping the time-step logic on the CPU. Phase 2 removes it by keeping the whole loop on the GPU.
        CUDA_CHECK(cudaMemcpy(&bits, d_max_bits, sizeof bits, cudaMemcpyDeviceToHost));
        double max_speed; memcpy(&max_speed, &bits, sizeof max_speed);      // reinterpret the bits as a double

        if(!(max_speed > 0.0) || std::isnan(max_speed)){ completed = false; break; }
        double dt = CFL*dx/max_speed;                // CFL condition, identical to the CPU
        if(t + dt > t_end) dt = t_end - t;

        k_flux<<<face_blocks, BLOCK>>>(d_W, d_F, N);                          // stage 2
        k_update_c2p<<<cell_blocks, BLOCK>>>(d_U, d_W, d_F, N, dt, dx,        // stage 3; starts only after k_flux ends
                                             d_floor, d_maxit, d_minP_bits);
        CUDA_CHECK(cudaGetLastError());              // catches bad launch configurations immediately
        t += dt; step_count++;
        if(step_count > max_steps){ completed = false; break; }
    }
    CUDA_CHECK(cudaDeviceSynchronize());             // make sure the last kernels finished (and surface any crash)

    // Copy the results GPU -> CPU, once, at the end.
    int floor_count, max_it; unsigned long long minP_bits; double min_P;
    CUDA_CHECK(cudaMemcpy(&floor_count, d_floor, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&max_it, d_maxit, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&minP_bits, d_minP_bits, sizeof minP_bits, cudaMemcpyDeviceToHost));
    memcpy(&min_P, &minP_bits, sizeof min_P);
    if(final_grid){ final_grid->resize(N); CUDA_CHECK(cudaMemcpy(final_grid->data(), d_W, N*sizeof(GridCell), cudaMemcpyDeviceToHost)); }

    cudaFree(d_W); cudaFree(d_U); cudaFree(d_F); cudaFree(d_floor); cudaFree(d_maxit); cudaFree(d_max_bits); cudaFree(d_minP_bits);
    double beta_left = (2.0*P_left)/(L.B.norm_squared());
    return SweepResult{P_left, P_right, By_left, By_right, vx_left, vx_right, beta_left, floor_count, completed, max_it, min_P, step_count};
}

// =====================================================================================
// PHASE 2: the whole sweep in ONE launch. One thread BLOCK = one complete simulation.
// =====================================================================================
//
// Phase 1's weakness: at N = 400 there are only 400 threads of work per kernel, while a T4 can keep
// tens of thousands of threads in flight, and every step pays kernel-launch and sync overhead.
// The fix: stop parallelising INSIDE one small simulation and run all 576 at once.
// Block b runs simulation b from t = 0 to the end, entirely on the GPU, with no CPU involvement per step.
//
// Inside a block, threads CAN wait for each other (__syncthreads), so the three Phase 1 kernels become
// three stages separated by __syncthreads. That works only because one simulation lives inside one
// block; blocks never need to talk to each other.
//
// Same OpenMP lesson, new hardware: stalled runs grind to max_steps while healthy ones finish fast.
// The GPU's block scheduler hands a new block to whichever streaming multiprocessor frees up first,
// which is the hardware's version of schedule(dynamic).

__global__ void k_sweep(const double* P_scale_list, const double* v_list, int n_v,
                        int N, double CFL, double t_end, int max_steps,
                        GridCell* W_all, Conserved* U_all, Conserved* F_all, SweepResult* out){
    __shared__ double s_d[BLOCK];          // shared scratch for double reductions
    __shared__ int    s_i[BLOCK];          // shared scratch for int reductions
    Brio_Wu_Physics phys;
    const int run = blockIdx.x;            // which simulation this block owns
    const int tid = threadIdx.x;

    // Same flat-index decoding as the OpenMP sweep, so row order matches the CPU CSV.
    int p = run / (n_v*n_v), a = (run / n_v) % n_v, b = run % n_v;
    double scale = P_scale_list[p], vL = v_list[a], vR = v_list[b];
    double P_left = 0.05*scale, P_right = 0.005*scale, By_left = 1.0, By_right = -1.0;

    // This block's private slice of the big arrays (each simulation gets N cells and N+1 faces).
    GridCell*  W = W_all + (size_t)run*N;
    Conserved* U = U_all + (size_t)run*N;
    Conserved* F = F_all + (size_t)run*(N+1);

    double x_min = -0.5, x_max = 0.5, dx = (x_max - x_min)/N, t = 0.0;
    GridCell L, R; make_states(P_left, P_right, By_left, By_right, vL, vR, L, R);

    // Block-stride loops: 256 threads cover 400 cells as i = tid, tid+256, ... (thread 0 gets cells 0 and 256, etc.)
    for(int i = tid; i < N; i += blockDim.x){ double x = x_min + (i+0.5)*dx; W[i] = (x < 0.0) ? L : R; U[i] = phys.prim2cons(W[i]); }
    __syncthreads();

    // Per-thread statistics, kept in registers and combined ONCE at the end (no atomics in the hot loop).
    int my_floor = 0, my_maxit = 0; double my_minP = DBL_MAX;
    int step_count = 0; bool completed = true;

    // CRITICAL: every thread must take the SAME path through this loop. __syncthreads() inside a branch
    // that only some threads reach would deadlock the block. It is safe here because t, dt and max_speed
    // are computed identically by every thread from the same shared value, so they all agree on when to stop.
    while(t < t_end){
        // ---- stage 1: block-wide max wavespeed ----
        double local = 0.0;
        for(int i = tid; i < N; i += blockDim.x){
            double lp, lm; phys.get_fast_wavespeeds(W[i].P, W[i].rho, W[i].B, W[i].v, lp, lm);
            local = max3(local, fabs(lp), fabs(lm));
        }
        s_d[tid] = local; __syncthreads();
        for(int stride = blockDim.x/2; stride > 0; stride >>= 1){
            if(tid < stride && s_d[tid] < s_d[tid+stride]) s_d[tid] = s_d[tid+stride];
            __syncthreads();
        }
        double max_speed = s_d[0];         // every thread reads the same winner
        __syncthreads();                   // ...and must finish reading before s_d is reused next step

        if(!(max_speed > 0.0) || isnan(max_speed)){ completed = false; break; }   // uniform: all threads break together
        double dt = CFL*dx/max_speed;
        if(t + dt > t_end) dt = t_end - t;

        // ---- stage 2: fluxes at all N+1 faces ----
        for(int i = tid; i <= N; i += blockDim.x){
            if(i == 0)      F[0] = phys.physical_flux(W[0]);
            else if(i == N) F[N] = phys.physical_flux(W[N-1]);
            else            F[i] = phys.hlle_flux(W[i-1], W[i]);
        }
        __syncthreads();                   // every face written before any cell update reads F[i+1]

        // ---- stage 3: update + cons2prim ----
        for(int i = tid; i < N; i += blockDim.x){
            Conserved Un = fv_update(U[i], F[i], F[i+1], dt, dx);
            int it; bool ok = phys.cons2prim(Un, W[i], it);
            if(!ok) my_floor++;
            if(it > my_maxit) my_maxit = it;
            if(W[i].P < my_minP) my_minP = W[i].P;
            U[i] = Un;
        }
        __syncthreads();                   // every cell updated before the next step reads its neighbours

        t += dt; step_count++;
        if(step_count > max_steps){ completed = false; break; }
    }

    // ---- combine per-thread statistics (sum floor counts, max iterations, min pressure) ----
    s_i[tid] = my_floor; __syncthreads();
    for(int s = blockDim.x/2; s > 0; s >>= 1){ if(tid < s) s_i[tid] += s_i[tid+s]; __syncthreads(); }
    int floor_count = s_i[0]; __syncthreads();
    s_i[tid] = my_maxit; __syncthreads();
    for(int s = blockDim.x/2; s > 0; s >>= 1){ if(tid < s && s_i[tid] < s_i[tid+s]) s_i[tid] = s_i[tid+s]; __syncthreads(); }
    int max_it = s_i[0];
    s_d[tid] = my_minP; __syncthreads();
    for(int s = blockDim.x/2; s > 0; s >>= 1){ if(tid < s && s_d[tid+s] < s_d[tid]) s_d[tid] = s_d[tid+s]; __syncthreads(); }

    if(tid == 0){                          // one thread writes the block's result row
        double beta_left = (2.0*P_left)/(L.B.norm_squared());
        out[run] = SweepResult{P_left, P_right, By_left, By_right, vL, vR, beta_left,
                               floor_count, completed, max_it, s_d[0], step_count};
    }
}

void run_sweep_gpu(){
    std::vector<double> pressure_scales = {1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001, 0.00005, 0.00002, 0.00001};
    std::vector<double> velocities = {-0.9, -0.5, 0.0, 0.5, 0.9, 0.99};
    const int N = 400, max_steps = 100000;
    const int n_P = pressure_scales.size(), n_v = velocities.size(), n_runs = n_P*n_v*n_v;

    double *d_Ps, *d_v; GridCell* d_W; Conserved *d_U, *d_F; SweepResult* d_out;
    CUDA_CHECK(cudaMalloc(&d_Ps, n_P*sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_v, n_v*sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_W, (size_t)n_runs*N*sizeof(GridCell)));        // 576 grids side by side, ~18 MB
    CUDA_CHECK(cudaMalloc(&d_U, (size_t)n_runs*N*sizeof(Conserved)));
    CUDA_CHECK(cudaMalloc(&d_F, (size_t)n_runs*(N+1)*sizeof(Conserved)));
    CUDA_CHECK(cudaMalloc(&d_out, n_runs*sizeof(SweepResult)));
    CUDA_CHECK(cudaMemcpy(d_Ps, pressure_scales.data(), n_P*sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, velocities.data(), n_v*sizeof(double), cudaMemcpyHostToDevice));

    // GPU timing uses CUDA events: timestamps recorded ON the GPU, so they measure the kernel itself.
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    k_sweep<<<n_runs, BLOCK>>>(d_Ps, d_v, n_v, N, 0.4, 0.2, max_steps, d_W, d_U, d_F, d_out);   // 576 blocks x 256 threads
    cudaEventRecord(e1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(e1));          // wait for the whole sweep
    float ms; cudaEventElapsedTime(&ms, e0, e1);

    std::vector<SweepResult> results(n_runs);
    CUDA_CHECK(cudaMemcpy(results.data(), d_out, n_runs*sizeof(SweepResult), cudaMemcpyDeviceToHost));

    // Same columns and same std::ostream number formatting as the CPU sweep, so the two CSVs can be compared directly.
    std::ofstream f("beta_velocity_asymmetric_sweep_results_gpu.csv");
    f << "P_left,P_right,beta_left,vx_left,vx_right,floor_count,completed,max_iterations_seen,min_pressure_seen,step_count\n";
    int n_stalled = 0;
    for(const SweepResult& r : results){
        f << r.P_left <<","<< r.P_right <<","<< r.beta_left <<","<< r.vx_left <<","<< r.vx_right <<","<< r.floor_count <<","<< r.completed <<","<< r.max_iterations_seen <<","
          << r.min_pressure_seen <<","<< r.step_count <<"\n";
        if(!r.completed) n_stalled++;
    }
    std::cout << "GPU sweep: " << n_runs << " runs in " << ms/1000.0 << " s, did not complete: " << n_stalled << " / " << n_runs << "\n"
              << "Wrote beta_velocity_asymmetric_sweep_results_gpu.csv\n";
    cudaFree(d_Ps); cudaFree(d_v); cudaFree(d_W); cudaFree(d_U); cudaFree(d_F); cudaFree(d_out);
}

// =====================================================================================
// Validation and benchmark
// =====================================================================================

void validate(){
    struct Case { const char* name; double PL, PR, vL, vR; };
    Case cases[] = { {"standard Brio-Wu (v=0)",          0.05, 0.005, 0.0,  0.0},
                     {"relativistic (vL=0.99, vR=0.9)",  0.05, 0.005, 0.99, 0.9} };
    for(const Case& c : cases){
        std::vector<GridCell> Wc, Wg;
        SweepResult rc = run_simulation_cpu(c.PL, c.PR, 1.0, -1.0, c.vL, c.vR, 400, 0.4, 0.2, 100000, &Wc);
        SweepResult rg = run_simulation_gpu(c.PL, c.PR, 1.0, -1.0, c.vL, c.vR, 400, 0.4, 0.2, 100000, &Wg);
        double d_rho = 0, d_P = 0, d_vx = 0, d_By = 0;   // largest absolute CPU-GPU difference anywhere in the grid
        for(int i=0;i<400;i++){
            d_rho = fmax(d_rho, fabs(Wc[i].rho - Wg[i].rho));
            d_P   = fmax(d_P,   fabs(Wc[i].P   - Wg[i].P));
            d_vx  = fmax(d_vx,  fabs(Wc[i].v.vector[0] - Wg[i].v.vector[0]));
            d_By  = fmax(d_By,  fabs(Wc[i].B.vector[1] - Wg[i].B.vector[1]));
        }
        printf("%s\n  steps CPU %d / GPU %d, completed CPU %d / GPU %d, floors CPU %d / GPU %d\n"
               "  max |CPU-GPU|: rho %.3e  P %.3e  vx %.3e  By %.3e\n",
               c.name, rc.step_count, rg.step_count, rc.completed, rg.completed, rc.floor_count, rg.floor_count,
               d_rho, d_P, d_vx, d_By);
    }
    printf("Default build: expect ~1e-15 differences (the GPU fuses a*b+c into one FMA instruction, rounding once\n"
           "instead of twice). The -fmad=false build turns that off and should show exactly 0.\n");
}

void bench(){
    // Time per step, not time to t_end: dt shrinks with dx, so a 1M-cell run would take ~2500x more
    // steps than a 400-cell run. Per-step cost is the fair comparison. t_end is set huge and max_steps
    // caps the run. The CPU gets fewer steps at large N so it finishes in reasonable time.
    run_simulation_gpu(0.05, 0.005, 1.0, -1.0, 0, 0, 400, 0.4, 1e9, 10);   // warm-up: the first CUDA call pays one-time setup cost
    printf("%10s %14s %14s %10s\n", "cells", "CPU ms/step", "GPU ms/step", "speedup");
    for(int N : {400, 4096, 32768, 262144, 1048576}){
        int gpu_steps = 200;
        int cpu_steps = N <= 4096 ? 200 : (N <= 32768 ? 30 : 5);
        auto t0 = std::chrono::high_resolution_clock::now();
        run_simulation_cpu(0.05, 0.005, 1.0, -1.0, 0, 0, N, 0.4, 1e9, cpu_steps - 1);   // stops after cpu_steps steps
        auto t1 = std::chrono::high_resolution_clock::now();
        run_simulation_gpu(0.05, 0.005, 1.0, -1.0, 0, 0, N, 0.4, 1e9, gpu_steps - 1);   // includes the per-step dt copy
        auto t2 = std::chrono::high_resolution_clock::now();
        double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / cpu_steps;
        double gpu_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / gpu_steps;
        printf("%10d %14.4f %14.4f %9.2fx\n", N, cpu_ms, gpu_ms, cpu_ms / gpu_ms);
    }
    printf("(CPU = one core. GPU times include allocation and the one-double copy each step.)\n");
}

int main(int argc, char** argv){
    const char* mode = argc > 1 ? argv[1] : "all";
    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (%d SMs)\n\n", prop.name, prop.multiProcessorCount);
    if(!strcmp(mode, "validate") || !strcmp(mode, "all")){ printf("== Phase 1: validate ==\n"); validate(); printf("\n"); }
    if(!strcmp(mode, "bench")    || !strcmp(mode, "all")){ printf("== Phase 1: benchmark ==\n"); bench(); printf("\n"); }
    if(!strcmp(mode, "sweep")    || !strcmp(mode, "all")){ printf("== Phase 2: full sweep ==\n"); run_sweep_gpu(); }
    return 0;
}
