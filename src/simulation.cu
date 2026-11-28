#include "simulation.cuh"

#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>

#include "cuda_check.hpp"

// ---------------------------------------------------------------------------
// Device-side data
// ---------------------------------------------------------------------------

// Time-control block. The CFL dt is computed on the GPU, so no host round trip is
// needed between substeps.
struct SimControl
{
    double time;    // model time after the most recent substep
    double target;  // time we want to reach this frame (set by host)
    double t0;      // model time at the start of the most recent substep
    float dt;       // dt of the most recent substep
};

struct SolverParams
{
    int   n;
    float g;
    float b, m, manning;       // trapezoid + roughness
    float baseQ, peakQ, tPeak, tWidth;
    float cfl;
    float hMin;                // dry-cell depth threshold [m]
};

constexpr float kGravity = 9.81f;
constexpr float kHMin = 0.01f;

// ---------------------------------------------------------------------------
// Trapezoid hydraulics: A = h*(b + m*h)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float DepthFromArea(float A, const SolverParams& p)
{
    if (p.m < 1e-6f) return A / p.b;
    return (sqrtf(p.b * p.b + 4.0f * p.m * A) - p.b) / (2.0f * p.m);
}

__device__ __forceinline__ float TopWidth(float h, const SolverParams& p)
{
    return p.b + 2.0f * p.m * h;
}

// Hydrostatic pressure integral I1 = integral_0^h (h - eta) * width(eta) d eta
__device__ __forceinline__ float PressureIntegral(float h, const SolverParams& p)
{
    return 0.5f * p.b * h * h + p.m * h * h * h * (1.0f / 3.0f);
}

__device__ __forceinline__ float MinArea(const SolverParams& p)
{
    return p.hMin * (p.b + p.m * p.hMin);
}

__device__ __forceinline__ float WaveSpeed(SolverState s, const SolverParams& p)
{
    const float h = DepthFromArea(s.A, p);
    const float c = sqrtf(p.g * s.A / TopWidth(h, p));
    return fabsf(s.Q / s.A) + c;
}

__device__ __forceinline__ float2 PhysicalFlux(SolverState s, const SolverParams& p)
{
    const float h = DepthFromArea(s.A, p);
    return make_float2(s.Q, s.Q * s.Q / s.A + p.g * PressureIntegral(h, p));
}

// Rusanov (local Lax-Friedrichs) numerical flux. Robust, positive, a bit diffusive.
__device__ __forceinline__ float2 RusanovFlux(SolverState L, SolverState R, const SolverParams& p)
{
    const float2 fL = PhysicalFlux(L, p);
    const float2 fR = PhysicalFlux(R, p);
    const float smax = fmaxf(WaveSpeed(L, p), WaveSpeed(R, p));
    return make_float2(0.5f * (fL.x + fR.x) - 0.5f * smax * (R.A - L.A),
                       0.5f * (fL.y + fR.y) - 0.5f * smax * (R.Q - L.Q));
}

__device__ __forceinline__ float InletDischarge(double t, const SolverParams& p)
{
    const float z = (float)((t - p.tPeak) / p.tWidth);
    return p.baseQ + (p.peakQ - p.baseQ) * expf(-0.5f * z * z);
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Single block: finds the CFL-limited dt, clamps it to the remaining time budget and
// advances the clock. Runs before every substep.
__global__ void ComputeDtKernel(const SolverState* s, const float4* center,
                                SimControl* ctl, SolverParams p)
{
    __shared__ float rate[256];
    float local = 1e-6f;
    for (int i = threadIdx.x; i < p.n; i += blockDim.x)
        local = fmaxf(local, WaveSpeed(s[i], p) / center[i].w);
    rate[threadIdx.x] = local;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            rate[threadIdx.x] = fmaxf(rate[threadIdx.x], rate[threadIdx.x + stride]);
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        const double remaining = fmax(0.0, ctl->target - ctl->time);
        const float dt = (float)fmin((double)(p.cfl / rate[0]), remaining);
        ctl->t0 = ctl->time;
        ctl->dt = dt;
        ctl->time += dt;
    }
}

__global__ void StepKernel(const SolverState* oldS, SolverState* newS,
                           const float4* center, const float4* right,
                           const SimControl* ctl, SolverParams p)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;

    const float dt = ctl->dt;
    const SolverState C = oldS[i];

    // Boundary conditions via ghost states:
    //  inlet  - prescribed discharge Q(t), depth taken from the first cell
    //  outlet - transmissive (zero gradient)
    SolverState L, R;
    L = (i > 0)      ? oldS[i - 1] : SolverState{ C.A, InletDischarge(ctl->t0, p) };
    R = (i < p.n - 1) ? oldS[i + 1] : C;

    const float2 fL = RusanovFlux(L, C, p);
    const float2 fR = RusanovFlux(C, R, p);

    const float dx = center[i].w;
    const float S0 = right[i].w;
    const float Amin = MinArea(p);

    float A = C.A - dt / dx * (fR.x - fL.x);
    float Q = C.Q - dt / dx * (fR.y - fL.y);
    A = fmaxf(A, Amin);

    // Bed slope source (explicit) + Manning friction (implicit, unconditionally stable):
    //   Q' = (Q + dt*g*A*S0) / (1 + dt*g*n^2*|u| / R^(4/3))
    const float h = DepthFromArea(A, p);
    const float P = p.b + 2.0f * h * sqrtf(1.0f + p.m * p.m);
    const float Rh = A / P;
    const float u = Q / A;
    const float fric = p.g * p.manning * p.manning * fabsf(u) / powf(Rh, 4.0f / 3.0f);
    Q = (Q + dt * p.g * A * S0) / (1.0f + dt * fric);

    if (h <= p.hMin * 1.05f) Q = 0.0f; // dry-cell guard

    newS[i] = SolverState{ A, Q };
}

__global__ void PackKernel(const SolverState* s, const float4* center,
                           StationRender* out, SolverParams p)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;

    const SolverState c = s[i];
    const float h = DepthFromArea(c.A, p);
    out[i] = make_float4(center[i].y + h, h, c.Q / c.A, TopWidth(h, p));
}

// ---------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------

static SolverParams MakeParams(int n, const ChannelSection& ch,
                               float baseQ, float peakQ, float tPeak, float tWidth,
                               float cfl)
{
    SolverParams p;
    p.n = n; p.g = kGravity;
    p.b = ch.bottomWidth; p.m = ch.bankSlope; p.manning = ch.manning;
    p.baseQ = baseQ; p.peakQ = peakQ; p.tPeak = tPeak; p.tWidth = tWidth;
    p.cfl = cfl; p.hMin = kHMin;
    return p;
}

RiverSimulation::~RiverSimulation()
{
    cudaFree(d_state[0]);
    cudaFree(d_state[1]);
    cudaFree(d_center);
    cudaFree(d_right);
    cudaFree(d_ctl);
}

void RiverSimulation::Initialize(const RiverSimInput& input)
{
    m_n = (int)input.center.size();
    m_channel = input.channel;

    double slopeSum = 0.0;
    for (const float4& r : input.right) slopeSum += r.w;
    m_meanSlope = (float)(slopeSum / m_n);
    if (m_meanSlope <= 1e-6f) m_meanSlope = 1e-3f;

    CUDA_CHECK(cudaMalloc(&d_state[0], m_n * sizeof(SolverState)));
    CUDA_CHECK(cudaMalloc(&d_state[1], m_n * sizeof(SolverState)));
    CUDA_CHECK(cudaMalloc(&d_center, m_n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_right, m_n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_ctl, sizeof(SimControl)));
    CUDA_CHECK(cudaMemcpy(d_center, input.center.data(), m_n * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_right, input.right.data(), m_n * sizeof(float4), cudaMemcpyHostToDevice));

    Reset(Scenario::FloodWave);
}

// Manning normal depth by bisection: Q = (1/n) * A * R^(2/3) * sqrt(S0)
float RiverSimulation::NormalDepth(float Q, float slope) const
{
    const float b = m_channel.bottomWidth, m = m_channel.bankSlope, n = m_channel.manning;
    auto discharge = [&](float h) {
        const float A = h * (b + m * h);
        const float P = b + 2.0f * h * std::sqrt(1.0f + m * m);
        return A * std::pow(A / P, 2.0f / 3.0f) * std::sqrt(slope) / n;
    };
    float lo = 1e-3f, hi = 50.0f;
    for (int it = 0; it < 60; ++it)
    {
        const float mid = 0.5f * (lo + hi);
        (discharge(mid) < Q ? lo : hi) = mid;
    }
    return 0.5f * (lo + hi);
}

void RiverSimulation::Reset(Scenario scenario)
{
    std::vector<SolverState> init(m_n);
    const float b = m_channel.bottomWidth, m = m_channel.bankSlope;
    auto area = [&](float h) { return h * (b + m * h); };

    if (scenario == Scenario::FloodWave || scenario == Scenario::SteadyFlow)
    {
        m_baseQ = 20.0f; m_tPeak = 60.0f; m_tWidth = 25.0f;
        m_peakQ = (scenario == Scenario::FloodWave) ? 150.0f : m_baseQ; // steady: no pulse
        const float h0 = NormalDepth(m_baseQ, m_meanSlope); // steady uniform flow
        for (auto& s : init) s = { area(h0), m_baseQ };
    }
    else // DamBreak: closed inlet, no hydrograph
    {
        m_baseQ = 0.0f; m_peakQ = 0.0f; m_tPeak = 0.0f; m_tWidth = 1.0f;
        for (int i = 0; i < m_n; ++i)
            init[i] = { area(i < m_n / 3 ? 3.0f : 0.8f), 0.0f };
    }

    m_cur = 0;
    CUDA_CHECK(cudaMemcpy(d_state[0], init.data(), m_n * sizeof(SolverState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_state[1], init.data(), m_n * sizeof(SolverState), cudaMemcpyHostToDevice));

    SimControl ctl = { 0.0, 0.0, 0.0, 0.0f };
    CUDA_CHECK(cudaMemcpy(d_ctl, &ctl, sizeof(ctl), cudaMemcpyHostToDevice));
    m_simTime = 0.0;
}

void RiverSimulation::Advance(double simSeconds)
{
    if (m_n == 0 || simSeconds <= 0.0) return;

    // Read the current model time (this also waits for the previous frame's kernels),
    // then set the new target relative to it so the sim never falls behind and never
    // runs away.
    double now = 0.0;
    CUDA_CHECK(cudaMemcpy(&now, &d_ctl->time, sizeof(double), cudaMemcpyDeviceToHost));
    m_simTime = now;
    const double target = now + simSeconds;
    CUDA_CHECK(cudaMemcpy(&d_ctl->target, &target, sizeof(double), cudaMemcpyHostToDevice));

    const SolverParams p = MakeParams(m_n, m_channel, m_baseQ, m_peakQ, m_tPeak, m_tWidth, kCfl);
    const int threads = 256;
    const int blocks = (m_n + threads - 1) / threads;

    // Fixed number of launches; once the target time is reached dt becomes 0 and the
    // remaining substeps are no-ops. No device->host sync inside the loop.
    for (int k = 0; k < kMaxSubsteps; ++k)
    {
        const int nxt = 1 - m_cur;
        ComputeDtKernel<<<1, 256>>>(d_state[m_cur], d_center, d_ctl, p);
        StepKernel<<<blocks, threads>>>(d_state[m_cur], d_state[nxt], d_center, d_right, d_ctl, p);
        m_cur = nxt;
    }
    CUDA_CHECK(cudaGetLastError());
}

void RiverSimulation::Pack(StationRender* dRender) const
{
    const SolverParams p = MakeParams(m_n, m_channel, m_baseQ, m_peakQ, m_tPeak, m_tWidth, kCfl);
    const int threads = 256;
    PackKernel<<<(m_n + threads - 1) / threads, threads>>>(d_state[m_cur], d_center, dRender, p);
    CUDA_CHECK(cudaGetLastError());
}
