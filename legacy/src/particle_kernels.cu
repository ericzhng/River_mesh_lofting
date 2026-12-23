// Tracer particles advected by the 1D flow field. Pure CUDA, no OpenGL.
#include <cuda_runtime.h>

#include "cuda_check.hpp"
#include "gpu_types.hpp"

// PCG-style hash PRNG; keeps per-particle state in a single uint.
__device__ __forceinline__ float Rand01(unsigned int& state)
{
    state = state * 747796405u + 2891336453u;
    unsigned int w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    w = (w >> 22u) ^ w;
    return (float)(w >> 8) * (1.0f / 16777216.0f);
}

struct RiverSample
{
    float3 center;   // horizontal centerline position
    float2 right;    // unit right vector (xz)
    float wse, depth, vel, width, cellLen;
};

// Linear interpolation of geometry + flow state at continuous station index s.
__device__ RiverSample SampleRiver(float s, const GpuRiver& r, const StationRender* render)
{
    const int i0 = min(max((int)floorf(s), 0), r.n - 1);
    const int i1 = min(i0 + 1, r.n - 1);
    const float f = fminf(fmaxf(s - (float)i0, 0.0f), 1.0f);

    const float4 c0 = r.center[i0], c1 = r.center[i1];
    const float4 r0 = r.right[i0],  r1 = r.right[i1];
    const float4 q0 = render[i0],   q1 = render[i1];

    RiverSample o;
    o.center = make_float3(c0.x + f * (c1.x - c0.x), c0.y + f * (c1.y - c0.y), c0.z + f * (c1.z - c0.z));
    float rx = r0.x + f * (r1.x - r0.x), rz = r0.z + f * (r1.z - r0.z);
    const float len = fmaxf(sqrtf(rx * rx + rz * rz), 1e-6f);
    o.right = make_float2(rx / len, rz / len);
    o.wse   = q0.x + f * (q1.x - q0.x);
    o.depth = q0.y + f * (q1.y - q0.y);
    o.vel   = q0.z + f * (q1.z - q0.z);
    o.width = q0.w + f * (q1.w - q0.w);
    o.cellLen = c0.w + f * (c1.w - c0.w);
    return o;
}

__global__ void InitParticlesKernel(Particle* particles, int count, GpuRiver river, unsigned int seed)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    unsigned int rng = seed ^ (idx * 2654435761u);
    Rand01(rng); Rand01(rng);

    Particle p;
    p.s = Rand01(rng) * (float)(river.n - 1);
    p.t = (Rand01(rng) * 2.0f - 1.0f) * 0.9f;
    p.life = 4.0f + Rand01(rng) * 4.0f;
    p.age = Rand01(rng) * p.life;   // staggered so they don't all fade in sync
    p.rng = rng;
    particles[idx] = p;
}

__global__ void UpdateParticlesKernel(Particle* particles, float4* vbo, int count, GpuRiver river,
                                      const StationRender* render, float dt)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    Particle p = particles[idx];
    p.age += dt;

    // Respawn when too old or when the flow carried us out of the reach. Respawning at
    // a random station keeps tracer density roughly uniform along the river.
    if (p.age >= p.life || p.s < 0.0f || p.s >= (float)(river.n - 1))
    {
        p.s = Rand01(p.rng) * (float)(river.n - 1);
        p.t = (Rand01(p.rng) * 2.0f - 1.0f) * 0.9f;
        p.age = 0.0f;
        p.life = 4.0f + Rand01(p.rng) * 4.0f;
    }

    // Advance along the channel. Velocity peaks mid-channel and drops towards the
    // banks (mean-preserving parabola: 1.2 * (1 - 0.4 t^2)).
    RiverSample a = SampleRiver(p.s, river, render);
    const float u = a.vel * 1.2f * (1.0f - 0.4f * p.t * p.t);
    p.s += u * dt / a.cellLen;

    const RiverSample b = SampleRiver(p.s, river, render);
    const float lateral = p.t * 0.5f * b.width;

    float fade = sinf(3.14159265f * fminf(p.age / p.life, 1.0f));
    if (b.depth < 0.05f) fade = 0.0f;

    vbo[idx] = make_float4(b.center.x + b.right.x * lateral,
                           b.wse + 0.03f,
                           b.center.z + b.right.y * lateral,
                           fade);
    particles[idx] = p;
}

void LaunchInitParticles(Particle* particles, int count, GpuRiver river, unsigned int seed)
{
    const int threads = 256;
    InitParticlesKernel<<<(count + threads - 1) / threads, threads>>>(particles, count, river, seed);
    CUDA_CHECK(cudaGetLastError());
}

void LaunchUpdateParticles(Particle* particles, float4* vbo, int count, GpuRiver river,
                           const StationRender* render, float dtSim)
{
    const int threads = 256;
    UpdateParticlesKernel<<<(count + threads - 1) / threads, threads>>>(particles, vbo, count, river, render, dtSim);
    CUDA_CHECK(cudaGetLastError());
}
