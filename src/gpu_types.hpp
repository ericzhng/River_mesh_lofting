#pragma once

// Plain types shared between host (.cpp) and device (.cu) code. Deliberately free of
// OpenGL headers so NVCC never has to parse them.

#include <vector>
#include <vector_types.h>

#include "channel_section.hpp"

// Device-side view of the river geometry (arrays owned by RiverSimulation).
struct GpuRiver
{
    int n = 0;
    const float4* center = nullptr; // (x, bed elevation, z, cell length)
    const float4* right  = nullptr; // (rx, 0, rz, bed slope)
};

// Host-side geometry in the form the solver consumes (one entry per station).
struct RiverSimInput
{
    std::vector<float4> center;   // (x, bed elevation, z, cell length)
    std::vector<float4> right;    // (rx, 0, rz, bed slope)
    ChannelSection channel;
};

// Layout of the per-station render record the solver publishes every frame.
// Anything that can produce these four numbers per station (this solver, or a
// HEC-RAS 1D result file later) can drive the renderer and the particles.
//   x = water surface elevation [m]   y = depth [m]
//   z = mean velocity [m/s]           w = water top width [m]
using StationRender = float4;

struct Particle
{
    float s;            // continuous station index along the river
    float t;            // lateral position, -1 (left) .. +1 (right)
    float age;
    float life;
    unsigned int rng;   // per-particle PRNG state
};

void LaunchInitParticles(Particle* particles, int count, GpuRiver river, unsigned int seed);

// Advects tracer particles with the flow and writes (x, y, z, fade) to vbo.
void LaunchUpdateParticles(Particle* particles, float4* vbo, int count, GpuRiver river,
                           const StationRender* render, float dtSim);
