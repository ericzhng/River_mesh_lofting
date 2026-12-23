#pragma once

#include "gl_interop.hpp"
#include "gpu_types.hpp"

// Tracer particles drawn as GL points. State lives on the GPU; the VBO is written
// directly by CUDA each frame. All geometry/flow input comes from GpuRiver + the
// station render buffer, so it works with any solver/data source.
class ParticleSystem
{
public:
    ParticleSystem() = default;
    ~ParticleSystem();
    ParticleSystem(const ParticleSystem&) = delete;
    ParticleSystem& operator=(const ParticleSystem&) = delete;

    void Initialize(int count, GpuRiver river);
    // dRender: device pointer to the current StationRender array.
    void Update(float dtSim, const StationRender* dRender);
    void Draw() const;

private:
    int m_count = 0;
    GpuRiver m_river;
    Particle* d_particles = nullptr;
    InteropBuffer m_vbo;
    GLuint m_vao = 0;
};
