#include "particle_system.hpp"

ParticleSystem::~ParticleSystem()
{
    if (m_vao) glDeleteVertexArrays(1, &m_vao);
    cudaFree(d_particles);
}

void ParticleSystem::Initialize(int count, GpuRiver river)
{
    m_count = count;
    m_river = river;

    CUDA_CHECK(cudaMalloc(&d_particles, count * sizeof(Particle)));
    LaunchInitParticles(d_particles, count, river, 12345u);

    m_vbo.Create(count, GL_ARRAY_BUFFER, false);

    glGenVertexArrays(1, &m_vao);
    glBindVertexArray(m_vao);
    glBindBuffer(GL_ARRAY_BUFFER, m_vbo.Buffer());
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)0);
    glBindVertexArray(0);
}

void ParticleSystem::Update(float dtSim, const StationRender* dRender)
{
    float4* vbo = m_vbo.Map();
    LaunchUpdateParticles(d_particles, vbo, m_count, m_river, dRender, dtSim);
    m_vbo.Unmap();
}

void ParticleSystem::Draw() const
{
    glBindVertexArray(m_vao);
    glDrawArrays(GL_POINTS, 0, m_count);
    glBindVertexArray(0);
}
