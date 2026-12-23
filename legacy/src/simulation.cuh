#pragma once

#include <vector>

#include "gpu_types.hpp"

// Conserved variables per cell: flow area and discharge.
struct SolverState { float A, Q; };
struct SimControl;   // device-side time-control block (defined in simulation.cu)

enum class Scenario
{
    SteadyFlow, // uniform flow at the base discharge (visual baseline / test)
    FloodWave, // steady base flow + Gaussian discharge pulse at the inlet
    DamBreak   // deep pool upstream, shallow water downstream, closed inlet
};

// 1D Saint-Venant (shallow water) solver on the GPU.
//   A_t + Q_x = 0
//   Q_t + (Q^2/A + g*I1)_x = g*A*(S0 - Sf)
// First-order finite volume, Rusanov flux, Manning friction treated implicitly,
// CFL-limited time step computed on the GPU. One cell per river station. The
// channel is assumed prismatic (same trapezoid everywhere) - see RiverGeometry.
//
// No OpenGL in here: the renderer hands us a mapped float4 device pointer.
class RiverSimulation
{
public:
    RiverSimulation() = default;
    ~RiverSimulation();
    RiverSimulation(const RiverSimulation&) = delete;
    RiverSimulation& operator=(const RiverSimulation&) = delete;

    void Initialize(const RiverSimInput& input);
    void Reset(Scenario scenario);

    // Advances the simulation by ~simSeconds of model time (fewer if the substep
    // budget runs out; the sim then simply runs slower than requested). Asynchronous
    // except for a tiny read of the current model time.
    void Advance(double simSeconds);

    // Writes one StationRender per station into dRender (device memory).
    void Pack(StationRender* dRender) const;

    double SimTime() const { return m_simTime; }  // model time at start of last Advance
    int NumCells() const { return m_n; }
    GpuRiver Gpu() const { return { m_n, d_center, d_right }; }

private:
    float NormalDepth(float Q, float slope) const;

    int m_n = 0;
    ChannelSection m_channel;
    float m_meanSlope = 0.001f;

    SolverState* d_state[2] = { nullptr, nullptr };
    int m_cur = 0;                        // index of the buffer holding current state
    float4* d_center = nullptr;
    float4* d_right = nullptr;
    SimControl* d_ctl = nullptr;

    // Scenario / hydrograph at the inlet
    float m_baseQ = 20.0f, m_peakQ = 150.0f, m_tPeak = 60.0f, m_tWidth = 25.0f;
    double m_simTime = 0.0;

    static constexpr int kMaxSubsteps = 64;
    static constexpr float kCfl = 0.45f;
};
