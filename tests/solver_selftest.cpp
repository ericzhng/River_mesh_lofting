// Headless sanity checks for the CUDA river solver (no window / OpenGL needed).
// Exit code 0 = all checks passed.
#include <cmath>
#include <cstdio>
#include <vector>

#include "cuda_check.hpp"
#include "river_geometry.hpp"
#include "simulation.cuh"

static int g_failures = 0;
#define CHECK(cond, ...)                                          \
    do {                                                          \
        if (!(cond)) { ++g_failures; std::printf("  FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); } \
        else { std::printf("  ok:   "); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

struct Snapshot { std::vector<float4> r; };

static Snapshot Read(const RiverSimulation& sim)
{
    float4* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, sim.NumCells() * sizeof(float4)));
    sim.Pack(d);
    Snapshot s;
    s.r.resize(sim.NumCells());
    CUDA_CHECK(cudaMemcpy(s.r.data(), d, s.r.size() * sizeof(float4), cudaMemcpyDeviceToHost));
    cudaFree(d);
    return s;
}

static bool AllFinite(const Snapshot& s)
{
    for (const float4& v : s.r)
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z) || !std::isfinite(v.w)) return false;
    return true;
}

static void Run(RiverSimulation& sim, double seconds, double step = 1.0)
{
    for (double t = 0; t < seconds; t += step) sim.Advance(step);
    sim.Advance(0.0001); // flush clock read
}

// Volume of water in the reach [m^3] from depth + top width, via A = h(b+mh).
static double Volume(const Snapshot& s, const RiverGeometry& g)
{
    const auto& ch = g.channel;
    double v = 0;
    for (size_t i = 0; i < s.r.size(); ++i)
    {
        const double h = s.r[i].y;
        v += h * (ch.bottomWidth + ch.bankSlope * h) * g.stations[i].cellLength;
    }
    return v;
}

int main()
{
    const RiverGeometry geom = MakeSyntheticRiver(200, 1000.0f);
    RiverSimulation sim;
    sim.Initialize(MakeSimInput(geom));
    const int n = sim.NumCells();

    std::printf("[1] steady uniform flow stays steady\n");
    sim.Reset(Scenario::SteadyFlow);
    const Snapshot s0 = Read(sim);
    const float h0 = s0.r[n / 2].y;
    std::printf("      normal depth = %.3f m, velocity = %.3f m/s\n", h0, s0.r[n / 2].z);
    Run(sim, 60.0);
    const Snapshot s1 = Read(sim);
    float maxDev = 0;
    for (int i = 0; i < n; ++i) maxDev = std::fmax(maxDev, std::fabs(s1.r[i].y - h0) / h0);
    CHECK(AllFinite(s1), "all values finite");
    CHECK(maxDev < 0.01f, "max depth deviation %.3f%% < 1%%", maxDev * 100);
    CHECK(sim.SimTime() > 59.0, "model clock advanced (t = %.2f s)", sim.SimTime());

    std::printf("[2] flood wave travels downstream\n");
    sim.Reset(Scenario::FloodWave);
    const int up = 20, down = 160;
    double tUp = 0, tDown = 0; float hUp = 0, hDown = 0;
    for (int t = 0; t < 400; ++t)
    {
        sim.Advance(1.0);
        const Snapshot s = Read(sim);
        if (s.r[up].y > hUp)   { hUp = s.r[up].y;     tUp = t; }
        if (s.r[down].y > hDown) { hDown = s.r[down].y; tDown = t; }
    }
    std::printf("      peak at station %d: %.2f m @ t=%.0f s;  station %d: %.2f m @ t=%.0f s\n",
                up, hUp, tUp, down, hDown, tDown);
    CHECK(hUp > 1.5f * h0, "flood raises depth well above base (%.2f vs %.2f m)", hUp, h0);
    CHECK(hUp < ChannelSection().bankHeight, "peak stays below bank crest (%.2f < %.2f m)", hUp, ChannelSection().bankHeight);
    CHECK(tDown > tUp + 20, "peak arrives later downstream (%.0f s -> %.0f s)", tUp, tDown);
    const double celerity = (geom.stations[down].chainage - geom.stations[up].chainage) / (tDown - tUp);
    CHECK(celerity > 1.5 && celerity < 8.0, "wave celerity %.2f m/s is physically plausible", celerity);

    std::printf("[3] dam break: conservation and positivity\n");
    sim.Reset(Scenario::DamBreak);
    const double v0 = Volume(Read(sim), geom);
    // The inlet is closed, the outlet is open, so the volume change must equal minus the
    // integrated outlet discharge (Q of the last cell). Integrate with the trapezoid rule.
    auto outletQ = [&](const Snapshot& sn) {
        const float4& e = sn.r[n - 1];
        return (double)e.z * e.y * (geom.channel.bottomWidth + geom.channel.bankSlope * e.y);
    };
    const double dtS = 0.25;
    double outflow = 0, qPrev = outletQ(Read(sim));
    for (double t = 0; t < 60.0; t += dtS)
    {
        sim.Advance(dtS);
        const double q = outletQ(Read(sim));
        outflow += 0.5 * (q + qPrev) * dtS;
        qPrev = q;
    }
    const Snapshot sd = Read(sim);
    double vol = Volume(sd, geom);
    float hmin = 1e9f, hmax = 0;
    for (auto& r : sd.r) { hmin = std::fmin(hmin, r.y); hmax = std::fmax(hmax, r.y); }
    CHECK(AllFinite(sd), "all values finite");
    CHECK(hmin > 0.0f, "depth stays positive (min %.3f m)", hmin);
    CHECK(std::fabs((vol - v0) + outflow) / v0 < 0.005,
          "mass balance: V %.0f -> %.0f m^3, outflow %.0f m^3, residual %.3f%% of V0", v0, vol, outflow,
          100 * ((vol - v0) + outflow) / v0);
    CHECK(hmax <= 3.05f, "no spurious overshoot above initial pool (max %.2f m)", hmax);
    CHECK(sd.r[n / 3 + 10].y > 0.8f && sd.r[n / 3 + 10].z > 0.5f, "bore moves into the downstream reach (h=%.2f, u=%.2f)",
          sd.r[n / 3 + 10].y, sd.r[n / 3 + 10].z);

    std::printf("\n%s (%d failure%s)\n", g_failures ? "SELFTEST FAILED" : "SELFTEST PASSED", g_failures, g_failures == 1 ? "" : "s");
    return g_failures ? 1 : 0;
}
