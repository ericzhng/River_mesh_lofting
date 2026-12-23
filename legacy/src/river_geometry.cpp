#include "river_geometry.hpp"

#include <algorithm>
#include <cmath>

void ComputeDerivedGeometry(RiverGeometry& geom)
{
    auto& st = geom.stations;
    const int n = (int)st.size();
    if (n < 2) return;

    auto horizDist = [&](int a, int b) {
        const glm::vec3 d = st[b].pos - st[a].pos;
        return std::sqrt(d.x * d.x + d.z * d.z);
    };

    st[0].chainage = 0.0f;
    for (int i = 1; i < n; ++i)
        st[i].chainage = st[i - 1].chainage + horizDist(i - 1, i);

    for (int i = 0; i < n; ++i)
    {
        const int a = std::max(i - 1, 0);
        const int b = std::min(i + 1, n - 1);

        // Central-difference tangent (one-sided at the ends); no kink at bends.
        glm::vec3 t = st[b].pos - st[a].pos;
        t.y = 0.0f;
        t = glm::normalize(t);
        st[i].right = glm::vec3(-t.z, 0.0f, t.x); // cross(t, up)

        // Control volume spans from the midpoint with the previous to the midpoint
        // with the next station, so cell lengths sum to the reach length.
        const float lo = (i == 0) ? st[0].chainage : 0.5f * (st[i - 1].chainage + st[i].chainage);
        const float hi = (i == n - 1) ? st[n - 1].chainage : 0.5f * (st[i].chainage + st[i + 1].chainage);
        st[i].cellLength = hi - lo;

        const float dCh = st[b].chainage - st[a].chainage;
        st[i].bedSlope = (dCh > 0.0f) ? (st[a].pos.y - st[b].pos.y) / dCh : 0.0f;
    }
}

RiverGeometry MakeSyntheticRiver(int numStations, float length)
{
    RiverGeometry geom;
    geom.stations.resize(numStations);

    const float amplitude = 25.0f;   // meander amplitude [m]
    const float wavelength = 400.0f; // meander wavelength [m]
    const float slope = 0.002f;      // nominal bed slope
    const float twoPi = 6.28318530718f;

    for (int i = 0; i < numStations; ++i)
    {
        const float z = length * (float)i / (float)(numStations - 1);
        const float x = amplitude * std::sin(twoPi * z / wavelength);
        geom.stations[i].pos = glm::vec3(x, -slope * z, z); // provisional: slope per z
    }
    ComputeDerivedGeometry(geom);

    // Re-assign bed elevation per chainage so the slope is exact along the channel.
    for (auto& s : geom.stations)
        s.pos.y = -slope * s.chainage;
    ComputeDerivedGeometry(geom);
    return geom;
}

RiverSimInput MakeSimInput(const RiverGeometry& geom)
{
    RiverSimInput in;
    in.channel = geom.channel;
    for (const RiverStation& s : geom.stations)
    {
        in.center.push_back(float4{ s.pos.x, s.pos.y, s.pos.z, s.cellLength });
        in.right.push_back(float4{ s.right.x, 0.0f, s.right.z, s.bedSlope });
    }
    return in;
}
