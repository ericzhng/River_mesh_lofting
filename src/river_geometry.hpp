#pragma once

#include <vector>
#include "glm/glm.hpp"
#include "channel_section.hpp"
#include "gpu_types.hpp"

// Solver-agnostic description of a 1D river. This is the single source of truth for
// geometry: the CUDA solver, the mesh generators and the particle system all derive
// from it. A future HEC-RAS 1D importer only has to fill this struct (plus results).
//
// Units: metres, seconds. Flow runs from station 0 (upstream) to station N-1.

struct RiverStation
{
    glm::vec3 pos;       // centerline point on the bed: (x, bed elevation, z)
    glm::vec3 right;     // unit horizontal vector pointing to the right bank (y = 0)
    float chainage;      // distance along the channel from station 0 [m]
    float cellLength;    // length of the control volume around this station [m]
    float bedSlope;      // -d(bed elevation)/d(chainage)  [-]
};

struct RiverGeometry
{
    std::vector<RiverStation> stations;
    ChannelSection channel;

    int NumStations() const { return (int)stations.size(); }
};

// Recomputes chainage, cell length, bed slope and right vectors from the station
// positions (x, bed y, z). Call after filling `stations[i].pos`.
void ComputeDerivedGeometry(RiverGeometry& geom);

// Gently meandering 1 km reach with a constant bed slope, for solver/render testing.
RiverGeometry MakeSyntheticRiver(int numStations = 200, float length = 1000.0f);

// glm-free packaging of the geometry for the CUDA solver (keeps glm out of .cu files).
RiverSimInput MakeSimInput(const RiverGeometry& geom);
