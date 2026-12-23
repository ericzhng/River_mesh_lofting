#pragma once

#include <vector>

#include "glm/glm.hpp"
#include "river_geometry.hpp"

// A single vertex for OpenGL.
struct Vertex
{
    glm::vec3 pos;      // bed mesh: world position. water mesh: bed centerline point
    glm::vec3 normal;
    glm::vec2 uv;       // u = chainage [m], v = lateral coordinate 0 (left) .. 1 (right)
    float simIndex;     // station index into the solver's render buffer
    glm::vec3 right;    // unit right-bank direction at this station (used by water)
};

struct Mesh
{
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
};

// Trapezoidal channel (bed + both banks) lofted along the stations.
Mesh GenerateRiverBedMesh(const RiverGeometry& geom);

// Water surface as a flat grid: `lateralDivisions` quads across the river. Vertices
// carry only the station index and lateral parameter; the vertex shader places them
// using the solver's water surface elevation and top width, so the surface follows
// the flow with zero CPU work per frame.
Mesh GenerateWaterSurfaceMesh(const RiverGeometry& geom, int lateralDivisions = 16);
