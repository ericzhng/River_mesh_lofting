#include "river_mesh.hpp"

Mesh GenerateRiverBedMesh(const RiverGeometry& geom)
{
    Mesh mesh;
    const int n = geom.NumStations();
    if (n < 2) return mesh;

    const ChannelSection& ch = geom.channel;
    const glm::vec3 up(0.0f, 1.0f, 0.0f);
    const float halfBottom = 0.5f * ch.bottomWidth;
    const float bankRun = ch.bankSlope * ch.bankHeight;

    // 4 profile points per station: left crest, left toe, right toe, right crest.
    const float lateral[4] = { -(halfBottom + bankRun), -halfBottom, halfBottom, halfBottom + bankRun };
    const float height[4]  = { ch.bankHeight, 0.0f, 0.0f, ch.bankHeight };
    const float v[4]       = { 0.0f, 0.2f, 0.8f, 1.0f };

    for (int i = 0; i < n; ++i)
    {
        const RiverStation& s = geom.stations[i];
        for (int k = 0; k < 4; ++k)
        {
            Vertex vert;
            vert.pos = s.pos + s.right * lateral[k] + up * height[k];
            vert.normal = glm::vec3(0.0f);          // accumulated below
            vert.uv = glm::vec2(s.chainage, v[k]);
            vert.simIndex = (float)i;
            vert.right = s.right;
            mesh.vertices.push_back(vert);
        }

        if (i > 0)
        {
            for (int k = 0; k < 3; ++k) // left bank, bed, right bank
            {
                const unsigned int p0 = (i - 1) * 4 + k, p1 = p0 + 1;
                const unsigned int c0 = i * 4 + k, c1 = c0 + 1;
                const unsigned int tri[6] = { p0, c0, p1, c1, p1, c0 };
                mesh.indices.insert(mesh.indices.end(), tri, tri + 6);
            }
        }
    }

    // Smooth normals by accumulating face normals; flip so they face up/inward
    // (a channel is seen from above, whatever the triangle winding turned out to be).
    for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3)
    {
        Vertex& a = mesh.vertices[mesh.indices[t]];
        Vertex& b = mesh.vertices[mesh.indices[t + 1]];
        Vertex& c = mesh.vertices[mesh.indices[t + 2]];
        glm::vec3 fn = glm::cross(b.pos - a.pos, c.pos - a.pos);
        if (fn.y < 0.0f) fn = -fn;
        a.normal += fn; b.normal += fn; c.normal += fn;
    }
    for (Vertex& vert : mesh.vertices)
        vert.normal = glm::normalize(vert.normal);

    return mesh;
}

Mesh GenerateWaterSurfaceMesh(const RiverGeometry& geom, int lateralDivisions)
{
    Mesh mesh;
    const int n = geom.NumStations();
    if (n < 2 || lateralDivisions < 1) return mesh;

    const int cols = lateralDivisions + 1;
    for (int i = 0; i < n; ++i)
    {
        const RiverStation& s = geom.stations[i];
        for (int k = 0; k < cols; ++k)
        {
            Vertex vert;
            vert.pos = s.pos;
            vert.normal = glm::vec3(0.0f, 1.0f, 0.0f);
            vert.uv = glm::vec2(s.chainage, (float)k / (float)lateralDivisions);
            vert.simIndex = (float)i;
            vert.right = s.right;
            mesh.vertices.push_back(vert);
        }

        if (i > 0)
        {
            for (int k = 0; k < lateralDivisions; ++k)
            {
                const unsigned int p0 = (i - 1) * cols + k, p1 = p0 + 1;
                const unsigned int c0 = i * cols + k, c1 = c0 + 1;
                const unsigned int tri[6] = { p0, c0, p1, p1, c0, c1 };
                mesh.indices.insert(mesh.indices.end(), tri, tri + 6);
            }
        }
    }
    return mesh;
}
