#version 430 core

layout (location = 0) in vec4 aParticleData; // xyz = position, w = life factor

uniform mat4 uView;
uniform mat4 uProjection;
uniform float uParticleSize;   // world-space diameter [m]
uniform float uViewportHeight; // pixels

out float vLifeFactor;

void main() {
    vec3 position = aParticleData.xyz;
    vLifeFactor = aParticleData.w;

    // Billboard the particle to face the camera
    vec4 viewPos = uView * vec4(position, 1.0);

    gl_Position = uProjection * viewPos;

        // Perspective-correct size: a particle is uParticleSize metres wide wherever it is,
    // clamped so distant ones stay visible but never merge into a white band.
    float px = uParticleSize * uProjection[1][1] * 0.5 * uViewportHeight / max(-viewPos.z, 0.1);
    gl_PointSize = clamp(px, 1.5, 14.0) * vLifeFactor;
}
