#pragma once

// OpenGL <-> CUDA interop wrappers. Plain C++ (compiled by the host compiler); the
// CUDA side only ever sees the mapped device pointer.

#include <GL/glew.h>
#include <cuda_gl_interop.h>

#include "cuda_check.hpp"
#include "gpu_types.hpp"

// A GL buffer (usable as a vertex buffer or as a buffer texture) that CUDA writes to.
class InteropBuffer
{
public:
    ~InteropBuffer() { Destroy(); }

    // asTexture: also create a GL_RGBA32F buffer texture over it (for texelFetch).
    void Create(size_t numFloat4, GLenum target, bool asTexture)
    {
        glGenBuffers(1, &m_buffer);
        glBindBuffer(target, m_buffer);
        glBufferData(target, numFloat4 * sizeof(float4), nullptr, GL_DYNAMIC_DRAW);
        if (asTexture)
        {
            glGenTextures(1, &m_texture);
            glBindTexture(GL_TEXTURE_BUFFER, m_texture);
            glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, m_buffer);
        }
        glBindBuffer(target, 0);
        CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&m_resource, m_buffer, cudaGraphicsRegisterFlagsNone));
    }

    float4* Map()
    {
        float4* ptr = nullptr;
        size_t bytes = 0;
        CUDA_CHECK(cudaGraphicsMapResources(1, &m_resource, 0));
        CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)&ptr, &bytes, m_resource));
        return ptr;
    }
    void Unmap() { CUDA_CHECK(cudaGraphicsUnmapResources(1, &m_resource, 0)); }

    GLuint Buffer() const { return m_buffer; }
    GLuint Texture() const { return m_texture; }

    void Destroy()
    {
        if (m_resource) { cudaGraphicsUnregisterResource(m_resource); m_resource = nullptr; }
        if (m_texture) { glDeleteTextures(1, &m_texture); m_texture = 0; }
        if (m_buffer) { glDeleteBuffers(1, &m_buffer); m_buffer = 0; }
    }

private:
    GLuint m_buffer = 0, m_texture = 0;
    cudaGraphicsResource* m_resource = nullptr;
};
