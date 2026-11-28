#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#define GLM_FORCE_RADIANS
#include "glm/glm.hpp"
#include "glm/gtc/matrix_transform.hpp"

#include "gl_interop.hpp"
#include "opengl_utils.hpp"
#include "particle_system.hpp"
#include "river_geometry.hpp"
#include "river_mesh.hpp"
#include "shader_utils.hpp"
#include "simulation.cuh"

// ---------------------------------------------------------------------------
// Application state (small enough to live in one struct)
// ---------------------------------------------------------------------------
struct App
{
    int width = 1280, height = 720;

    // Fly camera: hold the right mouse button to look, WASD to move, Shift = faster.
    glm::vec3 camPos = glm::vec3(0.0f, 30.0f, -45.0f);
    float yaw = glm::radians(90.0f);   // looking down +z, the flow direction
    float pitch = glm::radians(-22.0f);
    bool looking = false;
    double lastX = 0.0, lastY = 0.0;

    // Simulation control
    bool paused = false;
    float timeScale = 10.0f;           // model seconds per real second
    Scenario scenario = Scenario::FloodWave;
    bool resetRequested = false;

    glm::vec3 Front() const
    {
        return glm::normalize(glm::vec3(std::cos(yaw) * std::cos(pitch), std::sin(pitch),
                                        std::sin(yaw) * std::cos(pitch)));
    }
};

static App g_app;

static const char* ScenarioName(Scenario s)
{
    switch (s)
    {
    case Scenario::FloodWave:  return "flood wave";
    case Scenario::DamBreak:   return "dam break";
    case Scenario::SteadyFlow: return "steady flow";
    }
    return "?";
}

// Writes the current back buffer as a binary PPM (used by --shot for headless checks).
static void SavePPM(const char* path, int w, int h)
{
    std::vector<unsigned char> px((size_t)w * h * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(GL_BACK);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    FILE* f = std::fopen(path, "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", path); return; }
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int y = h - 1; y >= 0; --y) std::fwrite(&px[(size_t)y * w * 3], 1, (size_t)w * 3, f);
    std::fclose(f);
}

static void FramebufferSizeCallback(GLFWwindow*, int w, int h)
{
    g_app.width = (w > 0) ? w : 1;
    g_app.height = (h > 0) ? h : 1;
    glViewport(0, 0, w, h);
}

static void MouseButtonCallback(GLFWwindow* window, int button, int action, int)
{
    if (button == GLFW_MOUSE_BUTTON_RIGHT)
    {
        g_app.looking = (action == GLFW_PRESS);
        glfwGetCursorPos(window, &g_app.lastX, &g_app.lastY);
    }
}

static void CursorPosCallback(GLFWwindow*, double x, double y)
{
    if (g_app.looking)
    {
        const float sens = 0.003f;
        g_app.yaw += (float)(x - g_app.lastX) * sens;
        g_app.pitch -= (float)(y - g_app.lastY) * sens;
        g_app.pitch = glm::clamp(g_app.pitch, glm::radians(-89.0f), glm::radians(89.0f));
    }
    g_app.lastX = x;
    g_app.lastY = y;
}

static void KeyCallback(GLFWwindow* window, int key, int, int action, int)
{
    if (action != GLFW_PRESS) return;
    switch (key)
    {
    case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(window, true); break;
    case GLFW_KEY_SPACE:  g_app.paused = !g_app.paused; break;
    case GLFW_KEY_1:      g_app.scenario = Scenario::FloodWave; g_app.resetRequested = true; break;
    case GLFW_KEY_2:      g_app.scenario = Scenario::DamBreak;  g_app.resetRequested = true; break;
    case GLFW_KEY_3:      g_app.scenario = Scenario::SteadyFlow; g_app.resetRequested = true; break;
    case GLFW_KEY_R:      g_app.resetRequested = true; break;
    case GLFW_KEY_PERIOD: g_app.timeScale = std::min(g_app.timeScale * 2.0f, 640.0f); break;
    case GLFW_KEY_COMMA:  g_app.timeScale = std::max(g_app.timeScale * 0.5f, 0.625f); break;
    default: break;
    }
}

static void ProcessMovement(GLFWwindow* window, float dt)
{
    const bool fast = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS;
    const float speed = (fast ? 160.0f : 40.0f) * dt; // metres per second: the scene is km-scale
    const glm::vec3 front = g_app.Front();
    const glm::vec3 side = glm::normalize(glm::cross(front, glm::vec3(0, 1, 0)));

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) g_app.camPos += speed * front;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) g_app.camPos -= speed * front;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) g_app.camPos -= speed * side;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) g_app.camPos += speed * side;
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) g_app.camPos.y += speed;
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) g_app.camPos.y -= speed;
}

int main(int argc, char** argv)
{
    // Optional deterministic capture:  --shot out.ppm [--frames N] [--scale S] [--scenario 1|2|3]
    //                                  [--cam x y z yawDeg pitchDeg]
    const char* shotPath = nullptr;
    int shotFrames = 240;
    for (int i = 1; i < argc; ++i)
    {
        if (!std::strcmp(argv[i], "--shot") && i + 1 < argc) shotPath = argv[++i];
        else if (!std::strcmp(argv[i], "--frames") && i + 1 < argc) shotFrames = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--scale") && i + 1 < argc) g_app.timeScale = (float)std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--scenario") && i + 1 < argc)
        {
            const int k = std::atoi(argv[++i]);
            g_app.scenario = k == 2 ? Scenario::DamBreak : k == 3 ? Scenario::SteadyFlow : Scenario::FloodWave;
            g_app.resetRequested = true;
        }
        else if (!std::strcmp(argv[i], "--cam") && i + 5 < argc)
        {
            g_app.camPos = glm::vec3((float)std::atof(argv[i + 1]), (float)std::atof(argv[i + 2]), (float)std::atof(argv[i + 3]));
            g_app.yaw = glm::radians((float)std::atof(argv[i + 4]));
            g_app.pitch = glm::radians((float)std::atof(argv[i + 5]));
            i += 5;
        }
    }

    if (!glfwInit()) { std::cerr << "Failed to initialize GLFW\n"; return -1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);

    GLFWwindow* window = glfwCreateWindow(g_app.width, g_app.height, "River", nullptr, nullptr);
    if (!window) { std::cerr << "Failed to create GLFW window\n"; glfwTerminate(); return -1; }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    glfwSetFramebufferSizeCallback(window, FramebufferSizeCallback);
    glfwSetMouseButtonCallback(window, MouseButtonCallback);
    glfwSetCursorPosCallback(window, CursorPosCallback);
    glfwSetKeyCallback(window, KeyCallback);

    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) { std::cerr << "Failed to initialize GLEW\n"; return -1; }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_MULTISAMPLE);
    glEnable(GL_PROGRAM_POINT_SIZE);

    // Everything that owns GL/CUDA resources lives in this scope so it is destroyed
    // while the GL context still exists.
    {
        Shader riverBedShader("shaders/river_bed.vert", "shaders/river_bed.frag");
        Shader waterShader("shaders/water.vert", "shaders/water.frag");
        Shader particleShader("shaders/particle.vert", "shaders/particle.frag");

        // 1. Geometry: one description feeds the solver, the meshes and the particles.
        const RiverGeometry river = MakeSyntheticRiver(200, 1000.0f);

        RenderObject bedRO, waterRO;
        bedRO.UploadMesh(GenerateRiverBedMesh(river));
        waterRO.UploadMesh(GenerateWaterSurfaceMesh(river, 16));

        // 2. GPU solver
        RiverSimulation sim;
        sim.Initialize(MakeSimInput(river));

        // 3. Shared GL buffer the solver writes and the water shader reads (texelFetch)
        InteropBuffer simBuffer;
        simBuffer.Create(river.NumStations(), GL_TEXTURE_BUFFER, true);

        // 4. Tracer particles
        ParticleSystem particles;
        particles.Initialize(20000, sim.Gpu());

        double lastTime = glfwGetTime();
        double titleTimer = 0.0;
        int frames = 0;
        int totalFrames = 0;

        while (!glfwWindowShouldClose(window))
        {
            const double wall = glfwGetTime();
            // In --shot mode time is fixed at 60 fps so the result is reproducible.
            const double realDt = shotPath ? 1.0 / 60.0 : wall - lastTime;
            const double now = shotPath ? (double)totalFrames / 60.0 : wall;
            const float frameDt = (float)std::min(realDt, 0.05);
            lastTime = wall;

            glfwPollEvents();
            ProcessMovement(window, (float)realDt);

            if (g_app.resetRequested)
            {
                sim.Reset(g_app.scenario);
                g_app.resetRequested = false;
            }

            // ---- GPU: simulate -> pack -> advect tracers (no CPU copy of results) ----
            const float simDt = g_app.paused ? 0.0f : frameDt * g_app.timeScale;
            sim.Advance(simDt);

            float4* dRender = simBuffer.Map();
            sim.Pack(dRender);
            particles.Update(simDt, dRender);
            simBuffer.Unmap();

            // ---- Render ----
            glClearColor(0.55f, 0.70f, 0.85f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

            const glm::mat4 projection = glm::perspective(
                glm::radians(45.0f), (float)g_app.width / (float)g_app.height, 0.5f, 5000.0f);
            const glm::mat4 view = glm::lookAt(g_app.camPos, g_app.camPos + g_app.Front(), glm::vec3(0, 1, 0));
            const glm::mat4 model(1.0f);
            const float t = (float)now;

            // Opaque river bed
            glDisable(GL_BLEND);
            riverBedShader.use();
            riverBedShader.setMat4("uProjection", projection);
            riverBedShader.setMat4("uView", view);
            riverBedShader.setMat4("uModel", model);
            riverBedShader.setFloat("uTime", t);
            bedRO.Draw();

            // Transparent water surface
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glDepthMask(GL_FALSE);
            waterShader.use();
            waterShader.setMat4("uProjection", projection);
            waterShader.setMat4("uView", view);
            waterShader.setMat4("uModel", model);
            waterShader.setFloat("uTime", t);
            waterShader.setVec3("uCameraPos", g_app.camPos);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_BUFFER, simBuffer.Texture());
            waterShader.setInt("uSimData", 0);
            waterRO.Draw();

            // Additive tracer particles
            glBlendFunc(GL_SRC_ALPHA, GL_ONE);
            particleShader.use();
            particleShader.setMat4("uProjection", projection);
            particleShader.setMat4("uView", view);
            particleShader.setFloat("uParticleSize", 0.35f);
            particleShader.setFloat("uViewportHeight", (float)g_app.height);
            particles.Draw();

            glDepthMask(GL_TRUE);

            if (shotPath && ++totalFrames >= shotFrames)
            {
                SavePPM(shotPath, g_app.width, g_app.height);
                std::printf("saved %s (t = %.1f s model time)\n", shotPath, sim.SimTime());
                break;
            }
            glfwSwapBuffers(window);

            // ---- HUD in the window title ----
            ++frames;
            titleTimer += realDt;
            if (titleTimer >= 0.5)
            {
                char title[160];
                std::snprintf(title, sizeof(title), "River | %s | t = %.0f s | x%.2f%s | %.0f fps",
                              ScenarioName(g_app.scenario),
                              sim.SimTime(), g_app.timeScale, g_app.paused ? " (paused)" : "",
                              frames / titleTimer);
                glfwSetWindowTitle(window, title);
                titleTimer = 0.0;
                frames = 0;
            }
        }
    }

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
