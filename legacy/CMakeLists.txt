cmake_minimum_required(VERSION 3.24) # CMAKE_CUDA_ARCHITECTURES=native needs 3.24

project(RiverMeshLofting LANGUAGES CXX CUDA)

# Build with the vcpkg toolchain so GLEW and GLFW are found:
#   -DCMAKE_TOOLCHAIN_FILE="C:/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake"
# (see CMakePresets.json, which uses $env{VCPKG_ROOT}).

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES native)

find_package(CUDAToolkit REQUIRED)
find_package(GLEW REQUIRED)
find_package(glfw3 REQUIRED)

# GLM is vendored (vendor/ is not tracked in git; see README/notes).
add_subdirectory(vendor/glm)

# Layering rule: .cu files never include OpenGL headers. CUDA<->GL interop is done in
# plain C++ (gl_interop.hpp) and only raw device pointers cross into .cu code.
add_executable(river_mesh_lofting
    src/main.cpp
    src/river_geometry.cpp
    src/river_mesh.cpp
    src/particle_system.cpp
    src/simulation.cu
    src/particle_kernels.cu
)

target_include_directories(river_mesh_lofting PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(river_mesh_lofting PRIVATE
    GLEW::glew
    glfw
    glm
    CUDA::cudart
)

# Shaders are loaded relative to the working directory; ship them next to the exe.
add_custom_command(TARGET river_mesh_lofting POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/shaders"
        "$<TARGET_FILE_DIR:river_mesh_lofting>/shaders"
    COMMENT "Copying shaders to output directory..."
)

# Headless solver checks:  cmake --build <dir> --target solver_selftest && solver_selftest
add_executable(solver_selftest
    tests/solver_selftest.cpp
    src/river_geometry.cpp
    src/simulation.cu
)
target_include_directories(solver_selftest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(solver_selftest PRIVATE glm CUDA::cudart)
