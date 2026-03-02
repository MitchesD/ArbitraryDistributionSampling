project(pathtracer LANGUAGES CXX)
cmake_minimum_required(VERSION 3.16)

find_package(OpenMP)
if (OPENMP_FOUND)
    SET(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    SET(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
endif()

set(SOURCES
    smallvcm.cpp
)

set(HEADERS
    bsdf.h
    camera.h
    config.hxx
    eyelight.h
    frame.h
    framebuffer.h
    geometry.h
    hashgrid.h
    lights.h
    materials.h
    math.h
    pathtracer.h
    ray.h
    renderer.h
    rng.h
    scene.h
    utils.h
    vertexcm.h
)

add_executable(${PROJECT_NAME} ${SOURCES} ${HEADERS})
add_executable(${PROJECT_NAME}_depth smallvcm_depth.cpp ${HEADERS})

set_target_properties(${PROJECT_NAME}
    PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/"
    CXX_STANDARD 20
)

set_target_properties(${PROJECT_NAME}_depth
    PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/"
    CXX_STANDARD 20
)

target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -pedantic -mavx2 -g)
target_link_libraries(${PROJECT_NAME} importance_distributions tbb)

target_compile_options(${PROJECT_NAME}_depth PRIVATE -Wall -Wextra -pedantic -mavx2 -g)
target_link_libraries(${PROJECT_NAME}_depth importance_distributions tbb)