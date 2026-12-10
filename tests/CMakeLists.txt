PROJECT(main_test LANGUAGES CXX)
cmake_minimum_required(VERSION 3.16)

ENABLE_TESTING()
FIND_PACKAGE(benchmark REQUIRED)
FIND_PACKAGE(Boost COMPONENTS program_options REQUIRED)
FIND_PACKAGE(fmt REQUIRED)
FIND_PACKAGE(GTest REQUIRED)

set(UNURAN_INCLUDE /usr/local/include/unuran)
set(UNURAN_LIB /usr/local/lib/libunuran.a)

SET(TESTS
    main.cpp
    isample.cpp
    benchmark.cpp
    circular_distributions.cpp
    depth.cpp
    rs_test_1d.cpp
    rs_test_2d.cpp
    rs_test_3d.cpp
    rs_test_4d.cpp
    rs_test_5d.cpp
    rs_test_params.cpp
    rs_test_grid_params.cpp
    misc_distributions.cpp
    ratio_uniform.cpp
    serial_dependence.cpp
    set_filter.cpp
    slice_sampling.cpp
    spherical_distributions.cpp
    unit_tests.cpp
    envmaps.cpp
)

FOREACH(TEST_CASE ${TESTS})
    GET_FILENAME_COMPONENT(EXE_NAME ${TEST_CASE} NAME_WE)
    ADD_EXECUTABLE(${EXE_NAME} ${TEST_CASE})
    IF(MSVC)
        TARGET_COMPILE_OPTIONS(${EXE_NAME} PRIVATE /W4 /WX)
    ELSE()
        TARGET_COMPILE_OPTIONS(${EXE_NAME} PRIVATE -Wall -Wextra -pedantic -mavx2 -O3)
    ENDIF()
    TARGET_LINK_LIBRARIES(${EXE_NAME} importance_distributions ${Boost_LIBRARIES} fmt::fmt tbb)
    set_target_properties(${EXE_NAME}
        PROPERTIES
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/"
        CXX_STANDARD 20
    )
ENDFOREACH()

# Additional libraries
TARGET_LINK_LIBRARIES(benchmark
    benchmark::benchmark
    ${UNURAN_LIB}
)

TARGET_LINK_LIBRARIES(unit_tests
    GTest::gtest_main
)

INCLUDE(GoogleTest)
GTEST_DISCOVER_TESTS(unit_tests)

