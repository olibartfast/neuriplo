# XSE (XLA Serving Engine) backend CMake configuration
#
# XSE requires:
# - Abseil (absl::status, absl::strings, absl::container, absl::synchronization, absl::time)
# - XLA (ifrt, pjrt, tsl)
# - XLA Serving Engine runtime libraries
# - protobuf
# - Eigen3
# - re2
#
# XSE version is tracked in versions.env as XSE_VERSION
# The XSE source is expected to be built separately and installed, or built from source.
#
# This configuration attempts to find XSE dependencies gracefully. If XSE is not
# available on the system, it will skip the backend integration with a warning
# rather than failing the entire build.

# Find basic dependencies that are commonly available
find_package(Protobuf QUIET)
find_package(Eigen3 3.4 QUIET)

# Try to find Abseil - XSE requires a relatively recent version
# We use QUIET to avoid failing if absl is not available
find_package(absl QUIET COMPONENTS
    absl_status
    absl_statusor
    absl_strings
    absl_container
    absl_synchronization
    absl_time
    absl_log
    absl_check
    absl_flags
    absl_flags_parse
    absl_flags_marshalling
    absl_random
    absl_hash
)

# Find XLA and XSE - these are typically built together as part of XSE
set(XSE_DIR "" CACHE PATH "Path to XSE installation (containing include/xla_serving and lib)")
set(XLA_DIR "" CACHE PATH "Path to XLA installation (if separate from XSE)")

if(XSE_DIR)
    set(CMAKE_PREFIX_PATH "${XSE_DIR}" ${CMAKE_PREFIX_PATH})
endif()
if(XLA_DIR)
    set(CMAKE_PREFIX_PATH "${XLA_DIR}" ${CMAKE_PREFIX_PATH})
endif()

# Find XSE - it installs its own config
find_package(xla_serving QUIET)

# Check if all required dependencies are available
set(XSE_DEPS_FOUND TRUE)
if(NOT Protobuf_FOUND)
    message(WARNING "XSE backend: Protobuf not found")
    set(XSE_DEPS_FOUND FALSE)
endif()
if(NOT Eigen3_FOUND)
    message(WARNING "XSE backend: Eigen3 not found")
    set(XSE_DEPS_FOUND FALSE)
endif()
if(NOT absl_FOUND)
    message(WARNING "XSE backend: Abseil not found")
    set(XSE_DEPS_FOUND FALSE)
endif()
if(NOT TARGET xla_serving::runtime)
    message(WARNING "XSE backend: xla_serving::runtime target not found. XSE must be built from source and installed.")
    set(XSE_DEPS_FOUND FALSE)
endif()

if(NOT XSE_DEPS_FOUND)
    message(WARNING "XSE backend dependencies not fully satisfied. Skipping XSE backend integration.")
    message(WARNING "To enable XSE backend: build openxla/xla-serving from source and set XSE_DIR to the install prefix.")
    # Remove USE_XSE definition so the backend is not registered
    return()
endif()

# XSE sources
set(XSE_SOURCES
    ${INFER_ROOT}/xse/src/XSEInfer.cpp
)

list(APPEND SOURCES ${XSE_SOURCES})

add_compile_definitions(USE_XSE)

# Include directories for XSE
target_include_directories(${PROJECT_NAME} PRIVATE
    ${INFER_ROOT}/xse/src
    ${XSE_DIR}/include
)

# Link XSE libraries
if(TARGET xla_serving::runtime)
    target_link_libraries(${PROJECT_NAME} PRIVATE
        xla_serving::runtime
        xla_serving::interpreter
        xla_serving::bundle_interpreter
        ${Protobuf_LIBRARIES}
        ${absl_LIBRARIES}
        Eigen3::Eigen
    )
endif()

# Compile options for XSE compatibility
target_compile_options(${PROJECT_NAME} PRIVATE
    -Wno-deprecated-declarations
    -Wno-unused-parameter
)