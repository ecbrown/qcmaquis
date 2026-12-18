# (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt).
# Optional in-process bridge to a caller-selected AIM build.
#
# Name exactly one source of AIM:
#   -DAIM_AMALGAMATION_DIR=<dir>
#       directory with the hosted aim.c and aim.h; aim.c is compiled into the
#       bridge library (the variable AIM's QC host build script passes to every
#       host, so the bridge runs the code of that bundle and nothing else)
#   -DQCMAQUIS_AIM_INCLUDE_DIR=<dir> -DQCMAQUIS_AIM_LIBRARY=<file>
#       header directory and a shared libaim built from the same AIM revision
#
# Either way the header is first checked by compiling aim_api_gate.cpp, which
# states every entry point, constant and result field the bridge relies on, so
# an AIM rename or argument change stops the configuration with one message.

set(AIM_AMALGAMATION_DIR "" CACHE PATH
    "Directory containing the hosted AIM source aim.c and header aim.h")
set(QCMAQUIS_AIM_INCLUDE_DIR "" CACHE PATH
    "Directory containing aim.h of a shared libaim build (alternative to AIM_AMALGAMATION_DIR)")
set(QCMAQUIS_AIM_LIBRARY "" CACHE FILEPATH
    "Path to a BLAS-backed shared libaim (alternative to AIM_AMALGAMATION_DIR)")

if(AIM_AMALGAMATION_DIR AND (QCMAQUIS_AIM_INCLUDE_DIR OR QCMAQUIS_AIM_LIBRARY))
  message(FATAL_ERROR
      "QCMAQUIS_ENABLE_AIM_DIRECT: name one AIM source, either AIM_AMALGAMATION_DIR "
      "or QCMAQUIS_AIM_INCLUDE_DIR with QCMAQUIS_AIM_LIBRARY, not both")
endif()

if(AIM_AMALGAMATION_DIR)
  if(NOT EXISTS "${AIM_AMALGAMATION_DIR}/aim.c" OR NOT EXISTS "${AIM_AMALGAMATION_DIR}/aim.h")
    message(FATAL_ERROR
        "AIM_AMALGAMATION_DIR=${AIM_AMALGAMATION_DIR} must contain aim.c and aim.h")
  endif()
  set(QCMAQUIS_AIM_HEADER_DIR "${AIM_AMALGAMATION_DIR}")
  set(QCMAQUIS_AIM_SELECTION "hosted bundle ${AIM_AMALGAMATION_DIR}")
else()
  if(NOT EXISTS "${QCMAQUIS_AIM_INCLUDE_DIR}/aim.h")
    message(FATAL_ERROR
        "QCMAQUIS_ENABLE_AIM_DIRECT requires AIM_AMALGAMATION_DIR (aim.c and aim.h) "
        "or QCMAQUIS_AIM_INCLUDE_DIR with aim.h")
  endif()
  if(NOT EXISTS "${QCMAQUIS_AIM_LIBRARY}")
    message(FATAL_ERROR
        "QCMAQUIS_AIM_INCLUDE_DIR is set, so QCMAQUIS_AIM_LIBRARY must name the shared libaim")
  endif()
  set(QCMAQUIS_AIM_HEADER_DIR "${QCMAQUIS_AIM_INCLUDE_DIR}")
  set(QCMAQUIS_AIM_SELECTION "shared library ${QCMAQUIS_AIM_LIBRARY}")
endif()

# Reconfigure, and so re-run the gate, when the selected header changes.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             "${QCMAQUIS_AIM_HEADER_DIR}/aim.h")
file(SHA256 "${QCMAQUIS_AIM_HEADER_DIR}/aim.h" QCMAQUIS_AIM_HEADER_SHA256)
message(STATUS "QCMaquis AIM bridge: ${QCMAQUIS_AIM_SELECTION}")
message(STATUS "QCMaquis AIM bridge: aim.h sha256 ${QCMAQUIS_AIM_HEADER_SHA256}")
if(AIM_AMALGAMATION_DIR)
  file(SHA256 "${AIM_AMALGAMATION_DIR}/aim.c" QCMAQUIS_AIM_SOURCE_SHA256)
  message(STATUS "QCMaquis AIM bridge: aim.c sha256 ${QCMAQUIS_AIM_SOURCE_SHA256}")
else()
  file(SHA256 "${QCMAQUIS_AIM_LIBRARY}" QCMAQUIS_AIM_LIBRARY_SHA256)
  message(STATUS "QCMaquis AIM bridge: libaim sha256 ${QCMAQUIS_AIM_LIBRARY_SHA256}")
endif()

# Compile gate: the bridge's view of the AIM API, checked against the selected header.
set(_qcm_saved_try_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
try_compile(QCMAQUIS_AIM_API_GATE
  "${CMAKE_CURRENT_BINARY_DIR}/aim_api_gate_try"
  SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/aim_api_gate.cpp"
  CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${QCMAQUIS_AIM_HEADER_DIR}"
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  OUTPUT_VARIABLE QCMAQUIS_AIM_API_GATE_LOG)
set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_qcm_saved_try_type}")
if(NOT QCMAQUIS_AIM_API_GATE)
  message(FATAL_ERROR
      "The AIM header ${QCMAQUIS_AIM_HEADER_DIR}/aim.h does not match the API the "
      "QCMaquis bridge was written against (see src/aim/aim_api_gate.cpp):\n"
      "${QCMAQUIS_AIM_API_GATE_LOG}")
endif()
message(STATUS "QCMaquis AIM bridge: API gate passed")

find_package(Threads REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS C)

add_library(
  aim_qcmaquis_direct SHARED
  aim_qcmaquis_direct.cpp
  ${PROJECT_SOURCE_DIR}/framework/dmrg/utils/aim_wfx_export.cpp)
set_target_properties(aim_qcmaquis_direct PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF)
target_include_directories(aim_qcmaquis_direct BEFORE PUBLIC
  "${QCMAQUIS_AIM_HEADER_DIR}")
target_include_directories(aim_qcmaquis_direct PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/framework
  ${PROJECT_SOURCE_DIR}/framework/dmrg/utils)
target_include_directories(aim_qcmaquis_direct SYSTEM PRIVATE ${HDF5_INCLUDE_DIRS})
target_link_libraries(aim_qcmaquis_direct PRIVATE Threads::Threads m ${HDF5_LIBRARIES})

if(AIM_AMALGAMATION_DIR)
  set(_qcm_aim_c "${AIM_AMALGAMATION_DIR}/aim.c")
  target_sources(aim_qcmaquis_direct PRIVATE "${_qcm_aim_c}")
  set(_qcm_aim_defs AIM_HAVE_HDF5=1)
  if(LAPACK_LIBRARIES)
    list(APPEND _qcm_aim_defs AIM_HAVE_SYSTEM_BLAS_LAPACK=1)
    if(LAPACK_64_BIT)
      list(APPEND _qcm_aim_defs AIM_BLAS_ILP64=1)
    else()
      list(APPEND _qcm_aim_defs AIM_BLAS_LP64=1)
    endif()
    target_link_libraries(aim_qcmaquis_direct PRIVATE ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
  endif()
  set_source_files_properties("${_qcm_aim_c}" PROPERTIES
    LANGUAGE C
    COMPILE_DEFINITIONS "${_qcm_aim_defs}")
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang|IntelLLVM")
    set_source_files_properties("${_qcm_aim_c}" PROPERTIES
      COMPILE_OPTIONS "-std=c17;-Werror=vla;-ffp-contract=off")
  endif()
else()
  get_filename_component(QCMAQUIS_AIM_LIBRARY_DIR "${QCMAQUIS_AIM_LIBRARY}" DIRECTORY)
  set_target_properties(aim_qcmaquis_direct PROPERTIES
    BUILD_RPATH "${QCMAQUIS_AIM_LIBRARY_DIR}")
  target_link_libraries(aim_qcmaquis_direct PRIVATE "${QCMAQUIS_AIM_LIBRARY}")
endif()

# The same check as a build target; the parent CMakeLists registers it with CTest.
add_library(aim_direct_api_gate OBJECT EXCLUDE_FROM_ALL aim_api_gate.cpp)
set_target_properties(aim_direct_api_gate PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF)
target_include_directories(aim_direct_api_gate BEFORE PRIVATE "${QCMAQUIS_AIM_HEADER_DIR}")
