# (C) 2026 Eric Brown
# Optional direct libaim bridge, linked to the caller-selected current AIM build.

set(QCMAQUIS_AIM_INCLUDE_DIR "" CACHE PATH
    "Directory containing the current hosted AIM aim.h")
set(QCMAQUIS_AIM_LIBRARY "" CACHE FILEPATH
    "Path to the current BLAS-backed libaim shared library")

if(NOT EXISTS "${QCMAQUIS_AIM_INCLUDE_DIR}/aim.h")
  message(FATAL_ERROR
      "QCMAQUIS_ENABLE_AIM_DIRECT requires QCMAQUIS_AIM_INCLUDE_DIR with aim.h")
endif()
if(NOT EXISTS "${QCMAQUIS_AIM_LIBRARY}")
  message(FATAL_ERROR
      "QCMAQUIS_ENABLE_AIM_DIRECT requires QCMAQUIS_AIM_LIBRARY")
endif()

find_package(Threads REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS C)
get_filename_component(QCMAQUIS_AIM_LIBRARY_DIR
  "${QCMAQUIS_AIM_LIBRARY}" DIRECTORY)

add_library(
  aim_qcmaquis_direct SHARED
  aim_qcmaquis_direct.cpp
  ${PROJECT_SOURCE_DIR}/framework/dmrg/utils/aim_wfx_export.cpp)
set_target_properties(aim_qcmaquis_direct PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  BUILD_RPATH "${QCMAQUIS_AIM_LIBRARY_DIR}")
target_include_directories(aim_qcmaquis_direct BEFORE PUBLIC
  "${QCMAQUIS_AIM_INCLUDE_DIR}")
target_include_directories(aim_qcmaquis_direct PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/framework
  ${PROJECT_SOURCE_DIR}/framework/dmrg/utils)
target_include_directories(aim_qcmaquis_direct SYSTEM PRIVATE ${HDF5_INCLUDE_DIRS})
target_link_libraries(aim_qcmaquis_direct PRIVATE
  "${QCMAQUIS_AIM_LIBRARY}"
  Threads::Threads
  m
  ${HDF5_LIBRARIES})
