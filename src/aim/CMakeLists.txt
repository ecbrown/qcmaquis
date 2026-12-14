# Optional direct libaim 0.0.1 C17 bridge (QCMAQUIS_ENABLE_AIM_DIRECT)

add_library(aim_direct_c OBJECT aim.c)
set_source_files_properties(
  aim.c PROPERTIES COMPILE_FLAGS "-std=c17 -ffp-contract=off -fPIC")
target_include_directories(aim_direct_c PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if(HDF5_FOUND)
  target_compile_definitions(aim_direct_c PRIVATE AIM_HAVE_HDF5)
  target_include_directories(aim_direct_c PRIVATE ${HDF5_INCLUDE_DIR})
endif()
if(OPENMP_FOUND)
  target_compile_options(aim_direct_c PRIVATE ${OpenMP_C_FLAGS})
endif()

add_library(
  aim_qcmaquis_direct SHARED
  $<TARGET_OBJECTS:aim_direct_c> aim_qcmaquis_direct.cpp
  ${PROJECT_SOURCE_DIR}/framework/dmrg/utils/aim_wfx_export.cpp)
set_target_properties(aim_qcmaquis_direct PROPERTIES CXX_STANDARD 17
                                                     CXX_STANDARD_REQUIRED ON)
target_include_directories(
  aim_qcmaquis_direct
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/framework
         ${PROJECT_SOURCE_DIR}/framework/dmrg/utils)
target_link_libraries(aim_qcmaquis_direct PUBLIC m pthread)
if(HDF5_FOUND)
  target_link_libraries(aim_qcmaquis_direct PUBLIC ${HDF5_LIBRARIES})
endif()
if(OPENMP_FOUND)
  target_link_libraries(aim_qcmaquis_direct PUBLIC ${OpenMP_C_FLAGS})
endif()
