# The implicit proxy, with one and four components per node, when the solver
# layer is built; the legacy targets take no matrix blocks. With HDF5 it
# reads meshes (-mesh) and writes its system (-write) for solve_hdf5.
set(OP2_IMPLICIT_NV "1;4" CACHE STRING "Components per node of the implicit proxy's builds")

if(_op2_solve_srcs)
    # Seen by the translator too, which preprocesses the source.
    set(_hdf5 "")
    set(_hdf5_def "")
    if(HDF5_FOUND)
        set(_hdf5 WITH_HDF5)
        set(_hdf5_def IMPLICIT_HDF5)
    endif()
    foreach(_nv IN LISTS OP2_IMPLICIT_NV)
        op2_add_app_variants(
            NAME     implicit${_nv}
            LANGUAGE cpp
            SOURCES  implicit.cpp
            COMPILE_DEFINITIONS NV=${_nv} ${_hdf5_def}
            EXCLUDE_VARIANTS *_legacy mpi_*_legacy
            ${_hdf5}
            TARGETS_VAR _targets)
        # The mesh reader (-mesh) is no part of the translation.
        foreach(_t IN LISTS _targets)
            target_link_libraries(${_t} PRIVATE MPI::MPI_CXX)
            target_sources(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/implicit_mesh.cpp)
            if(HDF5_FOUND)
                target_link_libraries(${_t} PRIVATE ${_op2_hdf5_target})
            endif()
        endforeach()
    endforeach()
endif()
