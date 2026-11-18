# A system written by op_mat_write_hdf5, read back and solved, for each of
# the implicit proxy's component counts (OP2_IMPLICIT_NV), when the solver
# layer and HDF5 are built; the legacy targets take no matrix blocks.
if(_op2_solve_srcs AND HDF5_FOUND)
    foreach(_nv IN LISTS OP2_IMPLICIT_NV)
        op2_add_app_variants(
            NAME     solve_hdf5_${_nv}
            LANGUAGE cpp
            SOURCES  solve_hdf5.cpp
            COMPILE_DEFINITIONS NV=${_nv}
            EXCLUDE_VARIANTS *_legacy mpi_*_legacy
            WITH_HDF5)
    endforeach()
endif()
