# The implicit proxy (apps/c/implicit) with each library built: from the mode,
# against the discrete solution; from the bump, by its true residual; and with
# four components under the Neumann preconditioner, which reads the matrix in
# solver memory.  MPI variants on two ranks, and there also from the mode on a
# randomly partitioned mesh, whose rows have as many blocks in other ranks'
# columns as in their own, and from the bump with each rank's nodes and edges
# reordered (op_renumber, a Hilbert curve).  Each library's other storage
# formats run from the mode, and under the Neumann preconditioner, on every
# variant and count.  Every test reads config.json (-config), each library's
# settings for the proxy's solvers, and picks its library and matrix storage
# by OP_SOLVE_CONFIG over it.

set(_libs "")
foreach(_def IN LISTS _op2_solve_defs)
    if(_def MATCHES "^OP2_SOLVE_(PETSC|HYPRE|GINKGO|AMGX|ROCALUTION|MOCK)$")
        string(TOLOWER "${CMAKE_MATCH_1}" _lib)
        list(APPEND _libs ${_lib})
    endif()
endforeach()

# Each library's other storage: a name, and the matrix's configuration.
set(_formats_mock
    "compact-column={\"format\":\"compact\",\"major\":\"column\"}" "bell={\"format\":\"bell\"}"
    "bell-column={\"format\":\"bell\",\"major\":\"column\"}"
    "bell-interleaved={\"format\":\"bell\",\"interleaved\":true}"
    "bell-interleaved-column={\"format\":\"bell\",\"interleaved\":true,\"major\":\"column\"}")
set(_formats_petsc "coo={\"format\":\"coo\"}" "aij-owned={\"format\":\"aij\",\"owned\":true}")
set(_formats_ginkgo "csr-classical={\"format\":\"csr\",\"strategy\":\"classical\"}" "coo={\"format\":\"coo\"}"
    "ell={\"format\":\"ell\"}" "sellp={\"format\":\"sellp\"}" "fbcsr={\"format\":\"fbcsr\"}")
set(_formats_rocalution "mcsr={\"format\":\"mcsr\"}" "bcsr={\"format\":\"bcsr\"}" "coo={\"format\":\"coo\"}"
    "ell={\"format\":\"ell\"}")
set(_formats_amgx "bcsr-diag={\"format\":\"bcsr\",\"external_diagonal\":true}" "csr={\"format\":\"csr\"}")
set(_config ${CMAKE_CURRENT_SOURCE_DIR}/config.json)
set(_mpi_run ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG})

# AmgX solves on the device only, and takes no par-loop preconditioner.
set(_device_only amgx)
set(_no_callbacks amgx)

foreach(_nv IN LISTS OP2_IMPLICIT_NV)
    set(_cases "mode:-init:mode:-dt:0.002" "bump:-init:bump")
    if(_nv GREATER 1)
        list(APPEND _cases "neumann:-init:bump:-pc:neumann")
    endif()
    foreach(_variant seq genseq openmp cuda hip mpi_seq mpi_genseq mpi_openmp mpi_cuda mpi_hip)
        set(_target implicit${_nv}_${_variant})
        if(NOT TARGET ${_target})
            continue()
        endif()
        set(_cmd "$<TARGET_FILE:${_target}>")
        set(_variant_cases ${_cases})
        set(_procs 2)
        if(_variant MATCHES "^mpi_")
            set(_procs 4)
            set(_cmd ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:${_target}>")
            list(APPEND _variant_cases "random:-init:mode:-dt:0.002:-partition:random" "reorder:-init:bump:-reorder:1")
        endif()
        foreach(_lib IN LISTS _libs)
            if(_lib IN_LIST _device_only AND NOT _variant MATCHES "cuda|hip")
                continue()
            endif()
            foreach(_case IN LISTS _variant_cases)
                string(REPLACE ":" ";" _args "${_case}")
                list(POP_FRONT _args _name)
                if(_name STREQUAL "neumann" AND _lib IN_LIST _no_callbacks)
                    continue()
                endif()
                set(_test ${_target}_${_lib}_${_name})
                add_test(NAME ${_test} COMMAND ${_cmd} -n 24 -steps 3 ${_args} -config ${_config} -check 1e-9)
                set_tests_properties(${_test} PROPERTIES PROCESSORS ${_procs} LABELS "solve" TIMEOUT 300
                    ENVIRONMENT "OP_SOLVE_CONFIG={\"library\":\"${_lib}\"};OMP_NUM_THREADS=2")
            endforeach()
            foreach(_format IN LISTS _formats_${_lib})
                string(FIND "${_format}" "=" _at)
                string(SUBSTRING "${_format}" 0 ${_at} _fname)
                math(EXPR _at "${_at} + 1")
                string(SUBSTRING "${_format}" ${_at} -1 _matrix)
                # PETSc's device arrays move under a borrower (op_solve_petsc.cpp).
                if(_fname STREQUAL "aij-owned" AND _variant MATCHES "cuda|hip")
                    continue()
                endif()
                # AmgX's distributed upload takes no external diagonal.
                if(_fname STREQUAL "bcsr-diag" AND _variant MATCHES "^mpi_")
                    continue()
                endif()
                # AmgX has block kernels for 1, 3 and 4 components (op_solve_amgx.cpp).
                if(_lib STREQUAL "amgx" AND _fname MATCHES "^bcsr" AND NOT _nv MATCHES "^[134]$")
                    continue()
                endif()
                set(_fcases "mode:-init:mode:-dt:0.002")
                if(_nv GREATER 1 AND _lib IN_LIST _no_callbacks)
                    list(APPEND _fcases "bump:-init:bump")
                elseif(_nv GREATER 1)
                    list(APPEND _fcases "neumann:-init:bump:-pc:neumann")
                endif()
                foreach(_case IN LISTS _fcases)
                    string(REPLACE ":" ";" _args "${_case}")
                    list(POP_FRONT _args _name)
                    set(_test ${_target}_${_lib}_${_fname}_${_name})
                    add_test(NAME ${_test} COMMAND ${_cmd} -n 24 -steps 3 ${_args} -config ${_config} -check 1e-9)
                    set_tests_properties(${_test} PROPERTIES PROCESSORS ${_procs} LABELS "solve" TIMEOUT 300
                        ENVIRONMENT
                        "OP_SOLVE_CONFIG={\"library\":\"${_lib}\",\"matrices\":{\"A\":${_matrix}}};OMP_NUM_THREADS=2")
                endforeach()
            endforeach()
        endforeach()
    endforeach()
endforeach()

# A system written by op_mat_write_hdf5 and solved again by solve_hdf5: each
# library writes the proxy's last system from its storage on two randomly
# partitioned ranks (and from the device), and solve_hdf5 solves each file;
# every variant of solve_hdf5 solves the first library's file with each
# library, on three randomly partitioned ranks under MPI. Each solve must
# reach the written solution. A second test of each reader runs a case list
# (-cases) on the same file: matrices A and B (both in the library's default
# storage) alternate, so each is built, freed and built again, and every
# solver is declared and freed per case, each solve repeated.
set(_cases ${CMAKE_CURRENT_BINARY_DIR}/cases.txt)
file(WRITE ${_cases} "# label matrix solver\nfirst A heat\nsecond B heat\nthird A heat\n")
foreach(_nv IN LISTS OP2_IMPLICIT_NV)
    set(_first "")
    foreach(_lib IN LISTS _libs)
        foreach(_writer mpi_seq mpi_cuda mpi_hip)
            set(_target implicit${_nv}_${_writer})
            if(NOT TARGET ${_target} OR NOT TARGET solve_hdf5_${_nv}_seq)
                continue()
            endif()
            if(_lib IN_LIST _device_only AND NOT _writer MATCHES "cuda|hip")
                continue()
            endif()
            set(_file ${CMAKE_CURRENT_BINARY_DIR}/system${_nv}_${_writer}_${_lib}.h5)
            set(_write ${_target}_${_lib}_write)
            add_test(NAME ${_write}
                COMMAND ${_mpi_run} 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${_target}>
                -n 24 -steps 3 -init bump -partition random -config ${_config} -check 1e-9
                -write ${_file})
            set_tests_properties(${_write} PROPERTIES PROCESSORS 4 LABELS "solve" TIMEOUT 300
                FIXTURES_SETUP ${_write}
                ENVIRONMENT "OP_SOLVE_CONFIG={\"library\":\"${_lib}\"};OMP_NUM_THREADS=2")
            set(_read solve_hdf5_${_nv}_seq_from_${_writer}_${_lib})
            set(_reader solve_hdf5_${_nv}_seq)
            if(_lib IN_LIST _device_only)
                string(REPLACE "mpi_" "" _reader solve_hdf5_${_nv}_${_writer})
            endif()
            add_test(NAME ${_read} COMMAND $<TARGET_FILE:${_reader}> -file ${_file}
                -config ${_config} -solver heat -check 1e-9 -check-solution 1e-8)
            set_tests_properties(${_read} PROPERTIES LABELS "solve" TIMEOUT 300
                FIXTURES_REQUIRED ${_write}
                ENVIRONMENT "OP_SOLVE_CONFIG={\"library\":\"${_lib}\"}")
            if(_first STREQUAL "" AND _writer STREQUAL "mpi_seq")
                set(_first ${_write})
                set(_first_file ${_file})
            endif()
        endforeach()
    endforeach()
    if(_first STREQUAL "")
        continue()
    endif()
    foreach(_variant seq genseq openmp cuda hip mpi_seq mpi_genseq mpi_openmp mpi_cuda mpi_hip)
        set(_target solve_hdf5_${_nv}_${_variant})
        if(NOT TARGET ${_target})
            continue()
        endif()
        set(_cmd $<TARGET_FILE:${_target}>)
        set(_procs 2)
        set(_partition "")
        if(_variant MATCHES "^mpi_")
            set(_cmd ${_mpi_run} 3 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${_target}>)
            set(_procs 3)
            set(_partition -partition random)
        endif()
        foreach(_lib IN LISTS _libs)
            if(_lib IN_LIST _device_only AND NOT _variant MATCHES "cuda|hip")
                continue()
            endif()
            set(_test ${_target}_${_lib})
            add_test(NAME ${_test} COMMAND ${_cmd} -file ${_first_file} ${_partition}
                -config ${_config} -solver heat -check 1e-9 -check-solution 1e-8)
            set_tests_properties(${_test} PROPERTIES PROCESSORS ${_procs} LABELS "solve"
                TIMEOUT 300 FIXTURES_REQUIRED ${_first}
                ENVIRONMENT "OP_SOLVE_CONFIG={\"library\":\"${_lib}\"};OMP_NUM_THREADS=2")
            add_test(NAME ${_test}_cases COMMAND ${_cmd} -file ${_first_file} ${_partition}
                -config ${_config} -cases ${_cases} -repeat 2 -check 1e-9 -check-solution 1e-8)
            set_tests_properties(${_test}_cases PROPERTIES PROCESSORS ${_procs} LABELS "solve"
                TIMEOUT 300 FIXTURES_REQUIRED ${_first}
                ENVIRONMENT "OP_SOLVE_CONFIG={\"library\":\"${_lib}\"};OMP_NUM_THREADS=2")
        endforeach()
    endforeach()
endforeach()
