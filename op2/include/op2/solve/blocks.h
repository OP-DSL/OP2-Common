#pragma once

// A matrix's blocks as op_mat_write_hdf5 writes them, apart from solve.h so
// that the HDF5 I/O builds without MPI.

#include <op_solve.h>

#include <string>
#include <vector>

namespace op::solve {

struct Blocks {
    std::string name;
    int dim = 0;
    idx_g_t global_rows = 0;
    idx_g_t global_cols = 0;
    // Each block's row and column by the sets' original numbering
    // (op_mpi_original_index), and its dim * dim values, row major.
    std::vector<idx_g_t> rows, cols;
    std::vector<double> values;
};

// The blocks of A this rank owns, row by row. Collective.
Blocks owned_blocks(op_mat A);

} // namespace op::solve
