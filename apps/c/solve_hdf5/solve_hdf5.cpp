// Solves a system written by op_mat_write_hdf5 and op_fetch_data_hdf5_file_path:
// the matrix of group M (-matrix, default A), its right-hand side M/b and, when
// the file has one, a reference solution M/x. The matrix is rebuilt on any
// number of ranks from the file's blocks, each added through op_arg_mat in a
// loop over them, in the library the configuration names (-config, and
// OP_SOLVE_CONFIG over it), and solved with its solver -solver (default
// solve). The solution is checked by its true residual, b - A x with A read
// in solver memory, and against the reference.
//
//   solve_hdf5 -file FILE [-matrix A] [-config FILE] [-solver solve]
//              [-partition kway|random] [-check TOL] [-check-solution TOL]
//              [-diags N] [-timing 1]
//
// -check fails the run on a true relative residual above TOL, or a solve that
// did not converge; -check-solution on a solution further than TOL from the
// reference, relative to its largest entry. Built for NV components per row,
// as the implicit proxy (OP2_IMPLICIT_NV).

#include "op_seq.h"
#include "op_hdf5.h"
#include "op_solve.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#ifndef NV
#define NV 1
#endif

#include "solve_hdf5_kernels.h"

static const char *option(int argc, char **argv, const char *name, const char *fallback) {
    for (int i = 1; i + 1 < argc; i++)
        if (strcmp(argv[i], name) == 0)
            return argv[i + 1];
    return fallback;
}

int main(int argc, char **argv) {
    op_init(argc, argv, atoi(option(argc, argv, "-diags", "1")));

    const char *file = option(argc, argv, "-file", NULL);
    if (file == NULL) {
        op_printf("solve_hdf5: -file FILE names the system\n");
        op_exit();
        return 1;
    }
    const std::string matrix = option(argc, argv, "-matrix", "A");
    auto member = [&](const char *name) { return matrix + "/" + name; };

    int dim = 0;
    op_get_const_hdf5(member("dim").c_str(), 1, "int", (char *)&dim, file);
    if (dim != NV) {
        op_printf("solve_hdf5: matrix %s has %d x %d blocks, and this build %d x %d\n",
                  matrix.c_str(), dim, dim, NV, NV);
        op_exit();
        return 1;
    }

    // The blocks' rows and columns read as dats: before op_partition each rank
    // holds a range of them, in the file's numbering.
    op_set rows = op_decl_set_hdf5(file, member("rows").c_str());
    op_set blocks = op_decl_set_hdf5(file, member("blocks").c_str());
    op_dat block_row = op_decl_dat_hdf5(blocks, 1, "int", file, member("block-->row").c_str());
    op_dat block_col = op_decl_dat_hdf5(blocks, 1, "int", file, member("block-->col").c_str());
    op_dat values = op_decl_dat_hdf5(blocks, NV * NV, "double", file, member("values").c_str());
    op_dat b = op_decl_dat_hdf5(rows, NV, "double", file, member("b").c_str());
    op_dat reference = op_decl_dat_hdf5(rows, NV, "double", file, member("x").c_str());
    op_dat x = op_decl_dat(rows, NV, "double", (double *)NULL, "x");
    op_dat ax = op_decl_dat(rows, NV, "double", (double *)NULL, "ax");
    if (block_row == NULL || block_col == NULL || values == NULL || b == NULL) {
        op_printf("solve_hdf5: file %s lacks matrix %s (int indices) or its right-hand side\n",
                  file, matrix.c_str());
        op_exit();
        return 1;
    }

    // The diagonal blocks apart, each through one map on both sides, as
    // generated code takes a diagonal block (a library may keep its diagonal
    // entries apart); each block's row and column as one element, the
    // matrix's graph, for a graph partitioner.
    const int *row = (const int *)block_row->data, *col = (const int *)block_col->data;
    const double *value = (const double *)values->data;
    std::vector<int> pairs, diag_rows, offd_rows, offd_cols;
    std::vector<double> diag_values, offd_values;
    for (int e = 0; e < blocks->size; e++) {
        pairs.insert(pairs.end(), {row[e], col[e]});
        const bool diagonal = row[e] == col[e];
        if (diagonal) {
            diag_rows.push_back(row[e]);
        } else {
            offd_rows.push_back(row[e]);
            offd_cols.push_back(col[e]);
        }
        std::vector<double>& to = diagonal ? diag_values : offd_values;
        to.insert(to.end(), value + (size_t)e * NV * NV, value + (size_t)(e + 1) * NV * NV);
    }
    op_map block_pair = op_decl_map(blocks, rows, 2, pairs.data(), "block-->pair");
    op_set diag = op_decl_set((int)diag_rows.size(), "diagonal_blocks");
    op_map diag_row = op_decl_map(diag, rows, 1, diag_rows.data(), "diagonal_block-->row");
    op_dat diag_value =
        op_decl_dat(diag, NV * NV, "double", diag_values.data(), "diagonal_values");
    op_set offd = op_decl_set((int)offd_rows.size(), "offdiagonal_blocks");
    op_map offd_row = op_decl_map(offd, rows, 1, offd_rows.data(), "offdiagonal_block-->row");
    op_map offd_col = op_decl_map(offd, rows, 1, offd_cols.data(), "offdiagonal_block-->col");
    op_dat offd_value =
        op_decl_dat(offd, NV * NV, "double", offd_values.data(), "offdiagonal_values");

    if (strcmp(option(argc, argv, "-partition", "kway"), "random") == 0)
        op_partition("RANDOM", NULL, rows, NULL, NULL);
    else
        op_partition("PARMETIS", "KWAY", blocks, block_pair, NULL);

    op_solve_init();
    const char *config = option(argc, argv, "-config", NULL);
    if (config != NULL)
        op_solve_set_config(config);
    op_map rowmaps[2] = {diag_row, offd_row}, colmaps[2] = {diag_row, offd_col};
    op_sparsity sp = op_decl_sparsity(rows, rows, 2, rowmaps, colmaps, matrix.c_str());
    op_mat A = op_decl_mat(sp, NV, "double", matrix.c_str());
    op_solver solver = op_decl_solver(A, option(argc, argv, "-solver", "solve"));

    double cpu, t0, t1, t2;
    op_timers(&cpu, &t0);
    op_mat_zero(A);
    op_par_loop(add_block, "add_diagonal_block", diag,
                op_arg_dat(diag_value, -1, OP_ID, NV * NV, "double", OP_READ),
                op_arg_mat(A, 0, diag_row, 0, diag_row, NV, "double", OP_INC));
    op_par_loop(add_block, "add_offdiagonal_block", offd,
                op_arg_dat(offd_value, -1, OP_ID, NV * NV, "double", OP_READ),
                op_arg_mat(A, 0, offd_row, 0, offd_col, NV, "double", OP_INC));
    op_mat_assemble(A);
    op_timers(&cpu, &t1);
    const int converged = op_solve(solver, b, x);
    op_timers(&cpu, &t2);
    int iterations;
    double residual;
    op_solver_stats(solver, &iterations, &residual);

    op_par_loop(zero_vector, "zero_vector", rows,
                op_arg_dat(ax, -1, OP_ID, NV, "double", OP_WRITE));
    op_par_loop(block_product, "diagonal_block_product", diag,
                op_arg_mat(A, 0, diag_row, 0, diag_row, NV, "double", OP_READ),
                op_arg_dat(x, 0, diag_row, NV, "double", OP_READ),
                op_arg_dat(ax, 0, diag_row, NV, "double", OP_INC));
    op_par_loop(block_product, "offdiagonal_block_product", offd,
                op_arg_mat(A, 0, offd_row, 0, offd_col, NV, "double", OP_READ),
                op_arg_dat(x, 0, offd_col, NV, "double", OP_READ),
                op_arg_dat(ax, 0, offd_row, NV, "double", OP_INC));
    double r2 = 0.0, b2 = 0.0;
    op_par_loop(residual_norms, "residual_norms", rows,
                op_arg_dat(ax, -1, OP_ID, NV, "double", OP_READ),
                op_arg_dat(b, -1, OP_ID, NV, "double", OP_READ),
                op_arg_gbl(&r2, 1, "double", OP_INC),
                op_arg_gbl(&b2, 1, "double", OP_INC));
    const double true_residual = b2 > 0.0 ? sqrt(r2 / b2) : sqrt(r2);

    double emax = 0.0, refmax = 0.0;
    if (reference != NULL)
        op_par_loop(solution_error, "solution_error", rows,
                    op_arg_dat(x, -1, OP_ID, NV, "double", OP_READ),
                    op_arg_dat(reference, -1, OP_ID, NV, "double", OP_READ),
                    op_arg_gbl(&emax, 1, "double", OP_MAX),
                    op_arg_gbl(&refmax, 1, "double", OP_MAX));
    const double error = refmax > 0.0 ? emax / refmax : emax;

    op_printf("matrix %s from %s: %lld rows of %d x %d blocks, %lld blocks\n", matrix.c_str(),
              file, (long long)op_get_size(rows), NV, NV, (long long)op_get_size(blocks));
    op_printf("solve: %d iterations, residual %.3e, %s; assembly %.4f s, solve %.4f s\n",
              iterations, residual, converged ? "converged" : "NOT converged", t1 - t0,
              t2 - t1);
    op_printf("true relative residual: %.3e\n", true_residual);
    if (reference != NULL)
        op_printf("against the reference solution: max error %.3e of its largest entry\n",
                  error);

    bool failed = false;
    const double tolerance = atof(option(argc, argv, "-check", "0"));
    if (tolerance > 0 && (!converged || !(true_residual <= tolerance))) {
        op_printf("check failed: true residual %.3e, tolerance %.1e\n", true_residual,
                  tolerance);
        failed = true;
    }
    const double solution_tolerance = atof(option(argc, argv, "-check-solution", "0"));
    if (solution_tolerance > 0 && (reference == NULL || !(error <= solution_tolerance))) {
        op_printf("check failed: solution error %.3e, tolerance %.1e\n", error,
                  solution_tolerance);
        failed = true;
    }

    if (atoi(option(argc, argv, "-timing", "0")))
        op_timing_output();
    op_solve_exit();
    op_exit();
    return failed ? 1 : 0;
}
