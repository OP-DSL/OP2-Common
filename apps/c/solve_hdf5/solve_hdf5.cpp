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
//              [-cases FILE] [-repeat N] [-from K] [-csv FILE] [-chunks N] [-release 0]
//              [-diags N] [-timing 1]
//
// -cases FILE solves the system once per line, "label matrix solver" (blank
// lines and # comments skipped): matrix and solver name the configuration's
// matrices and solvers sections, so one run, reading the file once, tries any
// number of libraries, storage formats and solver settings. A matrix is built
// the first time a case names it and freed after the last; each solve starts
// from zero and runs -repeat times (the first includes the library's setup,
// the best of the rest is the solve proper). Each case prints a line, and
// goes to -csv FILE (appended) with the system's name; -from K resumes at
// case K after a run a configuration error ended. The blocks' values are kept
// in -chunks sets (default 8); when the cases name one matrix each chunk is freed
// from the device once it is in the matrix (-release 0 keeps them), so the
// values are not resident beside it: at tens of millions of rows that is the
// matrix's own size again.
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

#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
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

    // The blocks' values in chunks, each a set of its own with its dat, so a
    // run that builds one matrix can free a chunk's device copy once its loop
    // has put it in: the values are not resident beside the matrix.
    struct Chunk {
        op_set set;
        op_map row, col;   // col is row for the diagonal blocks
        op_dat value;
        bool diagonal;
    };
    std::vector<Chunk> chunks;
    const int nchunks = std::max(1, atoi(option(argc, argv, "-chunks", "8")));
    for (int kind = 0; kind < 2; kind++) {
        const bool diagonal = kind == 0;
        const std::vector<int>& r = diagonal ? diag_rows : offd_rows;
        const std::vector<int>& c = diagonal ? diag_rows : offd_cols;
        std::vector<double>& v = diagonal ? diag_values : offd_values;
        for (int k = 0; k < nchunks; k++) {
            const size_t first = r.size() * k / nchunks, last = r.size() * (k + 1) / nchunks;
            const std::string tag = std::string(diagonal ? "diagonal" : "offdiagonal") + "_" +
                                    std::to_string(k);
            Chunk ch;
            ch.diagonal = diagonal;
            ch.set = op_decl_set((int)(last - first), (tag + "_blocks").c_str());
            ch.row = op_decl_map(ch.set, rows, 1, (int *)r.data() + first,
                                 (tag + "_block-->row").c_str());
            ch.col = diagonal ? ch.row
                              : op_decl_map(ch.set, rows, 1, (int *)c.data() + first,
                                            (tag + "_block-->col").c_str());
            ch.value = op_decl_dat(ch.set, NV * NV, "double", v.data() + first * NV * NV,
                                   (tag + "_values").c_str());
            chunks.push_back(ch);
        }
    }
    std::vector<double>().swap(diag_values);
    std::vector<double>().swap(offd_values);
    // The file's values have been taken apart: they are not partitioned and kept.
    op_free_dat_temp_char(values);

    if (strcmp(option(argc, argv, "-partition", "kway"), "random") == 0)
        op_partition("RANDOM", NULL, rows, NULL, NULL);
    else
        op_partition("PARMETIS", "KWAY", blocks, block_pair, NULL);

    op_solve_init();
    const char *config = option(argc, argv, "-config", NULL);
    if (config != NULL)
        op_solve_set_config(config);
    std::vector<op_map> rowmaps, colmaps;
    for (const Chunk& ch : chunks) {
        rowmaps.push_back(ch.row);
        colmaps.push_back(ch.col);
    }
    op_sparsity sp = op_decl_sparsity(rows, rows, (int)chunks.size(), rowmaps.data(),
                                      colmaps.data(), matrix.c_str());

    struct Case {
        std::string label, matrix, solver;
    };
    std::vector<Case> cases;
    if (const char *list = option(argc, argv, "-cases", NULL)) {
        std::ifstream in(list);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream words(line);
            Case c;
            if (words >> c.label && c.label[0] != '#' && words >> c.matrix >> c.solver)
                cases.push_back(c);
        }
        if (cases.empty()) {
            op_printf("solve_hdf5: no cases in %s\n", list);
            op_exit();
            return 1;
        }
    } else {
        const std::string solver = option(argc, argv, "-solver", "solve");
        cases.push_back({solver, matrix, solver});
    }
    const int repeat = std::max(1, atoi(option(argc, argv, "-repeat", "1")));
    const int from = atoi(option(argc, argv, "-from", "0"));
    const char *csv = option(argc, argv, "-csv", NULL);
    const std::string path = file;
    const std::string system = path.substr(path.find_last_of('/') + 1);

    std::map<std::string, int> last_use;
    for (size_t k = 0; k < cases.size(); k++)
        last_use[cases[k].matrix] = (int)k;

    // A run that builds one matrix needs the values only for that build: each
    // chunk is freed once its loop has run (-release 0 keeps them).
    const bool release = atoi(option(argc, argv, "-release", "1")) != 0 && last_use.size() == 1;
    bool values_gone = false;

    op_mat A = NULL;
    std::string built;
    double matrix_mib = 0.0;
    double assembly = 0.0;
    bool failed = false;
    const double tolerance = atof(option(argc, argv, "-check", "0"));
    const double solution_tolerance = atof(option(argc, argv, "-check-solution", "0"));

    op_printf("matrix %s from %s: %lld rows of %d x %d blocks, %lld blocks; %d cases\n",
              matrix.c_str(), file, (long long)op_get_size(rows), NV, NV,
              (long long)op_get_size(blocks), (int)cases.size());
    if (csv != NULL && op_is_root()) {
        std::ifstream probe(csv);
        if (!probe.good()) {
            std::ofstream out(csv);
            out << "system,case,matrix,solver,converged,iterations,residual,true_residual,"
                   "solution_error,assembly_s,first_s,best_s,solver_device_mib,"
                   "matrix_device_mib\n";
        }
    }

    for (size_t k = from; k < cases.size(); k++) {
        const Case& c = cases[k];
        double cpu, t0, t1;
        op_printf("[%d/%d] %s: matrix %s, solver %s\n", (int)k + 1, (int)cases.size(),
                  c.label.c_str(), c.matrix.c_str(), c.solver.c_str());
        fflush(stdout);
        if (A == NULL || built != c.matrix) {
            if (A != NULL)
                op_mat_free(A);
            if (values_gone) {
                op_printf("solve_hdf5: matrix %s needs the values, freed after the first build "
                          "(-release 0)\n", c.matrix.c_str());
                op_exit();
                return 1;
            }
            const size_t memory_before = op_solve_device_memory();
            op_timers(&cpu, &t0);
            A = op_decl_mat(sp, NV, "double", c.matrix.c_str());
            op_mat_zero(A);
            for (Chunk& ch : chunks) {
                if (ch.diagonal)
                    op_par_loop(add_block, "add_diagonal_block", ch.set,
                                op_arg_dat(ch.value, -1, OP_ID, NV * NV, "double", OP_READ),
                                op_arg_mat(A, 0, ch.row, 0, ch.row, NV, "double", OP_INC));
                else
                    op_par_loop(add_block, "add_offdiagonal_block", ch.set,
                                op_arg_dat(ch.value, -1, OP_ID, NV * NV, "double", OP_READ),
                                op_arg_mat(A, 0, ch.row, 0, ch.col, NV, "double", OP_INC));
                if (release) {
                    op_free_dat_temp_char(ch.value);
                    ch.value = NULL;
                }
            }
            values_gone = release;
            op_mat_assemble(A);
            matrix_mib = ((double)op_solve_device_memory() - (double)memory_before) / 1048576.0;
            op_timers(&cpu, &t1);
            assembly = t1 - t0;
            built = c.matrix;
        }
        const size_t device_before = op_solve_device_memory();
        op_solver solver = op_decl_solver(A, c.solver.c_str());

        int converged = 0, iterations = 0;
        double residual = 0.0, first = 0.0, best = 0.0;
        for (int r = 0; r < repeat; r++) {
            op_par_loop(zero_vector, "zero_solution", rows,
                        op_arg_dat(x, -1, OP_ID, NV, "double", OP_WRITE));
            op_timers(&cpu, &t0);
            converged = op_solve(solver, b, x);
            op_timers(&cpu, &t1);
            if (r == 0)
                first = t1 - t0;
            else
                best = r == 1 ? t1 - t0 : std::min(best, t1 - t0);
            op_solver_stats(solver, &iterations, &residual);
        }
        if (repeat == 1)
            best = first;
        const double solver_mib =
            ((double)op_solve_device_memory() - (double)device_before) / 1048576.0;

        op_par_loop(zero_vector, "zero_product", rows,
                    op_arg_dat(ax, -1, OP_ID, NV, "double", OP_WRITE));
        for (const Chunk& ch : chunks) {
            if (ch.diagonal)
                op_par_loop(block_product, "diagonal_block_product", ch.set,
                            op_arg_mat(A, 0, ch.row, 0, ch.row, NV, "double", OP_READ),
                            op_arg_dat(x, 0, ch.row, NV, "double", OP_READ),
                            op_arg_dat(ax, 0, ch.row, NV, "double", OP_INC));
            else
                op_par_loop(block_product, "offdiagonal_block_product", ch.set,
                            op_arg_mat(A, 0, ch.row, 0, ch.col, NV, "double", OP_READ),
                            op_arg_dat(x, 0, ch.col, NV, "double", OP_READ),
                            op_arg_dat(ax, 0, ch.row, NV, "double", OP_INC));
        }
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

        op_printf("  -> %-28s %3d its, residual %.2e, true %.2e, error %.1e, %s; "
                  "first %.4f s, best %.4f s, solver %.0f MiB\n",
                  c.label.c_str(), iterations, residual, true_residual, error,
                  converged ? "converged" : "NOT converged", first, best, solver_mib);
        if (csv != NULL && op_is_root()) {
            std::ofstream out(csv, std::ios::app);
            out << system << ',' << c.label << ',' << c.matrix << ',' << c.solver << ','
                << converged << ',' << iterations << ',' << residual << ','
                << true_residual << ',' << error << ',' << assembly << ',' << first << ','
                << best << ',' << solver_mib << ',' << matrix_mib << '\n';
        }
        if (tolerance > 0 && (!converged || !(true_residual <= tolerance))) {
            op_printf("check failed: true residual %.3e, tolerance %.1e\n", true_residual,
                      tolerance);
            failed = true;
        }
        if (solution_tolerance > 0 && (reference == NULL || !(error <= solution_tolerance))) {
            op_printf("check failed: solution error %.3e, tolerance %.1e\n", error,
                      solution_tolerance);
            failed = true;
        }

        op_solver_free(solver);
        if (last_use[c.matrix] == (int)k) {
            op_mat_free(A);
            A = NULL;
        }
    }

    if (atoi(option(argc, argv, "-timing", "0")))
        op_timing_output();
    op_solve_exit();
    op_exit();
    return failed ? 1 : 0;
}
