#pragma once

// Linear solvers on OP2 data: matrices whose blocks par loops write and read
// through op_arg_mat, in the solver library's own storage, solved by the
// library (PETSc, hypre, Ginkgo, AmgX, rocALUTION) in the memory the loops
// run in. See SOLVERS_DESIGN.md.

#include <stddef.h>

#include <op_lib_core.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct op_sparsity_core *op_sparsity;
typedef struct op_mat_core *op_mat;
typedef struct op_solver_core *op_solver;

/* y = op(x) for a par-loop operator, or z = M^-1 r for a par-loop
   preconditioner: in and out are dats on the matrix's column and row sets. */
typedef void (*op_apply_fn)(op_dat in, op_dat out, void *ctx);

/* After op_init, and op_partition under MPI. */
void op_solve_init(void);
void op_solve_exit(void);

/* The configuration: JSON, or the path of a file of it when config does not
   start with '{'. Each call merges its configuration over the earlier ones
   (JSON merge patch, RFC 7386), and OP_SOLVE_CONFIG, which takes the same two
   forms, over them all; before the first op_decl_mat.

     {
       "library": "hypre",                  the default for matrices
       "libraries": { "<library>": {...} }, each library's own settings
       "matrices": { "<matrix>": { "library": "...", <the library's> } },
       "solvers": { "<solver>": { "<library>": {...}, ... } }
     }

   Matrices and solvers are found by the names they are declared with. A
   matrix's library has its own members (its storage format); a solver has a
   section for each library it may run with, in that library's own terms,
   and runs with its matrix's. SOLVERS_DESIGN.md lists each library's. */
void op_solve_set_config(char const *config);

/* The block pattern of a matrix with rows on `rows` and columns on `cols`: for
   each pair k, block (rowmaps[k][e][i], colmaps[k][e][j]) for every element e
   of the set the two maps share and every i, j. OP_ID is the identity of its
   side's set. With rows == cols the diagonal is always in it. */
op_sparsity op_decl_sparsity(op_set rows, op_set cols, int npairs, op_map *rowmaps,
                             op_map *colmaps, char const *name);

/* dim x dim blocks of type ("double") on the pattern, zero, in the library
   and storage its configuration names. */
op_mat op_decl_mat(op_sparsity sparsity, int dim, char const *type, char const *name);

/* Block (rowmap[e][rowidx], colmap[e][colidx]) of A as dim * dim values, row
   major, in a loop over the maps' set; OP_ID with index -1 for the element
   itself. acc is OP_INC or OP_READ. */
op_arg op_arg_mat(op_mat A, int rowidx, op_map rowmap, int colidx, op_map colmap, int dim,
                  char const *type, op_access acc);

void op_mat_zero(op_mat A);
/* After the loops that write A and before it is solved with or read: the
   values are final, so the library takes them and rebuilds what depends on
   them (its preconditioner). */
void op_mat_assemble(op_mat A);

/* Write A's blocks to an HDF5 file as OP2 objects in a group named as A:

     <A>/rows, <A>/cols    the row and column sets' global sizes
     <A>/dim               dim
     <A>/blocks            the number of blocks
     <A>/block-->row       maps from the blocks to the sets, numbered as
     <A>/block-->col       their files number them (declaration order)
     <A>/values            each block's dim * dim values, row major

   so that op_decl_set_hdf5, op_decl_map_hdf5 and op_decl_dat_hdf5 read them
   back on any number of ranks, and loops adding each block through
   op_arg_mat rebuild A (the diagonal blocks through one map on both sides, as
   a format keeping diagonal entries apart needs; apps/c/solve_hdf5). Dats on
   A's sets written with op_fetch_data_hdf5_file(_path) are numbered the same.
   Replaces the group if the file has it; collective; needs OP2's HDF5
   library. */
void op_mat_write_hdf5(op_mat A, char const *file);

/* A solver for A x = b in A's library, configured as its section of the
   configuration's solver name says. */
op_solver op_decl_solver(op_mat A, char const *name);

/* Precondition with P (assembled by par loops) instead of A. */
void op_solver_set_pc_mat(op_solver s, op_mat P);
/* Precondition with apply(r, z, ctx), par loops computing z = M^-1 r, in
   place of the library's preconditioner: the solver's configuration then
   names none. */
void op_solver_set_pc(op_solver s, op_apply_fn apply, void *ctx);
/* Apply A by apply(x, y, ctx), par loops computing y = A x; the matrix given to
   op_decl_solver then serves only the preconditioner. */
void op_solver_set_operator(op_solver s, op_apply_fn apply, void *ctx);

/* Free a solver, or a matrix once no solver uses it: what each holds in its
   library (preconditioner, storage) is returned, for runs that go through many. */
void op_solver_free(op_solver s);
void op_mat_free(op_mat A);

/* x holds the initial guess and receives the solution; b and x are dim-dim
   "double" dats on A's row and column sets. Returns 1 when converged. */
int op_solve(op_solver s, op_dat b, op_dat x);
void op_solver_stats(op_solver s, int *iterations, double *residual);
/* Bytes in use on the device this rank runs on (every process's: as the
   library reports memory), 0 in host builds. Differences between calls show
   what a matrix or solver holds. */
size_t op_solve_device_memory(void);

#ifdef __cplusplus
}
#endif
