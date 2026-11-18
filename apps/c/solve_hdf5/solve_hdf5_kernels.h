#pragma once

// Rebuilding a matrix from its blocks, and checking a solution.

inline void add_block(const double *values, double *A) {
    for (int k = 0; k < NV * NV; k++)
        A[k] += values[k];
}

inline void zero_vector(double *v) {
    for (int r = 0; r < NV; r++)
        v[r] = 0.0;
}

// y += A x for one block, A read in solver memory.
inline void block_product(const double *A, const double *x, double *y) {
    for (int r = 0; r < NV; r++) {
        double s = 0.0;
        for (int c = 0; c < NV; c++)
            s += A[r * NV + c] * x[c];
        y[r] += s;
    }
}

inline void residual_norms(const double *ax, const double *b, double *r2, double *b2) {
    for (int r = 0; r < NV; r++) {
        *r2 += (b[r] - ax[r]) * (b[r] - ax[r]);
        *b2 += b[r] * b[r];
    }
}

inline void solution_error(const double *x, const double *reference, double *emax,
                           double *refmax) {
    for (int r = 0; r < NV; r++) {
        *emax = fmax(*emax, fabs(x[r] - reference[r]));
        *refmax = fmax(*refmax, fabs(reference[r]));
    }
}
