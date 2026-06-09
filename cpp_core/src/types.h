#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

namespace materialdft {

// ---------------------------------------------------------------------------
// Fundamental types — internal units are atomic units (Hartree, Bohr)
// ---------------------------------------------------------------------------

using Vec3d = std::array<double, 3>;
using Vec3i = std::array<int, 3>;
using Mat3d = std::array<std::array<double, 3>, 3>; // column-major: M[col][row]
using Mat3i = std::array<std::array<int, 3>, 3>; // column-major: M[col][row]
using Complex = std::complex<double>;

constexpr double RYDBERG_TO_EV = 13.605826;
constexpr double HA_TO_EV  = 2.0 * RYDBERG_TO_EV;
constexpr double BOHR_TO_ANG = 0.529177249;
constexpr double ANG_TO_BOHR = 1.0 / BOHR_TO_ANG;
constexpr double EV_TO_HA  = 1.0 / HA_TO_EV;
constexpr double PI = 3.14159265358979323846;
constexpr double TWO_PI = 2.0 * PI;

// ---------------------------------------------------------------------------
// Vec3d helpers
// ---------------------------------------------------------------------------

inline Vec3d operator+(const Vec3d& a, const Vec3d& b) {
    return {a[0]+b[0], a[1]+b[1], a[2]+b[2]};
}
inline Vec3d operator-(const Vec3d& a, const Vec3d& b) {
    return {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
}
inline Vec3d operator*(double s, const Vec3d& v) {
    return {s*v[0], s*v[1], s*v[2]};
}
inline double dot(const Vec3d& a, const Vec3d& b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
inline double norm2(const Vec3d& v) { return dot(v, v); }
inline double norm(const Vec3d& v) { return std::sqrt(norm2(v)); }

// ---------------------------------------------------------------------------
// Mat3d helpers (column-major: M[col][row])
// ---------------------------------------------------------------------------

/// Matrix-vector product: result[i] = sum_j M[j][i] * v[j]  (col-major)
inline Vec3d matvec(const Mat3d& M, const Vec3d& v) {
    return {
        M[0][0]*v[0] + M[1][0]*v[1] + M[2][0]*v[2],
        M[0][1]*v[0] + M[1][1]*v[1] + M[2][1]*v[2],
        M[0][2]*v[0] + M[1][2]*v[1] + M[2][2]*v[2],
    };
}

/// Mat3d * Vec3i (integer Miller indices → double)
inline Vec3d matvec(const Mat3d& M, const Vec3i& v) {
    return matvec(M, Vec3d{static_cast<double>(v[0]),
                           static_cast<double>(v[1]),
                           static_cast<double>(v[2])});
}

/// Determinant of 3×3 column-major matrix
inline double det3(const Mat3d& M) {
    return M[0][0]*(M[1][1]*M[2][2] - M[1][2]*M[2][1])
         - M[1][0]*(M[0][1]*M[2][2] - M[0][2]*M[2][1])
         + M[2][0]*(M[0][1]*M[1][2] - M[0][2]*M[1][1]);
}

/// Inverse of 3×3 column-major matrix. Throws on singular input.
inline Mat3d inv3(const Mat3d& M) {
    double d = det3(M);
    if (std::abs(d) < 1e-30)
        throw std::invalid_argument("inv3: singular matrix (det ≈ 0)");
    double inv_d = 1.0 / d;
    Mat3d I;
    // cofactor / det, transposed for inverse
    I[0][0] = (M[1][1]*M[2][2] - M[1][2]*M[2][1]) * inv_d;
    I[0][1] = (M[0][2]*M[2][1] - M[0][1]*M[2][2]) * inv_d;
    I[0][2] = (M[0][1]*M[1][2] - M[0][2]*M[1][1]) * inv_d;
    I[1][0] = (M[1][2]*M[2][0] - M[1][0]*M[2][2]) * inv_d;
    I[1][1] = (M[0][0]*M[2][2] - M[0][2]*M[2][0]) * inv_d;
    I[1][2] = (M[0][2]*M[1][0] - M[0][0]*M[1][2]) * inv_d;
    I[2][0] = (M[1][0]*M[2][1] - M[1][1]*M[2][0]) * inv_d;
    I[2][1] = (M[0][1]*M[2][0] - M[0][0]*M[2][1]) * inv_d;
    I[2][2] = (M[0][0]*M[1][1] - M[0][1]*M[1][0]) * inv_d;
    return I;
}

/// Matrix-matrix product: C[i][j] = sum_k A[k][j] * B[i][k] (column-major)
inline Mat3d matmul(const Mat3d& A, const Mat3d& B) {
    Mat3d C{};
    for (int i = 0; i < 3; ++i)       // col of result
        for (int j = 0; j < 3; ++j)   // row of result
            for (int k = 0; k < 3; ++k)
                C[i][j] += A[k][j] * B[i][k];
    return C;
}

/// Maximum absolute element-wise difference between two Mat3d
inline double max_abs_diff(const Mat3d& A, const Mat3d& B) {
    double m = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double d = std::abs(A[i][j] - B[i][j]);
            if (d > m) m = d;
        }
    return m;
}

/// Transpose of 3×3 column-major matrix
inline Mat3d transpose3(const Mat3d& M) {
    Mat3d T;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            T[i][j] = M[j][i];
    return T;
}

inline Mat3i transpose3i(const Mat3i& M) {
    Mat3i T{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            T[i][j] = M[j][i];
    return T;
}

// ---------------------------------------------------------------------------
// Mat3i helpers (column-major: M[col][row])
// ---------------------------------------------------------------------------

/// Determinant of 3×3 integer column-major matrix
inline int det3i(const Mat3i& M) {
    return M[0][0]*(M[1][1]*M[2][2] - M[1][2]*M[2][1])
         - M[1][0]*(M[0][1]*M[2][2] - M[0][2]*M[2][1])
         + M[2][0]*(M[0][1]*M[1][2] - M[0][2]*M[1][1]);
}

/// Mat3i → Mat3d conversion
inline Mat3d to_mat3d(const Mat3i& M) {
    Mat3d R;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            R[i][j] = static_cast<double>(M[i][j]);
    return R;
}

/// Matrix-vector product: Mat3i * Vec3d → Vec3d (column-major)
inline Vec3d matvec(const Mat3i& M, const Vec3d& v) {
    return {
        static_cast<double>(M[0][0])*v[0] + static_cast<double>(M[1][0])*v[1] + static_cast<double>(M[2][0])*v[2],
        static_cast<double>(M[0][1])*v[0] + static_cast<double>(M[1][1])*v[1] + static_cast<double>(M[2][1])*v[2],
        static_cast<double>(M[0][2])*v[0] + static_cast<double>(M[1][2])*v[1] + static_cast<double>(M[2][2])*v[2],
    };
}

/// Integer matrix-vector product: Mat3i * Vec3i → Vec3i (column-major)
inline Vec3i matvec(const Mat3i& M, const Vec3i& v) {
    return {
        M[0][0]*v[0] + M[1][0]*v[1] + M[2][0]*v[2],
        M[0][1]*v[0] + M[1][1]*v[1] + M[2][1]*v[2],
        M[0][2]*v[0] + M[1][2]*v[1] + M[2][2]*v[2],
    };
}

} // namespace materialdft
