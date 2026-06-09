#pragma once

#include "types.h"
#include <fftw3.h>
#include <vector>

namespace materialdft {

/// RAII wrapper around FFTW3 for 3D complex-to-complex transforms.
/// Normalization convention: forward has no coefficient, inverse divides by N.
class FFT3D {
public:
    FFT3D(int nx, int ny, int nz);
    ~FFT3D();

    // Non-copyable, movable
    FFT3D(const FFT3D&) = delete;
    FFT3D& operator=(const FFT3D&) = delete;
    FFT3D(FFT3D&& other) noexcept;
    FFT3D& operator=(FFT3D&& other) noexcept;

    /// Forward FFT: real-space → reciprocal-space. No normalization factor.
    /// Input and output are both size N = nx*ny*nz.
    void forward(const Complex* in, Complex* out) const;

    /// Inverse FFT: reciprocal-space → real-space. Divides by N.
    void backward(const Complex* in, Complex* out) const;

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int nz() const { return nz_; }
    int size() const { return n_; }

private:
    int nx_, ny_, nz_, n_;
    fftw_plan plan_fwd_;
    fftw_plan plan_bwd_;
    // Scratch buffers for FFTW (in-place not used to keep const-correctness)
    mutable fftw_complex* buf_in_;
    mutable fftw_complex* buf_out_;

    void destroy_unlocked();
    void destroy();
};

} // namespace materialdft
