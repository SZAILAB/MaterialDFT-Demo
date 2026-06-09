#include "fft3d.h"
#include <cstring>
#include <mutex>
#include <stdexcept>

#ifdef MaterialDFT_HAS_OPENMP
#include <omp.h>
#endif

namespace materialdft {
namespace {

std::mutex& fftw_planner_mutex() {
    static std::mutex mutex;
    return mutex;
}

#ifdef MaterialDFT_HAS_FFTW_THREADS
bool should_enable_fftw_threads() {
#ifdef MaterialDFT_HAS_OPENMP
    return omp_get_max_threads() > 1;
#else
    return false;
#endif
}

void ensure_fftw_threads_initialized() {
    static std::once_flag once;
    std::call_once(once, []() {
        if (fftw_init_threads() == 0) {
            throw std::runtime_error("FFT3D: fftw_init_threads failed");
        }
    });
}
#endif

} // namespace

FFT3D::FFT3D(int nx, int ny, int nz)
    : nx_(nx), ny_(ny), nz_(nz), n_(nx * ny * nz),
      plan_fwd_(nullptr), plan_bwd_(nullptr),
      buf_in_(nullptr), buf_out_(nullptr)
{
    if (n_ <= 0)
        throw std::invalid_argument("FFT3D: grid dimensions must be positive");

#ifdef MaterialDFT_HAS_FFTW_THREADS
    if (should_enable_fftw_threads()) {
        ensure_fftw_threads_initialized();
    }
#endif

    buf_in_  = fftw_alloc_complex(n_);
    buf_out_ = fftw_alloc_complex(n_);
    if (!buf_in_ || !buf_out_) {
        destroy_unlocked();
        throw std::runtime_error("FFT3D: fftw_alloc_complex failed");
    }

    // FFTW uses row-major (C order): first index varies slowest.
    // Dimensions passed as (nx, ny, nz).
    {
        std::lock_guard<std::mutex> lock(fftw_planner_mutex());
        plan_fwd_ = fftw_plan_dft_3d(nx, ny, nz, buf_in_, buf_out_,
                                      FFTW_FORWARD, FFTW_ESTIMATE);
        plan_bwd_ = fftw_plan_dft_3d(nx, ny, nz, buf_in_, buf_out_,
                                      FFTW_BACKWARD, FFTW_ESTIMATE);

        if (!plan_fwd_ || !plan_bwd_) {
            destroy_unlocked();
            throw std::runtime_error("FFT3D: fftw_plan_dft_3d failed");
        }
    }
}

void FFT3D::destroy_unlocked() {
    if (plan_fwd_) { fftw_destroy_plan(plan_fwd_); plan_fwd_ = nullptr; }
    if (plan_bwd_) { fftw_destroy_plan(plan_bwd_); plan_bwd_ = nullptr; }
    if (buf_in_)   { fftw_free(buf_in_);  buf_in_  = nullptr; }
    if (buf_out_)  { fftw_free(buf_out_); buf_out_ = nullptr; }
}

void FFT3D::destroy() {
    std::lock_guard<std::mutex> lock(fftw_planner_mutex());
    destroy_unlocked();
}

FFT3D::~FFT3D() { destroy(); }

FFT3D::FFT3D(FFT3D&& other) noexcept
    : nx_(other.nx_), ny_(other.ny_), nz_(other.nz_), n_(other.n_),
      plan_fwd_(other.plan_fwd_), plan_bwd_(other.plan_bwd_),
      buf_in_(other.buf_in_), buf_out_(other.buf_out_)
{
    other.plan_fwd_ = nullptr;
    other.plan_bwd_ = nullptr;
    other.buf_in_ = nullptr;
    other.buf_out_ = nullptr;
}

FFT3D& FFT3D::operator=(FFT3D&& other) noexcept {
    if (this != &other) {
        destroy();
        nx_ = other.nx_; ny_ = other.ny_; nz_ = other.nz_; n_ = other.n_;
        plan_fwd_ = other.plan_fwd_; plan_bwd_ = other.plan_bwd_;
        buf_in_ = other.buf_in_; buf_out_ = other.buf_out_;
        other.plan_fwd_ = nullptr; other.plan_bwd_ = nullptr;
        other.buf_in_ = nullptr; other.buf_out_ = nullptr;
    }
    return *this;
}

void FFT3D::forward(const Complex* in, Complex* out) const {
    // Copy input to FFTW buffer
    std::memcpy(buf_in_, in, sizeof(fftw_complex) * n_);
    fftw_execute(plan_fwd_);
    // Copy result out (no normalization for forward)
    std::memcpy(out, buf_out_, sizeof(fftw_complex) * n_);
}

void FFT3D::backward(const Complex* in, Complex* out) const {
    // Copy input to FFTW buffer
    std::memcpy(buf_in_, in, sizeof(fftw_complex) * n_);
    fftw_execute(plan_bwd_);
    // Copy result and apply 1/N normalization
    double inv_n = 1.0 / static_cast<double>(n_);
    for (int i = 0; i < n_; ++i) {
        out[i] = Complex(buf_out_[i][0] * inv_n, buf_out_[i][1] * inv_n);
    }
}

} // namespace materialdft
