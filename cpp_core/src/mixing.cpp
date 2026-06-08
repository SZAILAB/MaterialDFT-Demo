#include "mixing.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace materialdft {
namespace {

std::vector<double> linear_update_from_residual(
    const std::vector<double>& rho_in,
    const std::vector<double>& residual,
    double beta
) {
    std::vector<double> out(rho_in.size(), 0.0);
    for (std::size_t i = 0; i < rho_in.size(); ++i) {
        out[i] = rho_in[i] + beta * residual[i];
    }
    return out;
}

bool solve_dense_linear_system(
    std::vector<double> a,
    std::vector<double> b,
    int n,
    std::vector<double>* x
) {
    constexpr double PIVOT_EPS = 1e-20;
    for (int k = 0; k < n; ++k) {
        int pivot = k;
        double pivot_abs = std::abs(a[static_cast<std::size_t>(k * n + k)]);
        for (int i = k + 1; i < n; ++i) {
            const double cand = std::abs(a[static_cast<std::size_t>(i * n + k)]);
            if (cand > pivot_abs) {
                pivot_abs = cand;
                pivot = i;
            }
        }
        if (pivot_abs < PIVOT_EPS) {
            return false;
        }

        if (pivot != k) {
            for (int j = k; j < n; ++j) {
                std::swap(a[static_cast<std::size_t>(k * n + j)], a[static_cast<std::size_t>(pivot * n + j)]);
            }
            std::swap(b[static_cast<std::size_t>(k)], b[static_cast<std::size_t>(pivot)]);
        }

        const double akk = a[static_cast<std::size_t>(k * n + k)];
        for (int i = k + 1; i < n; ++i) {
            const double factor = a[static_cast<std::size_t>(i * n + k)] / akk;
            a[static_cast<std::size_t>(i * n + k)] = 0.0;
            for (int j = k + 1; j < n; ++j) {
                a[static_cast<std::size_t>(i * n + j)] -= factor * a[static_cast<std::size_t>(k * n + j)];
            }
            b[static_cast<std::size_t>(i)] -= factor * b[static_cast<std::size_t>(k)];
        }
    }

    x->assign(static_cast<std::size_t>(n), 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double rhs = b[static_cast<std::size_t>(i)];
        for (int j = i + 1; j < n; ++j) {
            rhs -= a[static_cast<std::size_t>(i * n + j)] * (*x)[static_cast<std::size_t>(j)];
        }
        const double aii = a[static_cast<std::size_t>(i * n + i)];
        if (std::abs(aii) < PIVOT_EPS) {
            return false;
        }
        (*x)[static_cast<std::size_t>(i)] = rhs / aii;
    }
    return true;
}

bool vector_is_finite(const std::vector<double>& values) {
    return std::all_of(values.begin(), values.end(), [](double value) {
        return std::isfinite(value);
    });
}

void validate_metric_weights(
    const std::vector<double>& metric_weights,
    std::size_t expected_size
) {
    if (metric_weights.empty()) {
        return;
    }
    if (metric_weights.size() != expected_size) {
        throw std::invalid_argument("history_mix_step: metric size mismatch");
    }
    for (double value : metric_weights) {
        if (!std::isfinite(value) || value < 0.0) {
            throw std::invalid_argument(
                "history_mix_step: metric entries must be finite and non-negative");
        }
    }
}

double metric_at(const std::vector<double>& metric_weights, std::size_t i) {
    return metric_weights.empty() ? 1.0 : metric_weights[i];
}

void validate_history_mixer_parameters(double beta, int memory, double regularization, const char* where) {
    if (!(beta > 0.0 && beta <= 1.0)) {
        throw std::invalid_argument(std::string(where) + ": beta must be in (0, 1]");
    }
    if (memory <= 0) {
        throw std::invalid_argument(std::string(where) + ": memory must be positive");
    }
    if (regularization < 0.0) {
        throw std::invalid_argument(std::string(where) + ": regularization must be non-negative");
    }
}

std::vector<double> history_mix_step(
    const std::vector<double>& rho_in,
    const std::vector<double>& residual,
    const std::vector<double>& metric_weights,
    double beta,
    int memory,
    double regularization,
    bool include_beta_dr,
    std::deque<std::pair<std::vector<double>, std::vector<double>>>* history,
    bool* used_history
) {
    if (rho_in.size() != residual.size()) {
        throw std::invalid_argument("history_mix_step: rho/residual sizes must match");
    }
    if (!vector_is_finite(rho_in) || !vector_is_finite(residual)) {
        throw std::invalid_argument("history_mix_step: rho/residual entries must be finite");
    }
    validate_metric_weights(metric_weights, rho_in.size());
    *used_history = false;
    const auto linear_next = linear_update_from_residual(rho_in, residual, beta);

    if (!history->empty() && history->back().first.size() != rho_in.size()) {
        history->clear();
    }
    history->push_back({rho_in, residual});
    const std::size_t max_hist = static_cast<std::size_t>(memory + 1);
    while (history->size() > max_hist) {
        history->pop_front();
    }

    const int m = static_cast<int>(history->size()) - 1;
    if (m <= 0) {
        return linear_next;
    }

    const std::size_t n = rho_in.size();
    std::vector<std::vector<double>> dx(static_cast<std::size_t>(m), std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> dr(static_cast<std::size_t>(m), std::vector<double>(n, 0.0));
    for (int j = 0; j < m; ++j) {
        const auto& x0 = (*history)[static_cast<std::size_t>(j)].first;
        const auto& x1 = (*history)[static_cast<std::size_t>(j + 1)].first;
        const auto& r0 = (*history)[static_cast<std::size_t>(j)].second;
        const auto& r1 = (*history)[static_cast<std::size_t>(j + 1)].second;
        for (std::size_t i = 0; i < n; ++i) {
            dx[static_cast<std::size_t>(j)][i] = x1[i] - x0[i];
            dr[static_cast<std::size_t>(j)][i] = r1[i] - r0[i];
        }
    }

    std::vector<double> a(static_cast<std::size_t>(m * m), 0.0);
    std::vector<double> b(static_cast<std::size_t>(m), 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            double dot = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                dot += metric_at(metric_weights, k)
                    * dr[static_cast<std::size_t>(i)][k]
                    * dr[static_cast<std::size_t>(j)][k];
            }
            if (i == j) {
                dot += regularization;
            }
            a[static_cast<std::size_t>(i * m + j)] = dot;
        }
        double rhs = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            rhs += metric_at(metric_weights, k)
                * dr[static_cast<std::size_t>(i)][k]
                * residual[k];
        }
        b[static_cast<std::size_t>(i)] = rhs;
    }

    std::vector<double> gamma;
    if (!solve_dense_linear_system(a, b, m, &gamma)) {
        return linear_next;
    }

    std::vector<double> mixed = linear_next;
    for (int j = 0; j < m; ++j) {
        const double coeff = gamma[static_cast<std::size_t>(j)];
        for (std::size_t i = 0; i < n; ++i) {
            double correction = dx[static_cast<std::size_t>(j)][i];
            if (include_beta_dr) {
                correction += beta * dr[static_cast<std::size_t>(j)][i];
            }
            mixed[i] -= coeff * correction;
        }
    }
    *used_history = true;
    return mixed;
}

} // namespace

std::vector<double> linear_mix_density(
    const std::vector<double>& rho_in,
    const std::vector<double>& rho_out,
    double beta
) {
    if (rho_in.size() != rho_out.size()) {
        throw std::invalid_argument("linear_mix_density: input/output density sizes must match");
    }
    if (!(beta > 0.0 && beta <= 1.0)) {
        throw std::invalid_argument("linear_mix_density: beta must be in (0, 1]");
    }

    std::vector<double> mixed(rho_in.size(), 0.0);
    for (std::size_t i = 0; i < rho_in.size(); ++i) {
        mixed[i] = (1.0 - beta) * rho_in[i] + beta * rho_out[i];
    }
    return mixed;
}

PulayMixer::PulayMixer(double beta, int memory, double regularization)
    : beta_(beta), memory_(memory), regularization_(regularization) {
    validate_history_mixer_parameters(beta_, memory_, regularization_, "PulayMixer");
}

std::vector<double> PulayMixer::mix(
    const std::vector<double>& rho_in,
    const std::vector<double>& residual,
    const std::vector<double>& metric_weights
) {
    return history_mix_step(
        rho_in,
        residual,
        metric_weights,
        beta_,
        memory_,
        regularization_,
        true,
        &history_,
        &last_step_used_pulay_
    );
}

Broyden2Mixer::Broyden2Mixer(double beta, int memory, double regularization)
    : beta_(beta), memory_(memory), regularization_(regularization) {
    validate_history_mixer_parameters(beta_, memory_, regularization_, "Broyden2Mixer");
}

std::vector<double> Broyden2Mixer::mix(
    const std::vector<double>& rho_in,
    const std::vector<double>& residual,
    const std::vector<double>& metric_weights
) {
    return history_mix_step(
        rho_in,
        residual,
        metric_weights,
        beta_,
        memory_,
        regularization_,
        true,
        &history_,
        &last_step_used_broyden2_
    );
}

AndersonMixer::AndersonMixer(double beta, int memory, double regularization)
    : pulay_(beta, memory, regularization) {}

std::vector<double> AndersonMixer::mix(
    const std::vector<double>& rho_in,
    const std::vector<double>& residual,
    const std::vector<double>& metric_weights
) {
    return pulay_.mix(rho_in, residual, metric_weights);
}

} // namespace materialdft
