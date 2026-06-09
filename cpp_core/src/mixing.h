#pragma once

#include <deque>
#include <utility>
#include <vector>

namespace materialdft {

std::vector<double> linear_mix_density(
    const std::vector<double>& rho_in,
    const std::vector<double>& rho_out,
    double beta
);

class PulayMixer {
public:
    PulayMixer(double beta, int memory, double regularization);

    std::vector<double> mix(
        const std::vector<double>& rho_in,
        const std::vector<double>& residual,
        const std::vector<double>& metric_weights = {}
    );

    bool last_step_used_pulay() const { return last_step_used_pulay_; }

private:
    double beta_;
    int memory_;
    double regularization_;
    bool last_step_used_pulay_ = false;
    std::deque<std::pair<std::vector<double>, std::vector<double>>> history_;
};

class Broyden2Mixer {
public:
    Broyden2Mixer(double beta, int memory, double regularization);

    std::vector<double> mix(
        const std::vector<double>& rho_in,
        const std::vector<double>& residual,
        const std::vector<double>& metric_weights = {}
    );

    bool last_step_used_broyden2() const { return last_step_used_broyden2_; }

private:
    double beta_;
    int memory_;
    double regularization_;
    bool last_step_used_broyden2_ = false;
    std::deque<std::pair<std::vector<double>, std::vector<double>>> history_;
};

class AndersonMixer {
public:
    AndersonMixer(double beta, int memory, double regularization);

    std::vector<double> mix(
        const std::vector<double>& rho_in,
        const std::vector<double>& residual,
        const std::vector<double>& metric_weights = {}
    );

    bool last_step_used_anderson() const { return pulay_.last_step_used_pulay(); }

private:
    PulayMixer pulay_;
};

} // namespace materialdft
