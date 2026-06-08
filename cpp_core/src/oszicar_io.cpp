#include "oszicar_io.h"

#include "types.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <ios>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace materialdft {
namespace {

std::string repeat(char ch, int count) {
  return std::string(static_cast<std::size_t>(std::max(count, 0)), ch);
}

std::string format_fortran_fixed(double value, int width, int precision) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(precision) << value;
  std::string text = out.str();
  if (static_cast<int>(text.size()) >= width) {
    return text;
  }
  return repeat(' ', width - static_cast<int>(text.size())) + text;
}

std::string format_fortran_exponential(double value, int width, int precision) {
  if (!std::isfinite(value)) {
    return format_fortran_fixed(value, width, precision);
  }

  auto assemble = [&](double mantissa, int exponent) {
    const bool negative = std::signbit(mantissa);
    if (negative) {
      mantissa = -mantissa;
    }

    std::ostringstream mantissa_stream;
    mantissa_stream << std::fixed << std::setprecision(precision) << mantissa;
    std::string mantissa_text = mantissa_stream.str();
    std::size_t dot = mantissa_text.find('.');
    if (dot == std::string::npos) {
      mantissa_text += '.';
      mantissa_text.append(static_cast<std::size_t>(precision), '0');
      dot = mantissa_text.find('.');
    }
    if (dot != 1) {
      mantissa_text = "0" + mantissa_text.substr(dot);
    }

    std::ostringstream exponent_stream;
    exponent_stream << (exponent >= 0 ? '+' : '-') << std::setw(2) << std::setfill('0') << std::abs(exponent);

    std::string text;
    text.reserve(static_cast<std::size_t>(precision + 8));
    text.push_back(negative ? '-' : ' ');
    text += mantissa_text;
    text.push_back('E');
    text += exponent_stream.str();
    if (static_cast<int>(text.size()) > width && text.size() >= 3 && text[1] == '0' && text[2] == '.') {
      text.erase(1, 1);
    }
    return text;
  };

  std::string text;
  if (value == 0.0) {
    text = assemble(0.0, 0);
  } else {
    const double abs_value = std::abs(value);
    int exponent = static_cast<int>(std::floor(std::log10(abs_value))) + 1;
    double mantissa = value / std::pow(10.0, exponent);
    const double scale = std::pow(10.0, precision);
    mantissa = std::round(mantissa * scale) / scale;
    if (std::abs(mantissa) >= 1.0) {
      mantissa /= 10.0;
      ++exponent;
    }
    text = assemble(mantissa, exponent);
  }

  if (static_cast<int>(text.size()) >= width) {
    return text;
  }
  return repeat(' ', width - static_cast<int>(text.size())) + text;
}

std::string format_fortran_exponential_compact_positive(double value, int width, int precision) {
  if (std::signbit(value)) {
    return format_fortran_exponential(value, width, precision);
  }

  std::string text = format_fortran_exponential(value, width + 1, precision);
  if (!text.empty() && text.front() == ' ') {
    text.erase(0, 1);
  }
  return text;
}

double signed_delta_from_history(const std::vector<double>& values, std::size_t index, double fallback) {
  if (index < values.size() && std::isfinite(values[index])) {
    const double current = values[index];
    if (index == 0) {
      return current;
    }
    if (std::isfinite(values[index - 1])) {
      return current - values[index - 1];
    }
  }
  return fallback;
}

}  // namespace

std::optional<std::filesystem::path> resolve_oszicar_path_from_env() {
  const char* path_env = std::getenv("MaterialDFT_OSZICAR_PATH");
  if (path_env == nullptr || path_env[0] == '\0') {
    return std::nullopt;
  }
  return std::filesystem::path(path_env);
}

void write_oszicar_header(std::ostream& out) {
  out << "       N       E                     dE             d eps       ncg     rms          rms(c)\n";
}

void append_oszicar_iteration(
    std::ostream& out,
    int electronic_step,
    double total_energy_ev,
    double energy_change_ev,
    double eval_change_ev,
    int ncg,
    double rms,
    bool has_density_rms,
    double density_rms) {
  out << "DAV: "
      << std::setw(3) << electronic_step
      << "   " << format_fortran_exponential(total_energy_ev, 20, 12)
      << "   " << format_fortran_exponential(energy_change_ev, 12, 5)
      << "   " << format_fortran_exponential(eval_change_ev, 12, 5)
      << std::setw(6) << ncg
      << "  " << format_fortran_exponential(rms, 10, 3);
  if (has_density_rms) {
    out << "   " << format_fortran_exponential(density_rms, 10, 3);
  }
  out << '\n';
}

void append_oszicar_summary(
    std::ostream& out,
    double free_energy_ev,
    double zero_temp_energy_ev,
    double energy_change_ev) {
  out << std::setw(4) << 1
      << " F= " << format_fortran_exponential_compact_positive(free_energy_ev, 14, 8)
      << " E0= " << format_fortran_exponential_compact_positive(zero_temp_energy_ev, 14, 8)
      << "  d E =" << format_fortran_exponential_compact_positive(energy_change_ev, 12, 6)
      << '\n';
}

void maybe_initialize_incremental_oszicar() {
  const auto path_opt = resolve_oszicar_path_from_env();
  if (!path_opt.has_value()) {
    return;
  }
  const std::filesystem::path output_path = *path_opt;
  const std::filesystem::path parent_dir = output_path.parent_path();
  if (!parent_dir.empty()) {
    std::filesystem::create_directories(parent_dir);
  }
  std::ofstream out(output_path, std::ios::out | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("failed to open OSZICAR for incremental writing");
  }
  write_oszicar_header(out);
  out.flush();
}

void maybe_append_incremental_oszicar_iteration(
    int electronic_step,
    double total_energy_ev,
    double energy_change_ev,
    double eval_change_ev,
    int ncg,
    double rms,
    bool has_density_rms,
    double density_rms) {
  const auto path_opt = resolve_oszicar_path_from_env();
  if (!path_opt.has_value()) {
    return;
  }
  std::ofstream out(*path_opt, std::ios::out | std::ios::app);
  if (!out) {
    throw std::runtime_error("failed to open OSZICAR for incremental append");
  }
  append_oszicar_iteration(
      out,
      electronic_step,
      total_energy_ev,
      energy_change_ev,
      eval_change_ev,
      ncg,
      rms,
      has_density_rms,
      density_rms);
  out.flush();
}

void write_oszicar_from_histories(
    const std::filesystem::path& output_path,
    const std::vector<double>& free_energy_history_ha,
    const std::vector<double>& e_band_raw_history_ha,
    const std::vector<double>& eval_change_history_ha,
    const std::vector<double>& residual_history_inf,
    const std::vector<double>& wave_rms_history_ha,
    const std::vector<int>& has_density_rms_history,
    const std::vector<double>& density_rms_history,
    const std::vector<int>& ncg_history,
    int iterations,
    double final_free_energy_ha,
    double final_zero_temp_energy_ha,
    double final_summary_delta_ha) {
  const std::filesystem::path parent_dir = output_path.parent_path();
  if (!parent_dir.empty()) {
    std::filesystem::create_directories(parent_dir);
  }

  std::ofstream out(output_path, std::ios::out | std::ios::trunc);
  if (!out) {
    throw std::runtime_error("failed to open OSZICAR for writing");
  }
  write_oszicar_header(out);

  const std::size_t n_steps = std::max(
      free_energy_history_ha.size(),
      static_cast<std::size_t>(std::max(0, iterations)));
  for (std::size_t i = 0; i < n_steps; ++i) {
    const double free_ha =
        (i < free_energy_history_ha.size() && std::isfinite(free_energy_history_ha[i]))
            ? free_energy_history_ha[i]
            : final_free_energy_ha;
    const double energy_change_ha = signed_delta_from_history(free_energy_history_ha, i, 0.0);
    const double eval_change_ha =
        (i < eval_change_history_ha.size() && std::isfinite(eval_change_history_ha[i]))
            ? eval_change_history_ha[i]
            : signed_delta_from_history(e_band_raw_history_ha, i, energy_change_ha);
    const double rms =
        (i < wave_rms_history_ha.size() && std::isfinite(wave_rms_history_ha[i]))
            ? wave_rms_history_ha[i] * HA_TO_EV
            : ((i < residual_history_inf.size() && std::isfinite(residual_history_inf[i]))
                ? residual_history_inf[i]
                : 0.0);
    const bool has_density_rms =
        i < has_density_rms_history.size() && has_density_rms_history[i] != 0;
    const double density_rms =
        (i < density_rms_history.size() && std::isfinite(density_rms_history[i]))
            ? density_rms_history[i]
            : 0.0;
    const int ncg = (i < ncg_history.size()) ? ncg_history[i] : 0;
    append_oszicar_iteration(
        out,
        static_cast<int>(i + 1),
        free_ha * HA_TO_EV,
        energy_change_ha * HA_TO_EV,
        eval_change_ha * HA_TO_EV,
        ncg,
        rms,
        has_density_rms,
        density_rms);
  }

  if (n_steps > 0) {
    const double summary_delta_ha = std::isfinite(final_summary_delta_ha)
        ? final_summary_delta_ha
        : signed_delta_from_history(free_energy_history_ha, n_steps - 1, 0.0);
    append_oszicar_summary(
        out,
        final_free_energy_ha * HA_TO_EV,
        final_zero_temp_energy_ha * HA_TO_EV,
        summary_delta_ha * HA_TO_EV);
  }
  out.flush();
}

}  // namespace materialdft
