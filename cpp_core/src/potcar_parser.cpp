#include "potcar_parser.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <locale>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace materialdft {
namespace {

/// Compute natural cubic spline coefficients for uniform-grid data.
/// Input:  y[0..n-1] on uniform grid with spacing h.
/// Output: b, c, d vectors such that for interval i:
///   f(x_i + rem) = y[i] + rem*(b[i] + rem*(c[i] + rem*d[i]))
/// where rem = x - x_i, 0 <= rem <= h.
void compute_cubic_spline_coefficients(
    const std::vector<double>& y,
    double h,
    std::vector<double>& b_out,
    std::vector<double>& c_out,
    std::vector<double>& d_out
) {
    const int n = static_cast<int>(y.size());
    if (n < 3) {
        // Fall back to linear for very short tables
        b_out.resize(static_cast<std::size_t>(n), 0.0);
        c_out.resize(static_cast<std::size_t>(n), 0.0);
        d_out.resize(static_cast<std::size_t>(n), 0.0);
        if (n == 2) {
            b_out[0] = (y[1] - y[0]) / h;
        }
        return;
    }

    // Natural BCs: M[0] = 0, M[n-1] = 0
    std::vector<double> M(static_cast<std::size_t>(n), 0.0);
    const double h2_inv = 1.0 / (h * h);

    // Forward elimination
    std::vector<double> cp(static_cast<std::size_t>(n), 0.0);  // modified upper diagonal
    std::vector<double> dp(static_cast<std::size_t>(n), 0.0);  // modified RHS
    // i=1 (first interior point): 4*M[1] + M[2] = rhs[1]  (M[0]=0 drops out)
    {
        const double rhs = 6.0 * h2_inv * (y[0] - 2.0 * y[1] + y[2]);
        cp[1] = 1.0 / 4.0;
        dp[1] = rhs / 4.0;
    }
    for (int i = 2; i < n - 1; ++i) {
        const double rhs = 6.0 * h2_inv * (
            y[static_cast<std::size_t>(i - 1)]
            - 2.0 * y[static_cast<std::size_t>(i)]
            + y[static_cast<std::size_t>(i + 1)]);
        const double w = 4.0 - cp[static_cast<std::size_t>(i - 1)];
        cp[static_cast<std::size_t>(i)] = 1.0 / w;
        dp[static_cast<std::size_t>(i)] = (rhs - dp[static_cast<std::size_t>(i - 1)]) / w;
    }
    // Back substitution
    for (int i = n - 2; i >= 1; --i) {
        M[static_cast<std::size_t>(i)] =
            dp[static_cast<std::size_t>(i)]
            - cp[static_cast<std::size_t>(i)] * M[static_cast<std::size_t>(i + 1)];
    }

    b_out.resize(static_cast<std::size_t>(n), 0.0);
    c_out.resize(static_cast<std::size_t>(n), 0.0);
    d_out.resize(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n - 1; ++i) {
        const double Mi = M[static_cast<std::size_t>(i)];
        const double Mi1 = M[static_cast<std::size_t>(i + 1)];
        b_out[static_cast<std::size_t>(i)] =
            (y[static_cast<std::size_t>(i + 1)] - y[static_cast<std::size_t>(i)]) / h
            - h * (2.0 * Mi + Mi1) / 6.0;
        c_out[static_cast<std::size_t>(i)] = Mi / 2.0;
        d_out[static_cast<std::size_t>(i)] = (Mi1 - Mi) / (6.0 * h);
    }
}

std::string trim_copy(const std::string& s) {
    std::size_t first = 0;
    while (first < s.size() && std::isspace(static_cast<unsigned char>(s[first])) != 0) {
        ++first;
    }
    std::size_t last = s.size();
    while (last > first && std::isspace(static_cast<unsigned char>(s[last - 1])) != 0) {
        --last;
    }
    return s.substr(first, last - first);
}

std::string lower_copy(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

std::vector<double> parse_numbers_in_line(const std::string& line);

double parse_nonlocal_projector_qmax_ang_inv(
    const std::vector<std::string>& lines,
    const std::vector<std::size_t>& nonlocal_idxs
) {
    if (nonlocal_idxs.empty()) {
        return 0.0;
    }
    std::size_t cursor = nonlocal_idxs.front();
    while (cursor > 0) {
        --cursor;
        const std::string trimmed = trim_copy(lines[cursor]);
        if (trimmed.empty()) {
            continue;
        }
        const auto nums = parse_numbers_in_line(trimmed);
        if (nums.empty()) {
            break;
        }
        if (nums.size() <= 2 && nums.front() > 0.0) {
            return nums.front();
        }
        break;
    }
    return 0.0;
}

std::string read_file_to_string(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("parse_potcar: failed to open POTCAR file: " + path);
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        out.push_back(line);
    }
    return out;
}

std::vector<std::string> split_datasets(const std::string& text) {
    const std::string marker = "End of Dataset";
    std::vector<std::string> out;

    std::size_t start = 0;
    while (true) {
        const std::size_t pos = text.find(marker, start);
        if (pos == std::string::npos) {
            break;
        }
        const std::string block = text.substr(start, pos - start);
        if (!trim_copy(block).empty()) {
            out.push_back(block);
        }
        start = pos + marker.size();
    }

    const std::string tail = text.substr(start);
    if (!trim_copy(tail).empty()) {
        out.push_back(tail);
    }
    if (out.empty() && !trim_copy(text).empty()) {
        out.push_back(text);
    }
    return out;
}

std::vector<double> parse_numbers_in_line(const std::string& line) {
    // Accept tightly packed Fortran-like numeric sequences such as "1.0-2.0".
    static const std::regex number_re(
        R"([+\-]?(?:(?:\d+\.\d*)|(?:\.\d+)|(?:\d+))(?:[EeDd][+\-]?\d+)?)");

    std::string normalized = line;
    for (char& ch : normalized) {
        if (ch == 'D' || ch == 'd') {
            ch = 'E';
        }
    }

    std::vector<double> out;
    const auto begin = std::sregex_iterator(normalized.begin(), normalized.end(), number_re);
    const auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) {
        const std::string token = it->str();
        std::istringstream iss(token);
        iss.imbue(std::locale::classic());
        double value = 0.0;
        iss >> value;
        if (!iss.fail() && iss.eof()) {
            out.push_back(value);
        }
    }
    return out;
}

bool is_marker_line(const std::string& trimmed_lower, const std::vector<std::string>& markers) {
    for (const auto& marker : markers) {
        if (trimmed_lower == marker || starts_with(trimmed_lower, marker)) {
            return true;
        }
    }
    return false;
}

struct NumberReadResult {
    std::vector<double> values;
    std::size_t next_index = 0;
};

NumberReadResult read_numbers_until_markers(
    const std::vector<std::string>& lines,
    std::size_t start_index,
    const std::vector<std::string>& markers
) {
    NumberReadResult result;
    std::size_t i = start_index;
    for (; i < lines.size(); ++i) {
        const std::string trimmed_lower = lower_copy(trim_copy(lines[i]));
        if (is_marker_line(trimmed_lower, markers)) {
            break;
        }
        const auto nums = parse_numbers_in_line(lines[i]);
        result.values.insert(result.values.end(), nums.begin(), nums.end());
    }
    result.next_index = i;
    return result;
}

NumberReadResult read_n_numbers_until_markers(
    const std::vector<std::string>& lines,
    std::size_t start_index,
    std::size_t required_count,
    const std::vector<std::string>& markers,
    const std::string& context
) {
    NumberReadResult result;
    std::size_t i = start_index;
    for (; i < lines.size() && result.values.size() < required_count; ++i) {
        const std::string trimmed_lower = lower_copy(trim_copy(lines[i]));
        if (is_marker_line(trimmed_lower, markers)) {
            break;
        }
        const auto nums = parse_numbers_in_line(lines[i]);
        for (double value : nums) {
            if (result.values.size() >= required_count) {
                break;
            }
            result.values.push_back(value);
        }
    }
    result.next_index = i;
    if (result.values.size() < required_count) {
        throw std::runtime_error(
            "parse_potcar: insufficient numeric data for " + context +
            " (required=" + std::to_string(required_count) +
            ", parsed=" + std::to_string(result.values.size()) + ")");
    }
    return result;
}

bool is_scalar_bool_trailer_line(const std::string& trimmed) {
    std::istringstream iss(trimmed);
    std::string first;
    std::string second;
    std::string extra;
    if (!(iss >> first >> second)) {
        return false;
    }
    if (iss >> extra) {
        return false;
    }
    const std::string second_lower = lower_copy(second);
    return second_lower == "t" || second_lower == "f";
}

std::size_t find_line_exact(
    const std::vector<std::string>& lines,
    std::size_t start,
    const std::string& target_lower
) {
    for (std::size_t i = start; i < lines.size(); ++i) {
        if (lower_copy(trim_copy(lines[i])) == target_lower) {
            return i;
        }
    }
    return lines.size();
}

std::optional<double> extract_value_by_key(const std::string& line, const std::string& key) {
    const std::string lower_line = lower_copy(line);
    const std::string lower_key = lower_copy(key);
    const std::size_t key_pos = lower_line.find(lower_key);
    if (key_pos == std::string::npos) {
        return std::nullopt;
    }
    const std::size_t eq_pos = line.find('=', key_pos);
    if (eq_pos == std::string::npos) {
        return std::nullopt;
    }
    const auto nums = parse_numbers_in_line(line.substr(eq_pos + 1));
    if (nums.empty()) {
        return std::nullopt;
    }
    return nums.front();
}

std::string extract_title_value(const std::string& line) {
    const std::size_t eq_pos = line.find('=');
    if (eq_pos == std::string::npos || eq_pos + 1 >= line.size()) {
        return trim_copy(line);
    }
    return trim_copy(line.substr(eq_pos + 1));
}

std::string extract_element_symbol(const std::string& title_or_header) {
    std::istringstream iss(title_or_header);
    std::string token;
    while (iss >> token) {
        std::string token_upper = token;
        for (char& ch : token_upper) {
            ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        }
        if (token_upper == "PAW" || starts_with(token_upper, "PAW_")) {
            continue;
        }

        std::string symbol;
        for (char ch : token) {
            if (std::isalpha(static_cast<unsigned char>(ch)) == 0) {
                break;
            }
            symbol.push_back(ch);
        }
        if (!symbol.empty() && symbol.size() <= 3) {
            symbol[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(symbol[0])));
            for (std::size_t i = 1; i < symbol.size(); ++i) {
                symbol[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(symbol[i])));
            }
            return symbol;
        }
    }
    return {};
}

PotcarDataset parse_dataset_block(const std::string& block_text, std::size_t dataset_index) {
    const auto lines = split_lines(block_text);
    if (lines.empty()) {
        throw std::runtime_error("parse_potcar: encountered empty dataset block");
    }

    PotcarDataset dataset;
    std::size_t local_part_idx = lines.size();
    std::size_t kinetic_error_idx = lines.size();
    std::size_t paw_radial_sets_idx = lines.size();
    std::size_t augmentation_idx = lines.size();
    std::size_t occupancies_idx = lines.size();
    std::size_t core_charge_partial_idx = lines.size();
    std::size_t core_charge_idx = lines.size();
    std::size_t core_charge_pseudo_idx = lines.size();
    std::size_t atomic_rho_idx = lines.size();
    std::vector<std::size_t> pseudo_wave_idxs;
    std::vector<std::size_t> ae_wave_idxs;
    std::vector<std::size_t> nonlocal_idxs;
    bool has_enmax = false;
    bool has_zval = false;
    bool has_mass = false;

    std::string first_nonempty_line;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const std::string trimmed = trim_copy(lines[i]);
        const std::string lower_trimmed = lower_copy(trimmed);
        if (first_nonempty_line.empty() && !trimmed.empty()) {
            first_nonempty_line = trimmed;
        }

        if (starts_with(lower_trimmed, "titel")) {
            dataset.titel = extract_title_value(trimmed);
        }
        if (!has_enmax) {
            if (const auto v = extract_value_by_key(lines[i], "ENMAX")) {
                dataset.enmax_ev = *v;
                has_enmax = true;
            }
        }
        if (!has_zval) {
            if (const auto v = extract_value_by_key(lines[i], "ZVAL")) {
                dataset.zval = *v;
                has_zval = true;
            }
        }
        if (!has_mass) {
            if (const auto v = extract_value_by_key(lines[i], "POMASS")) {
                dataset.mass_amu = *v;
                has_mass = true;
            }
        }
        if (!dataset.has_eatom) {
            if (const auto v = extract_value_by_key(lines[i], "EATOM")) {
                dataset.eatom_ev = *v;
                dataset.has_eatom = true;
            }
        }
        if (!dataset.has_pscenc) {
            if (const auto v = extract_value_by_key(lines[i], "PSCENC")) {
                dataset.pscenc_ev = *v;
                dataset.has_pscenc = true;
            }
        }
        if (!dataset.has_dexc) {
            if (const auto v = extract_value_by_key(lines[i], "DEXC")) {
                dataset.dexc_ev = *v;
                dataset.has_dexc = true;
            }
        }
        if (dataset.rmax_bohr == 0.0) {
            if (const auto v = extract_value_by_key(lines[i], "RMAX")) {
                dataset.rmax_bohr = *v;
            }
        }
        if (dataset.raug == 0.0) {
            if (const auto v = extract_value_by_key(lines[i], "RAUG")) {
                dataset.raug = *v;
            }
        }
        if (dataset.rdep_bohr == 0.0) {
            if (const auto v = extract_value_by_key(lines[i], "RDEP")) {
                dataset.rdep_bohr = *v;
            }
        }
        if (dataset.rdept_bohr == 0.0) {
            if (const auto v = extract_value_by_key(lines[i], "RDEPT")) {
                dataset.rdept_bohr = *v;
            }
        }

        if (lower_trimmed == "local part" && local_part_idx == lines.size()) {
            local_part_idx = i;
        } else if (starts_with(lower_trimmed, "error from kinetic energy argument")
                   && kinetic_error_idx == lines.size()) {
            kinetic_error_idx = i;
        } else if (lower_trimmed == "paw radial sets" && paw_radial_sets_idx == lines.size()) {
            paw_radial_sets_idx = i;
        } else if (starts_with(lower_trimmed, "augmentation charges") && augmentation_idx == lines.size()) {
            augmentation_idx = i;
        } else if ((lower_trimmed == "uccopancies in atom" || lower_trimmed == "occupancies in atom")
                   && occupancies_idx == lines.size()) {
            occupancies_idx = i;
        } else if (lower_trimmed == "core charge-density (partial)"
                   && core_charge_partial_idx == lines.size()) {
            core_charge_partial_idx = i;
        } else if (lower_trimmed == "core charge-density" && core_charge_idx == lines.size()) {
            core_charge_idx = i;
        } else if (lower_trimmed == "core charge-density (pseudized)" && core_charge_pseudo_idx == lines.size()) {
            core_charge_pseudo_idx = i;
        } else if ((lower_trimmed == "atomic pseudo charge-density"
                    || starts_with(lower_trimmed, "rho(1:nr)"))
                   && atomic_rho_idx == lines.size()) {
            atomic_rho_idx = i;
        } else if (lower_trimmed == "pseudo wavefunction") {
            pseudo_wave_idxs.push_back(i);
        } else if (lower_trimmed == "ae wavefunction") {
            ae_wave_idxs.push_back(i);
        } else if (lower_trimmed == "non local part") {
            nonlocal_idxs.push_back(i);
        }
    }

    if (dataset.titel.empty()) {
        dataset.titel = first_nonempty_line;
    }
    dataset.element = extract_element_symbol(dataset.titel);
    if (dataset.element.empty()) {
        dataset.element = extract_element_symbol(first_nonempty_line);
    }
    if (dataset.element.empty()) {
        throw std::runtime_error(
            "parse_potcar: failed to infer element symbol for dataset #" +
            std::to_string(dataset_index + 1));
    }
    if (!has_enmax) {
        throw std::runtime_error("parse_potcar: missing ENMAX in dataset " + dataset.element);
    }
    if (!has_zval) {
        throw std::runtime_error("parse_potcar: missing ZVAL in dataset " + dataset.element);
    }
    if (!has_mass) {
        throw std::runtime_error("parse_potcar: missing POMASS in dataset " + dataset.element);
    }

    if (kinetic_error_idx != lines.size()) {
        std::vector<double> kinetic_values;
        int ndata = 0;
        double step_start_ev = 0.0;
        double step_factor = 0.0;
        bool has_step = false;
        const std::vector<std::string> stop_markers{
            "end of psctr-controll parameters",
            "local part",
            "gradient corrections used for xc",
            "paw radial sets",
            "end of dataset"
        };
        for (std::size_t i = kinetic_error_idx + 1; i < lines.size(); ++i) {
            const std::string trimmed = trim_copy(lines[i]);
            const std::string lower_trimmed = lower_copy(trimmed);
            if (is_marker_line(lower_trimmed, stop_markers)) {
                break;
            }
            if (lower_trimmed.find("ndata") != std::string::npos) {
                const auto nums = parse_numbers_in_line(lines[i]);
                if (!nums.empty()) {
                    const int parsed = static_cast<int>(std::lround(nums.front()));
                    if (parsed > 0) {
                        ndata = parsed;
                    }
                }
                continue;
            }
            if (lower_trimmed.find("step") != std::string::npos) {
                const std::size_t eq_pos = lines[i].find('=');
                const auto nums = parse_numbers_in_line(
                    eq_pos == std::string::npos ? lines[i] : lines[i].substr(eq_pos + 1));
                if (nums.size() >= 2) {
                    step_start_ev = nums[0];
                    step_factor = nums[1];
                    has_step = true;
                }
                continue;
            }
            const auto nums = parse_numbers_in_line(lines[i]);
            kinetic_values.insert(kinetic_values.end(), nums.begin(), nums.end());
        }
        if (ndata > 0) {
            if (static_cast<int>(kinetic_values.size()) < ndata) {
                throw std::runtime_error(
                    "parse_potcar: kinetic-error table shorter than NDATA in dataset "
                    + dataset.element);
            }
            kinetic_values.resize(static_cast<std::size_t>(ndata));
        }
        if (has_step && !kinetic_values.empty() && step_start_ev > 0.0 && step_factor > 0.0) {
            dataset.has_kinetic_error_table = true;
            dataset.kinetic_error_ndata =
                (ndata > 0) ? ndata : static_cast<int>(kinetic_values.size());
            dataset.kinetic_error_step_start_ev = step_start_ev;
            dataset.kinetic_error_step_factor = step_factor;
            dataset.kinetic_error_values_ev = std::move(kinetic_values);
        }
    }

    if (paw_radial_sets_idx != lines.size()) {
        for (std::size_t i = paw_radial_sets_idx + 1; i < lines.size(); ++i) {
            const auto nums = parse_numbers_in_line(lines[i]);
            if (nums.empty()) {
                continue;
            }
            const double n_candidate = nums.front();
            const int n_int = static_cast<int>(std::lround(n_candidate));
            if (n_int > 0 && std::abs(n_candidate - static_cast<double>(n_int)) < 1e-8) {
                dataset.radial_grid_size = n_int;
                if (nums.size() >= 2) {
                    dataset.paw_radial_sets_radius_ang = nums[1];
                    dataset.paw_radial_sets_radius_bohr =
                        dataset.paw_radial_sets_radius_ang * ANG_TO_BOHR;
                }
                break;
            }
        }
        if (dataset.radial_grid_size <= 0) {
            throw std::runtime_error(
                "parse_potcar: failed to parse radial grid size after 'PAW radial sets' in dataset "
                + dataset.element);
        }

        const std::size_t grid_idx = find_line_exact(lines, paw_radial_sets_idx + 1, "grid");
        if (grid_idx == lines.size()) {
            throw std::runtime_error(
                "parse_potcar: missing radial 'grid' section in dataset " + dataset.element);
        }
        const auto grid = read_n_numbers_until_markers(
            lines,
            grid_idx + 1,
            static_cast<std::size_t>(dataset.radial_grid_size),
            {
                "aepotential",
                "core charge-density",
                "core charge-density (pseudized)",
                "pseudo wavefunction",
                "ae wavefunction",
                "non local part",
                "end of dataset"
            },
            "radial grid"
        );
        dataset.radial_grid = std::move(grid.values);
    } else {
        throw std::runtime_error(
            "parse_potcar: missing 'PAW radial sets' section in dataset " + dataset.element);
    }

    if (local_part_idx != lines.size()) {
        std::size_t local_values_start = local_part_idx + 1;
        if (local_values_start < lines.size()) {
            const auto maybe_local_potential_qmax = parse_numbers_in_line(lines[local_values_start]);
            if (maybe_local_potential_qmax.size() == 1) {
                dataset.local_potential_qmax_ang_inv = maybe_local_potential_qmax.front();
                ++local_values_start;
            }
        }
        const auto local_vals = read_numbers_until_markers(
            lines,
            local_values_start,
            {"gradient corrections used for xc", "paw radial sets", "end of dataset"});
        dataset.local_potential = std::move(local_vals.values);
        // Pre-compute cubic spline coefficients.
        if (dataset.local_potential.size() >= 3 && dataset.local_potential_qmax_ang_inv > 0.0) {
            const double dq = dataset.local_potential_qmax_ang_inv / static_cast<double>(dataset.local_potential.size());
            compute_cubic_spline_coefficients(
                dataset.local_potential, dq,
                dataset.local_potential_spline_b,
                dataset.local_potential_spline_c,
                dataset.local_potential_spline_d);
        }
    }

    if (augmentation_idx != lines.size()) {
        const auto aug = read_numbers_until_markers(
            lines,
            augmentation_idx + 1,
            {
                // Some POTCAR files contain this original misspelling.
                "uccopancies in atom",
                "occupancies in atom",
                "grid",
                "aepotential",
                "core charge-density",
                "non local part",
                "end of dataset"
            });
        dataset.augmentation_charges = std::move(aug.values);
    }
    if (occupancies_idx != lines.size()) {
        const auto occ = read_numbers_until_markers(
            lines,
            occupancies_idx + 1,
            {
                "grid",
                "aepotential",
                "core charge-density",
                "core charge-density (pseudized)",
                "pseudo wavefunction",
                "ae wavefunction",
                "non local part",
                "end of dataset"
            });
        dataset.atomic_occupancies = std::move(occ.values);
    }

    if (atomic_rho_idx != lines.size()) {
        const auto atomic_rho = read_numbers_until_markers(
            lines,
            atomic_rho_idx + 1,
            {
                "non local part",
                "augmentation charges",
                "uccopancies in atom",
                "occupancies in atom",
                "grid",
                "pseudo wavefunction",
                "ae wavefunction",
                "core charge-density",
                "core charge-density (pseudized)",
                "paw radial sets",
                "end of dataset"
            });
        dataset.atomic_rho = std::move(atomic_rho.values);
        if (!dataset.atomic_rho.empty()
            && dataset.local_potential.size() > 0
            && dataset.atomic_rho.size() == dataset.local_potential.size() + 1) {
            std::size_t trailer_idx = atomic_rho.next_index;
            while (trailer_idx > atomic_rho_idx + 1) {
                --trailer_idx;
                const std::string trimmed = trim_copy(lines[trailer_idx]);
                if (trimmed.empty()) {
                    continue;
                }
                if (is_scalar_bool_trailer_line(trimmed)) {
                    dataset.atomic_rho.resize(dataset.local_potential.size());
                }
                break;
            }
        }
        // POTCAR stores the reciprocal atomic pseudo charge grid in 1/Angstrom,
        // while MaterialDFT works internally in 1/Bohr.
        dataset.atomic_rho_qmax = dataset.local_potential_qmax_ang_inv * BOHR_TO_ANG;
        dataset.atomic_rho_has_uniform_q_grid =
            std::isfinite(dataset.atomic_rho_qmax) && dataset.atomic_rho_qmax > 0.0
            && !dataset.atomic_rho.empty();
    }

    if (core_charge_partial_idx != lines.size()) {
        const auto core_partial = read_numbers_until_markers(
            lines,
            core_charge_partial_idx + 1,
            {
                "kinetic energy density (partial)",
                "kinetic energy density of atom",
                "atomic pseudo charge-density",
                "non local part",
                "augmentation charges",
                "uccopancies in atom",
                "occupancies in atom",
                "grid",
                "pseudo wavefunction",
                "ae wavefunction",
                "core charge-density",
                "core charge-density (pseudized)",
                "paw radial sets",
                "end of dataset"
            });
        dataset.core_charge_partial = std::move(core_partial.values);
        // POTCAR stores reciprocal tables in 1/Angstrom; MaterialDFT uses 1/Bohr.
        dataset.core_charge_partial_qmax = dataset.local_potential_qmax_ang_inv * BOHR_TO_ANG;
        dataset.core_charge_partial_has_uniform_q_grid =
            std::isfinite(dataset.core_charge_partial_qmax)
            && dataset.core_charge_partial_qmax > 0.0
            && !dataset.core_charge_partial.empty();
    }

    const std::vector<std::string> core_stop_markers{
        "core charge-density (pseudized)",
        "pseudo wavefunction",
        "ae wavefunction",
        "non local part",
        "end of dataset",
        "aepotential"
    };
    if (core_charge_idx != lines.size()) {
        if (dataset.radial_grid_size > 0) {
            const auto core = read_n_numbers_until_markers(
                lines,
                core_charge_idx + 1,
                static_cast<std::size_t>(dataset.radial_grid_size),
                core_stop_markers,
                "core charge-density");
            dataset.core_charge = std::move(core.values);
        } else {
            const auto core = read_numbers_until_markers(lines, core_charge_idx + 1, core_stop_markers);
            dataset.core_charge = std::move(core.values);
        }
    }

    if (core_charge_pseudo_idx != lines.size()) {
        if (dataset.radial_grid_size > 0) {
            const auto core = read_n_numbers_until_markers(
                lines,
                core_charge_pseudo_idx + 1,
                static_cast<std::size_t>(dataset.radial_grid_size),
                {
                    "pseudo wavefunction",
                    "ae wavefunction",
                    "non local part",
                    "end of dataset"
                },
                "core charge-density (pseudized)");
            dataset.core_charge_pseudized = std::move(core.values);
        } else {
            const auto core = read_numbers_until_markers(
                lines,
                core_charge_pseudo_idx + 1,
                {
                    "pseudo wavefunction",
                    "ae wavefunction",
                    "non local part",
                    "end of dataset"
                });
            dataset.core_charge_pseudized = std::move(core.values);
        }
    }

    if (dataset.radial_grid_size > 0) {
        for (std::size_t idx : pseudo_wave_idxs) {
            const auto wave = read_n_numbers_until_markers(
                lines,
                idx + 1,
                static_cast<std::size_t>(dataset.radial_grid_size),
                {
                    "ae wavefunction",
                    "pseudo wavefunction",
                    "non local part",
                    "end of dataset"
                },
                "pseudo wavefunction");
            dataset.pseudo_partial_waves.push_back(std::move(wave.values));
        }
        for (std::size_t idx : ae_wave_idxs) {
            const auto wave = read_n_numbers_until_markers(
                lines,
                idx + 1,
                static_cast<std::size_t>(dataset.radial_grid_size),
                {
                    "pseudo wavefunction",
                    "ae wavefunction",
                    "non local part",
                    "end of dataset"
                },
                "ae wavefunction");
            dataset.ae_partial_waves.push_back(std::move(wave.values));
        }
    }

    dataset.nonlocal_projector_qmax_ang_inv =
        parse_nonlocal_projector_qmax_ang_inv(lines, nonlocal_idxs);

    for (std::size_t idx : nonlocal_idxs) {
        PotcarNonLocalChannel channel;

        std::size_t header_idx = idx + 1;
        bool header_parsed = false;
        for (; header_idx < lines.size(); ++header_idx) {
            const auto nums = parse_numbers_in_line(lines[header_idx]);
            if (nums.size() >= 3) {
                channel.l = static_cast<int>(std::lround(nums[0]));
                channel.n_projectors = static_cast<int>(std::lround(nums[1]));
                channel.radius = nums[2];
                header_parsed = true;
                break;
            }
            if (lower_copy(trim_copy(lines[header_idx])) == "non local part") {
                break;
            }
        }
        if (!header_parsed) {
            throw std::runtime_error(
                "parse_potcar: malformed nonlocal header in dataset " + dataset.element);
        }

        if (channel.n_projectors <= 0) {
            throw std::runtime_error(
                "parse_potcar: non-positive projector count in dataset " + dataset.element);
        }

        const std::size_t full_d0_size = static_cast<std::size_t>(channel.n_projectors)
                                        * static_cast<std::size_t>(channel.n_projectors);
        const std::size_t tri_d0_size = static_cast<std::size_t>(channel.n_projectors)
                                      * static_cast<std::size_t>(channel.n_projectors + 1) / 2;

        auto d0_read = read_numbers_until_markers(
            lines,
            header_idx + 1,
            {
                "reciprocal space part",
                "real space part",
                "non local part",
                "paw radial sets",
                "end of dataset"
            });
        if (d0_read.values.size() != tri_d0_size && d0_read.values.size() != full_d0_size) {
            throw std::runtime_error(
                "parse_potcar: failed to parse D_ij^(0) for nonlocal channel in dataset " +
                dataset.element + " (expected " + std::to_string(tri_d0_size) +
                " (triangular) or " + std::to_string(full_d0_size) + " (full), parsed " +
                std::to_string(d0_read.values.size()) + ")");
        }
        if (d0_read.values.size() < tri_d0_size) {
            throw std::runtime_error(
                "parse_potcar: internal D_ij^(0) size guard failed in dataset " + dataset.element +
                " (expected at least " + std::to_string(tri_d0_size) +
                " values, parsed " + std::to_string(d0_read.values.size()) + ")");
        }

        channel.d0_matrix.assign(
            static_cast<std::size_t>(channel.n_projectors),
            std::vector<double>(static_cast<std::size_t>(channel.n_projectors), 0.0));
        if (d0_read.values.size() == full_d0_size) {
            for (int i = 0; i < channel.n_projectors; ++i) {
                for (int j = 0; j < channel.n_projectors; ++j) {
                    channel.d0_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                        d0_read.values[static_cast<std::size_t>(i * channel.n_projectors + j)];
                }
            }
        } else {
            std::size_t c = 0;
            for (int i = 0; i < channel.n_projectors; ++i) {
                for (int j = i; j < channel.n_projectors; ++j) {
                    const double v = d0_read.values[c++];
                    channel.d0_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = v;
                    channel.d0_matrix[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = v;
                }
            }
        }

        std::size_t cursor = d0_read.next_index;
        for (int proj = 0; proj < channel.n_projectors; ++proj) {
            while (cursor < lines.size()) {
                const std::string t = lower_copy(trim_copy(lines[cursor]));
                if (t == "reciprocal space part" || t.empty()) {
                    break;
                }
                if (t == "non local part" || t == "paw radial sets" || t == "end of dataset") {
                    throw std::runtime_error(
                        "parse_potcar: incomplete projector blocks for nonlocal channel l=" +
                        std::to_string(channel.l) + " in dataset " + dataset.element +
                        " (expected " + std::to_string(channel.n_projectors) +
                        " projector blocks, parsed " +
                        std::to_string(channel.projector_real.size()) + ")");
                }
                ++cursor;
            }
            if (cursor >= lines.size()) {
                throw std::runtime_error(
                    "parse_potcar: unexpected EOF while parsing projector blocks for nonlocal channel l=" +
                    std::to_string(channel.l) + " in dataset " + dataset.element);
            }
            if (lower_copy(trim_copy(lines[cursor])) != "reciprocal space part") {
                throw std::runtime_error(
                    "parse_potcar: expected 'Reciprocal Space Part' for nonlocal channel l=" +
                    std::to_string(channel.l) + " in dataset " + dataset.element);
            }

            const auto recip = read_numbers_until_markers(
                lines,
                cursor + 1,
                {"real space part", "non local part", "paw radial sets", "end of dataset"});
            if (recip.values.empty()) {
                throw std::runtime_error(
                    "parse_potcar: empty reciprocal projector block for nonlocal channel l=" +
                    std::to_string(channel.l) + " in dataset " + dataset.element);
            }
            cursor = recip.next_index;
            if (cursor >= lines.size() || lower_copy(trim_copy(lines[cursor])) != "real space part") {
                throw std::runtime_error(
                    "parse_potcar: expected 'Real Space Part' after reciprocal projector block "
                    "for nonlocal channel l=" + std::to_string(channel.l) +
                    " in dataset " + dataset.element);
            }
            const auto real = read_numbers_until_markers(
                lines,
                cursor + 1,
                {"reciprocal space part", "non local part", "paw radial sets", "end of dataset"});
            if (real.values.empty()) {
                throw std::runtime_error(
                    "parse_potcar: empty real-space projector block for nonlocal channel l=" +
                    std::to_string(channel.l) + " in dataset " + dataset.element);
            }
            cursor = real.next_index;

            channel.projector_reciprocal.push_back(recip.values);
            channel.projector_real.push_back(real.values);
        }
        if (static_cast<int>(channel.projector_reciprocal.size()) != channel.n_projectors
            || static_cast<int>(channel.projector_real.size()) != channel.n_projectors) {
            throw std::runtime_error(
                "parse_potcar: nonlocal projector block count mismatch for channel l=" +
                std::to_string(channel.l) + " in dataset " + dataset.element +
                " (expected " + std::to_string(channel.n_projectors) +
                ", reciprocal=" + std::to_string(channel.projector_reciprocal.size()) +
                ", real=" + std::to_string(channel.projector_real.size()) + ")");
        }

        dataset.nonlocal_channels.push_back(std::move(channel));
    }

    return dataset;
}

} // namespace

std::vector<PotcarDataset> parse_potcar(const std::string& potcar_path) {
    const std::string text = read_file_to_string(potcar_path);
    const auto blocks = split_datasets(text);
    if (blocks.empty()) {
        throw std::runtime_error("parse_potcar: no dataset blocks found");
    }

    std::vector<PotcarDataset> datasets;
    datasets.reserve(blocks.size());
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        datasets.push_back(parse_dataset_block(blocks[i], i));
    }
    return datasets;
}

std::vector<int> flatten_potcar_projector_l_values(const PotcarDataset& dataset) {
    std::vector<int> projector_l;
    for (const auto& channel : dataset.nonlocal_channels) {
        if (channel.n_projectors <= 0) {
            throw std::invalid_argument(
                "flatten_potcar_projector_l_values: non-positive projector count");
        }
        if (channel.l < 0) {
            throw std::invalid_argument(
                "flatten_potcar_projector_l_values: nonlocal channel l must be non-negative");
        }
        for (int ip = 0; ip < channel.n_projectors; ++ip) {
            projector_l.push_back(channel.l);
        }
    }
    return projector_l;
}

std::vector<std::vector<double>> build_potcar_augmentation_qij_same_l(
    const PotcarDataset& dataset,
    int n_projectors
) {
    if (n_projectors <= 0) {
        throw std::invalid_argument(
            "build_potcar_augmentation_qij_same_l: n_projectors must be positive");
    }

    const auto projector_l = flatten_potcar_projector_l_values(dataset);
    if (static_cast<int>(projector_l.size()) != n_projectors) {
        throw std::invalid_argument(
            "build_potcar_augmentation_qij_same_l: projector count mismatch with nonlocal channels "
            "(flattened=" + std::to_string(projector_l.size()) + ", requested="
            + std::to_string(n_projectors) + ")");
    }

    const std::size_t full =
        static_cast<std::size_t>(n_projectors) * static_cast<std::size_t>(n_projectors);
    const std::size_t tri =
        static_cast<std::size_t>(n_projectors) * static_cast<std::size_t>(n_projectors + 1) / 2;
    const std::size_t m = dataset.augmentation_charges.size();
    if (m != full && m != tri) {
        throw std::invalid_argument(
            "build_potcar_augmentation_qij_same_l: augmentation size mismatch with projector count "
            "(size=" + std::to_string(m) + ", nproj=" + std::to_string(n_projectors) + ")");
    }

    std::vector<std::vector<double>> qij(
        static_cast<std::size_t>(n_projectors),
        std::vector<double>(static_cast<std::size_t>(n_projectors), 0.0));
    if (m == full) {
        for (int i = 0; i < n_projectors; ++i) {
            for (int j = 0; j < n_projectors; ++j) {
                qij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                    dataset.augmentation_charges[static_cast<std::size_t>(i * n_projectors + j)];
            }
        }
    } else {
        std::size_t c = 0;
        for (int i = 0; i < n_projectors; ++i) {
            for (int j = i; j < n_projectors; ++j) {
                const double v = dataset.augmentation_charges[c++];
                qij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = v;
                qij[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = v;
            }
        }
    }

    for (int i = 0; i < n_projectors; ++i) {
        for (int j = 0; j < n_projectors; ++j) {
            if (projector_l[static_cast<std::size_t>(i)] != projector_l[static_cast<std::size_t>(j)]) {
                qij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = 0.0;
            }
        }
    }
    return qij;
}

double interpolate_potcar_kinetic_error_ev(const PotcarDataset& dataset, double encut_ev) {
    if (!dataset.has_kinetic_error_table || dataset.kinetic_error_values_ev.empty()) {
        return 0.0;
    }
    if (!(encut_ev > 0.0) || !std::isfinite(encut_ev)) {
        return dataset.kinetic_error_values_ev.front();
    }
    const int ndata_header = dataset.kinetic_error_ndata;
    const int ndata = (ndata_header > 0)
        ? std::min(ndata_header, static_cast<int>(dataset.kinetic_error_values_ev.size()))
        : static_cast<int>(dataset.kinetic_error_values_ev.size());
    if (ndata <= 0) {
        return 0.0;
    }
    const double e0 = dataset.kinetic_error_step_start_ev;
    const double ratio = dataset.kinetic_error_step_factor;
    if (!(e0 > 0.0) || !std::isfinite(e0) || !(ratio > 0.0) || !std::isfinite(ratio)) {
        return dataset.kinetic_error_values_ev.front();
    }
    if (ndata == 1 || std::abs(ratio - 1.0) < 1e-14) {
        return dataset.kinetic_error_values_ev.front();
    }

    if (ndata >= 3) {
        const double log_ratio = std::log(ratio);
        if (std::isfinite(log_ratio) && std::abs(log_ratio) > 1e-14) {
            const double x = std::log(encut_ev / e0) / log_ratio;
            if (!std::isfinite(x) || x <= 0.0) {
                return dataset.kinetic_error_values_ev.front();
            }
            if (x >= static_cast<double>(ndata - 1)) {
                return dataset.kinetic_error_values_ev[static_cast<std::size_t>(ndata - 1)];
            }

            std::vector<double> table_values(
                dataset.kinetic_error_values_ev.begin(),
                dataset.kinetic_error_values_ev.begin() + ndata);
            std::vector<double> b;
            std::vector<double> c;
            std::vector<double> d;
            compute_cubic_spline_coefficients(table_values, 1.0, b, c, d);

            const int interval = std::clamp(
                static_cast<int>(std::floor(x)),
                0,
                ndata - 2);
            const double rem = x - static_cast<double>(interval);
            const std::size_t idx = static_cast<std::size_t>(interval);
            return table_values[idx] + rem * (b[idx] + rem * (c[idx] + rem * d[idx]));
        }
    }

    double e_prev = e0;
    double v_prev = dataset.kinetic_error_values_ev.front();
    if (encut_ev <= e_prev) {
        return v_prev;
    }
    for (int i = 1; i < ndata; ++i) {
        const double e_curr = e_prev * ratio;
        const double v_curr = dataset.kinetic_error_values_ev[static_cast<std::size_t>(i)];
        if (encut_ev <= e_curr || i == ndata - 1) {
            const double denom = e_curr - e_prev;
            if (std::abs(denom) < 1e-14) {
                return v_curr;
            }
            double w = (encut_ev - e_prev) / denom;
            w = std::clamp(w, 0.0, 1.0);
            return v_prev + w * (v_curr - v_prev);
        }
        e_prev = e_curr;
        v_prev = v_curr;
    }
    return dataset.kinetic_error_values_ev[static_cast<std::size_t>(ndata - 1)];
}

} // namespace materialdft
