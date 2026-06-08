#include "pseudo_upf.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace materialdft {
namespace {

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

std::string read_file_to_string(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("parse_upf_minimal: failed to open UPF file: " + path);
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

std::string extract_header_block(const std::string& text) {
    const std::size_t header_pos = text.find("<PP_HEADER");
    if (header_pos == std::string::npos) {
        throw std::runtime_error("parse_upf_minimal: missing <PP_HEADER> tag");
    }
    const std::size_t header_end = text.find('>', header_pos);
    if (header_end == std::string::npos) {
        throw std::runtime_error("parse_upf_minimal: malformed <PP_HEADER> tag");
    }
    return text.substr(header_pos, header_end - header_pos + 1);
}

std::string extract_attribute(const std::string& header, const std::string& name) {
    const std::string needle = name + "=\"";
    const std::size_t pos = header.find(needle);
    if (pos == std::string::npos) {
        throw std::runtime_error("parse_upf_minimal: missing PP_HEADER attribute: " + name);
    }
    const std::size_t start = pos + needle.size();
    const std::size_t end = header.find('"', start);
    if (end == std::string::npos) {
        throw std::runtime_error("parse_upf_minimal: malformed PP_HEADER attribute: " + name);
    }
    return trim_copy(header.substr(start, end - start));
}

std::string extract_tag_block(const std::string& text, const std::string& open_tag_prefix, const std::string& close_tag) {
    const std::size_t open_pos = text.find(open_tag_prefix);
    if (open_pos == std::string::npos) {
        throw std::runtime_error("parse_upf_minimal: missing tag: " + open_tag_prefix);
    }
    const std::size_t body_start = text.find('>', open_pos);
    if (body_start == std::string::npos) {
        throw std::runtime_error("parse_upf_minimal: malformed tag start: " + open_tag_prefix);
    }
    const std::size_t close_pos = text.find(close_tag, body_start + 1);
    if (close_pos == std::string::npos) {
        throw std::runtime_error("parse_upf_minimal: missing closing tag: " + close_tag);
    }
    return text.substr(body_start + 1, close_pos - body_start - 1);
}

std::vector<double> parse_real_array(const std::string& block, const std::string& name) {
    std::vector<double> out;
    std::istringstream iss(block);
    double value = 0.0;
    while (iss >> value) {
        out.push_back(value);
    }
    if (out.empty()) {
        throw std::runtime_error("parse_upf_minimal: parsed empty numeric array for " + name);
    }
    return out;
}

struct BetaTagBlock {
    std::string header;
    std::string body;
};

std::vector<BetaTagBlock> extract_beta_blocks(const std::string& nonlocal_block) {
    std::vector<BetaTagBlock> blocks;
    std::size_t search_pos = 0;
    while (true) {
        const std::size_t open_pos = nonlocal_block.find("<PP_BETA.", search_pos);
        if (open_pos == std::string::npos) {
            break;
        }
        const std::size_t header_end = nonlocal_block.find('>', open_pos);
        if (header_end == std::string::npos) {
            throw std::runtime_error("parse_upf_minimal: malformed PP_BETA start tag");
        }
        const std::size_t close_pos = nonlocal_block.find("</PP_BETA.", header_end + 1);
        if (close_pos == std::string::npos) {
            throw std::runtime_error("parse_upf_minimal: missing PP_BETA closing tag");
        }
        const std::size_t close_end = nonlocal_block.find('>', close_pos);
        if (close_end == std::string::npos) {
            throw std::runtime_error("parse_upf_minimal: malformed PP_BETA closing tag");
        }
        blocks.push_back(BetaTagBlock{
            nonlocal_block.substr(open_pos, header_end - open_pos + 1),
            nonlocal_block.substr(header_end + 1, close_pos - header_end - 1),
        });
        search_pos = close_end + 1;
    }
    return blocks;
}

std::vector<std::vector<double>> reshape_square_matrix(
    const std::vector<double>& values,
    int n,
    const std::string& name
) {
    if (n <= 0) {
        throw std::runtime_error("parse_upf_minimal: invalid matrix size for " + name);
    }
    const std::size_t expected = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    if (values.size() != expected) {
        throw std::runtime_error(
            "parse_upf_minimal: " + name + " size mismatch; expected " +
            std::to_string(expected) + ", parsed " + std::to_string(values.size()));
    }

    std::vector<std::vector<double>> matrix(
        static_cast<std::size_t>(n),
        std::vector<double>(static_cast<std::size_t>(n), 0.0)
    );
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                values[static_cast<std::size_t>(i * n + j)];
        }
    }
    return matrix;
}

} // namespace

UpfPseudoData parse_upf_minimal(const std::string& upf_path) {
    const std::string text = read_file_to_string(upf_path);
    const std::string header = extract_header_block(text);

    UpfPseudoData data;
    data.element = extract_attribute(header, "element");
    data.z_valence = std::stod(extract_attribute(header, "z_valence"));
    data.mesh_size = std::stoi(extract_attribute(header, "mesh_size"));
    const int declared_nproj = std::stoi(extract_attribute(header, "number_of_proj"));

    const std::string r_block = extract_tag_block(text, "<PP_R ", "</PP_R>");
    const std::string local_block = extract_tag_block(text, "<PP_LOCAL ", "</PP_LOCAL>");
    data.radial_grid_bohr = parse_real_array(r_block, "PP_R");
    const auto local_potential_ry = parse_real_array(local_block, "PP_LOCAL");
    data.local_potential_ha = local_potential_ry;
    for (double& value : data.local_potential_ha) {
        // UPF PP_LOCAL values are in Rydberg; internal convention here is Hartree.
        value *= 0.5;
    }

    if (data.mesh_size <= 0) {
        throw std::runtime_error("parse_upf_minimal: mesh_size must be positive");
    }
    if (static_cast<int>(data.radial_grid_bohr.size()) != data.mesh_size) {
        throw std::runtime_error(
            "parse_upf_minimal: PP_R size mismatch with PP_HEADER mesh_size "
            "(mesh_size=" + std::to_string(data.mesh_size) +
            ", parsed=" + std::to_string(data.radial_grid_bohr.size()) + ")");
    }
    if (static_cast<int>(data.local_potential_ha.size()) != data.mesh_size) {
        throw std::runtime_error(
            "parse_upf_minimal: PP_LOCAL size mismatch with PP_HEADER mesh_size "
            "(mesh_size=" + std::to_string(data.mesh_size) +
            ", parsed=" + std::to_string(data.local_potential_ha.size()) + ")");
    }

    for (std::size_t i = 1; i < data.radial_grid_bohr.size(); ++i) {
        if (!(data.radial_grid_bohr[i] >= data.radial_grid_bohr[i - 1])) {
            throw std::runtime_error("parse_upf_minimal: radial grid must be non-decreasing");
        }
    }

    const std::string nonlocal_block = extract_tag_block(text, "<PP_NONLOCAL", "</PP_NONLOCAL>");
    const auto beta_blocks = extract_beta_blocks(nonlocal_block);
    data.n_projectors = static_cast<int>(beta_blocks.size());
    if (declared_nproj != data.n_projectors) {
        throw std::runtime_error(
            "parse_upf_minimal: PP_HEADER number_of_proj mismatch with PP_BETA count "
            "(declared=" + std::to_string(declared_nproj) +
            ", parsed=" + std::to_string(data.n_projectors) + ")");
    }

    data.projector_l.reserve(static_cast<std::size_t>(data.n_projectors));
    data.projector_beta_r.reserve(static_cast<std::size_t>(data.n_projectors));
    for (const auto& beta_block : beta_blocks) {
        const int l = std::stoi(extract_attribute(beta_block.header, "angular_momentum"));
        auto beta_values = parse_real_array(beta_block.body, "PP_BETA");
        if (static_cast<int>(beta_values.size()) != data.mesh_size) {
            throw std::runtime_error(
                "parse_upf_minimal: PP_BETA size mismatch with PP_HEADER mesh_size "
                "(mesh_size=" + std::to_string(data.mesh_size) +
                ", parsed=" + std::to_string(beta_values.size()) + ")");
        }
        data.projector_l.push_back(l);
        data.projector_beta_r.push_back(std::move(beta_values));
    }

    const std::string dij_block = extract_tag_block(nonlocal_block, "<PP_DIJ", "</PP_DIJ>");
    const auto dij_values_ry = parse_real_array(dij_block, "PP_DIJ");
    data.dij = reshape_square_matrix(dij_values_ry, data.n_projectors, "PP_DIJ");
    for (auto& row : data.dij) {
        for (double& value : row) {
            // For SG15-style UPF NC files, PP_DIJ entries are in 1/Ry.
            // Convert to the shared operator-native units expected by the
            // nonlocal kernel before the final prefactor is applied.
            value *= 2.0;
        }
    }
    for (int i = 0; i < data.n_projectors; ++i) {
        for (int j = i + 1; j < data.n_projectors; ++j) {
            const double sym = 0.5 * (
                data.dij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                + data.dij[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]);
            data.dij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = sym;
            data.dij[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = sym;
        }
    }

    return data;
}

} // namespace materialdft
