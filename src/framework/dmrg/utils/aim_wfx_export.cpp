/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#include "dmrg/utils/aim_wfx_export.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace maquis {
namespace aim_export {

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

const int32_t kTab35[35][3] = {
    {0, 0, 0},
    {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
    {2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {1, 1, 0}, {1, 0, 1}, {0, 1, 1},
    {3, 0, 0}, {0, 3, 0}, {0, 0, 3},
    {2, 1, 0}, {2, 0, 1}, {0, 2, 1},
    {1, 2, 0}, {1, 0, 2}, {0, 1, 2},
    {1, 1, 1},
    {4, 0, 0}, {0, 4, 0}, {0, 0, 4},
    {3, 1, 0}, {3, 0, 1}, {1, 3, 0}, {0, 3, 1}, {1, 0, 3}, {0, 1, 3},
    {2, 2, 0}, {2, 0, 2}, {0, 2, 2},
    {2, 1, 1}, {1, 2, 1}, {1, 1, 2}
};

double double_factorial_odd(int32_t k) {
  double v = 1.0;
  for (int32_t m = k; m >= 3; m -= 2) {
    v *= static_cast<double>(m);
  }
  return v;
}

const char* const element_symbols[118] = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg",
    "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr",
    "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf",
    "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs",
    "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"
};

void emit_int_list(
    std::ostringstream& os, const char* tag, const std::vector<int32_t>& vals,
    int32_t shift = 0, int per_line = 10
) {
  os << "<" << tag << ">\n";
  const std::size_t n = vals.size();
  for (std::size_t i = 0; i < n; ++i) {
    os << " " << (vals[i] + shift);
    if (i % static_cast<std::size_t>(per_line) ==
            static_cast<std::size_t>(per_line - 1) ||
        i + 1 == n) {
      os << "\n";
    }
  }
  os << "</" << tag << ">\n";
}

void emit_real_list(
    std::ostringstream& os, const char* tag, const std::vector<double>& vals,
    int per_line = 5
) {
  os << "<" << tag << ">\n";
  os << std::scientific << std::setprecision(16);
  const std::size_t n = vals.size();
  for (std::size_t i = 0; i < n; ++i) {
    os << " " << vals[i];
    if (i % static_cast<std::size_t>(per_line) ==
            static_cast<std::size_t>(per_line - 1) ||
        i + 1 == n) {
      os << "\n";
    }
  }
  os << "</" << tag << ">\n";
}

void emit_lxyz_list(
    std::ostringstream& os, const char* tag, const std::vector<int32_t>& lxyz
) {
  os << "<" << tag << ">\n";
  const std::size_t n = lxyz.size() / 3;
  for (std::size_t i = 0; i < n; ++i) {
    os << " " << lxyz[3 * i + 0] << " " << lxyz[3 * i + 1] << " "
       << lxyz[3 * i + 2] << "\n";
  }
  os << "</" << tag << ">\n";
}

void emit_mo_block(
    std::ostringstream& os, const char* tag, int32_t n_mo, int32_t n_prims,
    const std::vector<double>& coeffs
) {
  os << "<" << tag << ">\n";
  os << std::scientific << std::setprecision(16);
  for (int32_t im = 0; im < n_mo; ++im) {
    os << "<MO Number>\n " << (im + 1) << "\n</MO Number>\n";
    const std::size_t base =
        static_cast<std::size_t>(im) * static_cast<std::size_t>(n_prims);
    for (int32_t ip = 0; ip < n_prims; ++ip) {
      os << " " << coeffs[base + static_cast<std::size_t>(ip)];
      if (ip % 5 == 4 || ip + 1 == n_prims) os << "\n";
    }
  }
  os << "</" << tag << ">\n";
}

void resolve_basis_types_and_lxyz(
    int32_t n_prims, const std::vector<int32_t>& keith_in,
    const std::vector<int32_t>& lxyz_in, std::vector<int32_t>& keith_out,
    std::vector<int32_t>& lxyz_out
) {
  keith_out.resize(static_cast<std::size_t>(n_prims));
  lxyz_out.resize(static_cast<std::size_t>(n_prims) * 3);
  const bool has_lxyz =
      lxyz_in.size() == static_cast<std::size_t>(n_prims) * 3;
  for (int32_t i = 0; i < n_prims; ++i) {
    if (has_lxyz) {
      const int32_t lx = lxyz_in[3 * i + 0];
      const int32_t ly = lxyz_in[3 * i + 1];
      const int32_t lz = lxyz_in[3 * i + 2];
      lxyz_out[3 * i + 0] = lx;
      lxyz_out[3 * i + 1] = ly;
      lxyz_out[3 * i + 2] = lz;
      keith_out[i] = (i < static_cast<int32_t>(keith_in.size()) &&
                      keith_in[i] > 0)
                         ? keith_in[i]
                         : lxyz_to_keith_type(lx, ly, lz);
    } else {
      const int32_t kt = (i < static_cast<int32_t>(keith_in.size()))
                             ? keith_in[i]
                             : 1;
      keith_out[i] = kt;
      int32_t e[3] = {0, 0, 0};
      keith_type_to_lxyz(kt, e);
      lxyz_out[3 * i + 0] = e[0];
      lxyz_out[3 * i + 1] = e[1];
      lxyz_out[3 * i + 2] = e[2];
    }
  }
}

bool write_text_file(
    const std::string& path, const std::string& content, std::string* err_out
) {
  std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
  }
  std::ofstream ofs(path, std::ios::out | std::ios::trunc);
  if (!ofs) {
    if (err_out) *err_out = "Failed to open output WFX path: " + path;
    return false;
  }
  ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
  if (!ofs.good()) {
    if (err_out) *err_out = "Failed writing output WFX path: " + path;
    return false;
  }
  return true;
}

void emit_common_geometry_header(
    std::ostringstream& os, const std::string& title,
    const std::string& keywords, const AimGeometry& geom,
    int32_t n_prims, int32_t n_mo_occ, double net_charge, double n_elec,
    int32_t n_alpha, int32_t n_beta, int32_t mult, const std::string& model
) {
  os << "<Title>\n " << title << "\n</Title>\n";
  os << "<Keywords>\n " << keywords << "\n</Keywords>\n";
  os << "<Number of Nuclei>\n " << geom.n_atoms << "\n</Number of Nuclei>\n";
  os << "<Number of Primitives>\n " << n_prims
     << "\n</Number of Primitives>\n";
  if (n_mo_occ > 0) {
    os << "<Number of Occupied Molecular Orbitals>\n " << n_mo_occ
       << "\n</Number of Occupied Molecular Orbitals>\n";
  }
  os << std::scientific << std::setprecision(16);
  os << "<Net Charge>\n " << net_charge << "\n</Net Charge>\n";
  if (std::abs(n_elec - std::round(n_elec)) < 1e-6) {
    os << "<Number of Electrons>\n "
       << static_cast<int64_t>(std::llround(n_elec))
       << "\n</Number of Electrons>\n";
  } else {
    os << "<Number of Electrons>\n " << n_elec
       << "\n</Number of Electrons>\n";
  }
  if (n_alpha >= 0) {
    os << "<Number of Alpha Electrons>\n " << n_alpha
       << "\n</Number of Alpha Electrons>\n";
  }
  if (n_beta >= 0) {
    os << "<Number of Beta Electrons>\n " << n_beta
       << "\n</Number of Beta Electrons>\n";
  }
  if (mult > 0) {
    os << "<Electronic Spin Multiplicity>\n " << mult
       << "\n</Electronic Spin Multiplicity>\n";
  }
  os << "<Model>\n " << model << "\n</Model>\n";
  if (!geom.atomic_numbers.empty()) {
    // critic2 and Multiwfn require the names; a centre that is no element (a ghost) has none
    bool elements = true;
    for (int32_t a = 0; a < geom.n_atoms; ++a) {
      const auto z = std::llround(geom.atomic_numbers[a]);
      elements = elements && z >= 1 && z <= 118;
    }
    if (elements) {
      os << "<Nuclear Names>\n";
      for (int32_t a = 0; a < geom.n_atoms; ++a) {
        os << " " << element_symbols[std::llround(geom.atomic_numbers[a]) - 1]
           << (a + 1) << "\n";
      }
      os << "</Nuclear Names>\n";
    }
    os << "<Atomic Numbers>\n";
    for (int32_t a = 0; a < geom.n_atoms; ++a) {
      os << " " << static_cast<int64_t>(std::llround(geom.atomic_numbers[a]))
         << "\n";
    }
    os << "</Atomic Numbers>\n";
  }
  emit_real_list(os, "Nuclear Charges", geom.nuclear_charges, 5);
  os << "<Nuclear Cartesian Coordinates>\n";
  os << std::scientific << std::setprecision(16);
  for (int32_t a = 0; a < geom.n_atoms; ++a) {
    os << " " << geom.coords_bohr[3 * a + 0] << " "
       << geom.coords_bohr[3 * a + 1] << " "
       << geom.coords_bohr[3 * a + 2] << "\n";
  }
  os << "</Nuclear Cartesian Coordinates>\n";
}

}  // namespace

int32_t lxyz_to_keith_type(int32_t lx, int32_t ly, int32_t lz) {
  if (lx < 0 || ly < 0 || lz < 0) return -1;
  const int32_t ltot = lx + ly + lz;
  if (ltot <= 4) {
    for (int32_t t = 0; t < 35; ++t) {
      if (kTab35[t][0] == lx && kTab35[t][1] == ly && kTab35[t][2] == lz) {
        return t + 1;
      }
    }
  }
  if (ltot == 5) return 36 + (lx * (13 - lx)) / 2 + ly;
  if (ltot == 6) return 57 + (lx * (15 - lx)) / 2 + ly;
  return 1 + (ltot * (ltot + 1) * (ltot + 2)) / 6 +
         (lx * (2 * ltot + 3 - lx)) / 2 + ly;
}

bool keith_type_to_lxyz(int32_t keith_type, int32_t out_lxyz[3]) {
  if (!out_lxyz || keith_type < 1) return false;
  if (keith_type <= 35) {
    out_lxyz[0] = kTab35[keith_type - 1][0];
    out_lxyz[1] = kTab35[keith_type - 1][1];
    out_lxyz[2] = kTab35[keith_type - 1][2];
    return true;
  }
  if (keith_type <= 56) {
    int32_t rem = keith_type - 36;
    for (int32_t lx = 0; lx <= 5; ++lx) {
      const int32_t row = 6 - lx;
      if (rem < row) {
        out_lxyz[0] = lx;
        out_lxyz[1] = rem;
        out_lxyz[2] = 5 - lx - rem;
        return true;
      }
      rem -= row;
    }
  }
  if (keith_type <= 84) {
    int32_t rem = keith_type - 57;
    for (int32_t lx = 0; lx <= 6; ++lx) {
      const int32_t row = 7 - lx;
      if (rem < row) {
        out_lxyz[0] = lx;
        out_lxyz[1] = rem;
        out_lxyz[2] = 6 - lx - rem;
        return true;
      }
      rem -= row;
    }
  }
  return false;
}

double cartesian_gto_norm(double alpha, int32_t lx, int32_t ly, int32_t lz) {
  const int32_t l = lx + ly + lz;
  const double pre = std::pow(2.0 * alpha / kPi, 0.75) *
                     std::pow(4.0 * alpha, 0.5 * static_cast<double>(l));
  const double denom = std::sqrt(
      double_factorial_odd(2 * lx - 1) * double_factorial_odd(2 * ly - 1) *
      double_factorial_odd(2 * lz - 1)
  );
  return pre / denom;
}

bool write_aim_wfx_1c(
    const std::string& path, const AimGeometry& geom,
    const AimPrimitiveBasis& basis, const AimScalarWavefunction& wfn,
    std::string* err_out
) {
  if (geom.n_atoms < 1 || basis.n_prims < 1 || wfn.n_mo < 1) {
    if (err_out) *err_out = "Invalid geometry, basis, or MO count for 1c WFX";
    return false;
  }
  std::vector<int32_t> keith_t, lxyz;
  resolve_basis_types_and_lxyz(
      basis.n_prims, basis.keith_type, basis.lxyz, keith_t, lxyz
  );

  std::ostringstream os;
  emit_common_geometry_header(
      os, wfn.title, wfn.keywords, geom, basis.n_prims, wfn.n_mo,
      wfn.net_charge, wfn.n_electrons, wfn.n_alpha, wfn.n_beta,
      wfn.multiplicity, wfn.model
  );
  emit_int_list(os, "Primitive Centers", basis.center_0based, 1, 10);
  emit_int_list(os, "Primitive Types", keith_t, 0, 10);
  emit_real_list(os, "Primitive Exponents", basis.exponents, 5);
  emit_real_list(
      os, "Molecular Orbital Occupation Numbers", wfn.mo_occ, 5
  );
  if (wfn.mo_energies.size() == static_cast<std::size_t>(wfn.n_mo)) {
    emit_real_list(os, "Molecular Orbital Energies", wfn.mo_energies, 5);
  }
  if (wfn.mo_spin_types.size() == static_cast<std::size_t>(wfn.n_mo)) {
    os << "<Molecular Orbital Spin Types>\n";
    for (const auto& s : wfn.mo_spin_types) {
      os << " " << s << "\n";
    }
    os << "</Molecular Orbital Spin Types>\n";
  }
  emit_mo_block(
      os, "Molecular Orbital Primitive Coefficients", wfn.n_mo, basis.n_prims,
      wfn.mo_coeffs_re
  );
  if (!wfn.mo_coeffs_im.empty()) {
    emit_mo_block(
        os, "Molecular Orbital Primitive Coefficients Imag", wfn.n_mo,
        basis.n_prims, wfn.mo_coeffs_im
    );
  }
  os << std::scientific << std::setprecision(16);
  if (wfn.has_energy) {
    os << "<Energy = T + Vne + Vee + Vnn>\n " << wfn.energy_hartree
       << "\n</Energy = T + Vne + Vee + Vnn>\n";
  }
  if (wfn.has_virial) {
    os << "<Virial Ratio (-V/T)>\n " << wfn.virial_ratio
       << "\n</Virial Ratio (-V/T)>\n";
  }
  os << "<AIM Extended WFX Version>\n AIM-WFX-3.0  QCMaquis\n"
     << "</AIM Extended WFX Version>\n";
  emit_lxyz_list(os, "Primitive Exponents Lx Ly Lz", lxyz);

  if (wfn.ext_mo_count > 0 &&
      wfn.ext_mo_coeffs_re.size() ==
          static_cast<std::size_t>(wfn.ext_mo_count) *
              static_cast<std::size_t>(basis.n_prims)) {
    os << "<Extended MO Count>\n " << wfn.ext_mo_count
       << "\n</Extended MO Count>\n";
    emit_mo_block(
        os, "Extended MO Primitive Coefficients", wfn.ext_mo_count,
        basis.n_prims, wfn.ext_mo_coeffs_re
    );
  }
  if (!wfn.state_1rdms.empty()) {
    os << "<State Specific 1-RDMs>\n";
    os << std::scientific << std::setprecision(16);
    for (const auto& blk : wfn.state_1rdms) {
      os << "<RDM Block>\n " << blk.state_1based << " " << blk.kind << "\n";
      for (std::size_t i = 0; i < blk.matrix.size(); ++i) {
        os << " " << blk.matrix[i];
        if (i % 5 == 4 || i + 1 == blk.matrix.size()) os << "\n";
      }
      os << "</RDM Block>\n";
    }
    os << "</State Specific 1-RDMs>\n";
  }
  if (wfn.n_active > 0 && !wfn.active_2rdms.empty()) {
    os << "<Active 2-RDMs>\n " << wfn.n_active << "\n";
    for (std::size_t i = 0; i < wfn.active_mo_indices_0based.size(); ++i) {
      os << " " << (wfn.active_mo_indices_0based[i] + 1);
      if (i + 1 == wfn.active_mo_indices_0based.size()) os << "\n";
    }
    os << std::scientific << std::setprecision(16);
    for (const auto& blk : wfn.active_2rdms) {
      os << "<2RDM Block>\n " << blk.state_1based << "\n";
      for (std::size_t i = 0; i < blk.tensor.size(); ++i) {
        os << " " << blk.tensor[i];
        if (i % 5 == 4 || i + 1 == blk.tensor.size()) os << "\n";
      }
      os << "</2RDM Block>\n";
    }
    os << "</Active 2-RDMs>\n";
  }
  if (!wfn.gas_spec_text.empty()) {
    os << "<GAS Subspace Specification>\n" << wfn.gas_spec_text
       << "\n</GAS Subspace Specification>\n";
  }
  os << "<End of WFX File>\n";
  return write_text_file(path, os.str(), err_out);
}

bool write_aim_wfx_4c(
    const std::string& path, const AimGeometry& geom,
    const AimPrimitiveBasis& basis, const AimSpinor4cWavefunction& wfn,
    std::string* err_out
) {
  if (geom.n_atoms < 1 || basis.n_prims < 1 || wfn.n_spinors < 1) {
    if (err_out) *err_out = "Invalid 4c geometry, basis, or spinor count";
    return false;
  }
  std::vector<int32_t> l_keith, l_lxyz;
  resolve_basis_types_and_lxyz(
      basis.n_prims, basis.keith_type, basis.lxyz, l_keith, l_lxyz
  );

  std::ostringstream os;
  emit_common_geometry_header(
      os, wfn.title, wfn.keywords, geom, basis.n_prims, 0, wfn.net_charge,
      wfn.n_electrons, -1, -1, 0, wfn.model
  );
  emit_int_list(os, "Primitive Centers", basis.center_0based, 1, 10);
  emit_int_list(os, "Primitive Types", l_keith, 0, 10);
  emit_real_list(os, "Primitive Exponents", basis.exponents, 5);
  os << std::scientific << std::setprecision(16);
  if (wfn.has_energy) {
    os << "<Energy = T + Vne + Vee + Vnn>\n " << wfn.energy_hartree
       << "\n</Energy = T + Vne + Vee + Vnn>\n";
  }
  if (wfn.has_virial) {
    os << "<Virial Ratio (-V/T)>\n " << wfn.virial_ratio
       << "\n</Virial Ratio (-V/T)>\n";
  }
  os << "<PGA Extended WFX Version>\n PGA-WFX-2.0  QCMaquis\n"
     << "</PGA Extended WFX Version>\n";
  emit_lxyz_list(os, "Primitive Exponents Lx Ly Lz", l_lxyz);

  os << "<Relativistic 4c and X2C Spinor Blocks>\n";
  os << "<Relativistic Hamiltonian>\n " << wfn.hamiltonian
     << "\n</Relativistic Hamiltonian>\n";
  os << "<Speed of Light au>\n " << wfn.c_au << "\n</Speed of Light au>\n";
  os << "<Small Component Primitive Count>\n " << basis.small_n_prims
     << "\n</Small Component Primitive Count>\n";
  if (basis.small_n_prims > 0) {
    std::vector<int32_t> s_keith, s_lxyz;
    resolve_basis_types_and_lxyz(
        basis.small_n_prims, basis.small_keith_type, basis.small_lxyz, s_keith,
        s_lxyz
    );
    emit_int_list(
        os, "Small Component Primitive Centers", basis.small_center_0based, 1,
        10
    );
    emit_int_list(os, "Small Component Primitive Types", s_keith, 0, 10);
    emit_real_list(
        os, "Small Component Primitive Exponents", basis.small_exponents, 5
    );
    emit_lxyz_list(
        os, "Small Component Primitive Exponents Lx Ly Lz", s_lxyz
    );
  }
  const int32_t n_kp =
      (wfn.n_kramers_pairs > 0) ? wfn.n_kramers_pairs : (wfn.n_spinors / 2);
  os << "<Kramers Spinor Count>\n " << wfn.n_spinors
     << "\n</Kramers Spinor Count>\n";
  os << "<Kramers Pair Spinor Count>\n " << n_kp
     << "\n</Kramers Pair Spinor Count>\n";

  os << "<Quaternion Kramers Spinor Basis>\n";
  os << std::scientific << std::setprecision(16);
  for (int32_t s = 0; s < wfn.n_spinors; ++s) {
    const int32_t pi1 =
        (s < static_cast<int32_t>(wfn.pair_index_0based.size()))
            ? (wfn.pair_index_0based[s] + 1)
            : (s / 2 + 1);
    const int32_t kp =
        (s < static_cast<int32_t>(wfn.kramers_partner.size()))
            ? wfn.kramers_partner[s]
            : ((s % 2 == 0) ? 1 : -1);
    const double ev =
        (s < static_cast<int32_t>(wfn.spinor_energies.size()))
            ? wfn.spinor_energies[s]
            : 0.0;
    const double ov =
        (s < static_cast<int32_t>(wfn.spinor_occ.size()))
            ? wfn.spinor_occ[s]
            : 0.0;
    const int32_t sc =
        (s < static_cast<int32_t>(wfn.spinor_class.size()))
            ? wfn.spinor_class[s]
            : 0;
    os << "<Spinor Number>\n " << (s + 1) << "\n</Spinor Number>\n";
    os << " " << pi1 << " " << kp << " " << ev << " " << ov << " " << sc
       << "\n";
    os << "<Large Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
    const std::size_t lbase =
        static_cast<std::size_t>(s) * static_cast<std::size_t>(basis.n_prims) *
        4u;
    for (int32_t i = 0; i < basis.n_prims; ++i) {
      const std::size_t idx = lbase + static_cast<std::size_t>(i) * 4u;
      os << " " << wfn.large_alpha_beta_re_im[idx + 0] << " "
         << wfn.large_alpha_beta_re_im[idx + 1] << " "
         << wfn.large_alpha_beta_re_im[idx + 2] << " "
         << wfn.large_alpha_beta_re_im[idx + 3] << "\n";
    }
    os << "</Large Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
    if (basis.small_n_prims > 0 && !wfn.small_alpha_beta_re_im.empty()) {
      os << "<Small Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
      const std::size_t sbase =
          static_cast<std::size_t>(s) *
          static_cast<std::size_t>(basis.small_n_prims) * 4u;
      for (int32_t i = 0; i < basis.small_n_prims; ++i) {
        const std::size_t idx = sbase + static_cast<std::size_t>(i) * 4u;
        os << " " << wfn.small_alpha_beta_re_im[idx + 0] << " "
           << wfn.small_alpha_beta_re_im[idx + 1] << " "
           << wfn.small_alpha_beta_re_im[idx + 2] << " "
           << wfn.small_alpha_beta_re_im[idx + 3] << "\n";
      }
      os << "</Small Spinor AlphaRe AlphaIm BetaRe BetaIm>\n";
    }
  }
  os << "</Quaternion Kramers Spinor Basis>\n";

  if (!wfn.gas_spec_text.empty()) {
    os << "<GAS Subspace Specification>\n" << wfn.gas_spec_text
       << "\n</GAS Subspace Specification>\n";
  }
  if (!wfn.state_ensemble_text.empty()) {
    os << "<State Ensemble Metadata>\n" << wfn.state_ensemble_text
       << "\n</State Ensemble Metadata>\n";
  }
  if (!wfn.kramers_1rdms.empty()) {
    os << "<Kramers State Specific Spinor 1-RDMs>\n";
    for (const auto& blk : wfn.kramers_1rdms) {
      os << "<KRDM Block>\n " << blk.state_1based << " " << blk.kind << " "
         << wfn.n_spinors << "\n";
      emit_real_list(os, "Real Part", blk.re, 5);
      emit_real_list(os, "Imag Part", blk.im, 5);
      os << "</KRDM Block>\n";
    }
    os << "</Kramers State Specific Spinor 1-RDMs>\n";
  }
  if (wfn.n_active > 0 && !wfn.kramers_active_2rdms.empty()) {
    const int32_t n_roots =
        (wfn.n_roots > 0)
            ? wfn.n_roots
            : static_cast<int32_t>(wfn.kramers_active_2rdms.size());
    os << "<Kramers State Specific Active 2-RDMs>\n " << n_roots << " "
       << wfn.n_active << " " << wfn.n_spinors << "\n";
    emit_int_list(
        os, "Active Spinor Map", wfn.active_spinor_map_0based, 1, 10
    );
    for (const auto& blk : wfn.kramers_active_2rdms) {
      os << "<K2RDM Block>\n " << blk.state_1based << " " << blk.kind << " "
         << wfn.n_active << "\n";
      emit_real_list(os, "Real Part", blk.re, 5);
      emit_real_list(os, "Imag Part", blk.im, 5);
      os << "</K2RDM Block>\n";
    }
    os << "</Kramers State Specific Active 2-RDMs>\n";
  }
  os << "</Relativistic 4c and X2C Spinor Blocks>\n";
  os << "<End of WFX File>\n";
  return write_text_file(path, os.str(), err_out);
}

bool write_aim_wfx_prebo(
    const std::string& path, const AimPreBOWavefunction& wfn,
    std::string* err_out
) {
  if (wfn.species.empty()) {
    if (err_out) *err_out = "PreBO WFX requires at least one quantum species";
    return false;
  }
  std::ostringstream os;
  if (wfn.has_electronic) {
    // Emit electronic header + basis + orbitals before <Non-BO Quantum Species>
    std::string tmp_err;
    std::vector<int32_t> keith_t, lxyz;
    resolve_basis_types_and_lxyz(
        wfn.basis.n_prims, wfn.basis.keith_type, wfn.basis.lxyz, keith_t, lxyz
    );
    emit_common_geometry_header(
        os, wfn.title, wfn.electronic_wfn.keywords, wfn.geom,
        wfn.basis.n_prims, wfn.electronic_wfn.n_mo,
        wfn.electronic_wfn.net_charge, wfn.electronic_wfn.n_electrons,
        wfn.electronic_wfn.n_alpha, wfn.electronic_wfn.n_beta,
        wfn.electronic_wfn.multiplicity, wfn.electronic_wfn.model
    );
    emit_int_list(os, "Primitive Centers", wfn.basis.center_0based, 1, 10);
    emit_int_list(os, "Primitive Types", keith_t, 0, 10);
    emit_real_list(os, "Primitive Exponents", wfn.basis.exponents, 5);
    emit_real_list(
        os, "Molecular Orbital Occupation Numbers", wfn.electronic_wfn.mo_occ,
        5
    );
    emit_mo_block(
        os, "Molecular Orbital Primitive Coefficients", wfn.electronic_wfn.n_mo,
        wfn.basis.n_prims, wfn.electronic_wfn.mo_coeffs_re
    );
    os << "<AIM Extended WFX Version>\n AIM-WFX-3.0  QCMaquis-PreBO\n"
       << "</AIM Extended WFX Version>\n";
    emit_lxyz_list(os, "Primitive Exponents Lx Ly Lz", lxyz);
  } else {
    os << "<Title>\n " << wfn.title << "\n</Title>\n";
    os << "<AIM Extended WFX Version>\n AIM-WFX-3.0  QCMaquis-PreBO\n"
       << "</AIM Extended WFX Version>\n";
  }

  os << "<Non-BO Quantum Species>\n";
  os << "<Number of Quantum Species>\n " << wfn.species.size()
     << "\n</Number of Quantum Species>\n";
  os << "<Coordinate Frame>\n " << wfn.coordinate_frame
     << "\n</Coordinate Frame>\n";
  os << "<RDM Normalization>\n " << wfn.rdm_norm
     << "\n</RDM Normalization>\n";

  os << std::scientific << std::setprecision(16);
  for (const auto& sp : wfn.species) {
    os << "<Quantum Species>\n";
    os << "<Species Symbol>\n " << sp.symbol << "\n</Species Symbol>\n";
    os << "<Species Mass Me>\n " << sp.mass_me << "\n</Species Mass Me>\n";
    os << "<Species Charge>\n " << sp.charge << "\n</Species Charge>\n";
    os << "<Species Spin>\n " << sp.spin << "\n</Species Spin>\n";
    os << "<Species Statistics>\n " << sp.statistics
       << "\n</Species Statistics>\n";
    os << "<Species Particle Count>\n " << sp.n_particles
       << "\n</Species Particle Count>\n";
    os << "<Species Number of Primitives>\n " << sp.n_prims
       << "\n</Species Number of Primitives>\n";
    emit_real_list(os, "Species Primitive Centers", sp.coords_bohr, 3);
    std::vector<int32_t> ptypes(static_cast<std::size_t>(sp.n_prims), 1);
    for (int32_t i = 0; i < sp.n_prims; ++i) {
      if (sp.lxyz.size() == static_cast<std::size_t>(sp.n_prims) * 3u) {
        const int32_t kt = lxyz_to_keith_type(
            sp.lxyz[3 * i + 0], sp.lxyz[3 * i + 1], sp.lxyz[3 * i + 2]
        );
        ptypes[i] = (kt > 0) ? kt : 1;
      }
    }
    emit_int_list(os, "Species Primitive Types", ptypes, 0, 10);
    emit_real_list(os, "Species Primitive Exponents", sp.exponents, 5);
    if (sp.lxyz.size() == static_cast<std::size_t>(sp.n_prims) * 3u) {
      emit_lxyz_list(
          os, "Species Primitive Exponents Lx Ly Lz", sp.lxyz
      );
    }
    if (sp.n_orb > 0) {
      os << "<Species Natural Orbitals Count>\n " << sp.n_orb
         << "\n</Species Natural Orbitals Count>\n";
      emit_real_list(os, "Species Natural Orbital Occupations", sp.occ, 5);
      emit_real_list(
          os, "Species Natural Orbital Coefficients", sp.orb_coeffs, 5
      );
    } else if (!sp.rdm1.empty() && !sp.mo_prim_coeffs.empty()) {
      // Naturalize MO-basis 1-RDM (e.g. PreBO-DMRG-SA-GASSCF) via Jacobi eigensolver
      const int32_t n_mo_sp = static_cast<int32_t>(
          sp.mo_prim_coeffs.size() / static_cast<std::size_t>(sp.n_prims)
      );
      if (n_mo_sp > 0 &&
          sp.rdm1.size() ==
              static_cast<std::size_t>(n_mo_sp) * static_cast<std::size_t>(n_mo_sp)) {
        std::vector<double> a = sp.rdm1;
        std::vector<double> v(
            static_cast<std::size_t>(n_mo_sp) * static_cast<std::size_t>(n_mo_sp),
            0.0
        );
        for (int32_t i = 0; i < n_mo_sp; ++i) {
          v[static_cast<std::size_t>(i) * n_mo_sp + i] = 1.0;
        }
        for (int sweep = 0; sweep < 40 * n_mo_sp; ++sweep) {
          int32_t p_best = 0, q_best = 0;
          double max_off = 0.0;
          for (int32_t p = 0; p < n_mo_sp; ++p) {
            for (int32_t q = p + 1; q < n_mo_sp; ++q) {
              const double apq =
                  std::abs(a[static_cast<std::size_t>(p) * n_mo_sp + q]);
              if (apq > max_off) {
                max_off = apq;
                p_best = p;
                q_best = q;
              }
            }
          }
          if (max_off < 1e-14) break;
          const double app = a[static_cast<std::size_t>(p_best) * n_mo_sp + p_best];
          const double aqq = a[static_cast<std::size_t>(q_best) * n_mo_sp + q_best];
          const double apq = a[static_cast<std::size_t>(p_best) * n_mo_sp + q_best];
          const double tau = (aqq - app) / (2.0 * apq);
          const double t =
              (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                           : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
          const double c = 1.0 / std::sqrt(1.0 + t * t);
          const double s = t * c;
          a[static_cast<std::size_t>(p_best) * n_mo_sp + p_best] = app - t * apq;
          a[static_cast<std::size_t>(q_best) * n_mo_sp + q_best] = aqq + t * apq;
          a[static_cast<std::size_t>(p_best) * n_mo_sp + q_best] = 0.0;
          a[static_cast<std::size_t>(q_best) * n_mo_sp + p_best] = 0.0;
          for (int32_t r = 0; r < n_mo_sp; ++r) {
            if (r == p_best || r == q_best) continue;
            const double arp = a[static_cast<std::size_t>(r) * n_mo_sp + p_best];
            const double arq = a[static_cast<std::size_t>(r) * n_mo_sp + q_best];
            a[static_cast<std::size_t>(r) * n_mo_sp + p_best] = c * arp - s * arq;
            a[static_cast<std::size_t>(p_best) * n_mo_sp + r] = c * arp - s * arq;
            a[static_cast<std::size_t>(r) * n_mo_sp + q_best] = s * arp + c * arq;
            a[static_cast<std::size_t>(q_best) * n_mo_sp + r] = s * arp + c * arq;
          }
          for (int32_t r = 0; r < n_mo_sp; ++r) {
            const double vrp = v[static_cast<std::size_t>(r) * n_mo_sp + p_best];
            const double vrq = v[static_cast<std::size_t>(r) * n_mo_sp + q_best];
            v[static_cast<std::size_t>(r) * n_mo_sp + p_best] = c * vrp - s * vrq;
            v[static_cast<std::size_t>(r) * n_mo_sp + q_best] = s * vrp + c * vrq;
          }
        }
        std::vector<int32_t> order(static_cast<std::size_t>(n_mo_sp));
        for (int32_t i = 0; i < n_mo_sp; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int32_t i, int32_t j) {
          return a[static_cast<std::size_t>(i) * n_mo_sp + i] >
                 a[static_cast<std::size_t>(j) * n_mo_sp + j];
        });
        std::vector<double> no_occ(static_cast<std::size_t>(n_mo_sp), 0.0);
        std::vector<double> no_coeffs(
            static_cast<std::size_t>(n_mo_sp) * static_cast<std::size_t>(sp.n_prims),
            0.0
        );
        for (int32_t k = 0; k < n_mo_sp; ++k) {
          const int32_t col = order[k];
          no_occ[k] = a[static_cast<std::size_t>(col) * n_mo_sp + col];
          for (int32_t mu = 0; mu < sp.n_prims; ++mu) {
            double acc = 0.0;
            for (int32_t m = 0; m < n_mo_sp; ++m) {
              acc += v[static_cast<std::size_t>(m) * n_mo_sp + col] *
                     sp.mo_prim_coeffs[static_cast<std::size_t>(m) * sp.n_prims + mu];
            }
            no_coeffs[static_cast<std::size_t>(k) * sp.n_prims + mu] = acc;
          }
        }
        os << "<Species Natural Orbitals Count>\n " << n_mo_sp
           << "\n</Species Natural Orbitals Count>\n";
        emit_real_list(os, "Species Natural Orbital Occupations", no_occ, 5);
        emit_real_list(os, "Species Natural Orbital Coefficients", no_coeffs, 5);
      } else {
        emit_real_list(os, "Species Primitive 1-RDM", sp.rdm1, 5);
      }
    } else if (!sp.rdm1.empty()) {
      emit_real_list(os, "Species Primitive 1-RDM", sp.rdm1, 5);
    }
    if (sp.ea_n_e_orb > 0 && sp.ea_n_sp_orb > 0) {
      const std::size_t ne2 = static_cast<std::size_t>(sp.ea_n_e_orb) *
                              static_cast<std::size_t>(sp.ea_n_e_orb);
      const std::size_t na2 = static_cast<std::size_t>(sp.ea_n_sp_orb) *
                              static_cast<std::size_t>(sp.ea_n_sp_orb);
      if (sp.ea_2rdm.size() == ne2 * na2) {
        os << "<Species Electron-Nucleus Pair 2-RDM>\n " << sp.ea_n_e_orb
           << " " << sp.ea_n_sp_orb << "\n";
        for (std::size_t k = 0; k < sp.ea_2rdm.size(); ++k) {
          os << " " << sp.ea_2rdm[k];
          if (k % 5u == 4u || k + 1u == sp.ea_2rdm.size()) os << "\n";
        }
        os << "</Species Electron-Nucleus Pair 2-RDM>\n";
      }
    }
    os << "</Quantum Species>\n";
  }
  os << "</Non-BO Quantum Species>\n";
  os << "<End of WFX File>\n";
  return write_text_file(path, os.str(), err_out);
}

void maybe_export_aim_wfx_from_env(
    const std::string& tag, int32_t n_orb, double n_elec, double energy_hartree,
    const std::string& symmetry, const std::vector<double>& rdm1_re,
    const std::vector<double>& rdm1_im, const std::vector<double>& rdm2_re,
    const std::vector<double>& rdm2_im
) {
  const char* env_dir = std::getenv("QCMAQUIS_AIM_EXPORT_DIR");
  if (!env_dir || !*env_dir || n_orb <= 0) return;

  std::filesystem::path out_dir(env_dir);
  std::string safe_tag = tag.empty() ? "qcmaquis_state" : tag;
  for (char& ch : safe_tag) {
    if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '.' ||
          ch == '_' || ch == '-')) {
      ch = '_';
    }
  }
  const std::string out_path = (out_dir / (safe_tag + ".wfx")).string();

  AimGeometry geom;
  geom.n_atoms = n_orb;
  geom.atomic_numbers.assign(static_cast<std::size_t>(n_orb), 1.0);
  geom.nuclear_charges.assign(static_cast<std::size_t>(n_orb), 1.0);
  geom.coords_bohr.assign(static_cast<std::size_t>(n_orb) * 3u, 0.0);
  for (int32_t a = 0; a < n_orb; ++a) {
    // Place well-separated centers when synthesizing standalone AO proxy
    geom.coords_bohr[3 * a + 2] = static_cast<double>(a) * 100.0;
  }

  AimPrimitiveBasis basis;
  basis.n_prims = n_orb;
  basis.center_0based.resize(static_cast<std::size_t>(n_orb));
  basis.keith_type.assign(static_cast<std::size_t>(n_orb), 1);
  basis.lxyz.assign(static_cast<std::size_t>(n_orb) * 3u, 0);
  basis.exponents.assign(static_cast<std::size_t>(n_orb), 1.0);
  for (int32_t i = 0; i < n_orb; ++i) basis.center_0based[i] = i;

  if (symmetry == "u1dg") {
    basis.small_n_prims = n_orb;
    basis.small_center_0based = basis.center_0based;
    basis.small_keith_type = basis.keith_type;
    basis.small_lxyz = basis.lxyz;
    basis.small_exponents = basis.exponents;

    AimSpinor4cWavefunction w4;
    w4.title = "QCMaquis 4c-DMRG " + safe_tag;
    w4.n_electrons = n_elec;
    w4.has_energy = true;
    w4.energy_hartree = energy_hartree;
    w4.n_spinors = n_orb;
    w4.n_kramers_pairs = std::max<int32_t>(1, n_orb / 2);
    w4.spinor_occ.assign(static_cast<std::size_t>(n_orb), 0.0);
    for (int32_t s = 0; s < n_orb; ++s) {
      w4.pair_index_0based.push_back(s / 2);
      w4.kramers_partner.push_back((s % 2 == 0) ? 1 : -1);
      w4.spinor_energies.push_back(0.0);
      w4.spinor_class.push_back(0);
      if (static_cast<std::size_t>(s) * n_orb + s < rdm1_re.size()) {
        w4.spinor_occ[s] = rdm1_re[static_cast<std::size_t>(s) * n_orb + s];
      }
    }
    const double n_s = cartesian_gto_norm(1.0, 0, 0, 0);
    w4.large_alpha_beta_re_im.assign(
        static_cast<std::size_t>(n_orb) * n_orb * 4u, 0.0
    );
    w4.small_alpha_beta_re_im.assign(
        static_cast<std::size_t>(n_orb) * n_orb * 4u, 0.0
    );
    for (int32_t s = 0; s < n_orb; ++s) {
      const std::size_t idx =
          (static_cast<std::size_t>(s) * n_orb + s) * 4u;
      w4.large_alpha_beta_re_im[idx + ((s % 2 == 0) ? 0 : 2)] = n_s;
    }
    if (!rdm1_re.empty()) {
      AimKramers1RdmBlock k1;
      k1.state_1based = 1;
      k1.kind = "CI_UNRELAXED";
      k1.re = rdm1_re;
      k1.im = rdm1_im.empty() ? std::vector<double>(rdm1_re.size(), 0.0) : rdm1_im;
      w4.kramers_1rdms.push_back(std::move(k1));
    }
    if (!rdm2_re.empty()) {
      w4.n_roots = 1;
      w4.n_active = n_orb;
      for (int32_t s = 0; s < n_orb; ++s) w4.active_spinor_map_0based.push_back(s);
      AimKramersActive2RdmBlock k2;
      k2.state_1based = 1;
      k2.kind = "CI_UNRELAXED";
      k2.re = rdm2_re;
      k2.im = rdm2_im.empty() ? std::vector<double>(rdm2_re.size(), 0.0) : rdm2_im;
      w4.kramers_active_2rdms.push_back(std::move(k2));
    }
    (void)write_aim_wfx_4c(out_path, geom, basis, w4, nullptr);
    return;
  }

  AimScalarWavefunction w1;
  w1.title = "QCMaquis " + safe_tag;
  w1.n_electrons = n_elec;
  w1.has_energy = true;
  w1.energy_hartree = energy_hartree;
  w1.n_mo = n_orb;
  w1.mo_occ.assign(static_cast<std::size_t>(n_orb), 0.0);
  w1.mo_coeffs_re.assign(static_cast<std::size_t>(n_orb) * n_orb, 0.0);
  const double n_s = cartesian_gto_norm(1.0, 0, 0, 0);
  for (int32_t i = 0; i < n_orb; ++i) {
    w1.mo_coeffs_re[static_cast<std::size_t>(i) * n_orb + i] = n_s;
    if (static_cast<std::size_t>(i) * n_orb + i < rdm1_re.size()) {
      w1.mo_occ[i] = rdm1_re[static_cast<std::size_t>(i) * n_orb + i];
    }
  }
  if (!rdm1_re.empty()) {
    w1.ext_mo_count = n_orb;
    w1.ext_mo_coeffs_re = w1.mo_coeffs_re;
    AimState1RdmBlock s1;
    s1.state_1based = 1;
    s1.kind = "CI_UNRELAXED";
    s1.matrix = rdm1_re;
    w1.state_1rdms.push_back(std::move(s1));
  }
  if (!rdm2_re.empty()) {
    w1.n_active = n_orb;
    for (int32_t i = 0; i < n_orb; ++i) w1.active_mo_indices_0based.push_back(i);
    AimActive2RdmBlock a2;
    a2.state_1based = 1;
    a2.tensor = rdm2_re;
    w1.active_2rdms.push_back(std::move(a2));
  }
  (void)write_aim_wfx_1c(out_path, geom, basis, w1, nullptr);
}

void maybe_export_prebo_aim_wfx_from_env(
    const std::string& tag, const AimPreBOWavefunction& prebo_wfn
) {
  const char* env_dir = std::getenv("QCMAQUIS_AIM_EXPORT_DIR");
  if (!env_dir || !*env_dir || prebo_wfn.species.empty()) return;
  std::filesystem::path out_dir(env_dir);
  std::string safe_tag = tag.empty() ? "qcmaquis_prebo" : tag;
  for (char& ch : safe_tag) {
    if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '.' ||
          ch == '_' || ch == '-')) {
      ch = '_';
    }
  }
  const std::string out_path = (out_dir / (safe_tag + ".wfx")).string();
  (void)write_aim_wfx_prebo(out_path, prebo_wfn, nullptr);
}

}  // namespace aim_export
}  // namespace maquis
