/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#include "dmrg/utils/aim_h5_export.hpp"
#include "dmrg/utils/aim_qcmaquis_h5.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

namespace maquis {
namespace aim_export {

namespace {

void split_lxyz(
    int32_t n_prims, const std::vector<int32_t>& lxyz,
    const std::vector<int32_t>& keith, std::vector<int32_t>& lx,
    std::vector<int32_t>& ly, std::vector<int32_t>& lz
) {
  lx.resize(static_cast<std::size_t>(n_prims));
  ly.resize(static_cast<std::size_t>(n_prims));
  lz.resize(static_cast<std::size_t>(n_prims));
  const bool has_lxyz =
      lxyz.size() == static_cast<std::size_t>(n_prims) * 3u;
  for (int32_t i = 0; i < n_prims; ++i) {
    if (has_lxyz) {
      lx[i] = lxyz[3 * i + 0];
      ly[i] = lxyz[3 * i + 1];
      lz[i] = lxyz[3 * i + 2];
    } else {
      int32_t e[3] = {0, 0, 0};
      const int32_t kt = (i < static_cast<int32_t>(keith.size())) ? keith[i] : 1;
      keith_type_to_lxyz(kt, e);
      lx[i] = e[0];
      ly[i] = e[1];
      lz[i] = e[2];
    }
  }
}

struct Prepared1cInput {
  aim_qcm_1c_input c{};
  std::vector<int32_t> lx, ly, lz;
  std::vector<char> spin_buf;
  std::vector<int32_t> rdm1_states;
  std::vector<char> rdm1_kinds;
  std::vector<double> rdm1_mats;
  std::vector<int32_t> rdm2_states;
  std::vector<double> rdm2_tens;

  void build(
      const AimGeometry& geom, const AimPrimitiveBasis& basis,
      const AimScalarWavefunction& wfn
  ) {
    split_lxyz(basis.n_prims, basis.lxyz, basis.keith_type, lx, ly, lz);
    c.title = wfn.title.c_str();
    c.keywords = wfn.keywords.c_str();
    c.model = wfn.model.c_str();
    c.net_charge = wfn.net_charge;
    c.n_electrons = wfn.n_electrons;
    c.n_alpha = wfn.n_alpha;
    c.n_beta = wfn.n_beta;
    c.multiplicity = wfn.multiplicity;
    c.has_energy = wfn.has_energy ? 1 : 0;
    c.energy_hartree = wfn.energy_hartree;
    c.has_virial = wfn.has_virial ? 1 : 0;
    c.virial_ratio = wfn.virial_ratio;
    c.c_au = wfn.c_au;
    c.n_atoms = geom.n_atoms;
    c.atomic_numbers = geom.atomic_numbers.data();
    c.nuclear_charges = geom.nuclear_charges.data();
    c.coords_bohr = geom.coords_bohr.data();
    c.n_prims = basis.n_prims;
    c.prim_center_0based = basis.center_0based.data();
    c.prim_lx = lx.data();
    c.prim_ly = ly.data();
    c.prim_lz = lz.data();
    c.prim_exponents = basis.exponents.data();
    c.n_mo = wfn.n_mo;
    c.mo_occ = wfn.mo_occ.data();
    c.mo_energies =
        wfn.mo_energies.empty() ? nullptr : wfn.mo_energies.data();
    if (wfn.mo_spin_types.size() == static_cast<std::size_t>(wfn.n_mo)) {
      spin_buf.assign(static_cast<std::size_t>(wfn.n_mo) * 16u, '\0');
      for (int32_t i = 0; i < wfn.n_mo; ++i) {
        std::snprintf(
            spin_buf.data() + static_cast<std::size_t>(i) * 16u, 16u, "%s",
            wfn.mo_spin_types[i].c_str()
        );
      }
      c.mo_spin_types_16 = spin_buf.data();
    }
    c.mo_coeffs_re = wfn.mo_coeffs_re.data();
    c.mo_coeffs_im =
        wfn.mo_coeffs_im.empty() ? nullptr : wfn.mo_coeffs_im.data();
    c.ext_mo_count = wfn.ext_mo_count;
    c.ext_mo_coeffs_re =
        wfn.ext_mo_coeffs_re.empty() ? nullptr : wfn.ext_mo_coeffs_re.data();

    c.n_rdm1_blocks = static_cast<int32_t>(wfn.state_1rdms.size());
    if (c.n_rdm1_blocks > 0) {
      const std::size_t nb = wfn.state_1rdms.size();
      rdm1_states.resize(nb);
      rdm1_kinds.assign(nb * 32u, '\0');
      const std::size_t blk_len = wfn.state_1rdms[0].matrix.size();
      rdm1_mats.resize(nb * blk_len);
      for (std::size_t b = 0; b < nb; ++b) {
        rdm1_states[b] = wfn.state_1rdms[b].state_1based - 1;
        std::snprintf(
            rdm1_kinds.data() + b * 32u, 32u, "%s",
            wfn.state_1rdms[b].kind.c_str()
        );
        std::copy(
            wfn.state_1rdms[b].matrix.begin(), wfn.state_1rdms[b].matrix.end(),
            rdm1_mats.begin() + static_cast<std::ptrdiff_t>(b * blk_len)
        );
      }
      c.rdm1_state_0based = rdm1_states.data();
      c.rdm1_kinds_32 = rdm1_kinds.data();
      c.rdm1_matrices = rdm1_mats.data();
    }

    c.n_active = wfn.n_active;
    c.active_mo_0based = wfn.active_mo_indices_0based.empty()
                             ? nullptr
                             : wfn.active_mo_indices_0based.data();
    c.n_rdm2_blocks = static_cast<int32_t>(wfn.active_2rdms.size());
    if (c.n_rdm2_blocks > 0 && wfn.n_active > 0) {
      const std::size_t nb = wfn.active_2rdms.size();
      const std::size_t n4 = wfn.active_2rdms[0].tensor.size();
      rdm2_states.resize(nb);
      rdm2_tens.resize(nb * n4);
      for (std::size_t b = 0; b < nb; ++b) {
        rdm2_states[b] = wfn.active_2rdms[b].state_1based - 1;
        std::copy(
            wfn.active_2rdms[b].tensor.begin(),
            wfn.active_2rdms[b].tensor.end(),
            rdm2_tens.begin() + static_cast<std::ptrdiff_t>(b * n4)
        );
      }
      c.rdm2_state_0based = rdm2_states.data();
      c.rdm2_tensors = rdm2_tens.data();
    }
  }
};

}  // namespace

bool write_aim_h5_1c(
    const std::string& path, const AimGeometry& geom,
    const AimPrimitiveBasis& basis, const AimScalarWavefunction& wfn,
    std::string* err_out
) {
  std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
  }
  Prepared1cInput prep;
  prep.build(geom, basis, wfn);
  const int32_t rc = aim_qcmaquis_h5_write_1c(path.c_str(), &prep.c);
  if (rc != 0 && err_out) {
    *err_out = "aim_qcmaquis_h5_write_1c failed with code " + std::to_string(rc);
  }
  return rc == 0;
}

bool write_aim_h5_4c(
    const std::string& path, const AimGeometry& geom,
    const AimPrimitiveBasis& basis, const AimSpinor4cWavefunction& wfn,
    std::string* err_out
) {
  std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
  }
  std::vector<int32_t> llx, lly, llz, slx, sly, slz;
  split_lxyz(basis.n_prims, basis.lxyz, basis.keith_type, llx, lly, llz);
  if (basis.small_n_prims > 0) {
    split_lxyz(
        basis.small_n_prims, basis.small_lxyz, basis.small_keith_type, slx, sly,
        slz
    );
  }

  aim_qcm_4c_input c{};
  c.title = wfn.title.c_str();
  c.keywords = wfn.keywords.c_str();
  c.model = wfn.model.c_str();
  c.hamiltonian = wfn.hamiltonian.c_str();
  c.c_au = wfn.c_au;
  c.net_charge = wfn.net_charge;
  c.n_electrons = wfn.n_electrons;
  c.has_energy = wfn.has_energy ? 1 : 0;
  c.energy_hartree = wfn.energy_hartree;
  c.n_atoms = geom.n_atoms;
  c.atomic_numbers = geom.atomic_numbers.data();
  c.nuclear_charges = geom.nuclear_charges.data();
  c.coords_bohr = geom.coords_bohr.data();
  c.n_prim_large = basis.n_prims;
  c.large_center_0based = basis.center_0based.data();
  c.large_lx = llx.data();
  c.large_ly = lly.data();
  c.large_lz = llz.data();
  c.large_exponents = basis.exponents.data();
  c.n_prim_small = basis.small_n_prims;
  c.small_center_0based =
      basis.small_n_prims > 0 ? basis.small_center_0based.data() : nullptr;
  c.small_lx = basis.small_n_prims > 0 ? slx.data() : nullptr;
  c.small_ly = basis.small_n_prims > 0 ? sly.data() : nullptr;
  c.small_lz = basis.small_n_prims > 0 ? slz.data() : nullptr;
  c.small_exponents =
      basis.small_n_prims > 0 ? basis.small_exponents.data() : nullptr;
  c.n_spinors = wfn.n_spinors;
  c.n_kramers_pairs = wfn.n_kramers_pairs;
  c.pair_index_0based = wfn.pair_index_0based.data();
  c.kramers_partner = wfn.kramers_partner.data();
  c.spinor_energies = wfn.spinor_energies.data();
  c.spinor_occ = wfn.spinor_occ.data();
  c.spinor_class = wfn.spinor_class.data();
  c.large_ab_re_im = wfn.large_alpha_beta_re_im.data();
  c.small_ab_re_im = wfn.small_alpha_beta_re_im.empty()
                         ? nullptr
                         : wfn.small_alpha_beta_re_im.data();

  std::vector<int32_t> k1_st, k2_st;
  std::vector<char> k1_kd, k2_kd;
  std::vector<double> k1_re, k1_im, k2_re, k2_im;

  c.n_k1_blocks = static_cast<int32_t>(wfn.kramers_1rdms.size());
  if (c.n_k1_blocks > 0) {
    const std::size_t nb = wfn.kramers_1rdms.size();
    const std::size_t n2 = wfn.kramers_1rdms[0].re.size();
    k1_st.resize(nb);
    k1_kd.assign(nb * 64u, '\0');
    k1_re.resize(nb * n2);
    k1_im.resize(nb * n2);
    for (std::size_t b = 0; b < nb; ++b) {
      k1_st[b] = wfn.kramers_1rdms[b].state_1based - 1;
      std::snprintf(
          k1_kd.data() + b * 64u, 64u, "%s", wfn.kramers_1rdms[b].kind.c_str()
      );
      std::copy(
          wfn.kramers_1rdms[b].re.begin(), wfn.kramers_1rdms[b].re.end(),
          k1_re.begin() + static_cast<std::ptrdiff_t>(b * n2)
      );
      std::copy(
          wfn.kramers_1rdms[b].im.begin(), wfn.kramers_1rdms[b].im.end(),
          k1_im.begin() + static_cast<std::ptrdiff_t>(b * n2)
      );
    }
    c.k1_state_0based = k1_st.data();
    c.k1_kinds_64 = k1_kd.data();
    c.k1_re = k1_re.data();
    c.k1_im = k1_im.data();
  }

  c.n_roots = wfn.n_roots;
  c.n_active = wfn.n_active;
  c.active_spinor_0based = wfn.active_spinor_map_0based.empty()
                               ? nullptr
                               : wfn.active_spinor_map_0based.data();
  c.n_k2_blocks = static_cast<int32_t>(wfn.kramers_active_2rdms.size());
  if (c.n_k2_blocks > 0 && wfn.n_active > 0) {
    const std::size_t nb = wfn.kramers_active_2rdms.size();
    const std::size_t n4 = wfn.kramers_active_2rdms[0].re.size();
    k2_st.resize(nb);
    k2_kd.assign(nb * 64u, '\0');
    k2_re.resize(nb * n4);
    k2_im.resize(nb * n4);
    for (std::size_t b = 0; b < nb; ++b) {
      k2_st[b] = wfn.kramers_active_2rdms[b].state_1based - 1;
      std::snprintf(
          k2_kd.data() + b * 64u, 64u, "%s",
          wfn.kramers_active_2rdms[b].kind.c_str()
      );
      std::copy(
          wfn.kramers_active_2rdms[b].re.begin(),
          wfn.kramers_active_2rdms[b].re.end(),
          k2_re.begin() + static_cast<std::ptrdiff_t>(b * n4)
      );
      std::copy(
          wfn.kramers_active_2rdms[b].im.begin(),
          wfn.kramers_active_2rdms[b].im.end(),
          k2_im.begin() + static_cast<std::ptrdiff_t>(b * n4)
      );
    }
    c.k2_state_0based = k2_st.data();
    c.k2_kinds_64 = k2_kd.data();
    c.k2_re = k2_re.data();
    c.k2_im = k2_im.data();
  }

  const int32_t rc = aim_qcmaquis_h5_write_4c(path.c_str(), &c);
  if (rc != 0 && err_out) {
    *err_out = "aim_qcmaquis_h5_write_4c failed with code " + std::to_string(rc);
  }
  return rc == 0;
}

bool write_aim_h5_prebo(
    const std::string& path, const AimPreBOWavefunction& wfn,
    std::string* err_out
) {
  std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
  }
  const std::size_t nsp = wfn.species.size();
  std::vector<aim_qcm_prebo_species> c_sp(nsp);
  std::vector<std::vector<int32_t>> slx(nsp), sly(nsp), slz(nsp);
  std::vector<std::vector<double>> nat_occ(nsp), nat_coeffs(nsp);
  for (std::size_t i = 0; i < nsp; ++i) {
    const auto& s = wfn.species[i];
    slx[i].assign(static_cast<std::size_t>(s.n_prims), 0);
    sly[i].assign(static_cast<std::size_t>(s.n_prims), 0);
    slz[i].assign(static_cast<std::size_t>(s.n_prims), 0);
    if (s.lxyz.size() == static_cast<std::size_t>(s.n_prims) * 3u) {
      for (int32_t k = 0; k < s.n_prims; ++k) {
        slx[i][k] = s.lxyz[3 * k + 0];
        sly[i][k] = s.lxyz[3 * k + 1];
        slz[i][k] = s.lxyz[3 * k + 2];
      }
    }
    c_sp[i].symbol = s.symbol.c_str();
    c_sp[i].mass_me = s.mass_me;
    c_sp[i].charge = s.charge;
    c_sp[i].spin = s.spin;
    c_sp[i].statistics = s.statistics.c_str();
    c_sp[i].n_particles = s.n_particles;
    c_sp[i].n_prims = s.n_prims;
    c_sp[i].coords_bohr = s.coords_bohr.data();
    c_sp[i].lx = slx[i].data();
    c_sp[i].ly = sly[i].data();
    c_sp[i].lz = slz[i].data();
    c_sp[i].exponents = s.exponents.data();
    int32_t out_norb = s.n_orb;
    const double* out_occ = s.occ.empty() ? nullptr : s.occ.data();
    const double* out_oc = s.orb_coeffs.empty() ? nullptr : s.orb_coeffs.data();
    if (out_norb == 0 && !s.rdm1.empty() && !s.mo_prim_coeffs.empty() &&
        s.n_prims > 0) {
      const int32_t n_mo_sp = static_cast<int32_t>(
          s.mo_prim_coeffs.size() / static_cast<std::size_t>(s.n_prims)
      );
      if (n_mo_sp > 0 &&
          s.rdm1.size() ==
              static_cast<std::size_t>(n_mo_sp) * static_cast<std::size_t>(n_mo_sp)) {
        std::vector<double> a = s.rdm1;
        std::vector<double> v(
            static_cast<std::size_t>(n_mo_sp) * static_cast<std::size_t>(n_mo_sp),
            0.0
        );
        for (int32_t k = 0; k < n_mo_sp; ++k) {
          v[static_cast<std::size_t>(k) * n_mo_sp + k] = 1.0;
        }
        for (int sweep = 0; sweep < 40 * n_mo_sp; ++sweep) {
          int32_t pb = 0, qb = 0;
          double max_off = 0.0;
          for (int32_t p = 0; p < n_mo_sp; ++p) {
            for (int32_t q = p + 1; q < n_mo_sp; ++q) {
              const double apq = std::abs(a[static_cast<std::size_t>(p) * n_mo_sp + q]);
              if (apq > max_off) {
                max_off = apq;
                pb = p;
                qb = q;
              }
            }
          }
          if (max_off < 1e-14) break;
          const double app = a[static_cast<std::size_t>(pb) * n_mo_sp + pb];
          const double aqq = a[static_cast<std::size_t>(qb) * n_mo_sp + qb];
          const double apq = a[static_cast<std::size_t>(pb) * n_mo_sp + qb];
          const double tau = (aqq - app) / (2.0 * apq);
          const double t =
              (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                           : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
          const double cs = 1.0 / std::sqrt(1.0 + t * t);
          const double sn = t * cs;
          a[static_cast<std::size_t>(pb) * n_mo_sp + pb] = app - t * apq;
          a[static_cast<std::size_t>(qb) * n_mo_sp + qb] = aqq + t * apq;
          a[static_cast<std::size_t>(pb) * n_mo_sp + qb] = 0.0;
          a[static_cast<std::size_t>(qb) * n_mo_sp + pb] = 0.0;
          for (int32_t r = 0; r < n_mo_sp; ++r) {
            if (r == pb || r == qb) continue;
            const double arp = a[static_cast<std::size_t>(r) * n_mo_sp + pb];
            const double arq = a[static_cast<std::size_t>(r) * n_mo_sp + qb];
            a[static_cast<std::size_t>(r) * n_mo_sp + pb] = cs * arp - sn * arq;
            a[static_cast<std::size_t>(pb) * n_mo_sp + r] = cs * arp - sn * arq;
            a[static_cast<std::size_t>(r) * n_mo_sp + qb] = sn * arp + cs * arq;
            a[static_cast<std::size_t>(qb) * n_mo_sp + r] = sn * arp + cs * arq;
          }
          for (int32_t r = 0; r < n_mo_sp; ++r) {
            const double vrp = v[static_cast<std::size_t>(r) * n_mo_sp + pb];
            const double vrq = v[static_cast<std::size_t>(r) * n_mo_sp + qb];
            v[static_cast<std::size_t>(r) * n_mo_sp + pb] = cs * vrp - sn * vrq;
            v[static_cast<std::size_t>(r) * n_mo_sp + qb] = sn * vrp + cs * vrq;
          }
        }
        std::vector<int32_t> ord(static_cast<std::size_t>(n_mo_sp));
        for (int32_t k = 0; k < n_mo_sp; ++k) ord[k] = k;
        std::sort(ord.begin(), ord.end(), [&](int32_t p, int32_t q) {
          return a[static_cast<std::size_t>(p) * n_mo_sp + p] >
                 a[static_cast<std::size_t>(q) * n_mo_sp + q];
        });
        nat_occ[i].resize(static_cast<std::size_t>(n_mo_sp));
        nat_coeffs[i].resize(
            static_cast<std::size_t>(n_mo_sp) * static_cast<std::size_t>(s.n_prims)
        );
        for (int32_t k = 0; k < n_mo_sp; ++k) {
          const int32_t col = ord[k];
          nat_occ[i][k] = a[static_cast<std::size_t>(col) * n_mo_sp + col];
          for (int32_t mu = 0; mu < s.n_prims; ++mu) {
            double acc = 0.0;
            for (int32_t m = 0; m < n_mo_sp; ++m) {
              acc += v[static_cast<std::size_t>(m) * n_mo_sp + col] *
                     s.mo_prim_coeffs[static_cast<std::size_t>(m) * s.n_prims + mu];
            }
            nat_coeffs[i][static_cast<std::size_t>(k) * s.n_prims + mu] = acc;
          }
        }
        out_norb = n_mo_sp;
        out_occ = nat_occ[i].data();
        out_oc = nat_coeffs[i].data();
      }
    }
    c_sp[i].n_orb = out_norb;
    c_sp[i].occ = out_occ;
    c_sp[i].orb_coeffs = out_oc;
    c_sp[i].rdm1 = s.rdm1.empty() ? nullptr : s.rdm1.data();
    const bool has_ea =
        (s.ea_n_e_orb > 0 && s.ea_n_sp_orb > 0 &&
         s.ea_2rdm.size() == static_cast<std::size_t>(s.ea_n_e_orb) *
                                 s.ea_n_e_orb * s.ea_n_sp_orb * s.ea_n_sp_orb);
    c_sp[i].has_ea_2rdm = has_ea ? 1 : 0;
    c_sp[i].ea_n_e_orb = has_ea ? s.ea_n_e_orb : 0;
    c_sp[i].ea_n_sp_orb = has_ea ? s.ea_n_sp_orb : 0;
    c_sp[i].gamma_ea = has_ea ? s.ea_2rdm.data() : nullptr;
  }

  Prepared1cInput elec_prep;
  if (wfn.has_electronic) {
    elec_prep.build(wfn.geom, wfn.basis, wfn.electronic_wfn);
  }

  aim_qcm_prebo_input c{};
  c.title = wfn.title.c_str();
  c.coordinate_frame = wfn.coordinate_frame.c_str();
  c.rdm_norm = (wfn.rdm_norm == "UNIT") ? 1 : 0;
  c.n_species = static_cast<int32_t>(nsp);
  c.species = c_sp.data();
  c.electronic_opt = wfn.has_electronic ? &elec_prep.c : nullptr;

  const int32_t rc = aim_qcmaquis_h5_write_prebo(path.c_str(), &c);
  if (rc != 0 && err_out) {
    *err_out =
        "aim_qcmaquis_h5_write_prebo failed with code " + std::to_string(rc);
  }
  return rc == 0;
}

void maybe_export_aim_h5_from_env(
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
  const std::string out_path = (out_dir / (safe_tag + ".h5")).string();

  AimGeometry geom;
  geom.n_atoms = n_orb;
  geom.atomic_numbers.assign(static_cast<std::size_t>(n_orb), 1.0);
  geom.nuclear_charges.assign(static_cast<std::size_t>(n_orb), 1.0);
  geom.coords_bohr.assign(static_cast<std::size_t>(n_orb) * 3u, 0.0);
  for (int32_t a = 0; a < n_orb; ++a) {
    geom.coords_bohr[3 * a + 2] = static_cast<double>(a) * 100.0;
  }

  AimPrimitiveBasis basis;
  basis.n_prims = n_orb;
  basis.center_0based.resize(static_cast<std::size_t>(n_orb));
  basis.keith_type.assign(static_cast<std::size_t>(n_orb), 1);
  basis.lxyz.assign(static_cast<std::size_t>(n_orb) * 3u, 0);
  basis.exponents.assign(static_cast<std::size_t>(n_orb), 1.0);
  for (int32_t i = 0; i < n_orb; ++i) basis.center_0based[i] = i;

  const double n_s = cartesian_gto_norm(1.0, 0, 0, 0);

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
    (void)write_aim_h5_4c(out_path, geom, basis, w4, nullptr);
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
  (void)write_aim_h5_1c(out_path, geom, basis, w1, nullptr);
}

void maybe_export_prebo_aim_h5_from_env(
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
  const std::string out_path = (out_dir / (safe_tag + ".h5")).string();
  (void)write_aim_h5_prebo(out_path, prebo_wfn, nullptr);
}

}  // namespace aim_export
}  // namespace maquis
