/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "dmrg/utils/aim_wfx_export.hpp"

#ifdef QCMAQUIS_ENABLE_AIM_H5
#include "dmrg/utils/aim_h5_export.hpp"
#endif

namespace {

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " --smoke-format --mode <1c|4c|prebo> --out-wfx <path.wfx> [--out-h5 <path.h5>]\n"
      << "       [--title <str>] [--nelec <float>] [--norb <int>] [--energy <float>]\n"
      << "       [--help]\n"
      << "\n"
      << "This tool writes files that exercise the AIM file writers only. The molecule in\n"
      << "them is a placeholder (one hydrogen atom per orbital, 100 bohr apart, identity\n"
      << "orbitals, uniform occupations) and has no relation to any calculation. It runs\n"
      << "only with --smoke-format and marks its output as a format test. To export a\n"
      << "DMRG state use scine_qcmaquis.aim_wfx_exporter.export_pyscf_dmrg_to_wfx or\n"
      << "scine_qcmaquis.aim_h5_exporter.export_pyscf_dmrg_to_aimh5 with the PySCF\n"
      << "molecule and the orbitals the integrals were built from.\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "1c";
  std::string out_wfx;
  std::string out_h5;
  std::string title = "QCMaquis AIM Export";
  bool smoke_format = false;
  double nelec = 2.0;
  int32_t norb = 2;
  double energy = 0.0;
  bool has_energy = false;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      print_usage(argv[0]);
      return 0;
    } else if (std::strcmp(argv[i], "--smoke-format") == 0) {
      smoke_format = true;
    } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
      mode = argv[++i];
    } else if (std::strcmp(argv[i], "--out-wfx") == 0 && i + 1 < argc) {
      out_wfx = argv[++i];
    } else if (std::strcmp(argv[i], "--out-h5") == 0 && i + 1 < argc) {
      out_h5 = argv[++i];
    } else if (std::strcmp(argv[i], "--title") == 0 && i + 1 < argc) {
      title = argv[++i];
    } else if (std::strcmp(argv[i], "--nelec") == 0 && i + 1 < argc) {
      nelec = std::stod(argv[++i]);
    } else if (std::strcmp(argv[i], "--norb") == 0 && i + 1 < argc) {
      norb = static_cast<int32_t>(std::stoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--energy") == 0 && i + 1 < argc) {
      energy = std::stod(argv[++i]);
      has_energy = true;
    } else {
      std::cerr << "Unknown or incomplete option: " << argv[i] << "\n";
      print_usage(argv[0]);
      return 2;
    }
  }

  if (!smoke_format) {
    std::cerr << "ERROR: qcmaquis_aim_export writes a placeholder molecule, not the state of a "
                 "calculation, so it runs only with --smoke-format. Export a DMRG state with "
                 "scine_qcmaquis.aim_wfx_exporter.export_pyscf_dmrg_to_wfx or "
                 "scine_qcmaquis.aim_h5_exporter.export_pyscf_dmrg_to_aimh5.\n";
    return 3;
  }
  title = "FORMAT SMOKE TEST, NOT A MOLECULE: " + title;

  if (out_wfx.empty() && out_h5.empty()) {
    print_usage(argv[0]);
    return 1;
  }

  if (norb < 1) {
    std::cerr << "ERROR: --norb must be >= 1\n";
    return 2;
  }

  maquis::aim_export::AimGeometry geom;
  geom.n_atoms = norb;
  geom.atomic_numbers.assign(static_cast<std::size_t>(norb), 1.0);
  geom.nuclear_charges.assign(static_cast<std::size_t>(norb), 1.0);
  geom.coords_bohr.assign(static_cast<std::size_t>(norb) * 3u, 0.0);
  for (int32_t a = 0; a < norb; ++a) {
    geom.coords_bohr[3 * a + 2] = static_cast<double>(a) * 100.0;
  }

  maquis::aim_export::AimPrimitiveBasis basis;
  basis.n_prims = norb;
  basis.center_0based.resize(static_cast<std::size_t>(norb));
  basis.keith_type.assign(static_cast<std::size_t>(norb), 1);
  basis.lxyz.assign(static_cast<std::size_t>(norb) * 3u, 0);
  basis.exponents.assign(static_cast<std::size_t>(norb), 1.0);
  for (int32_t i = 0; i < norb; ++i) basis.center_0based[i] = i;

  std::string err;
  const double n_s = maquis::aim_export::cartesian_gto_norm(1.0, 0, 0, 0);

  if (mode == "1c") {
    maquis::aim_export::AimScalarWavefunction wfn;
    wfn.title = title;
    wfn.n_electrons = nelec;
    wfn.has_energy = has_energy;
    wfn.energy_hartree = energy;
    wfn.n_mo = norb;
    wfn.mo_occ.assign(static_cast<std::size_t>(norb), nelec / norb);
    wfn.mo_coeffs_re.assign(static_cast<std::size_t>(norb) * norb, 0.0);
    for (int32_t i = 0; i < norb; ++i) {
      wfn.mo_coeffs_re[static_cast<std::size_t>(i) * norb + i] = n_s;
    }
    if (!out_wfx.empty() &&
        !maquis::aim_export::write_aim_wfx_1c(out_wfx, geom, basis, wfn, &err)) {
      std::cerr << "ERROR: " << err << "\n";
      return 1;
    }
#ifdef QCMAQUIS_ENABLE_AIM_H5
    if (!out_h5.empty() &&
        !maquis::aim_export::write_aim_h5_1c(out_h5, geom, basis, wfn, &err)) {
      std::cerr << "ERROR: " << err << "\n";
      return 1;
    }
#endif
  } else if (mode == "4c") {
    basis.small_n_prims = norb;
    basis.small_center_0based = basis.center_0based;
    basis.small_keith_type = basis.keith_type;
    basis.small_lxyz = basis.lxyz;
    basis.small_exponents = basis.exponents;

    maquis::aim_export::AimSpinor4cWavefunction w4;
    w4.title = title;
    w4.n_electrons = nelec;
    w4.has_energy = has_energy;
    w4.energy_hartree = energy;
    w4.n_spinors = norb;
    w4.n_kramers_pairs = std::max<int32_t>(1, norb / 2);
    w4.spinor_occ.assign(static_cast<std::size_t>(norb), nelec / norb);
    w4.large_alpha_beta_re_im.assign(
        static_cast<std::size_t>(norb) * norb * 4u, 0.0
    );
    w4.small_alpha_beta_re_im.assign(
        static_cast<std::size_t>(norb) * norb * 4u, 0.0
    );
    for (int32_t s = 0; s < norb; ++s) {
      w4.pair_index_0based.push_back(s / 2);
      w4.kramers_partner.push_back((s % 2 == 0) ? 1 : -1);
      w4.spinor_energies.push_back(0.0);
      w4.spinor_class.push_back(0);
      const std::size_t idx =
          (static_cast<std::size_t>(s) * norb + s) * 4u;
      w4.large_alpha_beta_re_im[idx + ((s % 2 == 0) ? 0 : 2)] = n_s;
    }
    if (!out_wfx.empty() &&
        !maquis::aim_export::write_aim_wfx_4c(out_wfx, geom, basis, w4, &err)) {
      std::cerr << "ERROR: " << err << "\n";
      return 1;
    }
#ifdef QCMAQUIS_ENABLE_AIM_H5
    if (!out_h5.empty() &&
        !maquis::aim_export::write_aim_h5_4c(out_h5, geom, basis, w4, &err)) {
      std::cerr << "ERROR: " << err << "\n";
      return 1;
    }
#endif
  } else if (mode == "prebo") {
    maquis::aim_export::AimPreBOWavefunction wp;
    wp.title = title;
    maquis::aim_export::AimPreBOSpecies sp;
    sp.symbol = "e-";
    sp.mass_me = 1.0;
    sp.charge = -1.0;
    sp.spin = 0.5;
    sp.statistics = "FERMION";
    sp.n_particles = nelec;
    sp.n_prims = norb;
    sp.coords_bohr = geom.coords_bohr;
    sp.lxyz = basis.lxyz;
    sp.exponents = basis.exponents;
    sp.n_orb = norb;
    sp.occ.assign(static_cast<std::size_t>(norb), nelec / norb);
    sp.orb_coeffs.assign(static_cast<std::size_t>(norb) * norb, 0.0);
    for (int32_t i = 0; i < norb; ++i) {
      sp.orb_coeffs[static_cast<std::size_t>(i) * norb + i] = n_s;
    }
    wp.species.push_back(std::move(sp));
    if (!out_wfx.empty() &&
        !maquis::aim_export::write_aim_wfx_prebo(out_wfx, wp, &err)) {
      std::cerr << "ERROR: " << err << "\n";
      return 1;
    }
#ifdef QCMAQUIS_ENABLE_AIM_H5
    if (!out_h5.empty() &&
        !maquis::aim_export::write_aim_h5_prebo(out_h5, wp, &err)) {
      std::cerr << "ERROR: " << err << "\n";
      return 1;
    }
#endif
  } else {
    std::cerr << "ERROR: unknown --mode '" << mode << "'\n";
    return 2;
  }

  return 0;
}
