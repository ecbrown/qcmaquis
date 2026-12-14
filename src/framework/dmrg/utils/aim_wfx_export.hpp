/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#ifndef MAQUIS_DMRG_AIM_WFX_EXPORT_HPP
#define MAQUIS_DMRG_AIM_WFX_EXPORT_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace maquis {
namespace aim_export {

struct AimGeometry {
  int32_t n_atoms = 0;
  std::vector<double> atomic_numbers;
  std::vector<double> nuclear_charges;
  // Flat [n_atoms * 3] in Bohr
  std::vector<double> coords_bohr;
};

struct AimPrimitiveBasis {
  int32_t n_prims = 0;
  std::vector<int32_t> center_0based;
  std::vector<int32_t> keith_type;
  // Flat [n_prims * 3]
  std::vector<int32_t> lxyz;
  std::vector<double> exponents;

  // Optional 4c small-component primitive basis
  int32_t small_n_prims = 0;
  std::vector<int32_t> small_center_0based;
  std::vector<int32_t> small_keith_type;
  std::vector<int32_t> small_lxyz;
  std::vector<double> small_exponents;
};

struct AimState1RdmBlock {
  int32_t state_1based = 1;
  std::string kind = "CI_UNRELAXED";
  // Row-major [dim * dim]
  std::vector<double> matrix;
};

struct AimActive2RdmBlock {
  int32_t state_1based = 1;
  // Row-major [n_active^4] in chemist (p,q|r,s) order
  std::vector<double> tensor;
};

struct AimScalarWavefunction {
  std::string title = "QCMaquis AIM-WFX-3.0 Wavefunction";
  std::string keywords = "GTO";
  std::string model = "DMRG-SCF";
  double net_charge = 0.0;
  double n_electrons = 0.0;
  int32_t n_alpha = -1;
  int32_t n_beta = -1;
  int32_t multiplicity = 1;
  bool has_energy = false;
  double energy_hartree = 0.0;
  bool has_virial = false;
  double virial_ratio = 2.0;
  double c_au = 137.035999084;

  int32_t n_mo = 0;
  std::vector<double> mo_occ;
  std::vector<double> mo_energies;
  std::vector<std::string> mo_spin_types;
  // Row-major [n_mo * n_prims]
  std::vector<double> mo_coeffs_re;
  std::vector<double> mo_coeffs_im;

  // Optional extended MOs + state-specific 1-RDMs + active 2-RDMs
  int32_t ext_mo_count = 0;
  std::vector<double> ext_mo_coeffs_re;
  std::vector<AimState1RdmBlock> state_1rdms;

  int32_t n_active = 0;
  std::vector<int32_t> active_mo_indices_0based;
  std::vector<AimActive2RdmBlock> active_2rdms;

  std::string gas_spec_text;
};

struct AimKramers1RdmBlock {
  int32_t state_1based = 1;
  std::string kind = "CI_UNRELAXED";
  // Row-major [n_spinors * n_spinors]
  std::vector<double> re;
  std::vector<double> im;
};

struct AimKramersActive2RdmBlock {
  int32_t state_1based = 1;
  std::string kind = "CI_UNRELAXED";
  // Row-major [n_active^4]
  std::vector<double> re;
  std::vector<double> im;
};

struct AimSpinor4cWavefunction {
  std::string title = "QCMaquis 4c-DMRG PGA-WFX-2.0 Wavefunction";
  std::string keywords = "GTO";
  std::string model = "4C-DMRG";
  std::string hamiltonian = "DIRAC-COULOMB";
  double c_au = 137.035999084;
  double net_charge = 0.0;
  double n_electrons = 0.0;
  bool has_energy = false;
  double energy_hartree = 0.0;
  bool has_virial = false;
  double virial_ratio = 2.0;

  int32_t n_spinors = 0;
  int32_t n_kramers_pairs = 0;
  std::vector<int32_t> pair_index_0based;
  std::vector<int32_t> kramers_partner;
  std::vector<double> spinor_energies;
  std::vector<double> spinor_occ;
  std::vector<int32_t> spinor_class;
  // [n_spinors * n_prims * 4]: (AlphaRe, AlphaIm, BetaRe, BetaIm)
  std::vector<double> large_alpha_beta_re_im;
  // [n_spinors * small_n_prims * 4]
  std::vector<double> small_alpha_beta_re_im;

  std::vector<AimKramers1RdmBlock> kramers_1rdms;
  int32_t n_roots = 0;
  int32_t n_active = 0;
  std::vector<int32_t> active_spinor_map_0based;
  std::vector<AimKramersActive2RdmBlock> kramers_active_2rdms;

  std::string gas_spec_text;
  std::string state_ensemble_text;
};

struct AimPreBOSpecies {
  std::string symbol = "e-";
  double mass_me = 1.0;
  double charge = -1.0;
  double spin = 0.5;
  std::string statistics = "FERMION";
  double n_particles = 0.0;

  int32_t n_prims = 0;
  // Flat [n_prims * 3]
  std::vector<double> coords_bohr;
  // Flat [n_prims * 3]
  std::vector<int32_t> lxyz;
  std::vector<double> exponents;

  // Either natural orbitals (n_orb > 0) or 1-RDM (+ optional MO->prim matrix)
  int32_t n_orb = 0;
  std::vector<double> occ;
  std::vector<double> orb_coeffs;
  std::vector<double> rdm1;
  std::vector<double> mo_prim_coeffs;

  // Optional electron-species pair 2-RDM Gamma^{e alpha}_{pq,rs} [ea_n_e_orb^2 * ea_n_sp_orb^2]
  int32_t ea_n_e_orb = 0;
  int32_t ea_n_sp_orb = 0;
  std::vector<double> ea_2rdm;
};

struct AimPreBOWavefunction {
  std::string title = "QCMaquis PreBO AIM-WFX-3.0 Wavefunction";
  std::string coordinate_frame = "body_frame";
  std::string rdm_norm = "PARTICLE_COUNTING";
  std::vector<AimPreBOSpecies> species;

  // Optional electronic Born-Oppenheimer / fixed-center component
  bool has_electronic = false;
  AimGeometry geom;
  AimPrimitiveBasis basis;
  AimScalarWavefunction electronic_wfn;
  std::string gas_spec_text;
};

int32_t lxyz_to_keith_type(int32_t lx, int32_t ly, int32_t lz);
bool keith_type_to_lxyz(int32_t keith_type, int32_t out_lxyz[3]);
double cartesian_gto_norm(double alpha, int32_t lx, int32_t ly, int32_t lz);

bool write_aim_wfx_1c(
    const std::string& path,
    const AimGeometry& geom,
    const AimPrimitiveBasis& basis,
    const AimScalarWavefunction& wfn,
    std::string* err_out = nullptr
);

bool write_aim_wfx_4c(
    const std::string& path,
    const AimGeometry& geom,
    const AimPrimitiveBasis& basis,
    const AimSpinor4cWavefunction& wfn,
    std::string* err_out = nullptr
);

bool write_aim_wfx_prebo(
    const std::string& path,
    const AimPreBOWavefunction& wfn,
    std::string* err_out = nullptr
);

/**
 * @brief Silent post-run hook triggered only when QCMAQUIS_AIM_EXPORT_DIR is set.
 */
void maybe_export_aim_wfx_from_env(
    const std::string& tag,
    int32_t n_orb,
    double n_elec,
    double energy_hartree,
    const std::string& symmetry,
    const std::vector<double>& rdm1_re,
    const std::vector<double>& rdm1_im,
    const std::vector<double>& rdm2_re,
    const std::vector<double>& rdm2_im
);

void maybe_export_prebo_aim_wfx_from_env(
    const std::string& tag,
    const AimPreBOWavefunction& prebo_wfn
);

}  // namespace aim_export
}  // namespace maquis

#endif
