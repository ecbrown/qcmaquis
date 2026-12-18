/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#ifndef MAQUIS_DMRG_AIM_DIRECT_HPP
#define MAQUIS_DMRG_AIM_DIRECT_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "dmrg/utils/aim_wfx_export.hpp"

namespace maquis {
namespace aim_direct {

struct AimAtomSummary {
  int32_t atom_index = 0;
  double nuclear_charge = 0.0;
  double N = 0.0;
  double q = 0.0;
  double volume = 0.0;
  double G = 0.0;
  double K = 0.0;
  double L = 0.0;
  double V_IQA = 0.0;
  double E_IQA = 0.0;
};

struct DirectAimOptions {
  int32_t n_threads = 0; /* 0 = all available processors */
  int32_t n_theta = 48;
  int32_t n_phi = 96;
  int32_t n_rad = 64;
  int32_t iqa_mode = 2; /* AIM_H5_IQA_AUTO */
  int32_t populate_integrals = 1;
  double tol_energy_hartree = 0.0; /* 0 = preserve AIM's existing default */
  int32_t max_cps = 512;
  std::string out_h5_path;
  std::string out_wfx_path;
  std::string mol_id = "mol0";
};

struct DirectAimReport {
  int32_t status = 0;
  int32_t aim_version[3] = {0, 0, 1};
  double ortho_err = 0.0;
  int32_t perm_repaired = 0;
  int32_t n_atoms = 0;
  int32_t n_cps = 0;
  int32_t counts_nbrc[4] = {0, 0, 0, 0};
  int32_t euler_poincare = 0;
  double delta_pair = 0.0;
  double total_N = 0.0;
  double total_q = 0.0;
  double total_G = 0.0;
  double total_K = 0.0;
  double total_L = 0.0;
  double total_V_IQA = 0.0;
  double total_E_IQA = 0.0;
  std::vector<AimAtomSummary> atoms;
};

bool is_direct_aim_available();
std::string direct_aim_version_string();

bool run_direct_aim_1c(
    const maquis::aim_export::AimGeometry& geom,
    const maquis::aim_export::AimPrimitiveBasis& basis,
    const maquis::aim_export::AimScalarWavefunction& wfn,
    const DirectAimOptions& opts,
    DirectAimReport* report_out,
    std::string* err_out = nullptr
);

struct DirectPreBOSpeciesReport {
  std::string symbol;
  double tr_rdm1 = 0.0;
  int32_t has_ea_2rdm = 0;
  int32_t ea_n_e_orb = 0;
  int32_t ea_n_sp_orb = 0;
  double tr_ea_2rdm = 0.0;
};

struct DirectPreBOAimReport {
  int32_t status = 0;
  int32_t total_species = 0;
  int32_t n_quantum_species = 0;
  double tr_gamma_mc = 0.0;
  std::vector<DirectPreBOSpeciesReport> species;
};

bool run_direct_aim_prebo(
    const maquis::aim_export::AimPreBOWavefunction& wfn,
    const DirectAimOptions& opts,
    DirectPreBOAimReport* report_out,
    std::string* err_out = nullptr
);

}  // namespace aim_direct
}  // namespace maquis

extern "C" {
int32_t qcmaquis_aim_direct_version(int32_t* major, int32_t* minor, int32_t* patch);
int32_t qcmaquis_aim_direct_run_h5(
    const char* h5_path,
    int32_t n_threads,
    int32_t iqa_mode,
    int32_t populate_integrals,
    int32_t* n_cps_out,
    int32_t* n_atoms_out
);
int32_t qcmaquis_aim_direct_run_h5_with_energy_tolerance(
    const char* h5_path,
    int32_t n_threads,
    int32_t iqa_mode,
    int32_t populate_integrals,
    double tol_energy_hartree,
    int32_t* n_cps_out,
    int32_t* n_atoms_out
);
int32_t qcmaquis_aim_direct_mc_set_ea_2rdm(
    void* mc_state,
    int32_t quantum_species_idx,
    int32_t n_e_orb,
    int32_t n_sp_orb,
    const double* gamma_ea
);
}

#endif
