/* (C) 2026 Eric C. Brown. Released under the 3-clause BSD license of this repository (see LICENSE.txt). */

/**
 * Compile-only check of the AIM API that aim_qcmaquis_direct.cpp is written
 * against. It is compiled when CMake selects an AIM build (configure time) and
 * as the target aim_direct_api_gate (CTest). An AIM rename or an argument
 * change then stops with the name of the entry point instead of an error deep
 * inside the bridge. Keep it in step with every aim_* call the bridge makes.
 */

#include <aim.h>

#include <cstdint>
#include <type_traits>

#define QCM_AIM_SAME_TYPE(fn, ...)                                          \
  static_assert(std::is_same<decltype(&fn), __VA_ARGS__>::value,           \
                "AIM changed the signature of " #fn                         \
                ": update src/aim/aim_qcmaquis_direct.cpp")

static_assert(AIM_VERSION_MAJOR > 0 || AIM_VERSION_MINOR > 0 ||
                  AIM_VERSION_PATCH >= 2,
              "the QCMaquis direct bridge needs AIM 0.0.2 or newer");

/* Context and parameters. */
QCM_AIM_SAME_TYPE(aim_version_major, int32_t (*)(void));
QCM_AIM_SAME_TYPE(aim_version_minor, int32_t (*)(void));
QCM_AIM_SAME_TYPE(aim_version_patch, int32_t (*)(void));
QCM_AIM_SAME_TYPE(aim_ctx_create, aim_ctx* (*)(int32_t, int32_t));
QCM_AIM_SAME_TYPE(aim_ctx_destroy, void (*)(aim_ctx*));
QCM_AIM_SAME_TYPE(aim_ctx_set_param_f64,
                  int32_t (*)(aim_ctx*, const char*, double));
QCM_AIM_SAME_TYPE(aim_param_find, int32_t (*)(const char*));

/* Wavefunction construction and the active-space pair density. */
QCM_AIM_SAME_TYPE(
    aim_wfn_create_raw_prims,
    aim_wfn* (*)(int32_t, const double*, const double*, int32_t,
                 const int32_t*, const int32_t*, const int32_t*, const double*,
                 int32_t, const double*, const double*, const double*, int32_t,
                 double*, int32_t*, int32_t*));
QCM_AIM_SAME_TYPE(aim_wfn_destroy, void (*)(aim_wfn*));
QCM_AIM_SAME_TYPE(
    aim_wfn_set_active_2rdm,
    int32_t (*)(aim_wfn*, int32_t, const int32_t*, int32_t, const int32_t*,
                const double*, const double*, const double*));
QCM_AIM_SAME_TYPE(aim_wfn_set_rhf_exchange_cumulant, int32_t (*)(aim_wfn*));
QCM_AIM_SAME_TYPE(aim_wfn_write_wfx3,
                  int32_t (*)(const aim_wfn*, const char*));

/* AIM-H5 project and WFX augmentation. */
QCM_AIM_SAME_TYPE(aim_h5_project_create,
                  int32_t (*)(const char*, const char*));
QCM_AIM_SAME_TYPE(aim_h5_add_wfn_molecule,
                  int32_t (*)(const char*, const char*, const aim_wfn*,
                              const char*));
QCM_AIM_SAME_TYPE(aim_h5_run_project,
                  int32_t (*)(aim_ctx*, const char*, int32_t, int32_t,
                              int32_t*, int32_t*));
QCM_AIM_SAME_TYPE(aim_wfx_augment_from_h5,
                  int32_t (*)(const char*, const char*, const char*));

/* Topology and basin integration (six arguments since the BIE rename). */
QCM_AIM_SAME_TYPE(aim_find_critical_points,
                  int32_t (*)(aim_ctx*, const aim_wfn*, int32_t, aim_cp*,
                              int32_t*, int32_t*));
QCM_AIM_SAME_TYPE(aim_integrate_basins,
                  int32_t (*)(aim_ctx*, const aim_wfn*, int32_t,
                              aim_atom_result*, double*, double*));

/* Multicomponent state (PreBO route). */
QCM_AIM_SAME_TYPE(aim_mc_state_create,
                  aim_mc_state* (*)(const char*, int32_t, int32_t*));
QCM_AIM_SAME_TYPE(aim_mc_state_destroy, void (*)(aim_mc_state*));
QCM_AIM_SAME_TYPE(aim_mc_state_attach_electrons_wfn,
                  int32_t (*)(aim_mc_state*, const aim_wfn*));
QCM_AIM_SAME_TYPE(
    aim_mc_state_add_species_gto,
    int32_t (*)(aim_mc_state*, const char*, double, double, double, int32_t,
                double, int32_t, const double*, const int32_t*, const double*,
                int32_t, const double*, const double*, const double*));
QCM_AIM_SAME_TYPE(aim_mc_state_set_species_ea_2rdm,
                  int32_t (*)(aim_mc_state*, int32_t, int32_t, int32_t,
                              const double*));
QCM_AIM_SAME_TYPE(aim_mc_state_get_info,
                  int32_t (*)(const aim_mc_state*, aim_mc_state_info*));
QCM_AIM_SAME_TYPE(aim_mc_state_get_species_info,
                  int32_t (*)(const aim_mc_state*, int32_t,
                              aim_mc_species_info*));

/* Constants. */
static_assert(AIM_OK == 0, "AIM_OK");
static_assert(AIM_ERR_ARG != AIM_OK && AIM_ERR_NOMEM != AIM_OK &&
                  AIM_ERR_UNSUPPORTED != AIM_OK && AIM_ERR_CONVERGE != AIM_OK,
              "AIM status codes");
static_assert(AIM_H5_BIE_OFF == 0 && AIM_H5_BIE_ON == 1 &&
                  AIM_H5_BIE_AUTO == 2,
              "AIM_H5_BIE_* modes");
static_assert(AIM_MC_FERMION != AIM_MC_BOSON &&
                  AIM_MC_BOSON != AIM_MC_DISTINGUISHABLE &&
                  AIM_MC_NORM_UNIT != AIM_MC_NORM_PARTICLE_COUNTING,
              "AIM_MC_* constants");
static_assert(static_cast<int>(AIM_EXEC_OPENMP) >= 0, "AIM_EXEC_OPENMP");

/* Result fields the bridge copies. */
#define QCM_AIM_FIELD(type, field, expected)                                \
  static_assert(std::is_same<decltype(type::field), expected>::value,      \
                #type "::" #field " changed type or name")
QCM_AIM_FIELD(aim_atom_result, atom_index, int32_t);
QCM_AIM_FIELD(aim_atom_result, nuclear_charge, double);
QCM_AIM_FIELD(aim_atom_result, N, double);
QCM_AIM_FIELD(aim_atom_result, q, double);
QCM_AIM_FIELD(aim_atom_result, volume, double);
QCM_AIM_FIELD(aim_atom_result, G, double);
QCM_AIM_FIELD(aim_atom_result, K, double);
QCM_AIM_FIELD(aim_atom_result, L, double);
QCM_AIM_FIELD(aim_atom_result, V_BIE, double);
QCM_AIM_FIELD(aim_atom_result, E_BIE, double);
QCM_AIM_FIELD(aim_mc_state_info, total_species, int32_t);
QCM_AIM_FIELD(aim_mc_state_info, n_quantum_species, int32_t);
QCM_AIM_FIELD(aim_mc_state_info, tr_gamma_mc, double);
QCM_AIM_FIELD(aim_mc_species_info, tr_rdm1, double);
QCM_AIM_FIELD(aim_mc_species_info, has_ea_2rdm, int32_t);
QCM_AIM_FIELD(aim_mc_species_info, ea_n_e_orb, int32_t);
QCM_AIM_FIELD(aim_mc_species_info, ea_n_sp_orb, int32_t);
QCM_AIM_FIELD(aim_mc_species_info, tr_ea_2rdm, double);
