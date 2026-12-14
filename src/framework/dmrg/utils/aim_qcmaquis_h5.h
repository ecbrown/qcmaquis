/*
 * aim_qcmaquis_h5.h — ISO C17 Canonical 14-Group AIM HDF5 (aimh5 v1.0.0) Writer
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef AIM_QCMAQUIS_H5_H
#define AIM_QCMAQUIS_H5_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void aim_qcmaquis_h5_io_lock(void);
void aim_qcmaquis_h5_io_unlock(void);

typedef struct aim_qcm_1c_input {
    const char *title;
    const char *keywords;
    const char *model;
    double net_charge;
    double n_electrons;
    int32_t n_alpha;
    int32_t n_beta;
    int32_t multiplicity;
    int32_t has_energy;
    double energy_hartree;
    int32_t has_virial;
    double virial_ratio;
    double c_au;

    int32_t n_atoms;
    const double *atomic_numbers;
    const double *nuclear_charges;
    const double *coords_bohr; /* [n_atoms * 3] */

    int32_t n_prims;
    const int32_t *prim_center_0based;
    const int32_t *prim_lx;
    const int32_t *prim_ly;
    const int32_t *prim_lz;
    const double *prim_exponents;

    int32_t n_mo;
    const double *mo_occ;
    const double *mo_energies;     /* nullable */
    const char *mo_spin_types_16;  /* nullable: [n_mo * 16] fixed-stride */
    const double *mo_coeffs_re;    /* [n_mo * n_prims] */
    const double *mo_coeffs_im;    /* nullable */

    int32_t ext_mo_count;
    const double *ext_mo_coeffs_re; /* nullable: [ext_mo_count * n_prims] */

    int32_t n_rdm1_blocks;
    const int32_t *rdm1_state_0based;
    const char *rdm1_kinds_32;     /* [n_rdm1_blocks * 32] */
    const double *rdm1_matrices;   /* [n_rdm1_blocks * dim * dim], dim = ext_mo_count or n_mo */

    int32_t n_active;
    const int32_t *active_mo_0based;
    int32_t n_rdm2_blocks;
    const int32_t *rdm2_state_0based;
    const double *rdm2_tensors;    /* [n_rdm2_blocks * n_active^4] */

    const char *raw_wfx_text;      /* nullable */
    size_t raw_wfx_len;
} aim_qcm_1c_input;

typedef struct aim_qcm_4c_input {
    const char *title;
    const char *keywords;
    const char *model;
    const char *hamiltonian;
    double c_au;
    double net_charge;
    double n_electrons;
    int32_t has_energy;
    double energy_hartree;

    int32_t n_atoms;
    const double *atomic_numbers;
    const double *nuclear_charges;
    const double *coords_bohr; /* [n_atoms * 3] */

    int32_t n_prim_large;
    const int32_t *large_center_0based;
    const int32_t *large_lx;
    const int32_t *large_ly;
    const int32_t *large_lz;
    const double *large_exponents;

    int32_t n_prim_small;
    const int32_t *small_center_0based;
    const int32_t *small_lx;
    const int32_t *small_ly;
    const int32_t *small_lz;
    const double *small_exponents;

    int32_t n_spinors;
    int32_t n_kramers_pairs;
    const int32_t *pair_index_0based;
    const int32_t *kramers_partner;
    const double *spinor_energies;
    const double *spinor_occ;
    const int32_t *spinor_class;
    const double *large_ab_re_im; /* [n_spinors * n_prim_large * 4] */
    const double *small_ab_re_im; /* nullable if n_prim_small==0 */

    int32_t n_k1_blocks;
    const int32_t *k1_state_0based;
    const char *k1_kinds_64;      /* [n_k1_blocks * 64] */
    const double *k1_re;          /* [n_k1_blocks * n_spinors^2] */
    const double *k1_im;

    int32_t n_roots;
    int32_t n_active;
    const int32_t *active_spinor_0based;
    int32_t n_k2_blocks;
    const int32_t *k2_state_0based;
    const char *k2_kinds_64;      /* [n_k2_blocks * 64] */
    const double *k2_re;          /* [n_k2_blocks * n_active^4] */
    const double *k2_im;

    const char *raw_wfx_text;     /* nullable */
    size_t raw_wfx_len;
} aim_qcm_4c_input;

typedef struct aim_qcm_prebo_species {
    const char *symbol;
    double mass_me;
    double charge;
    double spin;
    const char *statistics;
    double n_particles;

    int32_t n_prims;
    const double *coords_bohr; /* [n_prims * 3] */
    const int32_t *lx;
    const int32_t *ly;
    const int32_t *lz;
    const double *exponents;

    int32_t n_orb;
    const double *occ;        /* [n_orb] if n_orb > 0 */
    const double *orb_coeffs; /* [n_orb * n_prims] if n_orb > 0 */
    const double *rdm1;       /* [n_prims * n_prims] if n_orb == 0 */

    int32_t has_ea_2rdm;
    int32_t ea_n_e_orb;
    int32_t ea_n_sp_orb;
    const double *gamma_ea;   /* nullable [ea_n_e_orb^2 * ea_n_sp_orb^2] */
} aim_qcm_prebo_species;

typedef struct aim_qcm_prebo_input {
    const char *title;
    const char *coordinate_frame;
    int32_t rdm_norm; /* 0 = PARTICLE_COUNTING, 1 = UNIT */
    int32_t n_species;
    const aim_qcm_prebo_species *species;
    const aim_qcm_1c_input *electronic_opt; /* nullable */
    const char *raw_wfx_text;               /* nullable */
    size_t raw_wfx_len;
} aim_qcm_prebo_input;

int32_t aim_qcmaquis_h5_write_1c(const char *h5_path, const aim_qcm_1c_input *in);
int32_t aim_qcmaquis_h5_write_4c(const char *h5_path, const aim_qcm_4c_input *in);
int32_t aim_qcmaquis_h5_write_prebo(const char *h5_path, const aim_qcm_prebo_input *in);

#ifdef __cplusplus
}
#endif

#endif /* AIM_QCMAQUIS_H5_H */
