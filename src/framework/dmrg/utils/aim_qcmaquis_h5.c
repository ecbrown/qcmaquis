/*
 * aim_qcmaquis_h5.c — ISO C17 Canonical 14-Group AIM HDF5 (aimh5 v1.0.0) Writer
 *
 * Enforces H5F_LIBVER_V110 bounds and recursive pthread_mutex_t HDF5 I/O lock.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif

#include "aim_qcmaquis_h5.h"

#include <hdf5.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_once_t g_qcm_h5_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_qcm_h5_mu;

static void qcm_h5_init_mutex(void)
{
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&g_qcm_h5_mu, &attr);
    pthread_mutexattr_destroy(&attr);
}

void aim_qcmaquis_h5_io_lock(void)
{
    (void)pthread_once(&g_qcm_h5_once, qcm_h5_init_mutex);
    (void)pthread_mutex_lock(&g_qcm_h5_mu);
}

void aim_qcmaquis_h5_io_unlock(void)
{
    (void)pthread_mutex_unlock(&g_qcm_h5_mu);
}

static hid_t qcm_make_fapl_v110(void)
{
    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    if (fapl < 0) return -1;
    if (H5Pset_libver_bounds(fapl, H5F_LIBVER_V110, H5F_LIBVER_V110) < 0) {
        H5Pclose(fapl);
        return -1;
    }
    return fapl;
}

static hid_t qcm_make_fcpl(void)
{
    hid_t fcpl = H5Pcreate(H5P_FILE_CREATE);
    if (fcpl >= 0) {
        (void)H5Pset_link_creation_order(fcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
        (void)H5Pset_attr_creation_order(fcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
    }
    return fcpl;
}

static hid_t qcm_make_gcpl(void)
{
    hid_t gcpl = H5Pcreate(H5P_GROUP_CREATE);
    if (gcpl >= 0) {
        (void)H5Pset_link_creation_order(gcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
        (void)H5Pset_attr_creation_order(gcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
    }
    return gcpl;
}

static hid_t qcm_group_create(hid_t loc, const char *name)
{
    hid_t gcpl = qcm_make_gcpl();
    hid_t g = (gcpl >= 0) ? H5Gcreate2(loc, name, H5P_DEFAULT, gcpl, H5P_DEFAULT)
                          : H5Gcreate2(loc, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (gcpl >= 0) H5Pclose(gcpl);
    return g;
}

static int qcm_put_str_attr(hid_t loc, const char *name, const char *val)
{
    const char *s = val ? val : "";
    size_t len = strlen(s) + 1u;
    hid_t tid = H5Tcopy(H5T_C_S1);
    hid_t sid = H5Screate(H5S_SCALAR);
    if (tid < 0 || sid < 0) {
        if (tid >= 0) H5Tclose(tid);
        if (sid >= 0) H5Sclose(sid);
        return 0;
    }
    herr_t st = H5Tset_size(tid, len);
    if (st >= 0) st = H5Tset_strpad(tid, H5T_STR_NULLTERM);
    hid_t aid = (st >= 0) ? H5Acreate2(loc, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT) : -1;
    if (aid >= 0) {
        st = H5Awrite(aid, tid, s);
        H5Aclose(aid);
    } else {
        st = -1;
    }
    H5Sclose(sid);
    H5Tclose(tid);
    return st >= 0;
}

static int qcm_put_i32_attr(hid_t loc, const char *name, int32_t val)
{
    hid_t sid = H5Screate(H5S_SCALAR);
    if (sid < 0) return 0;
    hid_t aid = H5Acreate2(loc, name, H5T_STD_I32LE, sid, H5P_DEFAULT, H5P_DEFAULT);
    herr_t st = (aid >= 0) ? H5Awrite(aid, H5T_NATIVE_INT32, &val) : -1;
    if (aid >= 0) H5Aclose(aid);
    H5Sclose(sid);
    return aid >= 0 && st >= 0;
}

static int qcm_put_i32_scalar(hid_t loc, const char *name, int32_t val)
{
    hid_t sid = H5Screate(H5S_SCALAR);
    if (sid < 0) return 0;
    hid_t did = H5Dcreate2(loc, name, H5T_STD_I32LE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    herr_t st = (did >= 0) ? H5Dwrite(did, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val) : -1;
    if (did >= 0) H5Dclose(did);
    H5Sclose(sid);
    return did >= 0 && st >= 0;
}

static int qcm_put_f64_scalar(hid_t loc, const char *name, double val)
{
    hid_t sid = H5Screate(H5S_SCALAR);
    if (sid < 0) return 0;
    hid_t did = H5Dcreate2(loc, name, H5T_IEEE_F64LE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    herr_t st = (did >= 0) ? H5Dwrite(did, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &val) : -1;
    if (did >= 0) H5Dclose(did);
    H5Sclose(sid);
    return did >= 0 && st >= 0;
}

static int qcm_put_str_scalar(hid_t loc, const char *name, const char *val)
{
    const char *s = val ? val : "";
    size_t len = strlen(s) + 1u;
    hid_t tid = H5Tcopy(H5T_C_S1);
    hid_t sid = H5Screate(H5S_SCALAR);
    if (tid < 0 || sid < 0) {
        if (tid >= 0) H5Tclose(tid);
        if (sid >= 0) H5Sclose(sid);
        return 0;
    }
    herr_t st = H5Tset_size(tid, len);
    if (st >= 0) st = H5Tset_strpad(tid, H5T_STR_NULLTERM);
    hid_t did = (st >= 0) ? H5Dcreate2(loc, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT) : -1;
    if (did >= 0) {
        st = H5Dwrite(did, tid, H5S_ALL, H5S_ALL, H5P_DEFAULT, s);
        H5Dclose(did);
    } else {
        st = -1;
    }
    H5Sclose(sid);
    H5Tclose(tid);
    return st >= 0;
}

static int qcm_put_i32_arr(hid_t loc, const char *name, int rank, const hsize_t *dims, const int32_t *buf)
{
    hid_t sid = H5Screate_simple(rank, dims, NULL);
    if (sid < 0) return 0;
    hid_t did = H5Dcreate2(loc, name, H5T_STD_I32LE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    herr_t st = (did >= 0) ? H5Dwrite(did, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) : -1;
    if (did >= 0) H5Dclose(did);
    H5Sclose(sid);
    return did >= 0 && st >= 0;
}

static int qcm_put_u8_arr(hid_t loc, const char *name, int rank, const hsize_t *dims, const uint8_t *buf)
{
    hid_t sid = H5Screate_simple(rank, dims, NULL);
    if (sid < 0) return 0;
    hid_t did = H5Dcreate2(loc, name, H5T_STD_U8LE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    herr_t st = (did >= 0) ? H5Dwrite(did, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) : -1;
    if (did >= 0) H5Dclose(did);
    H5Sclose(sid);
    return did >= 0 && st >= 0;
}

static int qcm_put_f64_arr(hid_t loc, const char *name, int rank, const hsize_t *dims, const double *buf)
{
    hid_t sid = H5Screate_simple(rank, dims, NULL);
    if (sid < 0) return 0;
    hid_t did = H5Dcreate2(loc, name, H5T_IEEE_F64LE, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    herr_t st = (did >= 0) ? H5Dwrite(did, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) : -1;
    if (did >= 0) H5Dclose(did);
    H5Sclose(sid);
    return did >= 0 && st >= 0;
}

static int qcm_put_str_arr(hid_t loc, const char *name, size_t n, size_t stride, const char *fixed_buf)
{
    if (n == 0 || stride == 0 || !fixed_buf) return 0;
    hsize_t dims[1] = {(hsize_t)n};
    hid_t tid = H5Tcopy(H5T_C_S1);
    hid_t sid = H5Screate_simple(1, dims, NULL);
    if (tid < 0 || sid < 0) {
        if (tid >= 0) H5Tclose(tid);
        if (sid >= 0) H5Sclose(sid);
        return 0;
    }
    herr_t st = H5Tset_size(tid, stride);
    if (st >= 0) st = H5Tset_strpad(tid, H5T_STR_NULLTERM);
    hid_t did = (st >= 0) ? H5Dcreate2(loc, name, tid, sid, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT) : -1;
    if (did >= 0) {
        st = H5Dwrite(did, tid, H5S_ALL, H5S_ALL, H5P_DEFAULT, fixed_buf);
        H5Dclose(did);
    } else {
        st = -1;
    }
    H5Sclose(sid);
    H5Tclose(tid);
    return st >= 0;
}

typedef struct qcm_h5_groups {
    hid_t fid;
    hid_t g_geom;
    hid_t g_sys;
    hid_t g_bas;
    hid_t g_orb;
    hid_t g_rdm;
    hid_t g_fld;
    hid_t g_mc;
    hid_t g_int;
    hid_t g_approx;
    hid_t g_aim;
    hid_t g_meta;
    hid_t g_traj;
    hid_t g_resp;
    hid_t g_pass;
} qcm_h5_groups;

static int qcm_open_14_groups(
    const char *h5_path, const char *src_fmt, const char *title, qcm_h5_groups *out)
{
    memset(out, 0, sizeof(*out));
    out->fid = -1;
    out->g_geom = out->g_sys = out->g_bas = out->g_orb = out->g_rdm = -1;
    out->g_fld = out->g_mc = out->g_int = out->g_approx = out->g_aim = -1;
    out->g_meta = out->g_traj = out->g_resp = out->g_pass = -1;

    hid_t fapl = qcm_make_fapl_v110();
    hid_t fcpl = qcm_make_fcpl();
    if (fapl >= 0) {
        out->fid = H5Fcreate(h5_path, H5F_ACC_TRUNC, (fcpl >= 0) ? fcpl : H5P_DEFAULT, fapl);
    }
    if (fapl >= 0) H5Pclose(fapl);
    if (fcpl >= 0) H5Pclose(fcpl);
    if (out->fid < 0) return 0;

    int ok = qcm_put_i32_attr(out->fid, "index_base", 0) &&
             qcm_put_str_attr(out->fid, "format", "aimh5") &&
             qcm_put_str_attr(out->fid, "format_name", "AIM HDF5") &&
             qcm_put_str_attr(out->fid, "format_version", "1.0.0") &&
             qcm_put_str_attr(out->fid, "units", "hartree_atomic_units") &&
             qcm_put_str_attr(out->fid, "source_format", src_fmt) &&
             qcm_put_str_attr(out->fid, "title", title ? title : "QCMaquis Wavefunction");

    out->g_geom   = ok ? qcm_group_create(out->fid, "geometry") : -1;
    out->g_sys    = ok ? qcm_group_create(out->fid, "system") : -1;
    out->g_bas    = ok ? qcm_group_create(out->fid, "basis") : -1;
    out->g_orb    = ok ? qcm_group_create(out->fid, "orbitals") : -1;
    out->g_rdm    = ok ? qcm_group_create(out->fid, "rdm") : -1;
    out->g_fld    = ok ? qcm_group_create(out->fid, "fields") : -1;
    out->g_mc     = ok ? qcm_group_create(out->fid, "multicomponent") : -1;
    out->g_int    = ok ? qcm_group_create(out->fid, "integrals") : -1;
    out->g_approx = ok ? qcm_group_create(out->fid, "approx_density") : -1;
    out->g_aim    = ok ? qcm_group_create(out->fid, "aim") : -1;
    out->g_meta   = ok ? qcm_group_create(out->fid, "metadata") : -1;
    out->g_traj   = ok ? qcm_group_create(out->fid, "trajectory") : -1;
    out->g_resp   = ok ? qcm_group_create(out->fid, "response") : -1;
    out->g_pass   = ok ? qcm_group_create(out->fid, "wfx_passthrough") : -1;

    if (out->g_geom < 0 || out->g_sys < 0 || out->g_bas < 0 || out->g_orb < 0 ||
        out->g_rdm < 0 || out->g_fld < 0 || out->g_mc < 0 || out->g_int < 0 ||
        out->g_approx < 0 || out->g_aim < 0 || out->g_meta < 0 || out->g_traj < 0 ||
        out->g_resp < 0 || out->g_pass < 0) {
        return 0;
    }

    ok = qcm_put_i32_scalar(out->g_int, "has_integrals", 0) &&
         qcm_put_i32_attr(out->g_approx, "present", 0) &&
         qcm_put_str_scalar(out->g_aim, "status", "pending") &&
         qcm_put_i32_scalar(out->g_aim, "has_topology", 0) &&
         qcm_put_i32_scalar(out->g_aim, "has_basins", 0) &&
         qcm_put_i32_scalar(out->g_aim, "has_iqa", 0) &&
         qcm_put_str_scalar(out->g_meta, "producer", "qcmaquis") &&
         qcm_put_str_scalar(out->g_meta, "format_version", "1.0.0") &&
         qcm_put_str_scalar(out->g_meta, "wfx_source_tag", src_fmt) &&
         qcm_put_str_scalar(out->g_meta, "molecule_title", title ? title : "QCMaquis Wavefunction");
    if (ok) {
        double zeros[3] = {0.0, 0.0, 0.0};
        hsize_t d3[1] = {3};
        ok = qcm_put_i32_scalar(out->g_fld, "has_ext_field_frame", 0) &&
             qcm_put_f64_arr(out->g_fld, "ext_efield_au", 1, d3, zeros) &&
             qcm_put_f64_arr(out->g_fld, "ext_bfield_au", 1, d3, zeros);
    }
    return ok;
}

static void qcm_close_14_groups(qcm_h5_groups *g)
{
    if (g->g_pass   >= 0) H5Gclose(g->g_pass);
    if (g->g_resp   >= 0) H5Gclose(g->g_resp);
    if (g->g_traj   >= 0) H5Gclose(g->g_traj);
    if (g->g_meta   >= 0) H5Gclose(g->g_meta);
    if (g->g_aim    >= 0) H5Gclose(g->g_aim);
    if (g->g_approx >= 0) H5Gclose(g->g_approx);
    if (g->g_int    >= 0) H5Gclose(g->g_int);
    if (g->g_mc     >= 0) H5Gclose(g->g_mc);
    if (g->g_fld    >= 0) H5Gclose(g->g_fld);
    if (g->g_rdm    >= 0) H5Gclose(g->g_rdm);
    if (g->g_orb    >= 0) H5Gclose(g->g_orb);
    if (g->g_bas    >= 0) H5Gclose(g->g_bas);
    if (g->g_sys    >= 0) H5Gclose(g->g_sys);
    if (g->g_geom   >= 0) H5Gclose(g->g_geom);
    if (g->fid      >= 0) H5Fclose(g->fid);
}

static int qcm_write_unrolled_prims(
    hid_t g_basis, const char *sector, int32_t n_prims, const int32_t *ctr0,
    const int32_t *lx, const int32_t *ly, const int32_t *lz, const double *exps)
{
    hid_t gs = qcm_group_create(g_basis, sector);
    if (gs < 0) return 0;
    hid_t gu = qcm_group_create(gs, "unrolled_primitives");
    if (gu < 0) {
        H5Gclose(gs);
        return 0;
    }
    hsize_t dp[1] = {(hsize_t)n_prims};
    int ok = qcm_put_i32_scalar(gu, "n_primitives", n_prims) &&
             qcm_put_i32_arr(gu, "center_index", 1, dp, ctr0) &&
             qcm_put_i32_arr(gu, "lx", 1, dp, lx) &&
             qcm_put_i32_arr(gu, "ly", 1, dp, ly) &&
             qcm_put_i32_arr(gu, "lz", 1, dp, lz) &&
             qcm_put_f64_arr(gu, "exponents", 1, dp, exps);
    H5Gclose(gu);
    H5Gclose(gs);
    return ok;
}

static int qcm_write_geometry(
    hid_t g_geom, int32_t n_atoms, const double *atomic_numbers,
    const double *nuclear_charges, const double *coords_bohr)
{
    hsize_t da[1] = {(hsize_t)n_atoms};
    hsize_t dc[2] = {(hsize_t)n_atoms, 3};
    return qcm_put_i32_scalar(g_geom, "n_atoms", n_atoms) &&
           qcm_put_f64_arr(g_geom, "atomic_numbers", 1, da, atomic_numbers) &&
           qcm_put_f64_arr(g_geom, "nuclear_charges", 1, da, nuclear_charges) &&
           qcm_put_f64_arr(g_geom, "coordinates_bohr", 2, dc, coords_bohr);
}

static int qcm_populate_1c_groups(qcm_h5_groups *g, const aim_qcm_1c_input *in)
{
    if (in->n_atoms < 1 || in->n_prims < 1 || in->n_mo < 1) return 0;
    int ok = qcm_write_geometry(
        g->g_geom, in->n_atoms, in->atomic_numbers, in->nuclear_charges, in->coords_bohr);

    if (ok) {
        double c_au = (in->c_au > 0.0) ? in->c_au : 137.035999084;
        ok = qcm_put_str_scalar(g->g_sys, "title", in->title ? in->title : "QCMaquis Wavefunction") &&
             qcm_put_str_scalar(g->g_sys, "keywords", in->keywords ? in->keywords : "GTO") &&
             qcm_put_str_scalar(g->g_sys, "model", in->model ? in->model : "DMRG-SCF") &&
             qcm_put_f64_scalar(g->g_sys, "net_charge", in->net_charge) &&
             qcm_put_f64_scalar(g->g_sys, "n_electrons", in->n_electrons) &&
             qcm_put_i32_scalar(g->g_sys, "is_four_component", 0) &&
             qcm_put_i32_scalar(g->g_sys, "is_spinor", 0) &&
             qcm_put_i32_scalar(g->g_sys, "is_spin_free", 1) &&
             qcm_put_f64_scalar(g->g_sys, "c_au", c_au) &&
             qcm_put_f64_scalar(g->g_sys, "xc_trunc_residual", 0.0) &&
             qcm_put_f64_scalar(g->g_sys, "horizon_lambda_c", 1.0 / c_au) &&
             qcm_put_i32_scalar(g->g_sys, "pair_density_unavailable", 0) &&
             qcm_put_i32_scalar(g->g_sys, "no_exchange", 0) &&
             qcm_put_str_scalar(g->g_sys, "aim_extended_wfx_version", "AIM-WFX-3.0  QCMaquis");
        if (ok && in->has_energy) ok = qcm_put_f64_scalar(g->g_sys, "energy_hartree", in->energy_hartree);
        if (ok && in->has_virial) ok = qcm_put_f64_scalar(g->g_sys, "virial_ratio", in->virial_ratio);
        if (ok && in->n_alpha >= 0) ok = qcm_put_i32_scalar(g->g_sys, "n_alpha_electrons", in->n_alpha);
        if (ok && in->n_beta >= 0) ok = qcm_put_i32_scalar(g->g_sys, "n_beta_electrons", in->n_beta);
        if (ok && in->multiplicity > 0) ok = qcm_put_i32_scalar(g->g_sys, "multiplicity", in->multiplicity);
    }

    if (ok) {
        ok = qcm_write_unrolled_prims(
            g->g_bas, "electronic_scalar", in->n_prims,
            in->prim_center_0based, in->prim_lx, in->prim_ly, in->prim_lz, in->prim_exponents);
    }

    if (ok) {
        hsize_t d_no[1] = {(hsize_t)in->n_mo};
        hsize_t d_mc[2] = {(hsize_t)in->n_mo, (hsize_t)in->n_prims};
        ok = qcm_put_i32_scalar(g->g_orb, "mo_count", in->n_mo) &&
             qcm_put_f64_arr(g->g_orb, "occupations", 1, d_no, in->mo_occ) &&
             qcm_put_f64_arr(g->g_orb, "prim_coeffs_re", 2, d_mc, in->mo_coeffs_re);
        if (ok && in->mo_coeffs_im) {
            ok = qcm_put_f64_arr(g->g_orb, "prim_coeffs_im", 2, d_mc, in->mo_coeffs_im);
        }
        if (ok && in->mo_spin_types_16) {
            ok = qcm_put_str_arr(g->g_orb, "spin_types", (size_t)in->n_mo, 16u, in->mo_spin_types_16);
        }
        if (ok && in->mo_energies) {
            ok = qcm_put_f64_arr(g->g_orb, "energies_hartree", 1, d_no, in->mo_energies);
        }
        if (ok && in->ext_mo_count > 0 && in->ext_mo_coeffs_re) {
            hsize_t d_ex[2] = {(hsize_t)in->ext_mo_count, (hsize_t)in->n_prims};
            ok = qcm_put_i32_scalar(g->g_orb, "extended_mo_count", in->ext_mo_count) &&
                 qcm_put_f64_arr(g->g_orb, "extended_prim_coeffs_re", 2, d_ex, in->ext_mo_coeffs_re);
        }
    }

    if (ok && in->n_rdm1_blocks > 0 && in->rdm1_state_0based && in->rdm1_kinds_32 && in->rdm1_matrices) {
        int32_t dim = (in->ext_mo_count > 0) ? in->ext_mo_count : in->n_mo;
        hid_t gss = qcm_group_create(g->g_rdm, "state_specific_1rdm");
        if (gss < 0) {
            ok = 0;
        } else {
            hsize_t db1[1] = {(hsize_t)in->n_rdm1_blocks};
            hsize_t dm3[3] = {(hsize_t)in->n_rdm1_blocks, (hsize_t)dim, (hsize_t)dim};
            ok = qcm_put_i32_scalar(gss, "block_count", in->n_rdm1_blocks) &&
                 qcm_put_i32_scalar(gss, "dimension", dim) &&
                 qcm_put_i32_arr(gss, "state_index", 1, db1, in->rdm1_state_0based) &&
                 qcm_put_str_arr(gss, "kind", (size_t)in->n_rdm1_blocks, 32u, in->rdm1_kinds_32) &&
                 qcm_put_f64_arr(gss, "matrices", 3, dm3, in->rdm1_matrices);
            H5Gclose(gss);
        }
    }

    if (ok && in->n_active > 0 && in->active_mo_0based &&
        in->n_rdm2_blocks > 0 && in->rdm2_state_0based && in->rdm2_tensors) {
        hid_t ga2 = qcm_group_create(g->g_rdm, "active_2rdm");
        if (ga2 < 0) {
            ok = 0;
        } else {
            size_t n4 = (size_t)in->n_active * (size_t)in->n_active *
                        (size_t)in->n_active * (size_t)in->n_active;
            hsize_t da[1] = {(hsize_t)in->n_active};
            hsize_t db1[1] = {(hsize_t)in->n_rdm2_blocks};
            hsize_t dt2[2] = {(hsize_t)in->n_rdm2_blocks, (hsize_t)n4};
            ok = qcm_put_i32_scalar(ga2, "n_active", in->n_active) &&
                 qcm_put_i32_arr(ga2, "active_mo_indices", 1, da, in->active_mo_0based) &&
                 qcm_put_i32_scalar(ga2, "block_count", in->n_rdm2_blocks) &&
                 qcm_put_i32_arr(ga2, "state_index", 1, db1, in->rdm2_state_0based) &&
                 qcm_put_f64_arr(ga2, "tensors", 2, dt2, in->rdm2_tensors);
            H5Gclose(ga2);
        }
    }

    if (ok && in->raw_wfx_text && in->raw_wfx_len > 0) {
        hsize_t dr[1] = {(hsize_t)in->raw_wfx_len};
        ok = qcm_put_u8_arr(g->g_pass, "raw_wfx_text", 1, dr, (const uint8_t *)in->raw_wfx_text);
    }
    return ok;
}

int32_t aim_qcmaquis_h5_write_1c(const char *h5_path, const aim_qcm_1c_input *in)
{
    if (!h5_path || !*h5_path || !in) return -1;
    aim_qcmaquis_h5_io_lock();
    qcm_h5_groups g;
    int ok = qcm_open_14_groups(h5_path, "AIM-WFX-3.0", in->title, &g);
    if (ok) ok = qcm_populate_1c_groups(&g, in);
    qcm_close_14_groups(&g);
    aim_qcmaquis_h5_io_unlock();
    return ok ? 0 : -4;
}

int32_t aim_qcmaquis_h5_write_4c(const char *h5_path, const aim_qcm_4c_input *in)
{
    if (!h5_path || !*h5_path || !in || in->n_atoms < 1 ||
        in->n_prim_large < 1 || in->n_spinors < 1) {
        return -1;
    }
    aim_qcmaquis_h5_io_lock();
    qcm_h5_groups g;
    int ok = qcm_open_14_groups(h5_path, "PGA-WFX-2.0", in->title, &g);

    if (ok) {
        ok = qcm_write_geometry(
            g.g_geom, in->n_atoms, in->atomic_numbers, in->nuclear_charges, in->coords_bohr);
    }
    if (ok) {
        double c_au = (in->c_au > 0.0) ? in->c_au : 137.035999084;
        ok = qcm_put_str_scalar(g.g_sys, "title", in->title ? in->title : "QCMaquis 4c-DMRG") &&
             qcm_put_str_scalar(g.g_sys, "keywords", in->keywords ? in->keywords : "GTO") &&
             qcm_put_str_scalar(g.g_sys, "model", in->model ? in->model : "4C-DMRG") &&
             qcm_put_str_scalar(g.g_sys, "relativistic_hamiltonian",
                                in->hamiltonian ? in->hamiltonian : "DIRAC-COULOMB") &&
             qcm_put_f64_scalar(g.g_sys, "net_charge", in->net_charge) &&
             qcm_put_f64_scalar(g.g_sys, "n_electrons", in->n_electrons) &&
             qcm_put_i32_scalar(g.g_sys, "is_four_component", 1) &&
             qcm_put_i32_scalar(g.g_sys, "is_spinor", 1) &&
             qcm_put_i32_scalar(g.g_sys, "is_spin_free", 0) &&
             qcm_put_f64_scalar(g.g_sys, "c_au", c_au) &&
             qcm_put_str_scalar(g.g_sys, "pga_extended_wfx_version", "PGA-WFX-2.0  QCMaquis");
        if (ok && in->has_energy) ok = qcm_put_f64_scalar(g.g_sys, "energy_hartree", in->energy_hartree);
    }
    if (ok) {
        ok = qcm_write_unrolled_prims(
            g.g_bas, "electronic_large", in->n_prim_large,
            in->large_center_0based, in->large_lx, in->large_ly, in->large_lz, in->large_exponents);
        if (ok && in->n_prim_small > 0 && in->small_center_0based) {
            ok = qcm_write_unrolled_prims(
                g.g_bas, "electronic_small", in->n_prim_small,
                in->small_center_0based, in->small_lx, in->small_ly, in->small_lz, in->small_exponents);
        }
    }
    if (ok) {
        int32_t n_kp = (in->n_kramers_pairs > 0) ? in->n_kramers_pairs : (in->n_spinors / 2);
        ok = qcm_put_i32_scalar(g.g_orb, "n_spinors", in->n_spinors) &&
             qcm_put_i32_scalar(g.g_orb, "n_kramers_pairs", n_kp);
        hid_t gspb = ok ? qcm_group_create(g.g_orb, "spinor_basis") : -1;
        if (gspb < 0) {
            ok = 0;
        } else {
            hsize_t ds1[1] = {(hsize_t)in->n_spinors};
            hsize_t d_la[3] = {(hsize_t)in->n_spinors, (hsize_t)in->n_prim_large, 4};
            ok = qcm_put_i32_arr(gspb, "pair_index", 1, ds1, in->pair_index_0based) &&
                 qcm_put_i32_arr(gspb, "kramers_partner", 1, ds1, in->kramers_partner) &&
                 qcm_put_f64_arr(gspb, "energies_hartree", 1, ds1, in->spinor_energies) &&
                 qcm_put_f64_arr(gspb, "occupations", 1, ds1, in->spinor_occ) &&
                 qcm_put_i32_arr(gspb, "shell_class", 1, ds1, in->spinor_class) &&
                 qcm_put_f64_arr(gspb, "large_alpha_beta_re_im", 3, d_la, in->large_ab_re_im);
            if (ok && in->n_prim_small > 0 && in->small_ab_re_im) {
                hsize_t d_sa[3] = {(hsize_t)in->n_spinors, (hsize_t)in->n_prim_small, 4};
                ok = qcm_put_f64_arr(gspb, "small_alpha_beta_re_im", 3, d_sa, in->small_ab_re_im);
            }
            H5Gclose(gspb);
        }
    }
    if (ok && in->n_k1_blocks > 0 && in->k1_state_0based && in->k1_kinds_64 && in->k1_re && in->k1_im) {
        hid_t gk1 = qcm_group_create(g.g_rdm, "kramers_1rdm");
        if (gk1 < 0) {
            ok = 0;
        } else {
            int32_t *dims_arr = (int32_t *)calloc((size_t)in->n_k1_blocks, sizeof(int32_t));
            if (!dims_arr) {
                ok = 0;
            } else {
                for (int32_t b = 0; b < in->n_k1_blocks; ++b) dims_arr[b] = in->n_spinors;
                hsize_t db1[1] = {(hsize_t)in->n_k1_blocks};
                hsize_t dm3[3] = {(hsize_t)in->n_k1_blocks, (hsize_t)in->n_spinors, (hsize_t)in->n_spinors};
                ok = qcm_put_i32_scalar(gk1, "block_count", in->n_k1_blocks) &&
                     qcm_put_i32_arr(gk1, "state_index", 1, db1, in->k1_state_0based) &&
                     qcm_put_str_arr(gk1, "kind", (size_t)in->n_k1_blocks, 64u, in->k1_kinds_64) &&
                     qcm_put_i32_arr(gk1, "dimension", 1, db1, dims_arr) &&
                     qcm_put_f64_arr(gk1, "re", 3, dm3, in->k1_re) &&
                     qcm_put_f64_arr(gk1, "im", 3, dm3, in->k1_im);
                free(dims_arr);
            }
            H5Gclose(gk1);
        }
    }
    if (ok && in->n_active > 0 && in->active_spinor_0based &&
        in->n_k2_blocks > 0 && in->k2_state_0based && in->k2_kinds_64 && in->k2_re && in->k2_im) {
        hid_t gk2 = qcm_group_create(g.g_rdm, "kramers_active_2rdm");
        if (gk2 < 0) {
            ok = 0;
        } else {
            size_t n4 = (size_t)in->n_active * (size_t)in->n_active *
                        (size_t)in->n_active * (size_t)in->n_active;
            hsize_t dam[1] = {(hsize_t)in->n_active};
            hsize_t db1[1] = {(hsize_t)in->n_k2_blocks};
            hsize_t d2r[2] = {(hsize_t)in->n_k2_blocks, (hsize_t)n4};
            int32_t n_roots = (in->n_roots > 0) ? in->n_roots : in->n_k2_blocks;
            ok = qcm_put_i32_scalar(gk2, "n_roots", n_roots) &&
                 qcm_put_i32_scalar(gk2, "n_active", in->n_active) &&
                 qcm_put_i32_scalar(gk2, "n_spinors", in->n_spinors) &&
                 qcm_put_i32_arr(gk2, "active_spinor_map", 1, dam, in->active_spinor_0based) &&
                 qcm_put_i32_scalar(gk2, "block_count", in->n_k2_blocks) &&
                 qcm_put_i32_arr(gk2, "state_index", 1, db1, in->k2_state_0based) &&
                 qcm_put_str_arr(gk2, "kind", (size_t)in->n_k2_blocks, 64u, in->k2_kinds_64) &&
                 qcm_put_f64_arr(gk2, "re", 2, d2r, in->k2_re) &&
                 qcm_put_f64_arr(gk2, "im", 2, d2r, in->k2_im);
            H5Gclose(gk2);
        }
    }
    if (ok && in->raw_wfx_text && in->raw_wfx_len > 0) {
        hsize_t dr[1] = {(hsize_t)in->raw_wfx_len};
        ok = qcm_put_u8_arr(g.g_pass, "raw_wfx_text", 1, dr, (const uint8_t *)in->raw_wfx_text);
    }

    qcm_close_14_groups(&g);
    aim_qcmaquis_h5_io_unlock();
    return ok ? 0 : -4;
}

int32_t aim_qcmaquis_h5_write_prebo(const char *h5_path, const aim_qcm_prebo_input *in)
{
    if (!h5_path || !*h5_path || !in || in->n_species < 1 || !in->species) return -1;
    aim_qcmaquis_h5_io_lock();
    qcm_h5_groups g;
    int ok = qcm_open_14_groups(h5_path, "AIM-WFX-3.0", in->title, &g);

    if (ok && in->electronic_opt) {
        ok = qcm_populate_1c_groups(&g, in->electronic_opt);
    }
    if (ok) {
        ok = qcm_put_str_scalar(g.g_mc, "coordinate_frame",
                                in->coordinate_frame ? in->coordinate_frame : "body_frame") &&
             qcm_put_i32_scalar(g.g_mc, "rdm_norm", in->rdm_norm) &&
             qcm_put_i32_scalar(g.g_mc, "n_species", in->n_species);
    }
    for (int32_t s = 0; ok && s < in->n_species; ++s) {
        const aim_qcm_prebo_species *sp = &in->species[s];
        if (sp->n_prims < 1) {
            ok = 0;
            break;
        }
        char gname[32];
        (void)snprintf(gname, sizeof(gname), "species_%d", (int)s);
        hid_t gs = qcm_group_create(g.g_mc, gname);
        if (gs < 0) {
            ok = 0;
            break;
        }
        hsize_t d_ctr[2] = {(hsize_t)sp->n_prims, 3};
        hsize_t d_1[1] = {(hsize_t)sp->n_prims};
        ok = qcm_put_str_scalar(gs, "symbol", sp->symbol ? sp->symbol : "X") &&
             qcm_put_f64_scalar(gs, "mass_me", sp->mass_me) &&
             qcm_put_f64_scalar(gs, "charge", sp->charge) &&
             qcm_put_f64_scalar(gs, "spin", sp->spin) &&
             qcm_put_str_scalar(gs, "statistics", sp->statistics ? sp->statistics : "FERMION") &&
             qcm_put_f64_scalar(gs, "n_particles", sp->n_particles) &&
             qcm_put_i32_scalar(gs, "n_prims", sp->n_prims) &&
             qcm_put_f64_arr(gs, "coordinates_bohr", 2, d_ctr, sp->coords_bohr) &&
             qcm_put_i32_arr(gs, "lx", 1, d_1, sp->lx) &&
             qcm_put_i32_arr(gs, "ly", 1, d_1, sp->ly) &&
             qcm_put_i32_arr(gs, "lz", 1, d_1, sp->lz) &&
             qcm_put_f64_arr(gs, "exponents", 1, d_1, sp->exponents);
        if (ok && sp->n_orb > 0 && sp->occ && sp->orb_coeffs) {
            hsize_t d_no[1] = {(hsize_t)sp->n_orb};
            hsize_t d_mc[2] = {(hsize_t)sp->n_orb, (hsize_t)sp->n_prims};
            ok = qcm_put_i32_scalar(gs, "n_orb", sp->n_orb) &&
                 qcm_put_f64_arr(gs, "occ", 1, d_no, sp->occ) &&
                 qcm_put_f64_arr(gs, "orb_coeffs", 2, d_mc, sp->orb_coeffs);
        } else if (ok && sp->rdm1) {
            hsize_t d_gp[2] = {(hsize_t)sp->n_prims, (hsize_t)sp->n_prims};
            ok = qcm_put_i32_scalar(gs, "n_orb", 0) &&
                 qcm_put_f64_arr(gs, "rdm1", 2, d_gp, sp->rdm1);
        }
        if (ok && sp->has_ea_2rdm && sp->ea_n_e_orb > 0 && sp->ea_n_sp_orb > 0 && sp->gamma_ea) {
            size_t ne2 = (size_t)sp->ea_n_e_orb * (size_t)sp->ea_n_e_orb;
            size_t na2 = (size_t)sp->ea_n_sp_orb * (size_t)sp->ea_n_sp_orb;
            hsize_t d_ea[1] = {(hsize_t)(ne2 * na2)};
            ok = qcm_put_i32_scalar(gs, "has_ea_2rdm", 1) &&
                 qcm_put_i32_scalar(gs, "ea_n_e_orb", sp->ea_n_e_orb) &&
                 qcm_put_i32_scalar(gs, "ea_n_sp_orb", sp->ea_n_sp_orb) &&
                 qcm_put_f64_arr(gs, "gamma_ea", 1, d_ea, sp->gamma_ea);
            if (ok) {
                (void)H5Lcreate_hard(gs, "gamma_ea", gs, "ea_2rdm", H5P_DEFAULT, H5P_DEFAULT);
            }
        }
        H5Gclose(gs);
    }
    if (ok && in->raw_wfx_text && in->raw_wfx_len > 0) {
        hsize_t dr[1] = {(hsize_t)in->raw_wfx_len};
        ok = qcm_put_u8_arr(g.g_pass, "raw_wfx_text", 1, dr, (const uint8_t *)in->raw_wfx_text);
    }

    qcm_close_14_groups(&g);
    aim_qcmaquis_h5_io_unlock();
    return ok ? 0 : -4;
}
