/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#include "aim_qcmaquis_direct.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <vector>

#include <aim.h>

namespace maquis {
namespace aim_direct {

bool is_direct_aim_available() { return true; }

std::string direct_aim_version_string() {
  std::ostringstream oss;
  oss << aim_version_major() << "." << aim_version_minor() << "."
      << aim_version_patch();
  return oss.str();
}

bool run_direct_aim_1c(
    const maquis::aim_export::AimGeometry& geom,
    const maquis::aim_export::AimPrimitiveBasis& basis,
    const maquis::aim_export::AimScalarWavefunction& wfn,
    const DirectAimOptions& opts,
    DirectAimReport* report_out,
    std::string* err_out
) {
  auto fail = [&](const std::string& msg) -> bool {
    if (err_out) *err_out = msg;
    return false;
  };

  if (geom.n_atoms <= 0 || basis.n_prims <= 0 || wfn.n_mo <= 0) {
    return fail("invalid dimensions for direct libaim execution");
  }
  if (static_cast<int32_t>(geom.nuclear_charges.size()) != geom.n_atoms ||
      static_cast<int32_t>(geom.coords_bohr.size()) != geom.n_atoms * 3 ||
      static_cast<int32_t>(basis.center_0based.size()) != basis.n_prims ||
      static_cast<int32_t>(basis.exponents.size()) != basis.n_prims ||
      static_cast<int32_t>(wfn.mo_occ.size()) != wfn.n_mo ||
      static_cast<int32_t>(wfn.mo_coeffs_re.size()) !=
          wfn.n_mo * basis.n_prims) {
    return fail("inconsistent geometry, basis, or MO array sizes");
  }

  if (!(opts.tol_energy_hartree >= 0.0) || !std::isfinite(opts.tol_energy_hartree)) {
    return fail("tol_energy_hartree must be zero (AIM default) or positive and finite");
  }
  aim_ctx* ctx = aim_ctx_create(AIM_EXEC_OPENMP, opts.n_threads);
  if (!ctx) return fail("aim_ctx_create failed");
  if (opts.tol_energy_hartree > 0.0) {
    const int32_t pst =
        aim_ctx_set_param_f64(ctx, "basin.energy_tol", opts.tol_energy_hartree);
    if (pst != AIM_OK) {
      aim_ctx_destroy(ctx);
      return fail("aim_ctx_set_param_f64(basin.energy_tol) failed with status=" +
                  std::to_string(pst));
    }
  }

  const int32_t* keith_ptr =
      basis.keith_type.empty() ? nullptr : basis.keith_type.data();
  const int32_t* lxyz_ptr = basis.lxyz.empty() ? nullptr : basis.lxyz.data();
  std::vector<int32_t> fallback_keith;
  if (!keith_ptr && !lxyz_ptr) {
    fallback_keith.assign(static_cast<std::size_t>(basis.n_prims), 1);
    keith_ptr = fallback_keith.data();
  }

  const int32_t dim1 = (wfn.ext_mo_count > 0) ? wfn.ext_mo_count : wfn.n_mo;
  const double* rdm1_ptr = nullptr;
  for (const auto& blk : wfn.state_1rdms) {
    if (blk.matrix.size() ==
        static_cast<std::size_t>(dim1) * static_cast<std::size_t>(dim1)) {
      rdm1_ptr = blk.matrix.data();
      if (blk.kind == "CI_UNRELAXED") break;
    }
  }
  const double* rdm1_raw_opt =
      (rdm1_ptr && dim1 == wfn.n_mo) ? rdm1_ptr : nullptr;

  double ortho_err = 0.0;
  int32_t perm_repaired = 0;
  int32_t status = AIM_OK;
  aim_wfn* raw_wfn = aim_wfn_create_raw_prims(
      geom.n_atoms,
      geom.nuclear_charges.data(),
      geom.coords_bohr.data(),
      basis.n_prims,
      basis.center_0based.data(),
      keith_ptr,
      lxyz_ptr,
      basis.exponents.data(),
      wfn.n_mo,
      wfn.mo_occ.data(),
      wfn.mo_coeffs_re.data(),
      rdm1_raw_opt,
      1,
      &ortho_err,
      &perm_repaired,
      &status
  );
  if (!raw_wfn) {
    aim_ctx_destroy(ctx);
    return fail("aim_wfn_create_raw_prims failed with status=" +
                std::to_string(status));
  }

  /* Attach active-space 2-RDM if provided; otherwise attempt closed-shell RHF exchange */
  const std::size_t expected_2rdm =
      (wfn.n_active > 0)
          ? static_cast<std::size_t>(wfn.n_active) *
                static_cast<std::size_t>(wfn.n_active) *
                static_cast<std::size_t>(wfn.n_active) *
                static_cast<std::size_t>(wfn.n_active)
          : 0u;
  if (wfn.n_active > 0 && !wfn.active_2rdms.empty() &&
      wfn.active_2rdms.front().tensor.size() == expected_2rdm) {
    std::vector<int32_t> act_idx = wfn.active_mo_indices_0based;
    if (static_cast<int32_t>(act_idx.size()) != wfn.n_active) {
      act_idx.resize(static_cast<std::size_t>(wfn.n_active));
      for (int32_t i = 0; i < wfn.n_active; ++i) act_idx[i] = i;
    }
    std::vector<uint8_t> is_active(static_cast<std::size_t>(wfn.n_mo), 0);
    for (int32_t idx : act_idx) {
      if (idx >= 0 && idx < wfn.n_mo) is_active[static_cast<std::size_t>(idx)] = 1;
    }
    std::vector<int32_t> inact_idx;
    for (int32_t i = 0; i < wfn.n_mo; ++i) {
      if (!is_active[static_cast<std::size_t>(i)] && wfn.mo_occ[i] > 1.999) {
        inact_idx.push_back(i);
      }
    }
    const int32_t n_act = wfn.n_active;
    std::vector<double> rdm1_act(
        static_cast<std::size_t>(n_act) * static_cast<std::size_t>(n_act), 0.0
    );
    if (rdm1_ptr) {
      for (int32_t p = 0; p < n_act; ++p) {
        for (int32_t q = 0; q < n_act; ++q) {
          const int32_t mp = act_idx[p];
          const int32_t mq = act_idx[q];
          if (mp >= 0 && mp < dim1 && mq >= 0 && mq < dim1) {
            rdm1_act[static_cast<std::size_t>(p) * n_act + q] =
                rdm1_ptr[static_cast<std::size_t>(mp) * dim1 + mq];
          }
        }
      }
    } else {
      for (int32_t p = 0; p < n_act; ++p) {
        rdm1_act[static_cast<std::size_t>(p) * n_act + p] =
            wfn.mo_occ[act_idx[p]];
      }
    }
    const int32_t st2 = aim_wfn_set_active_2rdm(
        raw_wfn,
        static_cast<int32_t>(inact_idx.size()),
        inact_idx.empty() ? nullptr : inact_idx.data(),
        n_act,
        act_idx.data(),
        nullptr,
        rdm1_act.data(),
        wfn.active_2rdms.front().tensor.data()
    );
    if (st2 != AIM_OK && opts.bie_mode == AIM_H5_BIE_ON) {
      aim_wfn_destroy(raw_wfn);
      aim_ctx_destroy(ctx);
      return fail("aim_wfn_set_active_2rdm failed with status=" +
                  std::to_string(st2));
    }
  } else {
    aim_wfn_set_rhf_exchange_cumulant(raw_wfn);
  }

  DirectAimReport rep;
  rep.aim_version[0] = aim_version_major();
  rep.aim_version[1] = aim_version_minor();
  rep.aim_version[2] = aim_version_patch();
  rep.ortho_err = ortho_err;
  rep.perm_repaired = perm_repaired;
  rep.n_atoms = geom.n_atoms;

  if (!opts.out_wfx_path.empty()) {
    const int32_t wst = aim_wfn_write_wfx3(raw_wfn, opts.out_wfx_path.c_str());
    if (wst != AIM_OK) {
      aim_wfn_destroy(raw_wfn);
      aim_ctx_destroy(ctx);
      return fail("aim_wfn_write_wfx3 failed with status=" +
                  std::to_string(wst));
    }
  }

  if (!opts.out_h5_path.empty()) {
    int32_t hst = aim_h5_project_create(
        opts.out_h5_path.c_str(),
        wfn.title.empty() ? "QCMaquis AIM Direct" : wfn.title.c_str()
    );
    if (hst == AIM_OK) {
      hst = aim_h5_add_wfn_molecule(
          opts.out_h5_path.c_str(),
          opts.mol_id.empty() ? "mol0" : opts.mol_id.c_str(),
          raw_wfn,
          wfn.title.empty() ? "QCMaquis State" : wfn.title.c_str()
      );
    }
    if (hst == AIM_OK) {
      int32_t n_cps_h5 = 0;
      int32_t n_atoms_h5 = 0;
      hst = aim_h5_run_project(
          ctx, opts.out_h5_path.c_str(), opts.bie_mode, opts.populate_integrals,
          &n_cps_h5, &n_atoms_h5);
      rep.n_cps = n_cps_h5;
      rep.n_atoms = n_atoms_h5;
    }
    if (hst != AIM_OK && hst != AIM_ERR_CONVERGE) {
      aim_wfn_destroy(raw_wfn);
      aim_ctx_destroy(ctx);
      return fail("aim_h5_run_project failed with status=" +
                  std::to_string(hst));
    }
    rep.status = hst;
    if (!opts.out_wfx_path.empty()) {
      aim_wfx_augment_from_h5(
          opts.out_wfx_path.c_str(),
          opts.out_h5_path.c_str(),
          opts.out_wfx_path.c_str()
      );
    }
  } else {
    const int32_t max_cps = std::max<int32_t>(32, opts.max_cps);
    std::vector<aim_cp> cps(static_cast<std::size_t>(max_cps));
    const int32_t n_cp_res = aim_find_critical_points(
        ctx, raw_wfn, max_cps, cps.data(), rep.counts_nbrc, &rep.euler_poincare
    );
    if (n_cp_res < 0) {
      aim_wfn_destroy(raw_wfn);
      aim_ctx_destroy(ctx);
      return fail("aim_find_critical_points failed with status=" +
                  std::to_string(n_cp_res));
    }
    rep.n_cps = n_cp_res;

    std::vector<aim_atom_result> atoms(static_cast<std::size_t>(geom.n_atoms));
    double summary[8] = {0.0};
    const int32_t compute_bie = (opts.bie_mode != AIM_H5_BIE_OFF) ? 1 : 0;
    int32_t bst = aim_integrate_basins(
        ctx,
        raw_wfn,
        compute_bie,
        atoms.data(),
        &rep.delta_pair,
        summary
    );
    if (bst == AIM_ERR_UNSUPPORTED && opts.bie_mode == AIM_H5_BIE_AUTO) {
      bst = aim_integrate_basins(
          ctx,
          raw_wfn,
          0,
          atoms.data(),
          &rep.delta_pair,
          summary
      );
    }
    if (bst != AIM_OK && bst != AIM_ERR_CONVERGE) {
      aim_wfn_destroy(raw_wfn);
      aim_ctx_destroy(ctx);
      return fail("aim_integrate_basins failed with status=" +
                  std::to_string(bst));
    }
    rep.status = bst;
    rep.atoms.reserve(static_cast<std::size_t>(geom.n_atoms));
    for (int32_t a = 0; a < geom.n_atoms; ++a) {
      AimAtomSummary s;
      s.atom_index = atoms[a].atom_index;
      s.nuclear_charge = atoms[a].nuclear_charge;
      s.N = atoms[a].N;
      s.q = atoms[a].q;
      s.volume = atoms[a].volume;
      s.G = atoms[a].G;
      s.K = atoms[a].K;
      s.L = atoms[a].L;
      s.V_BIE = atoms[a].V_BIE;
      s.E_BIE = atoms[a].E_BIE;
      rep.total_N += s.N;
      rep.total_q += s.q;
      rep.total_G += s.G;
      rep.total_K += s.K;
      rep.total_L += s.L;
      if (std::isfinite(s.V_BIE)) rep.total_V_BIE += s.V_BIE;
      if (std::isfinite(s.E_BIE)) rep.total_E_BIE += s.E_BIE;
      rep.atoms.push_back(s);
    }
  }

  aim_wfn_destroy(raw_wfn);
  aim_ctx_destroy(ctx);
  if (report_out) *report_out = std::move(rep);
  return true;
}

bool run_direct_aim_prebo(
    const maquis::aim_export::AimPreBOWavefunction& wfn,
    const DirectAimOptions& opts,
    DirectPreBOAimReport* report_out,
    std::string* err_out
) {
  auto fail = [&](const std::string& msg) -> bool {
    if (err_out) *err_out = msg;
    return false;
  };
  if (wfn.species.empty()) {
    return fail("PreBO wavefunction contains no quantum species");
  }
  const int32_t rdm_norm =
      (wfn.rdm_norm == "UNIT") ? AIM_MC_NORM_UNIT : AIM_MC_NORM_PARTICLE_COUNTING;
  int32_t st = AIM_OK;
  aim_mc_state* mc = aim_mc_state_create(
      wfn.coordinate_frame.empty() ? "body_frame" : wfn.coordinate_frame.c_str(),
      rdm_norm,
      &st
  );
  if (!mc) {
    return fail("aim_mc_state_create failed with status=" + std::to_string(st));
  }

  aim_wfn* elec_wfn = nullptr;
  if (wfn.has_electronic) {
    const auto& eg = wfn.geom;
    const auto& eb = wfn.basis;
    const auto& ew = wfn.electronic_wfn;
    const int32_t* keith_ptr =
        eb.keith_type.empty() ? nullptr : eb.keith_type.data();
    const int32_t* lxyz_ptr = eb.lxyz.empty() ? nullptr : eb.lxyz.data();
    double ortho_err = 0.0;
    int32_t perm_rep = 0;
    int32_t wst = AIM_OK;
    elec_wfn = aim_wfn_create_raw_prims(
        eg.n_atoms,
        eg.nuclear_charges.data(),
        eg.coords_bohr.data(),
        eb.n_prims,
        eb.center_0based.data(),
        keith_ptr,
        lxyz_ptr,
        eb.exponents.data(),
        ew.n_mo,
        ew.mo_occ.data(),
        ew.mo_coeffs_re.data(),
        nullptr,
        1,
        &ortho_err,
        &perm_rep,
        &wst
    );
    if (!elec_wfn) {
      aim_mc_state_destroy(mc);
      return fail("aim_wfn_create_raw_prims (electronic) failed with status=" +
                  std::to_string(wst));
    }
    const int32_t ast = aim_mc_state_attach_electrons_wfn(mc, elec_wfn);
    if (ast != AIM_OK) {
      aim_mc_state_destroy(mc);
      aim_wfn_destroy(elec_wfn);
      return fail("aim_mc_state_attach_electrons_wfn failed with status=" +
                  std::to_string(ast));
    }
  }

  for (std::size_t idx = 0; idx < wfn.species.size(); ++idx) {
    const auto& sp = wfn.species[idx];
    if (sp.n_prims <= 0) {
      aim_mc_state_destroy(mc);
      if (elec_wfn) aim_wfn_destroy(elec_wfn);
      return fail("PreBO species " + sp.symbol + " has n_prims <= 0");
    }
    std::vector<int32_t> ptypes(static_cast<std::size_t>(sp.n_prims), 1);
    if (sp.lxyz.size() == static_cast<std::size_t>(sp.n_prims) * 3u) {
      for (int32_t p = 0; p < sp.n_prims; ++p) {
        const int32_t kt = maquis::aim_export::lxyz_to_keith_type(
            sp.lxyz[3 * p + 0], sp.lxyz[3 * p + 1], sp.lxyz[3 * p + 2]
        );
        ptypes[p] = (kt > 0) ? kt : 1;
      }
    }
    int32_t stat_code = AIM_MC_FERMION;
    if (sp.statistics == "BOSON") {
      stat_code = AIM_MC_BOSON;
    } else if (sp.statistics == "DISTINGUISHABLE") {
      stat_code = AIM_MC_DISTINGUISHABLE;
    }

    int32_t n_orb_use = sp.n_orb;
    const double* occ_ptr = sp.occ.empty() ? nullptr : sp.occ.data();
    const double* moc_ptr =
        sp.orb_coeffs.empty() ? nullptr : sp.orb_coeffs.data();
    const double* gprim_ptr = nullptr;
    if (n_orb_use <= 0 || !occ_ptr || !moc_ptr) {
      n_orb_use = 0;
      occ_ptr = nullptr;
      moc_ptr = nullptr;
      gprim_ptr = sp.rdm1.empty() ? nullptr : sp.rdm1.data();
    }

    const int32_t add_st = aim_mc_state_add_species_gto(
        mc,
        sp.symbol.c_str(),
        sp.mass_me,
        sp.charge,
        sp.spin,
        stat_code,
        sp.n_particles,
        sp.n_prims,
        sp.coords_bohr.data(),
        ptypes.data(),
        sp.exponents.data(),
        n_orb_use,
        occ_ptr,
        moc_ptr,
        gprim_ptr
    );
    if (add_st != AIM_OK) {
      aim_mc_state_destroy(mc);
      if (elec_wfn) aim_wfn_destroy(elec_wfn);
      return fail("aim_mc_state_add_species_gto failed for " + sp.symbol +
                  " with status=" + std::to_string(add_st));
    }

    if (sp.ea_n_e_orb > 0 && sp.ea_n_sp_orb > 0 && !sp.ea_2rdm.empty()) {
      const int32_t ea_st = aim_mc_state_set_species_ea_2rdm(
          mc,
          static_cast<int32_t>(idx),
          sp.ea_n_e_orb,
          sp.ea_n_sp_orb,
          sp.ea_2rdm.data()
      );
      if (ea_st != AIM_OK) {
        aim_mc_state_destroy(mc);
        if (elec_wfn) aim_wfn_destroy(elec_wfn);
        return fail("aim_mc_state_set_species_ea_2rdm failed for " +
                    sp.symbol + " with status=" + std::to_string(ea_st));
      }
    }
  }

  aim_mc_state_info info{};
  (void)aim_mc_state_get_info(mc, &info);
  DirectPreBOAimReport rep;
  rep.status = AIM_OK;
  rep.total_species = info.total_species;
  rep.n_quantum_species = info.n_quantum_species;
  rep.tr_gamma_mc = info.tr_gamma_mc;
  for (int32_t s = 0; s < info.total_species; ++s) {
    aim_mc_species_info sinfo{};
    if (aim_mc_state_get_species_info(mc, s, &sinfo) == AIM_OK) {
      DirectPreBOSpeciesReport sr;
      sr.symbol = sinfo.symbol;
      sr.tr_rdm1 = sinfo.tr_rdm1;
      sr.has_ea_2rdm = sinfo.has_ea_2rdm;
      sr.ea_n_e_orb = sinfo.ea_n_e_orb;
      sr.ea_n_sp_orb = sinfo.ea_n_sp_orb;
      sr.tr_ea_2rdm = sinfo.tr_ea_2rdm;
      rep.species.push_back(std::move(sr));
    }
  }

  if (!opts.out_wfx_path.empty()) {
    (void)maquis::aim_export::write_aim_wfx_prebo(
        opts.out_wfx_path, wfn, nullptr
    );
  }

  aim_mc_state_destroy(mc);
  if (elec_wfn) aim_wfn_destroy(elec_wfn);
  if (report_out) *report_out = std::move(rep);
  return true;
}

}  // namespace aim_direct
}  // namespace maquis

extern "C" int32_t qcmaquis_aim_direct_version(
    int32_t* major, int32_t* minor, int32_t* patch
) {
  if (major) *major = aim_version_major();
  if (minor) *minor = aim_version_minor();
  if (patch) *patch = aim_version_patch();
  return AIM_OK;
}

extern "C" int32_t qcmaquis_aim_direct_run_h5(
    const char* h5_path,
    int32_t n_threads,
    int32_t bie_mode,
    int32_t populate_integrals,
    int32_t* n_cps_out,
    int32_t* n_atoms_out
) {
  if (!h5_path) return AIM_ERR_ARG;
  aim_ctx* ctx = aim_ctx_create(AIM_EXEC_OPENMP, n_threads);
  if (!ctx) return AIM_ERR_NOMEM;
  int32_t n_cps = 0;
  int32_t n_atoms = 0;
  const int32_t st = aim_h5_run_project(
      ctx, h5_path, bie_mode, populate_integrals, &n_cps, &n_atoms
  );
  if (n_cps_out) *n_cps_out = n_cps;
  if (n_atoms_out) *n_atoms_out = n_atoms;
  aim_ctx_destroy(ctx);
  return st;
}

extern "C" int32_t qcmaquis_aim_direct_run_h5_with_energy_tolerance(
    const char* h5_path,
    int32_t n_threads,
    int32_t bie_mode,
    int32_t populate_integrals,
    double tol_energy_hartree,
    int32_t* n_cps_out,
    int32_t* n_atoms_out
) {
  if (!h5_path || !(tol_energy_hartree > 0.0) || !std::isfinite(tol_energy_hartree))
    return AIM_ERR_ARG;
  aim_ctx* ctx = aim_ctx_create(AIM_EXEC_OPENMP, n_threads);
  if (!ctx) return AIM_ERR_NOMEM;
  int32_t n_cps = 0;
  int32_t n_atoms = 0;
  int32_t st = aim_ctx_set_param_f64(ctx, "basin.energy_tol", tol_energy_hartree);
  if (st == AIM_OK) {
    st = aim_h5_run_project(
        ctx, h5_path, bie_mode, populate_integrals, &n_cps, &n_atoms);
  }
  if (n_cps_out) *n_cps_out = n_cps;
  if (n_atoms_out) *n_atoms_out = n_atoms;
  aim_ctx_destroy(ctx);
  return st;
}

extern "C" int32_t qcmaquis_aim_direct_mc_set_ea_2rdm(
    void* mc_state,
    int32_t quantum_species_idx,
    int32_t n_e_orb,
    int32_t n_sp_orb,
    const double* gamma_ea
) {
  return aim_mc_state_set_species_ea_2rdm(
      static_cast<aim_mc_state*>(mc_state),
      quantum_species_idx,
      n_e_orb,
      n_sp_orb,
      gamma_ea
  );
}
