/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#define BOOST_TEST_MAIN

#include <boost/test/included/unit_test.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>
#include "Fixtures/GASSCFFixture.h"
#include "dmrg/models/lattice/lattice.h"
#include "dmrg/models/model.h"
#include "dmrg/mp_tensors/mps_sectors.h"
#include "maquis_cinterface.h"
#ifdef QCMAQUIS_ENABLE_AIM_WFX
#include <fstream>
#include "dmrg/utils/aim_wfx_export.hpp"
#endif

BOOST_FIXTURE_TEST_CASE(TestGASSCFConstraintsAndRotations, GASSCFFixture) {
  // Verify N_GAS = 8 parsing and boundary sector filtering
  const auto cfg8 = maquis::gas::parse_gas_config(parametersEightGas, 8, 8);
  BOOST_CHECK_EQUAL(cfg8.n_gas, 8);
  BOOST_CHECK_EQUAL(cfg8.spaces.size(), 8u);
  BOOST_CHECK_EQUAL(cfg8.prefix_electron_bounds(4).first, 4);
  BOOST_CHECK_EQUAL(cfg8.prefix_electron_bounds(4).second, 8);

  // Inter-GAS rotations (GAS_I <-> GAS_J for I != J) with n_inact = 1, n_mo = 10
  const auto mask = maquis::gas::GasOrbitalRotationMask::build(1, 10, cfg8);
  BOOST_CHECK_EQUAL(mask.count_inter_gas_pairs(), 28u);

  // Verify GAS HF occupation construction
  const auto cfg2 = maquis::gas::parse_gas_config(parametersGasLiH, 4, 2);
  const auto hf = maquis::gas::build_gas_hf_occupations(cfg2, 0);
  BOOST_REQUIRE_EQUAL(hf.size(), 4u);
  std::vector<int> e_per_site(4, 0);
  for (int i = 0; i < 4; ++i) {
    e_per_site[i] = (hf[i] == 4) ? 2 : ((hf[i] == 2 || hf[i] == 3) ? 1 : 0);
  }
  BOOST_CHECK(maquis::gas::is_valid_gas_occupations(e_per_site, cfg2));

  // Verify state-averaged RDM accumulation for scalar and 4c complex
  maquis::gas::SAGasscfResult<double> sa_res;
  sa_res.n_states = 2;
  sa_res.n_active = 2;
  sa_res.weights = maquis::gas::parse_sa_weights(2, "0.25,0.75");
  maquis::gas::SAGasscfRootResult<double> r0, r1;
  r0.root_index = 0;
  r0.weight = sa_res.weights[0];
  r0.energy = -2.0;
  r0.rdm1 = {2.0, 0.0, 0.0, 0.0};
  r0.rdm2 = std::vector<double>(16, 1.0);
  r1.root_index = 1;
  r1.weight = sa_res.weights[1];
  r1.energy = -1.0;
  r1.rdm1 = {1.0, 0.0, 0.0, 1.0};
  r1.rdm2 = std::vector<double>(16, 3.0);
  sa_res.roots = {r0, r1};
  maquis::gas::accumulate_state_averaged_rdms(sa_res);
  BOOST_CHECK_CLOSE(sa_res.state_averaged_energy, -1.25, 1e-12);
  BOOST_CHECK_CLOSE(sa_res.sa_rdm1[0], 1.25, 1e-12);
  BOOST_CHECK_CLOSE(sa_res.sa_rdm1[3], 0.75, 1e-12);
  BOOST_CHECK_CLOSE(sa_res.sa_rdm2[0], 2.5, 1e-12);
}

BOOST_FIXTURE_TEST_CASE(TestPreBOGASSCFIntersection, GASSCFFixture) {
  const auto pcfg = maquis::gas::parse_prebo_gas_config(parametersPreBOGas);
  BOOST_CHECK_EQUAL(pcfg.n_species, 6);
  BOOST_CHECK_EQUAL(pcfg.total_sites, 14);
  BOOST_CHECK_EQUAL(pcfg.species_meta[0].symbol, "e-");
  BOOST_CHECK_EQUAL(pcfg.species_meta[1].symbol, "H+");
  BOOST_CHECK_EQUAL(pcfg.species_meta[2].symbol, "D+");
  BOOST_CHECK(!pcfg.species_meta[2].is_fermion);
  BOOST_CHECK_EQUAL(pcfg.species_meta[3].symbol, "T+");
  BOOST_CHECK_EQUAL(pcfg.species_meta[4].symbol, "e+");
  BOOST_CHECK_EQUAL(pcfg.species_meta[5].symbol, "mu-");

  const auto masks =
      pcfg.build_per_species_rotation_masks({0, 0, 0, 0, 0, 0}, {4, 2, 2, 2, 2, 2});
  BOOST_REQUIRE_EQUAL(masks.size(), 6u);
  BOOST_CHECK_EQUAL(masks[0].count_inter_gas_pairs(), 4u);
  BOOST_CHECK_EQUAL(masks[1].count_inter_gas_pairs(), 1u);
  BOOST_CHECK_EQUAL(masks[2].count_inter_gas_pairs(), 1u);

  maquis::gas::PreBOSAGasscfResult<double> prebo_sa;
  prebo_sa.n_states = 2;
  prebo_sa.weights = {0.25, 0.75};
  maquis::gas::PreBOSAGasscfRootResult<double> r0, r1;
  r0.root_index = 0;
  r0.weight = 0.25;
  r0.energy = -2.0;
  r1.root_index = 1;
  r1.weight = 0.75;
  r1.energy = -1.0;
  maquis::gas::PreBOSAGasscfSpeciesResult<double> sp0, sp1;
  sp0.species_index = 1;
  sp0.symbol = "H+";
  sp0.n_e_active = 2;
  sp0.n_active = 2;
  sp0.ea_2rdm = std::vector<double>(16, 1.0);
  sp1 = sp0;
  sp1.ea_2rdm = std::vector<double>(16, 3.0);
  r0.species = {sp0};
  r1.species = {sp1};
  prebo_sa.roots = {r0, r1};
  maquis::gas::accumulate_prebo_state_averaged_rdms(prebo_sa);
  BOOST_CHECK_CLOSE(prebo_sa.state_averaged_energy, -1.25, 1e-12);
  BOOST_CHECK_CLOSE(prebo_sa.sa_species[0].ea_2rdm[0], 2.5, 1e-12);
}

namespace {

// Exact spin-summed 2-RDM of a real many-electron state in a small spin-orbital Fock space,
// built by applying creation and annihilation operators. It does not depend on how QCMaquis
// stores or unpacks the measured elements, so it is an independent reference for them.
using Fock = std::vector<double>;

int fock_sign_below(unsigned det, int i) {
  int n = 0;
  for (int k = 0; k < i; ++k) n += static_cast<int>((det >> k) & 1u);
  return (n % 2) ? -1 : 1;
}

Fock fock_annihilate(const Fock& psi, int i) {
  Fock out(psi.size(), 0.0);
  for (unsigned d = 0; d < psi.size(); ++d) {
    if (((d >> i) & 1u) && psi[d] != 0.0) out[d ^ (1u << i)] += fock_sign_below(d, i) * psi[d];
  }
  return out;
}

Fock fock_create(const Fock& psi, int i) {
  Fock out(psi.size(), 0.0);
  for (unsigned d = 0; d < psi.size(); ++d) {
    if (!((d >> i) & 1u) && psi[d] != 0.0) out[d | (1u << i)] += fock_sign_below(d, i) * psi[d];
  }
  return out;
}

double fock_dot(const Fock& a, const Fock& b) {
  double s = 0.0;
  for (std::size_t k = 0; k < a.size(); ++k) s += a[k] * b[k];
  return s;
}

void fock_add_scaled(Fock& target, const Fock& source, double c) {
  for (std::size_t k = 0; k < target.size(); ++k) target[k] += c * source[k];
}

// Closed-shell determinant of n_occ doubly occupied orbitals; spin orbital 2 p + sigma.
Fock fock_closed_shell(int norb, int n_occ) {
  Fock psi(static_cast<std::size_t>(1) << (2 * norb), 0.0);
  psi[(1u << (2 * n_occ)) - 1u] = 1.0;
  return psi;
}

// Spin-adapted excitations of a closed-shell state.
Fock fock_single_excitation(const Fock& psi, int from, int to) {  // E_to,from / sqrt(2)
  Fock out(psi.size(), 0.0);
  for (int sg = 0; sg < 2; ++sg) {
    fock_add_scaled(out, fock_create(fock_annihilate(psi, 2 * from + sg), 2 * to + sg), 1.0 / std::sqrt(2.0));
  }
  return out;
}

Fock fock_double_excitation(const Fock& psi, int from, int to) {
  return fock_create(fock_create(fock_annihilate(fock_annihilate(psi, 2 * from), 2 * from + 1), 2 * to + 1), 2 * to);
}

std::vector<double> fock_exact_rdm2(const Fock& psi, int n) {  // PySCF order <p+ r+ s q>
  std::vector<double> g(static_cast<std::size_t>(n) * n * n * n, 0.0);
  for (int p = 0; p < n; ++p)
    for (int q = 0; q < n; ++q)
      for (int r = 0; r < n; ++r)
        for (int s = 0; s < n; ++s) {
          double v = 0.0;
          for (int sg = 0; sg < 2; ++sg)
            for (int tau = 0; tau < 2; ++tau) {
              const Fock bra = fock_annihilate(fock_annihilate(psi, 2 * p + sg), 2 * r + tau);
              const Fock ket = fock_annihilate(fock_annihilate(psi, 2 * q + sg), 2 * s + tau);
              v += fock_dot(bra, ket);
            }
          g[((static_cast<std::size_t>(p) * n + q) * n + r) * n + s] = v;
        }
  return g;
}

std::vector<double> fock_exact_rdm1(const Fock& psi, int n) {  // <q+ p>
  std::vector<double> g(static_cast<std::size_t>(n) * n, 0.0);
  for (int p = 0; p < n; ++p)
    for (int q = 0; q < n; ++q)
      for (int sg = 0; sg < 2; ++sg) {
        g[static_cast<std::size_t>(p) * n + q] +=
            fock_dot(fock_annihilate(psi, 2 * p + sg), fock_annihilate(psi, 2 * q + sg));
      }
  return g;
}

// The representatives QCMaquis measures (iterate_rdm_indices<F, 2>, bra == ket); tuple
// (a,b,c,d) is <a+ b+ c d> = dm2[a,d,b,c] in the PySCF order.
std::pair<std::vector<std::vector<int>>, std::vector<double>> measured_representatives(
    const std::vector<double>& dm2, int n
) {
  const auto element = [&](int a, int b, int c, int d) {
    return dm2[((static_cast<std::size_t>(a) * n + d) * n + b) * n + c];
  };
  std::pair<std::vector<std::vector<int>>, std::vector<double>> meas;
  for (int p1 = 0; p1 < n; ++p1)
    for (int p2 = p1; p2 < n; ++p2)
      for (int p3 = p1; p3 < n; ++p3)
        for (int p4 = p1; p4 < n; ++p4) {
          if (((p1 == p2) && (p3 > p4)) || ((p1 == p3) && (p2 > p4)) ||
              ((p1 == p4) && (p2 > p3))) {
            continue;
          }
          const double v = element(p1, p2, p3, p4);
          // the four equal elements the representative stands for
          BOOST_REQUIRE_SMALL(v - element(p2, p1, p4, p3), 1e-13);
          BOOST_REQUIRE_SMALL(v - element(p3, p4, p1, p2), 1e-13);
          BOOST_REQUIRE_SMALL(v - element(p4, p3, p2, p1), 1e-13);
          meas.first.push_back({p1, p2, p3, p4});
          meas.second.push_back(v);
        }
  return meas;
}

double max_abs_difference(const std::vector<double>& a, const std::vector<double>& b) {
  BOOST_REQUIRE_EQUAL(a.size(), b.size());
  double m = 0.0;
  for (std::size_t k = 0; k < a.size(); ++k) m = std::max(m, std::abs(a[k] - b[k]));
  return m;
}

void check_unpack(const Fock& psi, int n, int n_electrons) {
  const auto dm2 = fock_exact_rdm2(psi, n);
  const auto dm1 = fock_exact_rdm1(psi, n);
  double trace = 0.0;
  for (int p = 0; p < n; ++p) trace += dm1[static_cast<std::size_t>(p) * n + p];
  BOOST_CHECK_SMALL(trace - n_electrons, 1e-12);
  const auto meas = measured_representatives(dm2, n);
  const auto unpacked = maquis::gas::unpack_2rdm_dense_chemist<double>(n, meas);
  BOOST_CHECK_SMALL(max_abs_difference(unpacked, dm2), 1e-13);
}

}  // namespace

// The scalar unpacker sets the four equal elements of each measured representative and no
// other element. An extra pair-swapped image is exact for two-electron singlets only; for a
// closed-shell state of four or more electrons it changes the tensor while the trace and the
// one-index contraction still pass, so the elements are compared one by one.
BOOST_AUTO_TEST_CASE(TestUnpack2RdmFromMeasuredRepresentatives) {
  // N = 2 reference
  check_unpack(fock_closed_shell(3, 1), 3, 2);
  // N = 4, closed-shell determinant and correlated singlets (double and single excitations)
  check_unpack(fock_closed_shell(4, 2), 4, 4);
  {
    Fock psi = fock_closed_shell(3, 2);
    const Fock ref = psi;
    for (double& v : psi) v *= std::cos(0.35);
    fock_add_scaled(psi, fock_double_excitation(ref, 1, 2), std::sin(0.35));
    check_unpack(psi, 3, 4);
  }
  {
    Fock psi = fock_closed_shell(4, 2);
    const Fock ref = psi;
    for (double& v : psi) v *= 0.8;
    fock_add_scaled(psi, fock_double_excitation(ref, 1, 2), 0.3);
    fock_add_scaled(psi, fock_single_excitation(ref, 1, 3), 0.4);
    fock_add_scaled(psi, fock_double_excitation(ref, 0, 3), -0.2);
    const double norm = std::sqrt(fock_dot(psi, psi));
    for (double& v : psi) v /= norm;
    check_unpack(psi, 4, 4);
  }
  // N = 6
  check_unpack(fock_closed_shell(5, 3), 5, 6);
  {
    Fock psi = fock_closed_shell(4, 3);
    const Fock ref = psi;
    for (double& v : psi) v *= 0.9;
    fock_add_scaled(psi, fock_double_excitation(ref, 2, 3), 0.35);
    fock_add_scaled(psi, fock_single_excitation(ref, 1, 3), 0.2);
    const double norm = std::sqrt(fock_dot(psi, psi));
    for (double& v : psi) v /= norm;
    check_unpack(psi, 4, 6);
  }
}

// The sweeps do not apply occupation restrictions, so more than one GAS subspace is refused, by name.
BOOST_AUTO_TEST_CASE(TestMoreThanOneGasSubspaceIsRefused) {
  const auto refusal = [](const std::runtime_error& e) { return std::string(e.what()) == maquis::gas::kGasRefusal; };
  DmrgParameters parms;
  maquis::gas::refuse_gas_restrictions(parms);
  parms.set("n_gas", 1);
  maquis::gas::refuse_gas_restrictions(parms);
  parms.set("n_gas", 2);
  BOOST_CHECK_EXCEPTION(maquis::gas::refuse_gas_restrictions(parms), std::runtime_error, refusal);

  DmrgParameters prebo;
  prebo.set("PreBO_GAS_n_gas", "1,1");
  maquis::gas::refuse_gas_restrictions(prebo);
  prebo.set("PreBO_GAS_n_gas", "1,2");
  BOOST_CHECK_EXCEPTION(maquis::gas::refuse_gas_restrictions(prebo), std::runtime_error, refusal);

  const int spaces[] = {2, 2}, gas_min[] = {3, 0}, gas_max[] = {4, 4}, n_gas[] = {2};
  BOOST_CHECK_EXCEPTION(qcmaquis_interface_set_gas(2, spaces, gas_min, gas_max, true), std::runtime_error, refusal);
  BOOST_CHECK_EXCEPTION(qcmaquis_interface_set_prebo_gas(1, n_gas, "2,2", "3,0", "4,4", "e-", true),
                        std::runtime_error, refusal);
}

#ifdef QCMAQUIS_ENABLE_AIM_WFX
// No state is GAS restricted, so the C++ exporters refuse to label one, before writing anything.
BOOST_AUTO_TEST_CASE(TestExportersRefuseGasLabels) {
  namespace aim = maquis::aim_export;
  const aim::AimGeometry geom{};
  const aim::AimPrimitiveBasis basis{};
  aim::AimScalarWavefunction scalar{};
  aim::AimSpinor4cWavefunction spinor{};
  aim::AimPreBOWavefunction prebo{};
  scalar.gas_spec_text = spinor.gas_spec_text = prebo.gas_spec_text = "2 2";
  const std::string path = "gas_refused.wfx";
  std::string err1, err2, err3;
  BOOST_CHECK(!aim::write_aim_wfx_1c(path, geom, basis, scalar, &err1));
  BOOST_CHECK(!aim::write_aim_wfx_4c(path, geom, basis, spinor, &err2));
  BOOST_CHECK(!aim::write_aim_wfx_prebo(path, prebo, &err3));
  for (const auto& err : {err1, err2, err3}) BOOST_CHECK(err.find("GAS labels are refused") != std::string::npos);
  BOOST_CHECK(!std::ifstream(path).good());
}
#endif
