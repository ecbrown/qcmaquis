/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#define BOOST_TEST_MAIN

#include <boost/test/included/unit_test.hpp>
#include "Fixtures/GASSCFFixture.h"
#include "dmrg/models/lattice/lattice.h"
#include "dmrg/models/model.h"
#include "dmrg/mp_tensors/mps_sectors.h"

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
