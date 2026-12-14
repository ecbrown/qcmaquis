/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#define BOOST_TEST_MAIN

#include <boost/test/included/unit_test.hpp>
#include "Fixtures/GASSCFFixture.h"
#include "dmrg/models/lattice/PreBOLattice.hpp"
#include "dmrg/mp_tensors/mps_sectors.h"

BOOST_FIXTURE_TEST_CASE(TestPreBOLatticeAndSectorFiltering, GASSCFFixture) {
  PreBOLattice lat(parametersPreBOGas);
  const auto syms = lat.get_prop<std::vector<std::string>>("species_symbols");
  BOOST_REQUIRE_EQUAL(syms.size(), 6u);
  BOOST_CHECK_EQUAL(syms[0], "e-");
  BOOST_CHECK_EQUAL(syms[2], "D+");
  BOOST_CHECK_EQUAL(syms[5], "mu-");

  const auto pcfg = maquis::gas::parse_prebo_gas_config(parametersPreBOGas);
  const auto b2 = pcfg.prefix_species_bounds(0, 2);
  BOOST_CHECK_EQUAL(b2.first, 1);
  BOOST_CHECK_EQUAL(b2.second, 2);

  // Verify NU1 bond sector filtering preserves valid GAS sectors
  DmrgParameters small_prebo;
  small_prebo.set("MODEL", "PreBO");
  small_prebo.set("symmetry", "nu1");
  small_prebo.set("PreBO_ParticleTypeVector", "2 1");
  small_prebo.set("PreBO_FermionOrBosonVector", "1 1");
  small_prebo.set("PreBO_OrbitalVector", "4 2");
  small_prebo.set("PreBO_InitialStateVector", "1 1 1 0");
  small_prebo.set("PreBO_SpeciesSymbols", "e-,H+");
  small_prebo.set("PreBO_GAS_n_gas", "2,2");
  small_prebo.set("PreBO_GAS_spaces", "2,2;1,1");
  small_prebo.set("PreBO_GAS_min", "1,0;0,0");
  small_prebo.set("PreBO_GAS_max", "2,1;1,1");
  const auto small_cfg = maquis::gas::parse_prebo_gas_config(small_prebo);
  BOOST_CHECK_EQUAL(small_cfg.n_species, 2);
  BOOST_CHECK_EQUAL(small_cfg.prefix_species_bounds(0, 2).first, 1);
  BOOST_CHECK_EQUAL(small_cfg.prefix_species_bounds(0, 2).second, 2);
}
