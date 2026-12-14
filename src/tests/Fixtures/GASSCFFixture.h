/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#ifndef TEST_GASSCF_FIXTURE_H
#define TEST_GASSCF_FIXTURE_H

#include "Fixtures/LiHFixture.h"
#include "dmrg/models/MolecularHamiltonians/gas_constraints.hpp"
#include "dmrg/models/MolecularHamiltonians/sa_gasscf_driver.hpp"

/**
 * @brief Fixture for DMRG-SA-GASSCF (N_GAS = 1..8) occupation constraints,
 *        inter-GAS rotations, and state-averaged RDM accumulation.
 */
struct GASSCFFixture : public LiHFixture {
  GASSCFFixture() : LiHFixture() {
    parametersGasLiH = parametersLiH;
    parametersGasLiH.set("symmetry", "su2u1");
    parametersGasLiH.set("n_gas", 2);
    parametersGasLiH.set("gas_spaces", "2,2");
    parametersGasLiH.set("gas_min", "1,0");
    parametersGasLiH.set("gas_max", "2,1");
    parametersGasLiH.set("gas_mode", "subspace");
    parametersGasLiH.set("gas_inter_rotations", true);
    parametersGasLiH.set("sa_nstates", 2);
    parametersGasLiH.set("sa_weights", "0.5,0.5");
    parametersGasLiH.set("MEASURE[1rdm]", 1);
    parametersGasLiH.set("MEASURE[2rdm]", 1);

    parametersEightGas.set("symmetry", "su2u1");
    parametersEightGas.set("L", 8);
    parametersEightGas.set("nelec", 8);
    parametersEightGas.set("spin", 0);
    parametersEightGas.set("n_gas", 8);
    parametersEightGas.set("gas_spaces", "1,1,1,1,1,1,1,1");
    parametersEightGas.set("gas_min", "1,1,1,1,0,0,0,0");
    parametersEightGas.set("gas_max", "2,2,2,2,1,1,1,1");
    parametersEightGas.set("gas_mode", "subspace");
    parametersEightGas.set("gas_inter_rotations", true);

    parametersPreBOGas.set("MODEL", "PreBO");
    parametersPreBOGas.set("symmetry", "nu1");
    parametersPreBOGas.set("PreBO_ParticleTypeVector", "2 1 1 1 1 1");
    parametersPreBOGas.set("PreBO_FermionOrBosonVector", "1 1 0 1 1 1");
    parametersPreBOGas.set("PreBO_OrbitalVector", "4 2 2 2 2 2");
    parametersPreBOGas.set("PreBO_InitialStateVector", "1 1 1 0 1 1 0 1 0 1 0");
    parametersPreBOGas.set("PreBO_SpeciesSymbols", "e-,H+,D+,T+,e+,mu-");
    parametersPreBOGas.set("PreBO_GAS_n_gas", "2,2,2,1,1,1");
    parametersPreBOGas.set("PreBO_GAS_spaces", "2,2;1,1;1,1;2;2;2");
    parametersPreBOGas.set("PreBO_GAS_min", "1,0;0,0;0,0;1;1;1");
    parametersPreBOGas.set("PreBO_GAS_max", "2,1;1,1;1,1;1;1;1");
    parametersPreBOGas.set("PreBO_GAS_mode", "subspace");
    parametersPreBOGas.set("PreBO_GAS_inter_rotations", true);
    parametersPreBOGas.set("sa_nstates", 2);
    parametersPreBOGas.set("sa_weights", "0.5,0.5");
  }

  DmrgParameters parametersGasLiH;
  DmrgParameters parametersEightGas;
  DmrgParameters parametersPreBOGas;
};

#endif
