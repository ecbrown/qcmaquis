/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#ifndef MAQUIS_DMRG_AIM_H5_EXPORT_HPP
#define MAQUIS_DMRG_AIM_H5_EXPORT_HPP

#include <string>
#include <vector>

#include "dmrg/utils/aim_wfx_export.hpp"

namespace maquis {
namespace aim_export {

bool write_aim_h5_1c(
    const std::string& path,
    const AimGeometry& geom,
    const AimPrimitiveBasis& basis,
    const AimScalarWavefunction& wfn,
    std::string* err_out = nullptr
);

bool write_aim_h5_4c(
    const std::string& path,
    const AimGeometry& geom,
    const AimPrimitiveBasis& basis,
    const AimSpinor4cWavefunction& wfn,
    std::string* err_out = nullptr
);

bool write_aim_h5_prebo(
    const std::string& path,
    const AimPreBOWavefunction& wfn,
    std::string* err_out = nullptr
);

void maybe_export_aim_h5_from_env(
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

void maybe_export_prebo_aim_h5_from_env(
    const std::string& tag,
    const AimPreBOWavefunction& prebo_wfn
);

}  // namespace aim_export
}  // namespace maquis

#endif
