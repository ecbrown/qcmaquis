/**
 * @file
 * @copyright This code is licensed under the 3-clause BSD license.
 *            Copyright ETH Zurich, Department of Chemistry and Applied
 * Biosciences, Reiher Group. See LICENSE.txt for details.
 */

#include "maquis_dmrg.h"
#include <complex>
#include <utility>

#include "dmrg/sim/symmetry_factory.h"
#include "dmrg/sim/matrix_types.h"
#include "dmrg/sim/interface_sim.h"
#include "dmrg/utils/DmrgParameters.h"
#include "dmrg/models/measurements/chementropy.h"
#include "dmrg/models/MolecularHamiltonians/sa_gasscf_driver.hpp"
#ifdef QCMAQUIS_ENABLE_AIM_WFX
#include "dmrg/utils/aim_wfx_export.hpp"
#endif
#ifdef QCMAQUIS_ENABLE_AIM_H5
#include "dmrg/utils/aim_h5_export.hpp"
#endif

namespace maquis {
#if defined(HAVE_SU2U1PG)
using SU2U1grp = SU2U1PG;
using TwoU1grp = TwoU1PG;
#elif defined(HAVE_SU2U1)
typedef SU2U1 SU2U1grp;
typedef TwoU1 TwoU1grp;
#endif

template <class ScalarType>
struct simulation_traits {
  using shared_ptr =
      std::shared_ptr<abstract_interface_sim<tmatrix<ScalarType>>>;
  template <class SymmGroup>
  struct F {
    using type = interface_sim<tmatrix<ScalarType>, SymmGroup>;
  };
};

template <typename ScalarType, Hamiltonian HamiltonianType>
struct DMRGInterface<ScalarType, HamiltonianType>::Impl {
  using sim_ptr = typename simulation_traits<ScalarType>::shared_ptr;
  sim_ptr sim;

  Impl(sim_ptr sim_) : sim(std::move(sim_)) {};
  ~Impl() = default;
};

template <typename ScalarType, Hamiltonian HamiltonianType>
DMRGInterface<ScalarType, HamiltonianType>::DMRGInterface(DmrgParameters& parms_
)
    : parms(parms_),
      impl_(new Impl(::dmrg::symmetry_factory<simulation_traits<ScalarType>>(
          parms_, parms_
      ))){};

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::run(const std::string& sim_type
) {
  try {
    impl_->sim->run(sim_type);
  } catch (std::exception& e) {
    maquis::cerr << "Exception thrown!" << std::endl;
    maquis::cerr << e.what() << std::endl;
    exit(1);
  }
}

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::optimize() {
  try {
    impl_->sim->run("optimize");
  } catch (std::exception& e) {
    maquis::cerr << "Exception thrown!" << std::endl;
    maquis::cerr << e.what() << std::endl;
    exit(1);
  }
}

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::evolve() {
  try {
    impl_->sim->run("evolve");
  } catch (std::exception& e) {
    maquis::cerr << "Exception thrown!" << std::endl;
    maquis::cerr << e.what() << std::endl;
    exit(1);
  }
}

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::run_measure() {
  try {
    impl_->sim->run_measure();
  } catch (std::exception& e) {
    maquis::cerr << "Exception thrown!" << std::endl;
    maquis::cerr << e.what() << std::endl;
    exit(1);
  }
}

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::runInversePowerIteration() {
  try {
    impl_->sim->run("ipi");
  } catch (std::exception& e) {
    maquis::cerr << "Exception thrown!" << std::endl;
    maquis::cerr << e.what() << std::endl;
    exit(1);
  }
}

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::runFEAST() {
  try {
    impl_->sim->run("feast");
  } catch (std::exception& e) {
    maquis::cerr << "Exception thrown!" << std::endl;
    maquis::cerr << e.what() << std::endl;
    throw;
    // exit(1);
  }
}

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::runTranscorrelated() {
  try {
    impl_->sim->run("transcorrelated");
  } catch (std::exception& e) {
    maquis::cerr << "Exception thrown!" << std::endl;
    maquis::cerr << e.what() << std::endl;
    throw;
  }
}

template <typename ScalarType, Hamiltonian HamiltonianType>
ScalarType DMRGInterface<ScalarType, HamiltonianType>::energy() {
  return impl_->sim->get_energy();
}

template <typename ScalarType, Hamiltonian HamiltonianType>
ScalarType DMRGInterface<ScalarType, HamiltonianType>::energyFEAST(int iState) {
  return impl_->sim->getFEASTEnergy(iState);
}

template <typename ScalarType, Hamiltonian HamiltonianType>
ScalarType DMRGInterface<ScalarType, HamiltonianType>::getCICoefficient(
    std::string determinantString
) {
  return impl_->sim->getCICoefficient(determinantString);
}

template <typename ScalarType, Hamiltonian HamiltonianType>
results_collector&
DMRGInterface<ScalarType, HamiltonianType>::get_iteration_results() {
  return impl_->sim->get_iteration_results();
}

template <typename ScalarType, Hamiltonian HamiltonianType>
int DMRGInterface<ScalarType, HamiltonianType>::get_last_sweep() {
  return impl_->sim->get_last_sweep();
}

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::measure() {
  measurements_ = impl_->sim->measure_out();
#ifdef QCMAQUIS_ENABLE_AIM_WFX
  if (const char* exp_dir = std::getenv("QCMAQUIS_AIM_EXPORT_DIR")) {
    if (*exp_dir && parms.is_set("L")) {
      const int n_orb = parms["L"].template as<int>();
      double n_elec = 0.0;
      if (parms.is_set("nelec")) {
        n_elec = parms["nelec"].template as<double>();
      } else if (parms.is_set("u1_total_charge1") &&
                 parms.is_set("u1_total_charge2")) {
        n_elec = parms["u1_total_charge1"].template as<double>() +
                 parms["u1_total_charge2"].template as<double>();
      }
      const std::string sym =
          parms.is_set("symmetry") ? parms["symmetry"].str() : "su2u1pg";
      const bool is_rel = (sym == "u1dg");
      auto to_re = [](const ScalarType& v) -> double {
        if constexpr (std::is_same_v<ScalarType, std::complex<double>> ||
                      std::is_same_v<ScalarType, std::complex<float>>) {
          return static_cast<double>(std::real(v));
        } else {
          return static_cast<double>(v);
        }
      };
      auto to_im = [](const ScalarType& v) -> double {
        if constexpr (std::is_same_v<ScalarType, std::complex<double>> ||
                      std::is_same_v<ScalarType, std::complex<float>>) {
          return static_cast<double>(std::imag(v));
        } else {
          return 0.0;
        }
      };
      std::vector<double> r1_re, r1_im, r2_re, r2_im;
      auto it1 = measurements_.find("oneptdm");
      if (it1 != measurements_.end()) {
        auto d1 = maquis::gas::unpack_1rdm_dense<ScalarType>(n_orb, it1->second);
        r1_re.resize(d1.size());
        r1_im.resize(d1.size());
        for (std::size_t k = 0; k < d1.size(); ++k) {
          r1_re[k] = to_re(d1[k]);
          r1_im[k] = to_im(d1[k]);
        }
      }
      auto it2 = measurements_.find("twoptdm");
      if (it2 != measurements_.end()) {
        auto d2 = maquis::gas::unpack_2rdm_dense_chemist<ScalarType>(
            n_orb, it2->second, is_rel
        );
        r2_re.resize(d2.size());
        r2_im.resize(d2.size());
        for (std::size_t k = 0; k < d2.size(); ++k) {
          r2_re[k] = to_re(d2[k]);
          r2_im[k] = to_im(d2[k]);
        }
      }
      const std::string tag =
          parms.is_set("resultfile") ? parms["resultfile"].str() : "qcmaquis";
<<<<<<< HEAD
      if (sym == "nu1" && parms.is_set("PreBO_ParticleTypeVector") &&
          parms.is_set("PreBO_OrbitalVector")) {
        const auto pcfg = maquis::gas::parse_prebo_gas_config(parms);
        maquis::aim_export::AimPreBOWavefunction wp;
        wp.title = "QCMaquis PreBO-SA-GASSCF " + tag;
        const double n_s = maquis::aim_export::cartesian_gto_norm(1.0, 0, 0, 0);
        const int32_t ne_orb =
            pcfg.species_meta.empty()
                ? 0
                : static_cast<int32_t>(pcfg.species_meta[0].n_orbitals);
        auto it_ea = measurements_.find("ea_twoptdm");
        for (int s = 0; s < pcfg.n_species; ++s) {
          const auto& meta = pcfg.species_meta[s];
          maquis::aim_export::AimPreBOSpecies sp;
          sp.symbol = meta.symbol;
          sp.mass_me = meta.mass_me;
          sp.charge = meta.charge;
          sp.spin = meta.spin;
          sp.statistics = meta.is_fermion ? "FERMION" : "BOSON";
          sp.n_particles = static_cast<double>(meta.n_particles);
          sp.n_prims = static_cast<int32_t>(meta.n_orbitals);
          sp.coords_bohr.assign(static_cast<std::size_t>(sp.n_prims) * 3u, 0.0);
          sp.lxyz.assign(static_cast<std::size_t>(sp.n_prims) * 3u, 0);
          sp.exponents.assign(static_cast<std::size_t>(sp.n_prims), 1.0);
          sp.mo_prim_coeffs.assign(
              static_cast<std::size_t>(sp.n_prims) * sp.n_prims, 0.0
          );
          for (int32_t i = 0; i < sp.n_prims; ++i) {
            sp.coords_bohr[3 * i + 2] = static_cast<double>(i) * 100.0;
            sp.mo_prim_coeffs[static_cast<std::size_t>(i) * sp.n_prims + i] = n_s;
          }
          if (it1 != measurements_.end()) {
            sp.rdm1.assign(
                static_cast<std::size_t>(sp.n_prims) * sp.n_prims, 0.0
            );
            const auto& lbls = it1->second.first;
            const auto& vals = it1->second.second;
            for (std::size_t k = 0; k < lbls.size(); ++k) {
              if (lbls[k].size() >= 3 && lbls[k][0] == s) {
                const int p = lbls[k][1];
                const int q = lbls[k][2];
                if (p >= 0 && p < sp.n_prims && q >= 0 && q < sp.n_prims) {
                  const double v = to_re(vals[k]);
                  sp.rdm1[static_cast<std::size_t>(p) * sp.n_prims + q] = v;
                  sp.rdm1[static_cast<std::size_t>(q) * sp.n_prims + p] = v;
                }
              }
            }
          }
          if (s > 0 && it_ea != measurements_.end() && ne_orb > 0 &&
              sp.n_prims > 0) {
            sp.ea_n_e_orb = ne_orb;
            sp.ea_n_sp_orb = sp.n_prims;
            const std::size_t ne2 =
                static_cast<std::size_t>(ne_orb) * ne_orb;
            const std::size_t na2 =
                static_cast<std::size_t>(sp.n_prims) * sp.n_prims;
            sp.ea_2rdm.assign(ne2 * na2, 0.0);
            const auto& lbls = it_ea->second.first;
            const auto& vals = it_ea->second.second;
            for (std::size_t k = 0; k < lbls.size(); ++k) {
              if (lbls[k].size() >= 6 && lbls[k][0] == 0 && lbls[k][1] == s) {
                const int p = lbls[k][2], q = lbls[k][3];
                const int r = lbls[k][4], u = lbls[k][5];
                if (p >= 0 && p < ne_orb && q >= 0 && q < ne_orb &&
                    r >= 0 && r < sp.n_prims && u >= 0 && u < sp.n_prims) {
                  sp.ea_2rdm[(((static_cast<std::size_t>(p) * ne_orb + q) *
                               sp.n_prims +
                               r) *
                              sp.n_prims) +
                             u] = to_re(vals[k]);
                }
              }
            }
          }
          wp.species.push_back(std::move(sp));
        }
        maquis::aim_export::maybe_export_prebo_aim_wfx_from_env(tag, wp);
#ifdef QCMAQUIS_ENABLE_AIM_H5
        maquis::aim_export::maybe_export_prebo_aim_h5_from_env(tag, wp);
#endif
      } else {
        maquis::aim_export::maybe_export_aim_wfx_from_env(
            tag, n_orb, n_elec, to_re(this->energy()), sym, r1_re, r1_im,
            r2_re, r2_im
        );
#ifdef QCMAQUIS_ENABLE_AIM_H5
        maquis::aim_export::maybe_export_aim_h5_from_env(
            tag, n_orb, n_elec, to_re(this->energy()), sym, r1_re, r1_im,
            r2_re, r2_im
        );
#endif
      }
    }
  }
#endif
}

// #ifdef TRANSCORR_INTEGRALSC
template <class V, Hamiltonian HamiltonianType>
void DMRGInterface<V, HamiltonianType>::update_tc_integrals(
    const tc_integral_map& integrals
) {
  impl_->sim->update_tc_integrals(integrals);
}
// #endif

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::update_integrals(
    const integral_map<ScalarType>& integrals
) {
  impl_->sim->update_integrals(integrals);
}

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::update_integrals(
    std::string fileName
) {
  impl_->sim->update_integrals(fileName);
}
template <typename ScalarType, Hamiltonian HamiltonianType>
std::string DMRGInterface<ScalarType, HamiltonianType>::fiedler_order(
    int n_states, const std::vector<std::vector<int>>& hf_occupations,
    std::string checkpoint_name
) {
  results_map_type tmp_measurements = measurements_;
  DmrgParameters tmp_parms = parms;
  std::string ordering =
      impl_->sim->get_fiedler_order(n_states, hf_occupations, checkpoint_name);
  measurements_ = tmp_measurements;
  parms = tmp_parms;
  std::cout << "Fiedler order: " << ordering << "\n";
  return ordering;
}

template <typename ScalarType, Hamiltonian HamiltonianType>
const typename DMRGInterface<ScalarType, HamiltonianType>::results_map_type&
DMRGInterface<ScalarType, HamiltonianType>::measurements() {
  if (measurements_.empty()) {
    measure();
  }
  // This is probably not going to work if we call optimize() several times
  // TODO: handle also these cases!
  return measurements_;
};

template <typename ScalarType, Hamiltonian HamiltonianType>
const typename DMRGInterface<
    ScalarType, HamiltonianType>::meas_with_results_type&
DMRGInterface<ScalarType, HamiltonianType>::mutinf() {
  return measurements().at("mutinf");
}

// TODO: This does not work for 2U1/2U1PG symmetry because "oneptdm" measurement
// is not recognised by the model! Fix the model to recognise it!
template <typename ScalarType, Hamiltonian HamiltonianType>
const typename DMRGInterface<
    ScalarType, HamiltonianType>::meas_with_results_type&
DMRGInterface<ScalarType, HamiltonianType>::onerdm() {
  return measurements().at("oneptdm");
}

template <typename ScalarType, Hamiltonian HamiltonianType>
const typename DMRGInterface<
    ScalarType, HamiltonianType>::meas_with_results_type&
DMRGInterface<ScalarType, HamiltonianType>::onespdm() {
  return measurements().at("oneptspdm");
}

template <typename ScalarType, Hamiltonian HamiltonianType>
const typename DMRGInterface<
    ScalarType, HamiltonianType>::meas_with_results_type&
DMRGInterface<ScalarType, HamiltonianType>::twordm() {
  return measurements().at("twoptdm");
}

template <typename ScalarType, Hamiltonian HamiltonianType>
const typename DMRGInterface<
    ScalarType, HamiltonianType>::meas_with_results_type&
DMRGInterface<ScalarType, HamiltonianType>::threerdm() {
  parms.set("MEASURE[3rdm]", 1);  // required for 3-RDM measurement
  return measurements().at("threeptdm");
}

template <typename ScalarType, Hamiltonian HamiltonianType>
const typename DMRGInterface<
    ScalarType, HamiltonianType>::meas_with_results_type&
DMRGInterface<ScalarType, HamiltonianType>::fourrdm() {
  parms.set("MEASURE[4rdm]", 1);  // required for 4-RDM measurement
  return measurements().at("fourptdm");
}

template <typename ScalarType, Hamiltonian HamiltonianType>
const typename DMRGInterface<
    ScalarType, HamiltonianType>::meas_with_results_type&
DMRGInterface<ScalarType, HamiltonianType>::getMeasurement(std::string measName
) {
  if (measurements().find(measName) == measurements().end()) {
    throw std::runtime_error("Measurement not available!");
  }
  return measurements().at(measName);
}

#define measure_and_save_rdm(N)                     \
  BaseParameters meas_parms = parms.measurements(); \
  parms.erase_measurements();                       \
  parms.set("MEASURE[" #N "rdm]", 1);               \
  impl_->sim->run_measure();                        \
  parms.erase_measurements();                       \
  parms << meas_parms

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::measure_and_save_3rdm() {
  measure_and_save_rdm(3);
}

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::measure_and_save_4rdm() {
  // Clear all unnecessary measurements before running 4-RDM measurement
  // FIXME: clearing parms here has NO EFFECT on the measurements! This has to
  // be changed in another way! For now the measurements are modified in
  // maquis_cinterface.cpp, but it won't work if DMRGInterface is called
  // directly! Back up measurements
  measure_and_save_rdm(4);
}

#undef measure_and_save_rdm

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::measure_and_save_trans3rdm(
    const std::string& bra_name
) {
  BaseParameters meas_parms = parms.measurements();
  parms.erase_measurements();
  parms.set("MEASURE[trans3rdm]", bra_name);
  impl_->sim->run_measure();
  parms.erase_measurements();
  parms << meas_parms;
}

template <typename ScalarType, Hamiltonian HamiltonianType>
DMRGInterface<ScalarType, HamiltonianType>::~DMRGInterface() = default;

template <typename ScalarType, Hamiltonian HamiltonianType>
ScalarType DMRGInterface<ScalarType, HamiltonianType>::overlap(
    const std::string& aux_mps_name
) {
  return impl_->sim->get_overlap(aux_mps_name);
}

template <typename ScalarType, Hamiltonian HamiltonianType>
void DMRGInterface<ScalarType, HamiltonianType>::dump_parameters(
    const std::string& file
) {
  std::ofstream fs(file);
  fs << parms;
}

// Explicit template instantiation
template class DMRGInterface<double>;
template class DMRGInterface<std::complex<double>>;
// Check if these should be there
template class DMRGInterface<double, Hamiltonian::PreBO>;
template class DMRGInterface<double, Hamiltonian::VibrationalNMode>;
template class DMRGInterface<double, Hamiltonian::VibrationalCanonical>;
template class DMRGInterface<double, Hamiltonian::Vibronic>;
template class DMRGInterface<double, Hamiltonian::Excitonic>;
}  // namespace maquis
