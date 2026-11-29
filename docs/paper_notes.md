# Paper Notes

Source: Jiang et al., *Boltz-Flow: Generating High-Quality Robot Action from Boltzmann Machine*, arXiv:2611.31038v1, submitted 2026-11-23. The main text was reviewed at Sections 2, 3.1-3.3, 4.1, 4.3, and 4.6. The supplementary PDF/source and author implementation have not yet been obtained; details absent from the main text remain unresolved.

## Symbols and module mapping

| Paper symbol | Meaning and shape | Local module / status |
|---|---|---|
| `o_t, l` | Observation and language instruction | Frozen policy/condition encoder adapter; not available yet |
| `z=f_phi(o_t,l)` | Visible CBM condition, shape `V` | `ConditionEncoder` integration pending checkpoint |
| `h` | Binary hidden state, shape `N_h` | `boltzflow` binary vectors |
| `E=-x^T b-x^T Q x` | CBM energy, `x=[z;h]` | `cbm_energy` |
| `alpha, beta` | Hidden QUBO linear and pair coefficients | `binary_quadratic_from_full` |
| `s=2h-1` | Ising spin | `ising_from_qubo` |
| `H,d_a,d_e,B_q` | Horizon, policy action dimensions, modeled dimensions, Gray bits | schema/config pending policy inspection |
| `epsilon(h)` | Gray-decoded midpoint Gaussian quantile noise | `decode_gray_noise` |
| `G_theta(o,l;epsilon)` | Frozen flow integration, 10 Euler steps in controlled comparison | OpenPI adapter pending compatible policy and assets |
| `e_k, w_k, p_k, L` | Candidate error, target/model distributions, listwise CE | `listwise_loss` (numerical reference; gradient training pending) |
| `M` | Candidate count | Paper main text does not specify; awaiting supplement/code |

## Formula and convention notes

The full quadratic equation in Eq. (3) permits a nonsymmetric `Q`; only its symmetric part affects `x^T Q x`. The reduction in this implementation includes both visible-hidden directions, hidden diagonal terms (`h_i^2=h_i`), and combined off-diagonal terms. Exact enumeration tests verify the reduction without assuming symmetric weights.

The affine bit-spin conversion is exact up to the returned additive constant. The implementation uses the upper-triangular pair coefficient once. Tests compare complete energies for every assignment in small systems.

The main text specifies Gray-code groups and midpoint Gaussian quantiles but not bit endianness or within-group ordering. The current codec defines each group MSB-first and uses the standard reflected Gray integer convention. This is an explicit local convention, not a claim about the authors' implementation. It must be compared against supplement or source before full reproduction.

The paper says the non-modeled dimensions use independent standard Gaussian values but does not detail seed plumbing. The codec accepts them from the process RNG today; future training/evaluation APIs must pass an explicit generator for reproducibility.

**OpenPI interface mismatch requiring adapter confirmation:** the pinned OpenPI `pi05_libero` config sets horizon 10 but inherits `Pi0Config.action_dim=32`; `Pi0.sample_actions` requires noise shaped `[batch,10,32]`. `LiberoOutputs` returns only the first 7 action coordinates after integration. The paper defines its LIBERO source over `d_a=7` and `N_h=10*7*14=980`. Therefore a compatible adapter must produce 32-D internal noise, Gray-code only the paper's selected 7 coordinates, and supply independent standard-normal values for the remaining 25 dimensions, unless author code demonstrates another policy configuration. Do not conclude from the wrapper's 7-D output that model noise is 7-D.

Candidate error standardization is within each candidate set, using population standard deviation and an epsilon added to the denominator. The paper does not specify epsilon, `T_e`, regularizer form, candidate count, or candidate mixing ratio in the main text. These remain implementation parameters, not attributed paper settings.

## Experimental facts used for planning

- Sec. 4.1 reports 40 LIBERO tasks and 50 rollouts per task (2,000 total), and 50 RoboTwin 2.0 bimanual tasks with 100 rollouts per task in each Clean/Random setting.
- Controlled OpenPI comparisons use ten Euler integration steps and set prediction/execution horizons to 10.
- LIBERO uses `H=10`, `d_a=7`, and `B_q=14` for `N_h=980`; RoboTwin uses `d_a=14`, `B_q=7`, also yielding 980 bits. These are paper settings, not SO-101 defaults.
- Sec. 4.3 reports the frozen Gaussian baseline at 94.65%, SA-trained Boltz-Flow at 98.10%, CIM-trained with SA inference at 98.6%, and CIM training/inference at 99.0%. These values are references only and are not local results.
- Sec. 4.6 is real-robot work in the paper and is excluded from this project by `RULES.md`.

