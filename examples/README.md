# Captus Paper Walkthroughs

We start with the Milky Way's density and velocity field, move to three-body
capture around two planetary hosts, then visit gravitational-wave capture by a
neutron star. Together, the notebooks trace several results from Saricaoglu and
Daylan's *Captured Primordial Black Holes in Microlensing Surveys*. Open them in
Jupyter or VS Code with a Python environment where Captus is installed.

`paper_environment.ipynb` recalculates the Milky Way density, circular speed,
and velocity dispersion in Table 1. A separate seeded Maxwellian draw shows how
the velocity model behaves in a toy sample. The paper's reported
results come from the full encounter simulations.

`paper_threebody_table.ipynb` plots selected 8 kpc entries from Table 2 for
Sun-Jupiter and Beta Pictoris. We transcribe the paper's reported central values
and 2-sigma uncertainties. Generating those estimates requires the separate
120,000-system encounter archives. The notebook also samples and integrates one
seeded three-planet encounter with Captus and REBOUND to demonstrate the direct
simulation API.

`paper_gw_capture.ipynb` calculates capture cross-section and coalescence-time
grids for a typical neutron star. Its 8-by-8 grid makes the trends quick to
inspect. Set `grid_size` to 100 to match the manuscript's resolution. With
`PBHBOUNDS_PATH` set to the Captus-compatible PBHbounds checkout, the notebook
also calculates the equilibrium-abundance grid.

`paper_microlensing_pcat.ipynb` uses MulensModel to generate synthetic single-
and binary-lens light curves, then fits the event time, impact parameter,
Einstein time, source and blend fluxes, and binary companion parameters with
PCAT. The binary prior is uniform in projected area over the stated annulus.
Noise is heteroscedastic and independent across epochs, with a photon-noise term
and systematic floor. These illustrative inputs are not a Roman instrument
noise model. The paired scenarios share standardized noise draws, each scaled
by its own uncertainty. The injected trajectory and companion generate the data
and initialize the chains, but remain free within the broader prior bounds
during both fits. Install the optional dependencies from the Captus repository
root with `python -m pip install -e '.[inference]'`. The notebook defaults to a
short, 121-epoch smoke test over 72 days, not the Roman cadence. Set
`SMOKE_TEST = False` to use 15-minute sampling and longer chains. The saved JSON
summary records the relative Monte Carlo error of each log-evidence estimate
and, for every fitted parameter, R-hat and effective sample size. Do not
interpret posterior model probabilities when the convergence flag is false or
the evidence estimate has poor Monte Carlo precision. Even a converged synthetic
comparison is not a Roman detection-yield forecast. A forecast requires a target
population and observing strategy. This is a Captus functionality example, not
a result from Saricaoglu and Daylan.

From the paper directory, `python generate_paper.py --smoke` writes the
Milky Way environment table, an 8-by-8 neutron-star GW-capture figure, the two
selected Table 2 plots, the PCAT injection-recovery figure and samples, and a
generation manifest. Without `--smoke`, the GW grid uses 100 points per axis
and the PCAT run uses the full 15-minute cadence. The Table 2 plots use values
transcribed from the paper. Generating the underlying 120,000-system results
requires the original Monte Carlo and REBOUND archives or a new production run.
The exact three-body notebook workflow is available through the runner's
explicit `--stages full-notebook` mode. It is excluded from the lightweight
default because it can take days and write about 3 TB.

The notebooks generate their figures directly beneath Captus's ignored
`visuals/` directory. The environment notebook also prints the recalculated
Table 1 values. Export a notebook from the repository root with
`jupyter nbconvert --to html examples/paper_environment.ipynb`.