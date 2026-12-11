# simplified-air-sea-fluxes

A small, self-contained example of **synthetic pretraining for a learned air-sea flux parameterization**, with an interactive explainer page.

**Interactive page:** https://julialsimpson.github.io/simplified-air-sea-fluxes/ (served from `docs/` once GitHub Pages is turned on)

> This is a simplified teaching version of the research in *Synthetic Pretraining for a Learned Air–Sea Flux Parameterization: Dependence Structure, Fine-Tuning, and a Measurement-Height Shortcut* (J. L. Simpson et al., in preparation). It replaces COARE 3.6 with a neutral-stability bulk formula and the observational record with toy data. **Nothing this repository computes is a result of the paper.** The full reproduction repository will be released with the preprint.

## The idea in four sentences

Direct measurements of air-sea fluxes are too sparse to train a neural network directly: a few thousand quality-controlled hours from a few dozen cruises, at a handful of instrument heights. So the network is first pretrained on synthetic weather states labeled by a bulk formula, then fine-tuned on observations. Two synthetic datasets share every marginal distribution and differ only in their copula, which isolates whether realistic *dependence* among the drivers matters. Instrument height is a physical input to the bulk formula, but it is also a campaign label, and a network that can retrain its first layer may learn the label instead of the physics.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # or: conda env create -f environment.yml
pip install -r requirements.txt
python -m airsea_example.demo          # full toy run (seconds on a laptop)
python web/export_web_data.py          # refresh the JSON the interactive page reads
pytest -q                              # tests
```

To view the page locally: `python -m http.server -d docs` and open http://localhost:8000.

## What is here

| Path | What it does |
|---|---|
| `airsea_example/bulk.py` | Neutral-stability bulk fluxes (τ, Q<sub>sen</sub>, Q<sub>lat</sub>) with Charnock roughness. Height enters through ln(z/z₀). Stands in for COARE 3.6. |
| `airsea_example/synthetic.py` | Two synthetic datasets with identical truncated-normal marginals: Student-*t* copula (ν = 4) vs. independence. Heights uniform over 2–25 m. |
| `airsea_example/network.py` | The 6–16–3 tanh network (163 parameters) in NumPy; Adam; optional frozen first layer; first-layer sensitivity (paper Eq. 6). |
| `airsea_example/demo.py` | End-to-end toy run: synthesize → label → pretrain → fine-tune (frozen/trainable) → score at ship and buoy heights. Writes `results/`. |
| `airsea_example/plots.py` | Static figures for the toy run. |
| `scripts/fit_drivers.py` | Fits the marginals and Kendall's τ from the NOAA PSL ship record (training years 1996–2008). Output is committed in `data/`. |
| `data/driver_fit.json` | Fitted marginal parameters and Kendall's τ matrix (4,933 ship hours). Summaries only; no observational rows. |
| `data/observed_heights.json` | Instrument heights in the ship record (hours per height), and the OOI/CLIMODE mooring heights. |
| `web/export_web_data.py` | Writes `docs/data/*.json` so every number on the page comes from this code. |
| `docs/` | The interactive page (plain HTML/SVG/JavaScript, no build step, no external libraries). |
| `tests/` | Unit tests for the bulk formula, the synthetic generator, and the network. |

## The interactive page

Five figures, all built from files in `docs/data/`:

1. **Where the measurements are**: instrument heights in the ship record, on moorings, and in the synthetic data.
2. **Why height is a physical input**: sliders for wind, temperature, humidity, and height drive the bulk formula (a JavaScript mirror of `bulk.py`; a test checks they agree).
3. **Same marginals, different dependence**: scatter of any two drivers with marginal histograms; toggle between the copula and independence datasets.
4. **The approach**: clickable pipeline, each step pointing at the code.
5. **A shortcut fine-tuning can take**: height inputs' share of first-layer sensitivity through fine-tuning, frozen vs. trainable (toy data, labeled as such).

Sections for findings and limitations are marked `[PLACEHOLDER]` until the preprint posts.

### Linking from the personal site

The same figures are embedded directly on https://julialsimpson.github.io/research/air-sea-fluxes.html (copies of `docs/assets/*.js` and `docs/data/*.json` live in the website repository under `assets/interactive/`; copy changes across when the figures change). The JavaScript finds its data relative to its own location, so it works in both places unchanged.

To also serve this repository's standalone page, turn on Pages for this repository (Settings → Pages → Deploy from branch → `main` / `docs`); it is then at `https://julialsimpson.github.io/simplified-air-sea-fluxes/`. Each figure section has an anchor (`#problem`, `#height`, `#sklar`, `#pipeline`, `#shortcut`) for deep links, and the page can be embedded:

```html
<iframe src="https://julialsimpson.github.io/simplified-air-sea-fluxes/#sklar" width="100%" height="900" loading="lazy" title="Synthetic pretraining explainer"></iframe>
```

## Simplifications relative to the research version

| Research version | This example |
|---|---|
| COARE 3.6 (stability, gustiness, cool skin, waves) | Neutral bulk formula with Charnock roughness |
| 7,991 h of NOAA PSL ship observations; OOI and CLIMODE moorings held out | Toy "ship" and "buoy" records generated from the fitted copula (campaign biases built in on purpose) |
| Copula fitted by maximum likelihood; 94,310 rows per arm | Copula correlation from Kendall's τ; 30,000 rows per arm |
| PyTorch; W&B sweeps; 12-cell fine-tuning factorial | NumPy; one learning rate; frozen vs. trainable only |
| Model selected on validation R² | Early stopping on validation MSE |

## Data and attribution

* NOAA Physical Sciences Laboratory hourly ship flux synthesis (FluxBase): only fitted summaries are stored here. **[FLAG]** confirm the formal product name and citation with NOAA PSL (same open item as the paper).
* Mooring heights: Ocean Observatories Initiative; CLIVAR Mode Water Dynamics Experiment (CLIMODE).
* Bulk-formula elements follow Fairall et al. (2003) and Edson et al. (2013).

## Before making this repository public

* [ ] **DECISION:** code license (MIT is in `LICENSE` as a draft; BSD-3 is the alternative) and figure/text license (proposed CC-BY-4.0).
* [ ] **DECISION:** co-authors and order in `CITATION.cff`, matching the paper.
* [ ] Turn on GitHub Pages (`main` / `docs`) and check the page on a phone.
* [ ] Replace the `[PLACEHOLDER]` sections once the preprint is posted.

## Citation

See `CITATION.cff`. Until the preprint is posted, cite the repository.
