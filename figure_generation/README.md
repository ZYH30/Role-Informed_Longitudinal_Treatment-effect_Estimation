# Figure-generation guide for the final ICML manuscript

This directory contains the standalone production code for the **final paper figures used in the manuscript**:

- **Figure 2**: simulation figure (`simulation_figure.py`)
- **Figure 3**: clinical figure (`clinical_figure.py`)

The scripts redraw the approved figures from frozen aggregate CSV inputs in `figure_generation/inputs/`.
They **do not** rerun simulations, refit models, access restricted clinical records, or estimate new intervals.

## Requirements

Install the plotting requirements from the repository root or with:

```bash
pip install -r figure_generation/requirements.txt
```

The figure scripts use only Python, ReportLab, and the bundled Liberation Sans fonts.
`conference_tables.py` additionally requires pandas.

## Produce the paper figures

From the repository root:

```bash
python figure_generation/simulation_figure.py --out figures/figure2.pdf
python figure_generation/clinical_figure.py --out figures/figure3.pdf
```

To regenerate both figures together:

```bash
python figure_generation/render_figures.py --figure all --png
```

This writes `figures/figure2.pdf`, `figures/figure3.pdf`, and (with `--png`) PNG companions.

## Export conference table snippets

```bash
python figure_generation/conference_tables.py --out tables/conference
```

This formats archived numerical summaries into `.tex` fragments for manuscript tables.

## Inputs used by the figure scripts

- `inputs/fig3/`: clinical summaries used for Figure 3.
- `inputs/fig4/`, `inputs/fig5/`, `inputs/fig6/`: archived simulation summaries combined into Figure 2.

The historical method identifiers inside some CSV files are preserved exactly as archived. The display labels in the final figure use the current method name **RILTE**.
