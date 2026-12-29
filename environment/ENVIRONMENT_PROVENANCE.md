# Environment provenance

The V3.1B validation run manifest records Python 3.13.5, NumPy 2.3.3, pandas 2.3.3, scikit-learn 1.7.2, and SciPy 1.15.3. These are historical execution facts for that block.

At packaging time, the local environment additionally reported LightGBM 4.6.0, PyArrow 22.0.0, Polars 1.36.1, and threadpoolctl 3.6.0. These four values are labeled `packaging_environment` because a complete historical clinical lock file was not present. They must not be represented as proven versions for every historical run.

No dependency installation or runtime environment reproduction was performed during packaging.

