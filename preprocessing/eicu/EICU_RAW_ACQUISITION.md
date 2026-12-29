# eICU-CRD v2.0 acquisition

## Access boundary

The full eICU Collaborative Research Database v2.0 is a credentialed PhysioNet resource. Every user must separately complete the required training, become credentialed, and sign the project data use agreement. Do not share downloaded files, credentials, cookies, or account-specific agreements.

Official project page: <https://physionet.org/content/eicu-crd/2.0/>  
Pinned file endpoint: <https://physionet.org/files/eicu-crd/2.0/>

The helper in this directory does not bypass access control. It never accepts a password as an argument and does not store credentials. The default acquisition is the manuscript dependency subset listed in `eicu_crd_v2_dependency_files.txt`, not the complete eICU release.

## Plan without network access

From the submission-code root:

```bash
python preprocessing/eicu/acquire_eicu_crd_raw.py plan
```

## Download after individual authorization

Interactive password prompt:

```bash
python preprocessing/eicu/acquire_eicu_crd_raw.py download \
  --destination data/raw_external/eicu-crd-2.0 \
  --auth-mode prompt \
  --physionet-user YOUR_PHYSIONET_USER \
  --acknowledge-credentialed-access
```

Alternatively, an authorized user may configure a private, permission-restricted `.netrc` outside this repository and use `--auth-mode netrc`. Never commit that file.

After download, the helper parses the official `SHA256SUMS.txt`, hashes each required data file, and writes `TASK2_EICU_RAW_ACQUISITION_MANIFEST.json`. A failed or incomplete official-checksum match returns a nonzero exit code.

To verify an existing directory without downloading:

```bash
python preprocessing/eicu/acquire_eicu_crd_raw.py verify \
  --destination data/raw_external/eicu-crd-2.0 \
  --write-manifest
```

## Relationship to the frozen analysis

The retained historical extraction queried `physionet-data.eicu_crd` through Google BigQuery; see `scripts/extract_eicu_strict_iv_external_panel.py` and the SQL under `preprocessing/eicu/sql/`. Therefore:

- these downloaded v2.0 CSV files provide a controlled RAW-recovery route;
- downloading them does not prove that their newly acquired byte hashes were the bytes used in the historical BigQuery execution;
- the frozen derived panel and its recorded hash remain the direct analysis input for the retained results;
- rebuilding the panel from local CSV files would additionally require loading the official schema into a compatible SQL engine or adapting the BigQuery SQL, and was not performed during packaging.

For the existing BigQuery path, use an authorized Google identity with PhysioNet access and a billing-enabled user project. Copy the frozen configs before replacing `billing_project` with your own project; do not overwrite the frozen configuration or change `dataset=physionet-data.eicu_crd` without recording a new provenance identity.

## Local handling

Keep `data/raw_external/eicu-crd-2.0/` on approved restricted storage. It is excluded by the supplied `.gitignore`. Do not place RAW files in `results_reference/`, the evidence ZIP, a public repository, or an external AI/API service.
