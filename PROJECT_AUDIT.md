# AML Intelligence — Completion and Audit Notes

## Inspected archive

The uploaded archive contained 63 entries, including source modules, two
existing test files, processed CSV reports, chart images, and generated cache
folders.

## Checks performed

- All Python source and test files in the uploaded archive compiled without
  syntax errors during static inspection.
- The original 15 tests passed in an isolated test run after substituting a
  minimal Streamlit stub. The stub was used because Streamlit was not installed
  in the audit runtime; this isolated the tested Python logic from UI imports.
- Two additional integration tests were added for the case-status contract.
- After the compatibility changes, all 19 tests passed in the isolated test
  run with the same Streamlit stub.
- Generated `__pycache__` and `.pytest_cache` content was excluded from this
  cleaned archive.

## Changes in this completion pack

1. Added a substantive README with setup, pipeline, dashboard, testing, and
   portfolio guidance.
2. Added a `.gitignore` for environments, caches, local secrets, and temporary
   files.
3. Added `pytest` to `requirements.txt`.
4. Added `src/__init__.py` as an explicit package marker.
5. Updated `case_management.py` and `alert_investigation.py` to synchronise
   `status` and `case_status` in the shared case register.
6. Added two integration test files covering that shared case-status contract.
7. Replaced the empty chart-helper file with reusable Plotly bar/line helpers.
8. Replaced the empty behavioural-analysis placeholder with a docstring
   pointing to the implemented Streamlit module.

## Not yet verified

- The Streamlit dashboards have not been launched in a browser in this
  environment.
- The complete pipeline has not been run from raw data to final dashboards.
- Specialist modules that display downloadable reports may need additional
  export wiring before their outputs appear in the central dashboard.
- The synthetic-data claim and all included CSVs/images should be personally
  reviewed before public GitHub publication.

## First local verification after extracting this ZIP

From the project root, activate your virtual environment, install
`requirements.txt`, and run:

```powershell
python -m pytest tests -v
python -m streamlit run src/central_dashboard.py --server.port 8510
```

Do not overwrite your existing project folder until you have retained a
backup. This ZIP is a separate completion copy.
