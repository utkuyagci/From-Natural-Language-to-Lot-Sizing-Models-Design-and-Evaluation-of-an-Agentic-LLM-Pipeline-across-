Pipeline: extract .tar.bz2 archives and save contents as JSON

Usage

Run the extraction script from the repository root:

```bash
python3 scripts/extract_to_json.py --input testdata --output output
```

Behavior

- Scans the `--input` directory for `*.tar.bz2` archives.
- For each archive, writes `output/<archive_name>.json` containing a list
  of files with `path`, `type` and `content` fields.
- Text files are stored as UTF-8 strings. Binary files are base64-encoded.
- If `pandas` is installed, `.xls`/`.xlsx` files will be parsed into JSON
  (sheets -> rows). Otherwise spreadsheets are stored as base64.

Notes

- To enable Excel parsing, install `pandas` (and engines):

```bash
pip install pandas openpyxl xlrd
```
