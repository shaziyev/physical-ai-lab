# Tool infrastructure tests

`test_common.py` contains four ordinary-Python cases:

1. every public asset registry entry names an existing file inside the repository;
2. unknown asset names fail with a clear error;
3. repository-relative paths use stable POSIX separators;
4. JSON reports are formatted, atomically replaced, and leave no temporary file.

Run this catalog with:

```powershell
python -m pytest tests\unit\tooling -q
```
