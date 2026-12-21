# Contributing

Issues and pull requests are welcome for reproducibility problems, documentation improvements and clearly scoped analytical corrections.

Before opening a pull request:

1. create a branch from `main`;
2. keep research data outside the repository;
3. run `python tools/check_release.py`;
4. run `ruff check src tests examples tools`;
5. run `pytest`; and
6. describe any change to a scientific definition explicitly.

Changes to reported definitions or frozen results should be proposed in an issue before implementation. Do not commit facility inventories, extracted hydrological values or licensed source records.
