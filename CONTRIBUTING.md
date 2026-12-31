# Contributing

Create a virtual environment and run `python -m pip install -e .`. Run the test suite with `python -m unittest discover -s tests -v` and the demo with `vibsplit-audit demo --output development-demo.json`.

For a reproducible issue, include your Python version, command, grouping plan, and a small synthetic fixture. For changes to scoring or splits, describe the expected generalization question and check that held-out samples only influence evaluation. Update the report schema version when changing the meaning or shape of an existing field. Share only recordings or metadata you are authorized to redistribute.
