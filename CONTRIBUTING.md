# Contributing

Issues and pull requests are welcome.

## Ways to contribute
- Report bugs with steps to reproduce and your environment (OS, Python and package versions)
- Propose changes in an issue before large pull requests
- Improve documentation and examples
- Add model plugins under `plugins/models/`

## Pull requests
1. Fork the repository and create a feature branch
2. Keep changes focused; avoid unrelated refactoring
3. Add or update tests for changed behavior and run them from the repository root:
   ```
   python -m unittest discover -s tests -t .
   ```
4. If outputs change, include a before/after example
5. Describe the motivation, approach and validation in the pull request

## Model changes
- Forecasts must use only data from before the forecast week. `tests/test_model.py` and `tests/test_pipeline.py` check this; extend them for new models.
- Compare new models against the `pooled` preset with `python evaluate.py`, on all demo scenarios. Report skill with its interval and the data period. Use new generator seeds for final comparisons:
  ```
  python demo-data/generate_dataset.py --seed <n> --output <dir outside the repository>
  ```
  Without `--output`, the generator overwrites the bundled dataset.

## Demo dataset
- Do not edit files under `demo-data/` by hand. `manifest.json` records their SHA-256 hashes; check them with `python demo-data/validate_dataset.py`. If you change the generator, regenerate into a separate directory, check that the data files keep their hashes, and replace `manifest.json`.
- `.gitattributes` stores these files byte for byte (`-text`), so the hashes stay valid on every platform.

## Plugin development
- Subclass `framework.base.ModelInterface` in a file under `plugins/models/`, or generate one with `python -m framework.scaffold_plugin --id <id>`
- Check discovery with `python -m framework.modular_runner --list-models`
- Document the model idea and its parameters in the class docstring
