# Install
Install as a editable module.
- `cd CrowdGym`
- `pip install -e .`
- `pip show crowd_gym`

# Uninstall
- `pip uninstall crowd_gym`
- `pip show crowd_gym`

# Run Demo
- `py demos\building_stair_demo.py`

## Unit Tests
- `python -m unittest discover -s .\CrowdGym\unittests`

## Pydeps graph
- `pip install pydeps`
- `pydeps CrowdGym\src\crowd_gym\env\environment.py --rankdir BT -x gymnasium matplotlib multiprocessing numpy torch --noise-level=5`
