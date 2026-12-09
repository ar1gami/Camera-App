# Third Party Attributions and Project History

## Filters and Portal Functionality

The Filters mode in this application builds upon work originating from [Filters by mishu006](https://github.com/mishu006/Filters).

The original project introduced the hand controlled visual portal and its initial collection of eight filters. The project was subsequently extended in my [ar1gami/Filters fork](https://github.com/ar1gami/Filters), which expanded the collection to 14 filters by introducing six additional effects and making other improvements.

This application represents a substantial redevelopment of that earlier project. Its application architecture, camera infrastructure, posture detection, recording functionality, and other components were developed independently.

The implementations in `camapp/filters.py` and `camapp/geometry.py` were rewritten for performance, robustness, and integration with the new application architecture.

The previous implementations are retained in:
- `tests/reference_filters.py`
- `tests/reference_geometry.py`

These files contain reference implementations used exclusively for automated testing and comparison against the rewritten production code.

The original Filters README states that the project is distributed under the MIT License. However, the repository archive examined during development did not contain a separate `LICENSE` file. Its current licensing status and applicable terms should therefore be verified before redistribution.

Attribution is retained in recognition of the original project's contributions and the subsequent development of the extended fork.

## MediaPipe

MediaPipe is developed by Google and is distributed under the Apache License 2.0.

The MediaPipe model files required by this application are downloaded separately at first run and are not included in this repository. Their respective licensing and distribution terms should be consulted separately.
