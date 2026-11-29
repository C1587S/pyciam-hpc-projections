# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- uv project with every package pinned exactly, and pyCIAM engines as dependency groups (`inequality`: GitLab fork at 93e7435).
- Apptainer image per engine, with build script and image check.
- `just validate`, which fails on any uv warning.
- Layered run configuration, scenarios by axes, and the paths of stages 1 to 6.
- `pyciam-hpc resolve` and `pyciam-hpc plan`.
