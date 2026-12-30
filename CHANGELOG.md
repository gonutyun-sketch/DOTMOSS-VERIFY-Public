# Changelog

## v0.9.0a1 · Public Alpha

First version prepared for the public. The checks and limits are those of the last internal candidate.

**Compared with 0.8.1a1, the last internal version**

- PNG files with a wrong checksum or a missing end are reported as damaged. Before, some of them passed.
- An object entry that is `null` in `scene_gt_info.json` is an error. Leaving the whole file out is still allowed.
- `inspect` and `batch` read `models_info.json` from the same CAD folder and now agree on `bop-strict` data.
- `batch` retries for up to 0.3 seconds when Windows briefly locks the exit code file of a worker. A lasting lock is still an ERROR.

**Prepared for the public**

- New README in English and Korean, validation results, testing guide, example, issue forms and CI.
- The README says how AI was used.
- Licensed under Apache-2.0. The bop_toolkit excerpt stays under MIT.

**Known problems**

- Linux has only been tested on Ubuntu 24.04 in GitHub Actions. Other distributions, macOS and ARM are untested.
- In one internal test run an HTML report was missing in picture mode. The cause is unknown. It did not come back in 13 repeated trials.
- One test prints a NumPy `RuntimeWarning` while it feeds extreme values to the renderer. It is expected.
