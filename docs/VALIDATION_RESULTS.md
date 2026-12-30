# Validation results

What has been tested, on how much data, and what that does not show. Version 0.9.0a1, December 2026.

**Everything on this page is internal.** The authors made the scenes, planted the errors and read the results. No outside user has tested this version. Independent tests are what the public alpha is for: see [EXTERNAL_TESTING.md](EXTERNAL_TESTING.md).

## Scenes with one planted error

Two groups of 24 base scenes, made with different random seeds. Depth and masks came from ray and triangle intersections computed by VTK 9.7.3, not from the renderer inside this tool. The seeds, conditions and scoring rules were written down before the results were seen. Group 2 was checked after the last change to the checks.

| Property | Value |
|---|---|
| Image size | 208 × 156 pixels |
| Objects | One or two boxes per scene, most with a cut corner. No outside CAD |
| Kinds, per group | 12 plain, 6 partly hidden, 6 very small |
| Conditions | Correct, moved 6 mm in x, turned 12° in z, wrong pixel convention, damaged RGB file |
| Scored | One object per scene, 120 results per group |

| Condition | Group 1 | Group 2 |
|---|---|---|
| Correct | 18 PASS, 6 HOLD | 18 PASS, 6 HOLD |
| Moved 6 mm | 24 REJECT | 24 REJECT |
| Turned 12° | 20 REJECT, 2 HOLD, 2 REVIEW | 19 REJECT, 5 HOLD |
| Wrong convention | 24 REVIEW | 24 REVIEW |
| Damaged RGB | 24 REJECT | 24 REJECT |

95 % intervals (Clopper-Pearson) for one group of 24:

| Observed | Interval |
|---|---|
| 24 of 24 | 85.8 to 100 % |
| 20 of 24 | 62.6 to 95.3 % |
| 19 of 24 | 57.8 to 92.9 % |
| 0 of 24 | 0 to 14.2 % |

The five turned objects on HOLD in group 2 cover only 9 to 12 pixels.

## Damaged and missing files

44 kinds of damage per group, for example a wrong checksum in a PNG, a missing camera file or a NaN in the poses. Each kind was tested once per group.

| Result for the target object | Per group |
|---|---:|
| REJECT | 34 |
| HOLD | 4 |
| Object could not be read, scene FAIL | 6 |
| PASS | **0** |

Every profile was also tested with a correct scene (14 PASS) and a damaged RGB file (14 REJECT). Nine further controls gave 7 PASS and 2 HOLD.

## Automated tests

207 tests passed in each of three setups on Windows 10 x64 with CPython 3.14.9, NumPy 2.5.5, Pillow 13.0.0 and embreex 4.4.0.post1: a Git checkout, an unpacked source archive and an installed wheel. It is the same set of tests three times, not 621 different ones. The public source tree passed the same 207 tests with CPython 3.14. Without embreex and the original bop_toolkit files, and with CPython 3.13.13 and NumPy 2.3.4, 203 passed and 4 were skipped. The tests check that the program does what it was written to do. They do not measure how well it finds errors in other people's data.

A comparison of 726 earlier decisions with the final build showed no difference. This counts three ways of running the same scenes, so it is a regression check, not 726 independent samples.

## What this does not show

- **Your scenes.** The shapes are simple, the images small, and the errors large (6 mm, 12°). Smaller errors are harder. `finds_sideways_mm` and similar values in `report.json` say what could be seen for each object.
- **Your generator.** These two groups came from one scene writer. The conventions named after BlenderProc were checked here with scenes that follow its rule, not with output of BlenderProc itself.
- **Real cameras.** Not supported.
- **Other tools.** No comparison is claimed.
- **Platforms** beyond the table in the [README](../README.md#scope-and-limits).

One failure from an earlier test run, a missing HTML report in picture mode, was never explained. It did not come back in 13 repeated trials.

The scene generator and raw results of these two groups are not part of this repository, so you cannot repeat this table from here. You can repeat the automated tests, the demo and the renderer benchmark. See [EXTERNAL_TESTING.md](EXTERNAL_TESTING.md).
