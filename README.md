# DOTMOSS VERIFY

Checks whether the labels, masks, depth images and CAD models of a **synthetic BOP-format** scene agree with each other. It runs on the CPU, reads your exported folder and CAD files, changes nothing in them, and lists what it could not check.

**v0.9.0a1 · Public Alpha · [Apache-2.0](LICENSE) · [한국어](README_KO.md) · [User guide](docs/USER_GUIDE.md)**

> **For rendered (synthetic) data only. Do not use it on real camera data.** In an internal trial with an earlier version, 1875 of 1950 published labels in six real-sensor scenes of [T-LESS](http://cmp.felk.cvut.cz/t-less/) were rejected. Nobody has confirmed the causes, so that number says nothing about the labels. It shows that the tool does not work there.

## What it is for

Synthetic training data often carries mistakes that no training script reports: a pose in the wrong unit, a visible mask that ignores the object in front, a `scene_gt_info.json` left over from an older export, or labels shifted by half a pixel. DOTMOSS VERIFY renders the CAD at the stored pose, compares it with the stored depth and masks, and reports one incident per likely error.

This alpha is published free of charge as a personal research and portfolio project, so that others can use it and check it.

It checks **consistency**. If the labels and the images are wrong in the same way, they agree, and the tool cannot see it.

## Install

You need CPython 3.13 or newer. Windows x64 with CPython 3.14 is the tested setup. No graphics card, compiler or administrator rights. Download or clone this repository and open a terminal in its folder.

```powershell
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install .
```

Linux: use `python3 -m venv .venv` and `.venv/bin/python`. [Installation details](docs/INSTALL.md), including the faster optional backend.

## Try it

```powershell
.venv/Scripts/python.exe demo/quickstart.py demo-out --backend cpu
```

The demo builds five small scenes with one error each, checks them, repairs them and checks them again. No download. The last lines should be:

```
case                              before  after
1_pose_2mm_off                    FAIL    PASS
2_visible_mask_ignores_occluder   FAIL    PASS
3_stale_gt_info                   FAIL    PASS
4_one_object_half_pixel_off       FAIL    PASS
5_wrong_convention                REVIEW  PASS

all as expected
```

Open `demo-out/index.html` for before and after pictures. A smaller example that also reads `report.json` is in [examples](examples/README.md).

## Check your own data

```powershell
.venv/Scripts/dotmoss-verify.exe inspect my_dataset/train_pbr/000000 --models my_dataset/models --convention minus-half-5mm --out result-000000
.venv/Scripts/dotmoss-verify.exe batch my_dataset/train_pbr --models my_dataset/models --convention minus-half-5mm --out result-all
```

`--convention` says how your exporter places pixel centres and decides visibility. The tool never guesses it:

| Your data | Convention |
|---|---|
| BlenderProc `write_bop()` | `blenderproc-pyrender` |
| Centre of the top left pixel at (0.5, 0.5), for example OpenGL or pyrender | `minus-half-5mm` or `minus-half-15mm` |
| Centre of the top left pixel at (0, 0), OpenCV style | `integer-5mm` or `integer-15mm` |

The [user guide](docs/USER_GUIDE.md) covers the folder layout, all conventions and every message.

## What the answers mean

Each object gets a decision, and each scene a status.

| Object | Meaning |
|---|---|
| PASS | All required values were measured and no contradiction was found. **Not proof that the label is right** |
| REJECT | The stored data contradict each other for this object |
| HOLD | Not enough evidence, neither right nor wrong. An error on this object would go unnoticed |
| REVIEW | Another known convention would explain the difference. Check the declaration first |

| Scene | Exit code | Meaning |
|---|---:|---|
| PASS | 0 | No contradiction in what could be checked |
| FAIL | 1 | At least one defect |
| INSUFFICIENT | 3 | No defect found, but at least one object is on HOLD |
| REVIEW | 5 | Another convention fits better |
| ERROR | 6 | `batch` only: a scene could not be checked |

Wrong arguments return 2, an interrupted batch 130.

## Results so far

All numbers come from **internal tests by the authors on synthetic scenes. No outside user has tested this version yet.** The scenes are simple computer-generated shapes with one or two objects in images of 208 × 156 pixels. Each group has 24 base scenes, and each scene was tested in five conditions. One object per scene was scored.

| Condition | Group 1 (24) | Group 2 (24) |
|---|---|---|
| Correct data | 18 PASS, 6 HOLD, **0 false alarms** | 18 PASS, 6 HOLD, **0 false alarms** |
| Pose moved 6 mm sideways | 24 REJECT | 24 REJECT |
| Pose turned by 12° | 20 REJECT, 2 HOLD, 2 REVIEW | 19 REJECT, 5 HOLD |
| Wrong pixel convention declared | 24 REVIEW | 24 REVIEW |
| Damaged RGB file | 24 REJECT | 24 REJECT |

HOLD and REVIEW are not counted as detections. With only 24 scenes the uncertainty is large: 24 of 24 is compatible with a true rate of 86 % and 0 false alarms with a rate of up to 14 % (95 % intervals). Your data will differ. [Methods, file damage tests and limits](docs/VALIDATION_RESULTS.md).

## Scope and limits

| | Status |
|---|---|
| Windows 10 x64, CPython 3.14 | Tested: install, demo and full test suite |
| Windows 10 x64, CPython 3.13 | Tested: install, demo and the test suite with the built-in backend |
| Windows 10 x64, CPython 3.15 | Install and demo tested, not the full suite |
| Ubuntu 24.04 x86-64, CPython 3.13 and 3.14 | Tested in GitHub Actions: install, demo and full test suite. Other distributions not tested |
| macOS, ARM | Not tested |
| Data | Rendered scenes in BOP format with the original CAD in mm |
| Real camera data, physical accuracy, a guaranteed tolerance | **Not supported** |

- Small, thin or mostly hidden objects often end in HOLD.
- A turn around a symmetry axis cannot be seen.
- Errors that exist in the labels and in the images alike pass.
- A reduced or changed CAD, or depth stored as 16-bit float, can cause false alarms.
- A valid image file does not have to show the right scene.
- No comparison with other tools is claimed.

Reports hold scene names and file hashes, and `--pictures` adds parts of your images. Read a report before you share it. Nothing is sent over the network.

## Help to test it

This alpha exists so that others can check it. False alarms and missed errors are the most useful reports.

- [How to test it yourself](docs/EXTERNAL_TESTING.md): reproduce the tests, plant errors, compare speed
- [Report a problem or give feedback](CONTRIBUTING.md)
- [Security](SECURITY.md)

## More

[Design](docs/DESIGN.md) · [Changelog](CHANGELOG.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Use of AI

AI coding assistants (Claude and ChatGPT/Codex) wrote most of the code, tests and documentation and helped to run the internal tests. A person set the goals and decided the scope of each step. Treat the code like any other unreviewed alpha: read it and test it before you rely on it.

## License

Copyright 2026 Dotmoss. Licensed under the [Apache License 2.0](LICENSE). The included excerpt from bop_toolkit is under MIT, see [Third-party notices](THIRD_PARTY_NOTICES.md).
