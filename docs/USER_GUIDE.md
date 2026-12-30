# User guide

> 0.9.0a1 · alpha · tested on Windows x64 with CPython 3.14. On Linux it was tested on Ubuntu 24.04 in GitHub Actions.

[한국어 설명서](USER_GUIDE_KO.md)

How to check your own synthetic scene, from installation to feedback. Read the [known limits](../README.md#scope-and-limits) first. This is a research alpha.

> **For rendered data only. Do not use it on images of a real depth sensor.**

## 1. Install

CPython 3.14 on Windows x64 is the tested setup. No compiler, administrator rights or graphics card. Run the commands in the unpacked folder.

Windows:

```powershell
python -m venv .venv
```

```powershell
.venv/Scripts/python.exe -m pip install ".[embree]"
```

Linux x86-64:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install ".[embree]"
```

If embreex has no package for your system (Linux ARM, Alpine, Windows ARM), install with `.venv/bin/python -m pip install .` on Linux instead. The checks are the same, only slower.

The commands below are written for Windows. On Linux replace `.venv/Scripts/` with `.venv/bin/` and drop `.exe`.

## 2. See it work

```powershell
.venv/Scripts/python.exe demo/quickstart.py demo-out
```

This makes five scenes with a label error, checks them, repairs them and checks them again. `demo-out/index.html` shows each error before and after. The last lines should be:

```
case                              before  after
1_pose_2mm_off                    FAIL    PASS
2_visible_mask_ignores_occluder   FAIL    PASS
3_stale_gt_info                   FAIL    PASS
4_one_object_half_pixel_off       FAIL    PASS
5_wrong_convention                REVIEW  PASS

all as expected
```

If yours differ, stop here and send [feedback](FEEDBACK_TEMPLATE.md).

## 3. Prepare your data

One scene is one folder in the [BOP format](https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets_format.md):

```
my_dataset/
  models/
    obj_000001.ply            the CAD that was rendered, in mm
  train_pbr/
    000000/                   <- the scene folder you pass to the tool
      scene_camera.json       cam_K, depth_scale
      scene_gt.json           cam_R_m2c, cam_t_m2c (mm), obj_id
      scene_gt_info.json      boxes and pixel counts
      rgb/000000.jpg          or .png
      depth/000000.png        16 bit, value x depth_scale = mm
      mask/000000_000000.png       whole object, image_object
      mask_visib/000000_000000.png visible part
```

- Depth is the distance along the camera axis, not along the ray.
- Write depth finely. A 16-bit float (half) has steps of 0.5 mm beyond 0.5 m and 1 mm beyond 1 m, which hides small errors and can still make correct labels look wrong. Blender EEVEE renders to such floats. Render to 32-bit floats and store 16-bit integers with `depth_scale` 0.1.
- PLY files need triangles. ASCII and binary both work.
- Missing files are not an error. They are listed under "Not checked".
- Start with one scene of 10 to 50 images. A check took about 0.1 to 0.3 seconds per object with embreex in our tests, and up to a few seconds for faulty objects or without it.

BlenderProc `write_bop()` writes this layout. For another generator, write these files from your own exporter.

## 4. Choose the convention

The tool never guesses how your data was written. Two questions decide it.

**Where is the centre of the top left pixel?**

| Your renderer | Convention |
|---|---|
| BlenderProc `write_bop()` | `blenderproc-pyrender-5mm` or `blenderproc-pyrender` |
| At (0.5, 0.5). The principal point of a centred camera is W/2. OpenGL, pyrender, your own export from Blender, most own ray casters | `minus-half-5mm` or `minus-half-15mm` |
| At (0, 0). The principal point of a centred camera is (W-1)/2. OpenCV style | `integer-5mm` or `integer-15mm` |

**How far may a surface lie behind another and still count as visible?** The number at the end is that tolerance. Take 15 mm for BlenderProc (`blenderproc-pyrender`) unless you set `delta` yourself. For an own exporter that compares depth directly, take 5 mm.

If your boxes store the number of pixels (last minus first plus one), add `-pixel-count`.

**Not sure?** Take one image whose labels you trust, with an object that fills a good part of the picture, and run it with each candidate. The right one gives PASS. If two give PASS, the image cannot tell them apart: use one with several objects farther from the camera. Do not choose the convention by trying until a scene you doubt passes.

## 5. Check

```powershell
.venv/Scripts/dotmoss-verify.exe inspect my_dataset/train_pbr/000000 --models my_dataset/models --convention minus-half-5mm --out result-000000
```

The output folder must be new and outside the scene. Your data is only read, never changed. Nothing is sent anywhere. Open `report.html` in a browser, or read `summary.txt`. `--pictures` adds outlines drawn over the photo. The page then contains parts of your images.

### A whole folder

```powershell
.venv/Scripts/dotmoss-verify.exe batch my_dataset/train_pbr --models my_dataset/models --convention minus-half-5mm --out result-all
```

Every scene below the folder is checked in a worker process. Open `result-all/index.html`: the worst scenes come first, and the same problem in many scenes is counted together. `scenes.csv` has one line per scene, `objects.csv` one line per object that is not PASS.

- **To continue after a crash, a restart or Ctrl+C, run the same command again.** Finished scenes are kept. A scene whose files changed is checked again, and all scenes when a CAD file changed. The tool checks SHA-256 of file contents and relative paths. A changed setting or version needs a new output folder. See [recovery and temporary space](DESIGN.md#resuming-a-batch).
- A damaged scene does not stop the others.
- Another convention or option needs a new `--out` folder.
- `--jobs` sets how many scenes run at the same time, `--timeout-min` stops a scene that takes too long.
- Continuing works per scene. One scene with thousands of images starts again from its beginning. Split it if you can.

## 6. Read the result

| Status | Exit code | What to do |
|---|---:|---|
| PASS | 0 | Everything that could be checked agrees. Look at "Not checked" to see what is missing |
| FAIL | 1 | Read the incidents, the worst first |
| REVIEW | 5 | Another known convention fits better. Check your declaration before the data |
| INSUFFICIENT | 3 | Some objects are on HOLD: a file is missing, or the object is hidden or so small that an error of 5 mm would not show. This is not a defect and not a confirmation. The reason is listed under "Not judged (HOLD)" |

A wrong argument, for example an unknown convention, ends with exit code 2 and no result. `batch` returns the worst status of all scenes, 6 when a scene could not be checked at all (ERROR), and 130 when it was stopped with Ctrl+C.

**Why an object is on HOLD.** `missing_evidence` of the object in `report.json` holds a code and a sentence:

| Code | Meaning |
|---|---|
| `no_outline`, `no_depth` | A file is missing, the CAD is missing, or too little of the object is visible |
| `no_pose_score` | The depth image gives no pose score: thin, tiny or seen at a steep angle |
| `no_noise_level` | The noise of the depth image could not be measured on this object, usually because it is very narrow. Unknown is not zero: the tool then uses the scatter of all depth values as an upper limit of the noise and reports only what is larger |
| `missing_value` | Another required value could not be measured. Its name is given |
| `not_finite` | A value is NaN or infinite. It counts neither for nor against the label. It is written as `null` |
| `blind` | A sideways error of 5 mm could stay hidden |
| `mask_only` | More than a tenth of the object mask is hidden. Nobody sees those pixels, so an exporter has computed them, maybe from this same label. A match is then no proof, and the visible depth alone could miss a sideways error of 5 mm |

A REJECT can list missing evidence too. The defect was then shown by other values.

One incident is one likely error. Its evidence lists measured value and limit:

| Incident | Usual reasons |
|---|---|
| CAD at the stored pose does not match depth and mask | wrong pose, unit, camera matrix, or another CAD version |
| object mask does not match the CAD outline | mask from another frame, dilated or cut mask, faces missing in the mask renderer |
| visible mask does not follow depth and CAD | occluder ignored, other visibility tolerance |
| stored labels contradict each other | `scene_gt_info.json` older than the masks |
| data follows another pixel rule than the declared one | wrong `--convention` |
| mask is shifted by part of a pixel: another sample position of the renderer, or a pose error | a renderer whose sample position the tool does not know, seen on too few objects. Add a scene with several objects |

**`depth_score` and `both_score`** are pose errors in standard deviations: the movement that would align the CAD, divided by how exactly this picture shows such a movement. `depth_score` uses the depth image alone, `both_score` depth and mask. The same 1 mm gives a high score for a near object and a low one for a small, distant or noisy one. `finds_sideways_mm`, `finds_along_view_mm` and `finds_turn_deg` in `report.json` say what the smallest visible error is for each object.

**`refit_gain`** renders the CAD again at the stored pose and at the pose that fits best, and counts the mask pixels that are wrong at each. Near 0 means that no other pose explains the mask better. **`rule_gain`** does the same for integer pixel centres when the scene is declared as BlenderProc data.

**`refit_z`** is the number behind the gain: how many wrong mask pixels the other pose removes, in standard deviations of a count. **`joint_score`** adds `depth_score` and `refit_z` as squares, because depth and mask are separate pictures. **`rule_shift`** is the shift in half pixels that all depth images of the scene share. 0 is right, 1 is another pixel rule.

**`sample` under `convention`** says where inside a pixel the mask renderer looks, in sixteenths of a pixel from the centre. Many renderers do not look at the centre. The tool tries the usual positions and keeps the one that reproduces the masks to the pixel. `sample_seen` is false when no object confirmed it.

**A notice "pixel count differs by one or two edge pixels"** is not a defect. Some exporters count on a larger canvas, and the edge rounds differently there.

**When does the tool say "another convention" and not "defect"?** When the other rule explains at least half of the objects outside the limits and no object that passes speaks against it. Objects that it does not explain stay defects. If one object is off and its neighbours contradict the other rule, it is reported as a defect. A single object has no neighbours, so the result stays REVIEW. `rule_check` in `report.json` lists which objects were compared and how well each rule fits them.

## 7. Test the tool on your data

A PASS means more when you have seen a FAIL. Copy a scene that passes, then change one thing in the copy and check again:

1. Add 3 to the first number of one `cam_t_m2c` in `scene_gt.json`. Expected: FAIL for this object.
2. Undo it. Add 5 to `px_count_visib` of one object in `scene_gt_info.json`. Expected: FAIL.
3. Undo it. Replace one file in `mask_visib` by the file of the same name in `mask`, for an object that is partly hidden. Expected: FAIL.

If one of these passes, that is valuable feedback.

## 8. Send feedback

Open a GitHub issue with one of the forms, or fill in [FEEDBACK_TEMPLATE.md](FEEDBACK_TEMPLATE.md). False alarms and missed errors are the most useful reports.

`report.json` holds numbers, object indices, file names inside the scene and their hashes. It holds no images, no CAD and no folder names of your computer. The results of `batch` hold the names of the scene folders, and `--pictures` adds parts of your images. Read it before you send it anyway. Issues are public.

## Problems

| Message | Reason |
|---|---|
| `requires a different Python` | Python is older than 3.13 |
| `embree is not available` | You asked for `--backend embree` without installing embreex. Leave the option out |
| `write results outside the input scene` | `--out` lies inside the scene folder |
| `no scene found` | No folder below the given one holds `scene_gt.json` or `scene_camera.json` |
| `belongs to a batch with other settings or another version` | Name a new `--out` folder |
| `another batch is writing to this output folder` | The same command is already running |
| `file missing` under "Not checked" | The CAD folder has no `obj_NNNNNN.ply` for this `obj_id` |
| FAIL, but 0 objects are counted | A scene file could not be read, for example because of one NaN. Nothing in this scene was judged. Repair the file named in the incident |
| Every object fails with a large `pose_mm` | Most often metres instead of mm, or a wrong `depth_scale` |
