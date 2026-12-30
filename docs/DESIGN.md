# Design

[한국어](DESIGN_KO.md)

## Contract

This tool checks the internal consistency of synthetic BOP exports. It cannot certify a real pose. It renders the CAD at the declared pose and compares depth and contours under the declared pixel convention. Missing evidence can lead to HOLD. The batch manager accepts a result only when its files, input hashes, runtime and summary agree. Other settings need a new output folder. Keep the input unchanged until the process exits.

## How one scene is checked

1. **Read.** `reader.py` matches image numbers and object order in the BOP JSON files and multiplies stored depth by `depth_scale` to get mm. `checks.py` compares mask inclusion, pixel counts, boxes and cameras.
2. **Render.** `hybrid/engine.py` moves object coordinates X to the camera with R·X+t and projects them with K and the pixel convention. CAD is in mm. The full mask and the visible mask are kept apart.
3. **Measure.** `geometry.py`, `evidence.py` and `refit.py` measure depth residuals, contour errors and how far a small pose correction would change them. The same movement gives different evidence depending on object size, distance and noise. An estimated correction is never written to your labels.
4. **Explain.** `convention.py` tests whether another pixel convention explains a difference. `incidents.py` groups related evidence. The limits are fixed in `limits.json`. A stated cause is a hypothesis.
5. **Sample position of the mask.** Renderers look at different points inside a pixel. The mask of BlenderProc looks at a point (2/16, −6/16) px from the centre. `find_sample()` tries the standard positions of 2x, 4x and 8x multisampling and the centre, and uses the one that reproduces two objects (one if the scene has only one) within one or two pixels. A renderer missing from the table is accepted only when two objects agree on the same shift. If the position stays unknown, this difference alone leads to REVIEW, not REJECT.
6. **Depth convention of the scene.** One object cannot tell a wrong pose from a half-pixel convention. `depth_rule()` uses only objects whose mask fits to the pixel and finds the shift that all depth images share. 0 means the declaration is right, 1 means another convention.
7. **Independent evidence.** `depth_score` and `refit_z` come from different pictures, so they are added as squares (`joint_score`). HOLD, REVIEW and missed detections are recorded separately.
8. **Hidden objects.** `occlusion.py` looks at the depth image alone: the noise of the whole picture, pixels that show something behind the object (`through_share`), a label pushed behind its own surface (`ghost_share`) and the depth of a few visible pixels (`few_z`). Noise measured on an object may not exceed twice the noise of the picture plus 2 mm. Beyond that it is treated as an error, because a wrong label can mix in the distance to the wall.
9. **Contradiction and confirmation differ.** Any source that contradicts the label leads to REJECT. Only depth counts as a reason for PASS on a hidden object. Hidden pixels of a full mask are computed from a pose and may share their source with the label (`mask_only`).
10. **Objects outside the image.** For missing or cut masks, `px_count_all` is compared with the CAD pixel count on a canvas three times as large. This is used only when another object of the scene fits to the pixel. An equal count is no reason for PASS.

## Resuming a batch

`batch.py` takes a lock on the output, marks the old summary as unfinished and hashes the inputs again: sorted relative paths, separators and the SHA-256 of each file. All regular files of a scene and the PLY files and `models_info.json` of the CAD folder count. A change is found even when size and modification time stay the same.

- The key of a scene holds the scene hash, the CAD hash, the relative scene name, convention, use of models, requested and chosen backend, near distance, picture option, hashes of code and limits, and the runtime. The number of jobs and the time limit are not part of it.
- `worker.py` checks up to 50 scenes in one process. After a failure, a timeout or a crash a new process takes over. Each scene is copied and hashed at the same time, and only a matching copy is checked. CAD files are copied once per batch.
- Exit code, manifest and report have to agree. Hashes and totals go into `done.json`, then the finished folder is moved into place. A finished FAIL is kept, an ERROR is tried again.
- The inputs are hashed again after each scene and at the end of the batch. If an input change caused an ERROR, finish writing and run the same command again.

## Operating limits

- Hashing time grows with the size of the data. You need temporary space for as many scenes as run at once and one set of CAD files.
- A hard kill or a timeout can leave `unfinished` or temporary `dotmoss-` folders behind.
- Old results of scenes that are no longer in the list can stay on disk. Read only scenes named in the latest summary.
- The file system is not locked as a whole. A file that is changed and changed back between two checks goes unnoticed. Keep inputs read-only.
- Links, network drives, power failures and disk errors are not covered.
- SHA-256 finds accidental changes. It is not a signature: whoever can replace all hashes can forge a result. Reuse only local folders you trust.
