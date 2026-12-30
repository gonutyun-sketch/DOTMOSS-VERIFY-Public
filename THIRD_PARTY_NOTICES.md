# Third-party notices

## Included in this repository

### bop_toolkit (MIT)

| | |
|---|---|
| File here | `src/dotmoss_verify/reference/__init__.py` |
| Source | https://github.com/thodan/bop_toolkit, commit `de5451f78c675ac0aaaf4e9e3852e479aa0963fc`, files `bop_toolkit_lib/misc.py` and `bop_toolkit_lib/visibility.py` |
| Taken | `Precomputer`, `depth_im_to_dist_im_fast`, `clip_pt_to_im`, `calc_2d_bbox`, `_estimate_visib_mask`, `estimate_visib_mask_gt` |
| Changes | Other definitions left out and imports reduced. The six definitions are unchanged |
| License | MIT, text below and in [LICENSES/MIT-bop_toolkit.txt](LICENSES/MIT-bop_toolkit.txt) |

MIT License

Copyright (c) 2019 Tomas Hodan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Installed separately, not included

| Package | Use | License |
|---|---|---|
| Python | runtime | PSF-2.0 |
| NumPy | required | BSD-3-Clause, with bundled parts under 0BSD, MIT, Zlib and CC0-1.0 |
| Pillow | required | MIT-CMU |
| embreex | optional | BSD-2-Clause. Its Windows wheel also contains Intel Embree and oneTBB (Apache-2.0) and the Microsoft C++ runtime |
| setuptools | build only | MIT |

Read the license files inside each installed package. If you redistribute one of these packages yourself, for example in an offline bundle, you have to supply its notices. The embreex 4.4.0.post1 wheel ships only the embreex license, not the Embree and oneTBB notices.

## File format

The BOP dataset format is documented at https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets_format.md. This project is not affiliated with or endorsed by the BOP benchmark, BlenderProc or Intel. No dataset, CAD model, photograph or font is included.
