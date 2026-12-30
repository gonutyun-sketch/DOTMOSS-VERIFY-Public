# Examples · 예제

| File | Shows |
|---|---|
| [minimal_inspect.py](minimal_inspect.py) | Makes one scene with a wrong pose, checks it and reads `report.json` |
| [../demo/quickstart.py](../demo/quickstart.py) | Five kinds of errors before and after the repair, with pictures |

```powershell
.venv/Scripts/python.exe examples/minimal_inspect.py example-out
```

Object 1 has a pose that is 2 mm off. The output (shortened):

물체 1의 자세가 2 mm 틀린 장면입니다. 출력의 일부는 다음과 같습니다.

```
FAIL  objects: REJECT=1 REVIEW=0 HOLD=0 PASS=1
convention minus-half-5mm, backend cpu (requested)
1 incidents from 4 findings
- [defect] image 0 object 1: CAD at the stored pose does not match depth and mask
    depth_score: pose error seen in the depth image, in standard deviations = 12.9, limit 3.29
    refit_gain: share of wrong mask pixels that another pose removes, see refit.py = 18.5, limit 0.31
    contour_px: mean outline distance, px = 2.49, limit 1.28
...
scene status: FAIL - exit code: 1
image 0 object 0: PASS
image 0 object 1: REJECT
as expected
```

Nothing is downloaded. The scene is made from a small bracket that the script computes itself. 내려받는 자료 없이, 스크립트가 직접 만든 작은 부품으로 장면을 구성합니다.

The output folder must not exist yet. 출력 폴더는 새 이름이어야 합니다.
