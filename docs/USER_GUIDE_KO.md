# 사용자 설명서

> 0.9.0a1 · 알파 · Windows x64와 CPython 3.14에서 시험했다. Linux는 GitHub Actions의 Ubuntu 24.04에서 시험했다.

합성(렌더링) 데이터의 라벨을 검사하는 방법을 설치부터 결과 읽기까지 설명한다. 자세한 영어판은 [USER_GUIDE.md](USER_GUIDE.md), 시험 결과와 한계는 [README](../README_KO.md#지원-범위와-한계)에 있다.

> **실제 센서로 찍은 데이터에는 쓰지 않는다.**

## 1. 준비물
- Windows 10 x64 또는 Linux x86-64 (Ubuntu 24.04에서 확인)
- CPython 3.14 권장
- 그래픽 카드, 관리자 권한, 컴파일러는 필요 없다

## 2. 설치
압축을 푼 폴더에서 한 줄씩 실행한다.

```powershell
python -m venv .venv
```

```powershell
.venv/Scripts/python.exe -m pip install ".[embree]"
```

`[embree]`는 검사를 빠르게 하는 선택 부품이다. 설치되지 않으면 `.venv/Scripts/python.exe -m pip install .`로 설치한다. 검사 내용은 같고 느리다. Linux에서는 `.venv/Scripts/`를 `.venv/bin/`으로 바꾸고 `.exe`를 뺀다.

## 3. 동작 확인
```powershell
.venv/Scripts/python.exe demo/quickstart.py demo-out
```

마지막 줄에 `all as expected`가 나오면 정상이다. 오류가 하나씩 든 장면 5개를 만들어 검사하고, 고친 뒤 다시 검사한다. `demo-out/index.html`을 열면 오류마다 전후 그림과 이유가 보인다.

## 4. 데이터 준비
BOP 형식의 폴더를 쓴다. 장면 하나가 폴더 하나다.

```
my_dataset/
  models/
    obj_000001.ply            그릴 때 쓴 바로 그 CAD, 단위 mm
  train_pbr/
    000000/
      scene_camera.json       cam_K, depth_scale
      scene_gt.json           cam_R_m2c, cam_t_m2c(mm), obj_id
      scene_gt_info.json      네모 칸과 픽셀 수
      rgb/000000.jpg          또는 .png
      depth/000000.png        16비트 정수. 값 x depth_scale = mm
      mask/000000_000000.png       물체 전체
      mask_visib/000000_000000.png 보이는 부분
```

- 깊이는 카메라 축 방향의 거리다. 광선의 길이가 아니다.
- **CAD를 줄이거나 바꾸지 않는다.** 그릴 때와 다른 CAD를 주면 맞는 라벨도 오류로 나온다.
- **깊이는 충분히 촘촘하게 저장한다.** 16비트 실수(half float)로 내보내면 0.5 m 너머에서 0.5 mm, 1 m 너머에서 1 mm 단위로 잘린다. 그만큼 작은 오류가 가려지고, 맞는 라벨이 오류로 나올 수도 있다. Blender EEVEE의 결과가 그렇다. 32비트 실수로 만들어 16비트 정수로 저장하고 `depth_scale`을 0.1로 둔다.

## 5. 규약 고르기
데이터를 어떻게 썼는지 직접 알려 줘야 한다. 도구가 짐작하지 않는다.

| 만든 프로그램 | `--convention` |
|---|---|
| BlenderProc `write_bop()` | `blenderproc-pyrender` |
| 왼쪽 위 픽셀의 중심이 (0.5, 0.5). 가운데를 보는 카메라의 주점이 W/2. OpenGL, Blender에서 직접 내보낸 자료, 대부분의 자작 프로그램 | `minus-half-5mm` |
| 왼쪽 위 픽셀의 중심이 (0, 0). 주점이 (W-1)/2. OpenCV 방식 | `integer-5mm` |

끝의 숫자는 다른 면보다 몇 mm 뒤에 있어도 "보인다"고 치는지를 뜻한다. `-5mm`와 `-15mm`가 있다. 네모 칸을 픽셀 개수로 저장했다면 `-pixel-count`를 붙인다.

잘 모르겠으면 **라벨이 맞다고 믿는 사진** 하나를 후보마다 검사한다. 맞는 규약에서 PASS가 나온다. 의심스러운 자료가 PASS가 될 때까지 규약을 바꾸면 안 된다.

## 6. 장면 하나 검사
```powershell
.venv/Scripts/dotmoss-verify.exe inspect my_dataset/train_pbr/000000 --models my_dataset/models --convention minus-half-5mm --out result-000000
```

`result-000000/report.html`을 브라우저로 연다. 원본 데이터는 읽기만 하고 고치지 않는다. 인터넷으로 보내는 것은 없다.

## 7. 폴더 전체 검사
```powershell
.venv/Scripts/dotmoss-verify.exe batch my_dataset/train_pbr --models my_dataset/models --convention minus-half-5mm --out result-all
```

`result-all/index.html`을 연다. 문제가 큰 장면이 위에 나오고, 먼저 고칠 것이 원인별로 묶여 있다.

| 파일 | 내용 |
|---|---|
| `index.html` | 전체 요약. 장면을 누르면 자세한 쪽으로 간다 |
| `scenes.csv` | 장면마다 한 줄 |
| `objects.csv` | PASS가 아닌 물체마다 한 줄과 이유 |
| `scenes/<장면>/` | 장면별 `report.html`, `summary.txt`, `report.json` |

- **중간에 멈춰도 된다.** Ctrl+C를 누르거나 컴퓨터가 꺼졌으면 **같은 명령을 다시** 실행한다. 끝난 장면은 건너뛴다.
- 데이터를 고친 뒤 같은 명령을 다시 실행하면 바뀐 장면만 다시 검사한다. CAD를 바꾸면 모두 다시 검사한다.
- 규약, 백엔드, 버전 등 결과에 관여하는 설정을 바꾸면 새 `--out` 폴더를 쓴다. 파일 내용과 상대 경로를 SHA-256으로 확인한다. [재개와 임시 저장소](DESIGN_KO.md#재개-시-데이터가-흐르는-경로)를 먼저 확인한다.
- 고장 난 장면이 있어도 나머지는 계속 검사한다.
- `--jobs 2`: 동시에 검사할 장면 수. 컴퓨터가 느려지면 줄인다.
- `--timeout-min 30`: 30분 넘게 걸리는 장면을 멈추고 ERROR로 적는다.
- `--pictures`: 윤곽을 겹친 그림을 넣는다. **결과 파일에 사진의 일부가 들어가므로** 남에게 줄 때 조심한다.
- 이어 하기는 장면 단위다. 사진 수천 장이 든 장면 하나는 중간부터 이어지지 않는다. 장면을 나누는 편이 좋다.

## 8. 결과 읽기

| 장면 | 종료 코드 | 뜻과 할 일 |
|---|---:|---|
| PASS | 0 | 검사할 수 있는 것은 모두 맞다 |
| FAIL | 1 | 오류가 하나 이상 있다. 사건(incident)부터 읽는다 |
| REVIEW | 5 | 다른 규약이 더 잘 맞는다. 데이터보다 `--convention`을 먼저 확인한다 |
| INSUFFICIENT | 3 | 오류는 못 찾았지만 판단하지 못한 물체가 있다. **확인되었다는 뜻이 아니다** |
| ERROR (`batch`만) | 6 | 검사 자체를 못 했다. 이유가 적혀 있다 |

종료 코드 2는 명령을 잘못 쓴 것이고, 130은 Ctrl+C로 멈춘 것이다.

| 물체 | 뜻 |
|---|---|
| REJECT | 오류가 보인다 |
| REVIEW | 다른 규약이라면 설명된다 |
| HOLD | 증거가 모자라 맞다고도 틀리다고도 할 수 없다. 여기에 오류가 있어도 찾지 못한 것이다 |
| PASS | 필요한 값을 모두 쟀고 모두 맞는다. 작은 오류는 남을 수 있다 |

| 사건의 제목 | 흔한 이유 |
|---|---|
| CAD at the stored pose does not match depth and mask | 자세, 단위, 카메라 행렬이 틀림. 다른 판의 CAD |
| object mask does not match the CAD outline | 다른 사진의 마스크, 부풀리거나 잘린 마스크 |
| visible mask does not follow depth and CAD | 앞을 가린 물체를 빼지 않음. 다른 허용 거리(5 mm, 15 mm) |
| stored labels contradict each other | 마스크를 바꾼 뒤 `scene_gt_info.json`을 다시 만들지 않음 |
| data follows another pixel rule than the declared one | 규약을 잘못 고름 |
| mask is shifted by part of a pixel | 마스크를 그린 렌더러의 표본 위치를 확인하지 못함. 물체가 여러 개인 장면을 함께 검사한다 |
| input cannot be used | 파일이 없거나 깨짐 |

물체마다 **이 사진에서 찾을 수 있는 가장 작은 오류**도 나온다(`report.json`의 `finds_sideways_mm`, `finds_along_view_mm`, `finds_turn_deg`). 이보다 작은 오류에는 PASS가 아무 뜻이 없다.

**가려진 물체.** 전체 마스크의 10 % 이상이 가려져 있으면 그 부분은 본 것이 아니라 계산한 것이다. 같은 틀린 라벨에서 계산했을 수 있으므로 마스크가 맞는다는 이유만으로 PASS를 주지 않는다. 보이는 깊이만으로 5 mm 옆 오류를 찾을 수 없으면 HOLD(`mask_only`)가 된다. 그 거리는 `depth_finds_sideways_mm`에 있다. 완전히 가려진 물체는 모순이 없으면 항상 HOLD다.

## 9. 믿기 전에 시험해 보기
PASS가 나온 장면을 복사하고, `scene_gt.json`에서 `cam_t_m2c`의 첫 숫자 하나에 3을 더한 뒤 다시 검사한다. 그 물체가 FAIL로 나와야 한다. 나오지 않으면 GitHub Issue나 [FEEDBACK_TEMPLATE.md](FEEDBACK_TEMPLATE.md)로 알려 준다.

## 10. 문제 해결

| 증상 | 이유 |
|---|---|
| `requires a different Python` | Python이 3.13보다 오래됨 |
| `embree is not available` | embreex를 설치하지 않고 `--backend embree`를 씀. 옵션을 뺀다 |
| `no scene found` | 아래에 `scene_gt.json`이나 `scene_camera.json`이 있는 폴더가 없음 |
| `belongs to a batch with other settings or another version` | 같은 `--out`에 다른 설정을 씀. 새 폴더를 쓴다 |
| `another batch is writing to this output folder` | 같은 폴더로 이미 실행 중 |
| FAIL인데 물체 수가 0 | 장면 파일을 읽지 못함(예: NaN 하나). 이 장면은 하나도 판정되지 않았다. 사건에 적힌 파일을 고치고 다시 검사한다 |
| 모든 물체가 큰 `pose_mm`으로 실패 | 대개 mm가 아니라 m를 썼거나 `depth_scale`이 틀림 |
| 모든 물체가 조금씩 실패 | 규약이 틀렸거나 다른 CAD임 |

결과 파일에는 숫자, 물체 번호, 장면 안의 파일 이름과 해시가 들어간다. 컴퓨터의 폴더 이름은 지운다. `batch`의 결과에는 장면 폴더의 이름이 들어간다. 그래도 남에게 주기 전에 한 번 읽어 본다.
