# DOTMOSS VERIFY

**BOP 형식 합성 데이터**의 라벨, 마스크, 깊이 영상, CAD가 서로 맞는지 검사하는 프로그램입니다. CPU에서 실행하고, 원본 폴더와 CAD를 읽기만 하며, 확인하지 못한 항목도 함께 알려 줍니다.

**v0.9.0a1 · 공개 알파 · [Apache-2.0](LICENSE) · [English](README.md) · [사용자 설명서](docs/USER_GUIDE_KO.md)**

> **렌더링한 합성 데이터에만 사용하세요. 실제 센서로 찍은 데이터에는 쓰지 않습니다.** 이전 버전의 내부 시험에서 실제 센서 자료인 [T-LESS](http://cmp.felk.cvut.cz/t-less/) 6장면의 공개 라벨 1,950개 중 1,875개를 REJECT로 판정했습니다. 원인은 확인되지 않았으므로 라벨이 틀렸다는 뜻이 아니라, 이 도구를 그 자료에 쓸 수 없다는 뜻입니다.

## 어디에 쓰나

합성 학습 데이터에는 학습 코드가 알려 주지 않는 실수가 들어가기 쉽습니다. 자세의 단위가 틀리거나, 가시 마스크가 앞 물체를 무시하거나, 이전에 내보낸 `scene_gt_info.json`이 남거나, 라벨이 반 픽셀 밀리는 경우입니다. DOTMOSS VERIFY는 저장된 자세로 CAD를 그려 깊이와 마스크에 대조하고, 오류로 보이는 것을 사건 단위로 알려 줍니다.

이 알파는 개인 연구와 포트폴리오로 무료 공개하며, 다른 사람이 써 보고 검증할 수 있게 하는 것이 목적입니다.

검사하는 것은 **일관성**입니다. 라벨과 영상이 똑같이 틀렸다면 서로 맞으므로 찾지 못합니다.

## 설치

CPython 3.13 이상이 필요합니다. 시험한 기준 환경은 Windows x64와 CPython 3.14입니다. 그래픽 카드, 컴파일러, 관리자 권한은 필요 없습니다. 저장소를 내려받거나 복제한 뒤 그 폴더에서 터미널을 엽니다.

```powershell
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install .
```

Linux에서는 `python3 -m venv .venv`와 `.venv/bin/python`을 씁니다. 더 빠른 선택 백엔드는 [설치 안내](docs/INSTALL.md)를 보세요.

## 실행해 보기

```powershell
.venv/Scripts/python.exe demo/quickstart.py demo-out --backend cpu
```

오류가 하나씩 든 작은 장면 5개를 만들어 검사하고, 고친 뒤 다시 검사합니다. 내려받는 자료는 없습니다. 수정 전 FAIL 4건과 REVIEW 1건, 수정 후 PASS 5건이 나오고 마지막 줄이 `all as expected`이면 정상입니다. `demo-out/index.html`에서 전후 그림을 볼 수 있습니다. `report.json`을 읽는 더 작은 예제는 [examples](examples/README.md)에 있습니다.

## 내 데이터 검사하기

```powershell
.venv/Scripts/dotmoss-verify.exe inspect my_dataset/train_pbr/000000 --models my_dataset/models --convention minus-half-5mm --out result-000000
.venv/Scripts/dotmoss-verify.exe batch my_dataset/train_pbr --models my_dataset/models --convention minus-half-5mm --out result-all
```

`--convention`은 내보내기 프로그램이 픽셀 중심과 가시성을 정한 방식입니다. 도구가 짐작하지 않으므로 직접 지정합니다.

| 데이터 | 규약 |
|---|---|
| BlenderProc `write_bop()` | `blenderproc-pyrender` |
| 왼쪽 위 픽셀의 중심이 (0.5, 0.5). OpenGL, pyrender 등 | `minus-half-5mm`, `minus-half-15mm` |
| 왼쪽 위 픽셀의 중심이 (0, 0). OpenCV 방식 | `integer-5mm`, `integer-15mm` |

폴더 구조와 전체 규약, 메시지 설명은 [사용자 설명서](docs/USER_GUIDE_KO.md)에 있습니다.

## 판정의 뜻

| 물체 | 뜻 |
|---|---|
| PASS | 필요한 값을 모두 쟀고 모순을 찾지 못했습니다. **라벨이 맞다는 증명은 아닙니다** |
| REJECT | 이 물체의 저장된 자료가 서로 모순됩니다 |
| HOLD | 증거가 모자라 맞다고도 틀리다고도 할 수 없습니다. 오류가 있어도 찾지 못한 상태입니다 |
| REVIEW | 다른 규약이면 차이가 설명됩니다. 규약 선언부터 확인하세요 |

| 장면 | 종료 코드 | 뜻 |
|---|---:|---|
| PASS | 0 | 확인한 범위에서 모순이 없음 |
| FAIL | 1 | 결함이 하나 이상 있음 |
| INSUFFICIENT | 3 | 결함은 못 찾았지만 HOLD인 물체가 있음 |
| REVIEW | 5 | 다른 규약이 더 잘 맞음 |
| ERROR | 6 | `batch`만 해당. 검사하지 못한 장면이 있음 |

잘못된 명령은 2, 중단된 배치는 130을 반환합니다.

## 지금까지의 결과

모든 수치는 **개발자가 합성 장면으로 수행한 내부 시험**입니다. **이 버전을 시험한 외부 사용자는 아직 없습니다.** 장면은 프로그램으로 만든 단순한 도형 1~2개를 208 × 156 픽셀로 그린 것입니다. 묶음마다 기본 장면이 24개이고, 장면마다 다섯 조건을 시험했습니다. 장면당 물체 하나만 채점했습니다.

| 조건 | 1군 (24) | 2군 (24) |
|---|---|---|
| 맞는 데이터 | PASS 18, HOLD 6, **오경보 0** | PASS 18, HOLD 6, **오경보 0** |
| 자세를 옆으로 6 mm 이동 | REJECT 24 | REJECT 24 |
| 자세를 12° 회전 | REJECT 20, HOLD 2, REVIEW 2 | REJECT 19, HOLD 5 |
| 픽셀 규약을 잘못 선언 | REVIEW 24 | REVIEW 24 |
| RGB 파일 손상 | REJECT 24 | REJECT 24 |

HOLD와 REVIEW는 검출로 세지 않습니다. 표본이 24개뿐이라 불확실성이 큽니다. 95 % 구간으로 보면 24/24는 실제 비율이 86 %여도 나올 수 있고, 오경보 0건은 실제 비율이 14 %여도 나올 수 있습니다. 데이터가 다르면 결과도 달라집니다. [시험 방법, 파일 손상 시험, 한계](docs/VALIDATION_RESULTS.md)

## 지원 범위와 한계

| | 상태 |
|---|---|
| Windows 10 x64, CPython 3.14 | 설치, 데모, 전체 시험 확인 |
| Windows 10 x64, CPython 3.13 | 설치, 데모, 내장 백엔드의 전체 시험 확인 |
| Windows 10 x64, CPython 3.15 | 설치와 데모만 확인 |
| Ubuntu 24.04 x86-64, CPython 3.13과 3.14 | GitHub Actions에서 설치, 데모, 전체 시험 확인. 다른 배포판은 확인하지 않음 |
| macOS, ARM | 확인하지 않음 |
| 데이터 | BOP 형식의 렌더링 장면과 mm 단위 원본 CAD |
| 실제 센서 데이터, 물리적 정확도, 허용오차 보증 | **지원하지 않음** |

- 작거나 얇거나 많이 가려진 물체는 HOLD가 되기 쉽습니다.
- 대칭축을 중심으로 한 회전은 찾을 수 없습니다.
- 라벨과 영상에 똑같이 들어간 오류는 통과합니다.
- 면을 줄이거나 바꾼 CAD, 16비트 실수로 저장한 깊이는 오경보를 낼 수 있습니다.
- 영상 파일이 정상이어도 내용이 맞는 장면인지는 확인하지 않습니다.
- 다른 도구와 비교한 우열은 주장하지 않습니다.

결과 파일에는 장면 이름과 파일 해시가 들어가고, `--pictures`를 쓰면 영상 일부도 들어갑니다. 공유하기 전에 확인하세요. 네트워크로 보내는 것은 없습니다.

## 시험에 참여하기

이 알파는 다른 사람이 직접 확인해 볼 수 있도록 준비한 것입니다. 오경보와 놓친 오류를 알려 주시면 가장 도움이 됩니다.

- [직접 시험하는 방법](docs/EXTERNAL_TESTING.md) (영어, 한국어 요약 포함)
- [오류 제보와 피드백](CONTRIBUTING.md)
- [보안 문제](SECURITY.md)

## 더 보기

[기술 원리](docs/DESIGN_KO.md) · [변경 이력](CHANGELOG.md) · [제3자 고지](THIRD_PARTY_NOTICES.md)

## AI 활용

코드, 시험, 문서의 대부분을 AI 코딩 도구(Claude, ChatGPT/Codex)가 작성했고, 내부 시험을 실행할 때도 AI의 도움을 받았습니다. 목표와 단계별 범위는 사람이 정했습니다. 다른 알파 소프트웨어와 마찬가지로, 믿고 쓰기 전에 코드를 읽고 직접 시험해 보세요.

## 라이선스

Copyright 2026 Dotmoss. [Apache License 2.0](LICENSE)에 따라 사용할 수 있습니다. 포함된 bop_toolkit 발췌 코드는 MIT이며 [제3자 고지](THIRD_PARTY_NOTICES.md)에 있습니다.
