# Installation · 설치

Run the commands in the folder that holds `pyproject.toml`. `pip` fetches NumPy and Pillow from your package index. 아래 명령은 `pyproject.toml`이 있는 폴더에서 실행합니다. NumPy와 Pillow는 `pip`가 받아 옵니다.

## Windows PowerShell

```powershell
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install .
.venv/Scripts/python.exe -m pip check
.venv/Scripts/dotmoss-verify.exe env
.venv/Scripts/python.exe demo/quickstart.py demo-out --backend cpu
```

## Linux x86-64

Tested on Ubuntu 24.04 in GitHub Actions. GitHub Actions의 Ubuntu 24.04에서 확인했습니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m pip check
.venv/bin/dotmoss-verify env
.venv/bin/python demo/quickstart.py demo-out --backend cpu
```

The demo should end with `all as expected`. Use a new output folder for every run. 데모는 `all as expected`로 끝나야 합니다. 실행할 때마다 새 출력 폴더를 쓰세요.

## Options · 선택 사항

| | |
|---|---|
| Faster backend · 빠른 백엔드 | `-m pip install ".[embree]"` adds [embreex](https://github.com/trimesh/embreex). The checks are the same. 검사 내용은 같고 계산이 빨라집니다 |
| Exact versions · 고정 버전 | `-m pip install --require-hashes -r requirements.lock`, then `-m pip install --no-build-isolation --no-deps .` The file covers Windows x64 and Linux x86-64 with CPython 3.14 |
| Offline · 오프라인 | Collect NumPy, Pillow and setuptools wheels for your platform in `wheelhouse`, then `-m pip install --no-index --find-links wheelhouse .` |
| Remove · 제거 | `-m pip uninstall dotmoss-verify`, or delete the `.venv` folder. `.venv` 폴더를 지워도 됩니다 |

## Tests · 시험

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests
```

207 tests take a few minutes. Without embreex and the original bop_toolkit files, 4 are skipped. embreex와 bop_toolkit 원본이 없으면 4개를 건너뜁니다. [Details](EXTERNAL_TESTING.md)
