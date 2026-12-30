# Contributing

This is an alpha. The most useful contribution is a clear report: a false alarm, a missed error, an unclear message or a failed installation.

## Report something

Use the issue forms on GitHub:

| Form | For |
|---|---|
| Bug report | Crash, failed installation, wrong or unclear message |
| Wrong decision | False alarm or missed error |
| Test report | What happened on your own data |

Issues are public. Before you attach a report:

- Check it for scene names and file names you do not want to show. `--pictures` adds parts of your images.
- Do not attach CAD, images or datasets unless you may publish them. A small scene that you made yourself is best.
- Report security problems as described in [SECURITY.md](SECURITY.md), not in an issue.

## Code

Please open an issue before you write code. Contributions are licensed under the [Apache License 2.0](LICENSE), like the project. Only submit code that you have the right to publish, and say if an AI tool wrote it.

During this alpha the checks and the limits in `limits.json` stay as they are. Results from different testers can only be compared if everyone uses the same version. Ideas for new checks are welcome as issues and will be collected.

## Run the tests

```powershell
.venv/Scripts/python.exe -m pip install .
.venv/Scripts/python.exe -m unittest discover -s tests
```

`tests/test_boundary.py` makes sure that the repository holds no CAD, images, personal paths or unexpected imports.

## 한국어

오경보, 놓친 오류, 이해하기 어려운 메시지, 설치 실패를 알려 주시면 가장 도움이 됩니다. GitHub Issue 양식을 한국어로 작성하셔도 됩니다.

- Issue는 공개됩니다. 장면 이름, 영상, CAD처럼 공개할 수 없는 내용은 빼 주세요.
- 코드를 쓰기 전에 Issue로 먼저 알려 주세요. 기여한 코드에는 Apache-2.0이 적용됩니다.
- 알파 기간에는 검사 방식과 임계값을 바꾸지 않습니다.
