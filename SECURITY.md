# Security

## Report a problem

Please do not open a public issue for a security problem. Use **Security → Report a vulnerability** on the GitHub page of this repository. Only the maintainers can read that report. If the button is missing, open an issue that says only that you have a security report, without details.

This is an alpha maintained on a best-effort basis. There is no promised response time. Only the latest version gets fixes.

## What to know when using it

- **Untrusted files.** The tool reads JSON, PNG, JPEG and PLY files. It limits PLY size and image size, but it has not been tested against hostile files. Check data from unknown sources in an isolated environment.
- **Local folders.** Use input and output folders that only you can write to. Hashes find accidental changes. They do not prove who wrote a file.
- **Reports.** They contain scene names, file names and hashes, and parts of your images with `--pictures`.
- **Network.** The tool opens no network connection. `pip` does while installing.
- **Git.** When run from a Git checkout, the tool calls `git rev-parse HEAD` to record the version.

## 한국어

보안 문제는 공개 Issue로 올리지 말고 저장소의 **Security → Report a vulnerability**로 알려 주세요. 버튼이 없으면 내용은 쓰지 말고 보안 제보가 있다는 사실만 Issue로 남겨 주세요. 답변 기한은 보장하지 않습니다.
