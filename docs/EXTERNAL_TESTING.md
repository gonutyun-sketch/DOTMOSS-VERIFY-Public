# Test it yourself

How to repeat our checks, test the tool on your own data, compare its speed and send the result. You can stop after any step. Partial results help too.

한국어 요약은 [맨 아래](#한국어-요약)에 있습니다.

## 1. Repeat our checks (about 10 minutes)

```powershell
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install .
.venv/Scripts/dotmoss-verify.exe env
.venv/Scripts/python.exe demo/quickstart.py demo-out --backend cpu
.venv/Scripts/python.exe examples/minimal_inspect.py example-out
.venv/Scripts/python.exe -m unittest discover -s tests
.venv/Scripts/python.exe -m bench.accuracy bench-out
```

| Step | Expected |
|---|---|
| Demo | Last line `all as expected` |
| Example | Last line `as expected` |
| Tests | 207 tests, `OK (skipped=4)`. Three need embreex, one needs the original bop_toolkit files |
| Benchmark | `"all_pass": true`. Compares the built-in renderer with exact formulas for a cube, a sphere and a cylinder |

To run all 207 tests, install `".[embree]"`, get [bop_toolkit](https://github.com/thodan/bop_toolkit) at commit `de5451f78c675ac0aaaf4e9e3852e479aa0963fc` and set `BOP_SOURCE` to its `bop_toolkit_lib` folder.

## 2. Test it on your data

Use synthetic scenes from your own generator, with the CAD that was rendered.

1. **Choose the convention first.** Take it from the documentation of your generator and write it down before the first check. Do not try conventions until a doubtful scene passes.
2. **Check data you trust.** Look at every incident by hand: false alarm, real error or unclear.
3. **Plant errors in a copy.** One error per copy, for example:
   - one object moved 3 mm sideways
   - one object turned by 3°
   - the visible mask of a partly hidden object replaced by its full mask
   - `px_count_visib` changed by 5 % without changing the mask
4. **Count honestly.** Only REJECT on the right object is a detection. HOLD and REVIEW are not. Keep the errors that were missed.

For a formal test with several testers, use [VALIDATION_PROTOCOL.md](VALIDATION_PROTOCOL.md).

## 3. Compare performance

**Speed.** Run the command six times, each time with a new output folder. Leave out the first run, which warms up the disk cache, and report the median of the other five, the number of images and objects, the image size, the number of CAD faces, the processor and the backend.

```powershell
1..6 | ForEach-Object { (Measure-Command { .venv/Scripts/dotmoss-verify.exe inspect demo-out/scenes/1_pose_2mm_off/after --models demo-out/models --convention minus-half-5mm --backend cpu --out "time-$_" }).TotalSeconds }
```

The time includes starting Python. Repeat with `--backend embree` to compare the two backends. Both should give the same decisions.

**Detection, against another method.** Give both the same scenes, CAD and planted errors. Set the limits of both on separate data before you look at the test data. Report for each: errors found, errors missed, undecided objects and false alarms on correct data, with the number of samples. A method that rejects everything finds every error, so always give both sides.

## 4. Send the result

| What | Where |
|---|---|
| Crash or wrong message | Issue form "Bug report" |
| False alarm or missed error | Issue form "Wrong decision" |
| Test on your own data | Issue form "Test report", or the longer [FEEDBACK_TEMPLATE.md](FEEDBACK_TEMPLATE.md) |

Issues are public. Reports hold scene names, file names inside the scene and hashes. `--pictures` adds parts of your images. Do not attach data, CAD or images that you may not publish.

## 한국어 요약

1. **재현:** 위 명령으로 설치, 데모, 예제, 자동 시험, 렌더러 비교를 실행합니다. 데모는 `all as expected`, 자동 시험은 207개 중 4개를 건너뛴 `OK`가 정상입니다.
2. **내 데이터 시험:** 규약을 먼저 정해 적어 두고, 믿을 수 있는 데이터에서 오경보를 확인한 뒤, 복사본에 오류를 하나씩 넣어 봅니다. 맞는 물체에 나온 REJECT만 검출로 세고 HOLD와 REVIEW는 세지 않습니다. 놓친 오류도 함께 적습니다.
3. **성능 비교:** 한 번 예열한 뒤 새 출력 폴더로 5회 이상 재고 중앙값을 적습니다. 다른 방법과 비교할 때는 같은 장면과 CAD를 쓰고, 한계값은 별도 자료로 먼저 정합니다. 검출, 미검출, 보류, 오경보를 모두 적습니다.
4. **제보:** GitHub Issue 양식을 사용합니다. Issue는 공개되므로 공개할 수 없는 데이터, CAD, 영상은 올리지 마세요.
