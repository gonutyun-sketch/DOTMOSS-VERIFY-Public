# Validation protocol for outside testers

This protocol is not a condition for the public alpha. The alpha is the stage in which it can be carried out. For a quick test see [EXTERNAL_TESTING.md](EXTERNAL_TESTING.md).

**Status: not started. No outside user has run this yet.** All results so far come from the authors and from synthetic data. This page says how an independent test should be done and what would count as a success or a failure, before anyone has seen a result.

## Purpose

Find out whether someone who did not write the tool can install it, check scenes made with their own generator, and trust the answer.

## Who and what

- At least three testers who took no part in the development, with at least two different generators.
- At least one generator that is not BlenderProc.
- Each tester uses their own CAD and at least 20 images with two or more objects per image.
- Only synthetic data. Real camera images are outside the scope of this alpha.

## Steps

| Step | What the tester does | What is recorded |
|---|---|---|
| 1. Install | Follow [USER_GUIDE.md](USER_GUIDE.md), section 1, without help | Worked at the first try or not, time, messages |
| 2. Demo | Run the demo | Last line is "all as expected" or not |
| 3. Declare | Choose the convention from the documentation of the generator, before the first check, and write it down | Convention and reason |
| 4. Trusted data | Check 10 or more images believed to be correct | Every incident. Each one is looked at by hand: false alarm, real error, or unclear |
| 5. Planted errors | Make copies and plant the errors below, one per copy. Someone other than the person reading the results should do it if possible | Found or missed, right object named or not |
| 6. Open data | Check data nobody has verified | Incidents confirmed by hand, and how |
| 7. Report | Fill in [FEEDBACK_TEMPLATE.md](FEEDBACK_TEMPLATE.md) | The form |

Planted errors, each in at least five images:

1. One object moved sideways by 3 mm
2. One object rotated by 3 degrees
3. The visible mask of a hidden object replaced by its full mask
4. `px_count_visib` changed by 5 % without changing the mask
5. All objects moved in the same direction by half a pixel. This equals another pixel rule: REVIEW is the right answer, FAIL is wrong, and PASS is recorded as "not noticed"

## Rules

- The limits in `limits.json` and the convention stay fixed after step 3. If either changes, the test starts again and both runs are reported.
- REVIEW on correct data under the right convention counts as a false alarm.
- Errors that were not found are reported in the same table as those that were.
- An unclear case stays unclear. It is not counted as a success.
- Results of different testers are shown one by one, not only as an average.

## What counts

| Question | Passed when |
|---|---|
| Can it be installed? | All testers reach the end of the demo, at most one of them with help |
| False alarms | At most 2 % of the objects in trusted data, for every tester |
| Planted errors 1 to 4 | At least 90 % found, with the right object named |
| Planted error 5 | No FAIL |
| Use | At least two testers say that the text told them what to fix |

Until all of these pass, the tool stays an alpha. If one fails, the reason goes into the known limits. These numbers are targets set by the authors, not results.

## What this does not show

A passed protocol says that the tool works for these testers and generators. It says nothing about real camera data, about industrial production, or about a comparison with other tools.

## Record

| Tester | Generator | Date | Step reached | Result |
|---|---|---|---|---|
| none yet |  |  |  |  |
