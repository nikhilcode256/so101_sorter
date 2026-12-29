# SO-101 cube sorter

Sorts red, green and blue cubes into the bowls of the same colour with an SO-101 arm, a phone that looks at the table and a camera on the hand. A learned world model compares the possible moves before each one, five times a second.

Everything that belongs to one particular arm is in `arms/NAME/`. The rest is the same for every arm.

**Presentation:** [PDF](presentation/ForeSort_CodeRed26_Round2.pdf), [PowerPoint with videos](presentation/ForeSort_CodeRed26_Round2.pptx)

**Tried on three real arms:** 21 of 29 runs sorted all three cubes within 150 s (red 6 of 8, black 6 of 9, orange 9 of 12), with the same networks and scenes chosen by hand. More under "What was tested". Do the first runs on a new arm with one hand at the power plug.

## You need

- a Mac with an Apple chip, `xcode-select --install`, [uv](https://docs.astral.sh/uv/) and `brew install android-platform-tools`
- an SO-101 follower arm (STS3215 motors, 12 V or 7.4 V)
- an Android phone with the app **DroidCam**, on USB, USB debugging allowed. It must see the whole arm and all bowls and cubes, and may stand anywhere. With SAM installed its place is found from any side in about 20 s; without SAM put it to the side of the arm, not straight in front
- a USB camera on the hand, held where it is in `docs/folded.png`. The same camera in the same holder as on the first arm is easiest
- three cubes of about 35 to 40 mm and three bowls, the bowls not higher than 10 cm

## Setup, once per Mac

```bash
bash setup.sh
```

```bash
bash simulate.sh
```

The second one runs the whole program with a simulated arm. No hardware is needed; it should end with `SORTED`.

Optional, for stacked cubes and cubes in bowls: SAM 3 as a second opinion (about 6 GB). Meta gives the weights only to people who accepted its licence at <https://huggingface.co/facebook/sam3>; then `.venv_sam/bin/hf auth login`, then:

```bash
bash setup.sh sam
```

`sort.sh` uses it by itself when it is there.

## A new arm, once per arm

| | Command | Moves? | What it does |
|---|---|---|---|
| 1 | `bash new_arm.sh NAME` | no | finds the port, reads the calibration that is already in the motors, how the arm is folded, which camera is on the hand |
| 2 | `bash check.sh` | no | motors, cameras, what it sees on the table, what the first motion would be |
| 3 | `bash calibrate.sh` | **yes**, about a minute, slowly, high above the table | the arm's positions in the phone's pictures give its angles |
| 4 | `bash calibrate.sh board` | **yes**, the same motion | only if the camera on the hand or its holder is another one than on the first arm |
| 5 | `bash check.sh` | no | once more, with the new numbers |

- **Step 1** never writes into the motors. If the arm was never calibrated, or not from end to end, it says so and names `calibrate_motors.sh` (LeRobot's own calibration, which **replaces** the one in the motors).
- **Step 3** says itself whether its result is `USABLE` and asks before it is kept. If it says `DO NOT USE`, move the phone so that it sees the whole arm from the side and do it again.
- **Step 4** needs `docs/board.pdf`, printed at 100 % and flat on the table, its middle 27 cm in front of the axis on which the arm turns, the marked edge towards the arm. It also measures the height of the table. Measure one square with a ruler, printers often scale.

## Sorting

```bash
bash sort.sh
```

Each scene waits for a person: SPACE tests the stop key, then type MOVE. **SPACE or ESC stops the arm at any time.** After 150 s it opens the hand and folds. Pictures and logs are in `arms/NAME/runs/`, the list of scenes in `trials.csv` there.

An order planner (`live/order.py`) works out which cube goes where next, and may first put one aside on the table, for example when every cube lies in another cube's bowl. While it cannot tell how everything lies, the plain rules in `live/mind.py` decide. `bash sort.sh --no-order` sorts without it.

| Command | |
|---|---|
| `bash fold.sh` / `bash fold.sh go` | shows / does the folding of the arm. `go` is **real motion** |
| `bash fold.sh person` | after the guard has locked the arm; asks a person at each step |
| `bash use_arm.sh NAME` | changes between arms |
| `bash camera.sh NAME`, `bash port.sh NAME` | another camera on the hand, another USB port |

### Start and stop from the page

```bash
bash ui.sh
```

It opens the same page with buttons. Start it in the Mac's own Terminal, which has to stay open: only there the Mac allows the camera.

- **Start**, then **Start the arm**: checks the hand camera, the phone and the arm, folds the arm if it is not folded, and sorts. After a break of 10 minutes or more DroidCam is started anew first, also when the page is opened; before that only if it sends no pictures. At the end the arm folds and its motors go off by themselves, so keep the space in front of it empty.
- **Stop** (or SPACE, on the page and in the Terminal): ends the preparations, or stops the arm where it is. The next Start folds it first.
- **Restart all**: starts DroidCam anew, checks camera and arm, and folds the arm if needed.

Before the motors go on, the program waits for a sign from the page that takes the same way as a stop. Without it nothing moves. If the phone is locked or a plug is out, the page says so and goes on by itself afterwards. The hand camera is started once and then left alone while it sends pictures, because starting it is what makes it hang; if it hangs the page says so, and only pulling its USB plug helps. After a lock of the safety guard the page starts nothing: look at the arm, then `bash fold.sh person`.

### The page: what it sees and does next

`sort.sh` opens http://127.0.0.1:8740 by itself (`PAGE=0 bash sort.sh`: without it). It shows the phone's picture with what the quick eye (filled) and SAM (dashed) find, what the arm does now and next, and the world model: the table from above, and below them up to four motions with where each would lead (violet: the one the arm makes, dots: 12 of its 60 possible ends, close together means sure, %: the cube is gripped, or stays in the hand or its bowl). "Reality" shows, while a cube moves, its last forecast (dotted) against what came about a second later (white), and otherwise the live picture of the hand's camera. "Next change" in a recording jumps to the next moment at which it changed the plan. SPACE on the page stops the arm as SPACE in the Terminal does; test the one in the Terminal first, it does not depend on a browser.

The options shown are asked again beside the running program (`live/foresee.py`, 60 tries each); the arm decides on its own with fewer tries and only for a clear gain. `.venv/bin/python live/foresee.py arms/NAME/runs/TIME` prints the forecast errors of a run.

`bash show.sh` opens the page alone, to replay recorded runs. The pictures stay on this computer. A run recorded before the page existed is made visible with `.venv/bin/python live/rewatch.py arms/NAME/runs/TIME`.

## If something is wrong

| It says | Do |
|---|---|
| the phone's place is not known | the phone must see the whole arm, nothing in front of it. Install SAM (`bash setup.sh sam`) if it is not there. If it stays: the angles are too far off, fold the arm exactly as in `docs/folded.png` and do `new_arm.sh` again |
| the motors' calibration differs | the arm was calibrated again with another program: `new_arm.sh` again |
| P, I, D differ from 16, 0, 32 | run any LeRobot program of this arm once, it sets them |
| voltage out of range | wrong power supply, or `motor_voltage` in `arms/NAME/limits.toml` |
| cannot go there safely | the arm does not start from where it stands: `bash fold.sh`, then `bash fold.sh go` |
| the hand's camera gives no picture | unplug its USB cable and plug it in again |

Only one program may use the arm at a time. Speed is limited to 15 degrees per second in `arms/NAME/limits.toml`; `programs/real_tower/guard/so101_guard.py` refuses anything beyond its own fixed limits.

## What was tested

The setup, the program and SAM ran from a clean copy of this folder on the Mac it was made on; SAM's weights were already there, so their download is untested. The first four are **simulation**, the others real:

- **Other angles.** A simulated arm whose joints were 2.5 to 6 degrees off: `calibrate.sh` brought lift, elbow and wrist flex mostly to within 1 degree (once 2.6), the turn of the wrist to within 5. In 2 of 5 arms it did not give a result (once the phone's place was not found, once it refused its own numbers): move the phone and repeat.
- **Another camera on the hand** (moved about 7 mm, turned 3 degrees): the board gave the table's height to within 3 mm, the camera to within about 6 to 10 mm and 2 to 5 degrees.
- **Sorting after calibration**: 6 of 6 scenes, 44 to 68 s. Two arms that were not calibrated also sorted theirs, so these scenes were easy and do not show how much calibration helps.
- **Sorting with the first arm's numbers**: 9 of 10 scenes, 41 to 119 s. In 3 more the safety check refused the first motion because of where the simulated arm happened to stand; the arm then does not start.
- **Phone anywhere**: with nothing known but its lens, its place was found in 8 of 8 recordings of the first arm, 1 to 5 cm off, and in both pictures of a new room.
- **Real, first arm, from this folder** (28 Dec, a room and table it had never seen, one scene): `calibrate.sh` kept the arm's numbers, as it should; `sort.sh` sorted all three cubes in 65 s, one of them out of a wrong bowl.

- **Real, two more arms** (black 28 Dec, orange 29 Dec, another room): each calibrated with its own cameras and sorted 3 of 3 in its first run. The 8 runs that failed on all three arms: 5 out of time, 2 stalls at the end stop of the wrist, 1 without a result.
- **The world model's forecasts** in 21 real runs: 14 mm off on average 1.4 s ahead for the cube being handled, a simple rule 21 mm. While carrying 6 mm, when a cube drops 44 mm. In simulation it does not sort more tables (66 % with it, 76 % without); on the real arm that is not compared yet.

**Known weakness:** with a black background behind the arm the phone's place was once found 17 cm wrong and nothing was sorted. Avoid a very dark background, and look at the picture that `check.sh` saves: what it lists must be where it really is.

## Where things are

`live/` the program: `robot.py` runs it, `solid.py` and `eye*.py` see, `mind.py` and `model.py` are the world model, `grip_free.py` finds the grips, `out/` has the three trained networks. `robust/` geometry and the simulator, `programs/` drivers and the safety guard, `armfile.py` reads `arms/NAME/`. Licences of the parts made by others are beside them.
