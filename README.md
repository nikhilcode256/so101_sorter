# SO-101 cube sorter

Sorts red, green and blue cubes into the bowls of the same colour with an SO-101 arm, a phone that looks at the table and a camera on the hand. A learned world model compares the possible moves before each one, five times a second.

Everything that belongs to one particular arm is in `arms/NAME/`. The rest is the same for every arm.

**Not tried yet on a second real arm.** What was tried is under "What was tested". Do the first runs with one hand at the power plug.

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

| Command | |
|---|---|
| `bash fold.sh` / `bash fold.sh go` | shows / does the folding of the arm. `go` is **real motion** |
| `bash fold.sh person` | after the guard has locked the arm; asks a person at each step |
| `bash use_arm.sh NAME` | changes between arms |
| `bash camera.sh NAME`, `bash port.sh NAME` | another camera on the hand, another USB port |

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

The setup, the program and SAM ran from a clean copy of this folder on the Mac it was made on; SAM's weights were already there, so their download is untested. The first four are **simulation**, the last two real:

- **Other angles.** A simulated arm whose joints were 2.5 to 6 degrees off: `calibrate.sh` brought lift, elbow and wrist flex mostly to within 1 degree (once 2.6), the turn of the wrist to within 5. In 2 of 5 arms it did not give a result (once the phone's place was not found, once it refused its own numbers): move the phone and repeat.
- **Another camera on the hand** (moved about 7 mm, turned 3 degrees): the board gave the table's height to within 3 mm, the camera to within about 6 to 10 mm and 2 to 5 degrees.
- **Sorting after calibration**: 6 of 6 scenes, 44 to 68 s. Two arms that were not calibrated also sorted theirs, so these scenes were easy and do not show how much calibration helps.
- **Sorting with the first arm's numbers**: 9 of 10 scenes, 41 to 119 s. In 3 more the safety check refused the first motion because of where the simulated arm happened to stand; the arm then does not start.
- **Phone anywhere**: with nothing known but its lens, its place was found in 8 of 8 recordings of the first arm, 1 to 5 cm off, and in both pictures of a new room.
- **Real, first arm, from this folder** (28 Dec, a room and table it had never seen, one scene): `calibrate.sh` kept the arm's numbers, as it should; `sort.sh` sorted all three cubes in 65 s, one of them out of a wrong bowl.

**Known weakness:** with a black background behind the arm the phone's place was once found 17 cm wrong and nothing was sorted. Avoid a very dark background, and look at the picture that `check.sh` saves: what it lists must be where it really is.

## Where things are

`live/` the program: `robot.py` runs it, `solid.py` and `eye*.py` see, `mind.py` and `model.py` are the world model, `grip_free.py` finds the grips, `out/` has the three trained networks. `robust/` geometry and the simulator, `programs/` drivers and the safety guard, `armfile.py` reads `arms/NAME/`. Licences of the parts made by others are beside them.
