# Kinova tic-tac-toe

The Python game reads the team's recorded movements from `manual/motions/sequence.json` and the four standalone joint presets from `manual/motions/jointAngles.json`. A laptop runs the game and sends one Kortex action at a time over TCP. The arm executes each action. The default game and both sequence-runner entry points use these local files.

## Command reference

Extract the ZIP and open a terminal in the folder containing this README and `run_sequence.py`. For hardware commands, activate the same Python environment you use to connect to the Kinova. The examples use `python3` on Linux or WSL. In Windows PowerShell with your project environment active, use `python` in its place. Replace the example IP if your arm uses a different address.

### Play a full round

| Command | What it does |
| --- | --- |
| `python3 manual/tic_tac_toe.py --simulate --no-camera` | Rehearses the prompts and move choices with typed input. Works offline. |
| `python3 manual/tic_tac_toe.py --no-camera --ip 192.168.1.10` | Plays on the **physical arm**. Enter the cell where you drew your O, such as `23` for row 2, column 3. |
| `python3 manual/tic_tac_toe.py --camera --ip 192.168.1.10` | Plays on the **physical arm** using your calibrated camera. Confirm the detected cell after each human move. |

For a hardware round, start with a blank board and the marker in its recorded holder position. Launch **one** of the two hardware game commands. Answer `yes`, choose `o` for yourself, then confirm when clear. The game picks up the marker, draws the grid, and draws the opening X. At the end, confirm marker return and erase by hand. The game runs these movements for you.

### Prepare the camera

| Command | What it does |
| --- | --- |
| `python3 -m pip install -r manual/requirements-camera.txt` | Installs the camera dependencies in the active environment. |
| `python3 manual/board_camera.py --calibrate` | With a grid already drawn, click the outer corners clockwise from top left and press Enter. Saves `board-camera.json` in the current folder. |
| `python3 manual/board_camera.py` | Tests cell detection with the camera alone. Capture the grid, draw an O, then capture again and check the reported cell. |
| `python3 manual/tic_tac_toe.py --simulate --camera` | Rehearses the camera-assisted game without moving the arm. Provide a physical grid for the camera. |

If your webcam is device 1, append `--camera-index 1` to calibration, camera testing and camera gameplay. Run all three from the same folder so they use the same calibration file.

### Inspect and test individual movements

| Command | What it does |
| --- | --- |
| `python3 run_sequence.py --list` | Lists local movement names and step counts offline. |
| `python3 run_sequence.py drawBoard --dry-run` | Prints each grid-drawing target, constraint and pause in order, offline. Substitute any recorded name, such as `drawx22`. |
| `python3 run_sequence.py drawx22 --ip 192.168.1.10` | Runs **one physical movement** after you type `YES`. This example draws the centre X and assumes the board and marker are already set up. |
| `python3 -m unittest discover -s tests -v` | Runs the offline test suite. Camera and SDK tests require their respective dependencies. |
| `python3 run_sequence.py --help` | Lists movement-runner options, including connection settings and timeout. |
| `python3 manual/tic_tac_toe.py --help` | Lists game options, including camera selection and legacy robot-stored playback. |
| `python3 manual/board_camera.py --help` | Lists camera settings for calibration, focus, exposure settling and frame capture. |

## Inspect a recording offline

Run these from the repository directory. Both commands work without the arm or the Kortex SDK.

```sh
python3 run_sequence.py --list
python3 run_sequence.py drawBoard --dry-run
```

The preview prints the tasks in order. `reachPose.targetPose` contains absolute tool targets in the recorded arm setup: x, y and z in metres and thetaX, thetaY and thetaZ in degrees. `reachJointAngles` contains joint IDs 0–5 and angles in degrees. The replay sends the exported constraints and gripper positions, and observes each recorded delay in seconds. All tasks in this recording are sequential. The runner rejects simultaneous task groups.

To edit a recording, change the target under the named sequence in `sequence.json`. Each task embeds its own values, including poses named Retract. Editing the standalone Retract preset only affects standalone playback. New Web App JSON exports in the same format can replace the corresponding files. The XML copies are unnecessary for playback.

## Run the arm

Use the same Kortex Python environment and robot network as the original project. Match the recorded board, tool and marker-holder positions before executing these absolute targets. Keep the E-stop available. For a first hardware check, start with the pen removed and inspect clearance relative to the board. Host-issued actions can have different inter-step timing from Web App playback.

```sh
python3 run_sequence.py drawBoard --ip 192.168.1.10
python3 manual/tic_tac_toe.py --no-camera --ip 192.168.1.10
```

The first command runs one movement after a confirmation. The second starts the interactive game. Choose **O for yourself** with the supplied export. The robot picks up its marker, draws the grid and plays X. The game checks all required local movements before motion. It opens a fresh session for each named movement, checks for a six-joint arm and waits for completion of each commanded action. A timeout, abort or interruption ends playback. The arm must be inspected before retrying a partially completed movement.

| Local name | Contents of this recording |
| --- | --- |
| `getMarker`, `markerDown` | Marker pickup and return, including gripper commands |
| `drawBoard` | 24 tasks to draw the grid |
| `drawx11` through `drawx33` | One X movement for each of the nine cells |
| `drawo11` through `drawo33` | Missing. Add taught movements to play against the robot as O. |
| `eraserUp`, `eraseBoard`, `eraserDown` | Each has a retract and one Cartesian target. The export contains no complete erasing routine. |

Local rounds end with `markerDown`. Erase the board by hand before another round. After teaching and checking complete eraser movements, pass `--robot-eraser` to include them in cleanup. The standalone runner can preview each one now.

The existing minimax opponent, typed input and camera input all use the same move names. In typed mode enter the row and column together (e.g. `11`), or `done` to end early. With full O recordings installed, either player can be X. To exercise game logic offline, run `python3 manual/tic_tac_toe.py --simulate --no-camera`. This simulation prints chosen movement names. Use the sequence runner's `--dry-run` to inspect actual targets.

Connection options include `--ip`, `--username`, `--password` and `--timeout` (seconds per named movement, default 300). For recordings still on the arm, the game's explicit legacy modes are `--kind sequence`, `--kind action` and `--kind auto`. These retain the original automatic eraser cleanup.

Run the tests from the repository root:

```sh
python3 -m unittest discover -s tests -v
```

The existing ROS 2 nodes are in `kinova_ws`. The local game uses the Kortex Python SDK directly.

## USB camera on a tripod

A tripod is a mount; a USB camera connected to the computer is required. This supports cameras OpenCV can open, including typical Microsoft USB webcams. It has not been tested with your specific camera or physical arm.

Install camera dependencies on the computer running the game (a virtual environment is recommended):

```sh
python3 -m pip install -r manual/requirements-camera.txt
```

Keep the camera and board fixed with all nine squares visible, even lighting, dark ink on a light board, and no glare. The arm must withdraw completely from the board view after each X. Keep marks inside the squares, away from grid lines. Detection assumes one new O per human turn.

### Calibrate once

Draw a grid manually before calibration. Run this on your desktop with a display:

```sh
python3 manual/board_camera.py --calibrate
```

Click the four **outer corners of the entire nine-square playing area**, in this order: top-left, top-right, bottom-right, bottom-left. These define the rectangle enclosing the whole board, not the four intersections of the interior grid lines. Row 1 is the top row and column 1 is the left column in this selected orientation; it must match the taught robot coordinates. Press Enter to save `board-camera.json`, R to reset clicks, or Escape to cancel. For another USB camera, add `--camera-index 1`. Recalibrate if the camera, board, resolution, or framing changes. Each newly drawn robot grid must occupy the same calibrated position.

### Test camera detection without moving the arm

Start with an empty grid:

```sh
python3 manual/board_camera.py
```

Press Enter to capture a reference **before** drawing O. Draw O, move clear, then press Enter again. Check the detected coordinate and answer yes or no. Repeat with other empty boxes or enter `done`. This command never connects to the robot.

### Play with camera input

Once detection is reliable and the robot movements have been tested:

```sh
python3 manual/tic_tac_toe.py --camera --ip 192.168.1.10
```

Use the same `--camera-index` as calibration if you changed it. The arm chooses and draws X. Before you draw O, the program asks for a reference image. Then draw O, clear the view, and press Enter to photograph your move. Confirm the detected box, then confirm the workspace is clear before the arm moves. At the end of a local round, the robot returns the marker. Omitting `--camera` retains typed O coordinates.

The camera detects **new dark ink**, not the shape of an O. Multiple changes, changes in occupied squares, large shadows, and large lighting changes are rejected when detected. These checks cannot guarantee recognition of every obstruction or camera movement: inspect every proposed coordinate before accepting it. Rejected pictures do not change the recorded board or trigger robot movement; retry with a clear view or enter `done` to end the round. Never confirm an incorrect coordinate. No automatic motion is triggered merely by a camera image.

### Autofocus and multi-frame capture

Each reference and move capture now discards frames for one second, then checks a rolling burst of seven frames for consistent sharpness and exposure. It combines a stable burst using the per-pixel median to reduce noise. Capture retries internally for up to six seconds; if focus or the image remains unstable, it asks you to retry. Do not draw O until it prints `Reference captured`.

Comparison tolerates small stroke-edge changes from focus variation (a three-pixel neighborhood in the rectified board image). It still rejects substantial missing ink, changes in occupied boxes, and multiple new marks. These thresholds are tested on synthetic images and may need tuning for your camera. No image averaging can recover detail from a persistently out-of-focus lens. If focus continues hunting, use the camera's supported controls to focus on the board and lock manual focus. Keep checking the proposed coordinate before confirming it.

### Autofocus and moving things around the board

Only the calibrated board area (the four clicked corners) is used for capture and detection, so people or objects moving outside the board are ignored. When the camera opens it warms up for 6 seconds so autofocus can settle, and every photo (each reference and each move) again waits 6 seconds before checking a burst of frames; keep the board clear while it waits. Change both with `--settle`. Sharpness is judged by whether it is steady across the burst, not by a fixed level, because a blank board has little detail even in perfect focus. If focus keeps hunting when hands come near, add `--lock-focus` to lock the focus found during warm-up (on cameras that support it). Both options work with `board_camera.py` and `tic_tac_toe.py --camera`.

### Detecting marks on a whiteboard

Ink is judged against the board around it, not against fixed darkness levels, so a greyish marker line on a whiteboard counts and soft shadows or lighting gradients do not. Anything solid and dark covering a large part of a square (a hand, the arm) is rejected. Each photo is the median of 15 frames (`--burst`), which lowers noise so fainter lines can be detected.

Calibration asks the camera for 1280x720 (`--resolution`); the game then uses whatever resolution the calibration recorded. Recalibrate after changing it. The board should fill as much of the camera view as possible: thin lines on a board that covers a small part of the image become faint after the board is stretched to 600x600 pixels.

When a move is not accepted, the program prints how much of each square changed and saves `camera-debug/move-HHMMSS-before.png`, `-after.png` and `-changes.png` (new ink in red, squares outlined in green).
