# Kinova tic-tac-toe

The game reads the recorded movements from `manual/motions/sequence.json` and the four standalone joint presets from `manual/motions/jointAngles.json`. A laptop runs the game and sends one Kortex action at a time over TCP. The arm executes each action. The default game and both sequence-runner entry points use these local files.

## Command reference

Extract the repo and open a terminal in the folder containing this README and `run_sequence.py`. This needs to be played on the first Kionva arm, closest to the door of the lab. The game is positioned to work for that arm. The whiteboard needs to be placed in the tape lines, the cup needs to be placed next to it, and the eraser needs to be placed on the right of the board.

### Prepare the camera

| `python3 -m pip install -r manual/requirements-camera.txt` 
Installs the camera dependencies in the environment. 
`python3 manual/board_camera.py --calibrate` 
Include the --camera-index because the camera uses a different index, usually camera index 4 or 6
`python3 manual/board_camera.py` 
Tests cell detection with the camera alone
`python3 manual/tic_tac_toe.py --ui --ip 192.168.1.10 --camera-index 4` |
Play the game and have the UI appear

All three must be run from the folder containing this repo. 

## Run the arm

The first command runs one movement after a confirmation. The second starts the interactive game. It lets the user select their move and check the workplace. The robot picks up its marker, draws the grid and plays X or O.

`getMarker`, `markerDown` 
Marker pickup and return, including gripper commands
`drawBoard` 
24 tasks to draw the grid |
`drawx11` through `drawx33` 
One X movement for each of the nine cells 
`drawo11` through `drawo33` 
Robot plays O
`eraserUp`, `eraseBoard`, `eraserDown`
Erasing routine

## USB camera on a tripod

A tripod is a mount, a USB camera connected to the computer is required. This supports cameras OpenCV can open.

Keep the camera and board fixed with all nine squares visible, even lighting, using dark ink on a light board, and minimizng the glare. The arm must withdraw completely from the board view after each move. Keep marks inside the squares, away from grid lines. Detection assumes one new move per human turn.

### Calibrate once

Click the four outer corners of the entire nine-square playing area, in this order: top-left, top-right, bottom-right, bottom-left. These define the rectangle on the whole board in a way that is scaled.

### Detecting marks on a whiteboard

Ink is judged against the board around it, not against fixed darkness levels. A greyish marker line on a whiteboard counts and soft shadows or lighting gradients do not. Anything solid and dark covering a large part of a square is rejected. Each photo is the median of 15 frames, which lowers noise so fainter lines can be detected.