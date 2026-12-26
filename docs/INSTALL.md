---
---

# Installation Guide

**LFP-TensorPipe** is a desktop application for end-to-end analysis of deep
brain stimulation (DBS) local field potential (LFP) recordings. It carries a
record from import, synchronization, and anatomical localization through
preprocessing, time-frequency and connectivity tensor construction, epoch
alignment, and feature extraction, and every stage can be replayed from the
command line.

This guide installs LFP-TensorPipe on macOS, Windows, and Linux. LFP-TensorPipe
is written in the Python programming language, and the desktop application
includes its own private copy of Python (its *Python runtime*) together with
every library the analysis needs. You do not need to install Python or Conda,
and the application does not change any Python already installed on your
computer. Users who work with Python, and all Linux users, install from source
in the `lfptp` Conda environment, which also provides the `lfptp`
command-line workflow.

## 1. System Requirements

LFP-TensorPipe has no strict hardware requirements. 16 GB of memory or more is
recommended.

| Item | Desktop application | Source installation |
|---|---|---|
| Operating system | macOS on Apple Silicon (M-series processor), or Windows | macOS, Windows, or Linux (tested on Ubuntu) |
| Memory | 16 GB or more recommended | 16 GB or more recommended |

## 2. Choose an Installation Method

| Method | Use it for | Requirements |
|---|---|---|
| Desktop application | Running the GUI without a Python environment | An application package for your operating system and CPU architecture |
| Source installation | Using the GUI, command-line workflow, or Python package | The source repository and the `lfptp` Conda environment |

MATLAB and Lead-DBS are external dependencies for atlas-based **Localize** and
**Contact Viewer**. User Labels requires only the imported record's channels.
Record import, preprocessing, Tensor computation, alignment, and
feature extraction do not require localization. Results can be analyzed without
location columns.

## 3. Desktop Application

### 3.1 macOS

The Apple Silicon package runs on Macs with an M-series processor.

1. Open the supplied `.dmg` file.
2. Drag `LFP-TensorPipe.app` onto the `Applications` shortcut in the installation
   window. Finder Copy/Paste into `Applications` also installs the application.
3. Eject the disk image.
4. Open `LFP-TensorPipe` from `Applications`.

Everything the application needs, including its Python runtime and analysis
libraries, is inside `LFP-TensorPipe.app`, so you do not need to install Python
or Conda.

The application has not been checked by Apple (it is not notarized), so the
first time you open it, macOS may block it with a message that it cannot verify
the app. To allow it:

1. Click `Done` in the message.
2. Open `System Settings` → `Privacy & Security`, scroll down to `Security`,
   and click `Open Anyway` next to the message about LFP-TensorPipe. The button
   is available for about an hour after macOS blocks the app.
3. Confirm when macOS asks again, and enter your login password if prompted.

After this, LFP-TensorPipe opens normally.

### 3.2 Windows

For a Windows desktop package:

1. Extract the supplied archive to a writable directory.
2. Keep the application folder and its bundled files together.
3. Launch `LFP-TensorPipe.exe` from that folder.

### 3.3 External Resources

Install MATLAB and Lead-DBS separately when using Localize or Contact Viewer.
Project data, subject reconstructions, normalization transforms, and atlases
are supplied separately from the application.

The managed MATLAB bridge uses the extension for the running Python and platform
from the selected installation, including the native `.pyd` on Windows.

## 4. Source Installation

Run these commands from the repository root.

### 4.1 Create the Environment

```bash
conda env create -f envs/lfptp_py311_base.yml
conda activate lfptp
```

To synchronize an installed environment with the environment file:

```bash
conda env update -f envs/lfptp_py311_base.yml --prune
conda activate lfptp
```

### 4.2 Install the Package

```bash
python -m pip install -e ".[dev]"
```

On Windows, create and activate the `lfptp` Conda environment directly.
A Python venv created inside an existing Qt-enabled Conda environment can
load the parent's `Qt6Core.dll` and fail when importing a different PySide6.

The desktop environment includes PySide6 for the window, PyAV for frame
decoding, and pyqtgraph and MNE Qt Browser for the synchronized signal view.
The spreadsheet library openpyxl reads and writes feature workbooks.
On Ubuntu with an X11 or Xwayland desktop, including WSL2 with WSLg, Qt needs the EGL and OpenGL shared libraries as well as the xcb libraries. Install them in the Ubuntu environment:

```bash
sudo apt-get install libegl1 libgl1 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libxcb-util1 libxcb-xkb1 libxkbcommon-x11-0
```

With a display available, check the installed video editor using a temporary
record. This opens the synchronized signal view, decodes the first two frames
and saves a frame mark:

```bash
python -m pip check
python -c "from lfptensorpipe.desktop_smoke import run_smoke_video; run_smoke_video()"
```

Run `python -I -c "import lfptensorpipe; print(lfptensorpipe.__file__)"` in the
`lfptp` environment to check which source the launcher will use. For a developer
checkout, the path should end in that checkout's `src/lfptensorpipe/__init__.py`.
Start a new application process after changing the editable installation.

### 4.3 Optional Native CPU and GPU Accelerators (Build Tensor)

Out of the box, **Build Tensor** runs on the standard Python CPU backend with no
compiler required. For substantially faster power, connectivity, SpecParam, and
Burst runs in a source installation, you can optionally build the native CPU
and GPU (Metal or CUDA) accelerator libraries inside the active `lfptp`
environment:

- **macOS (Apple Silicon / ARM64 + Metal):** requires Xcode Command Line Tools
  (`clang++`) and the `lfptp` environment's OpenMP/LAPACK libraries. Builds both
  `tensor_cpu.dylib` (ARM64 CPU) and `tensor_metal.dylib` (Metal GPU):

  ```bash
  conda activate lfptp
  sh src/lfptensorpipe/lfp/accelerator/build_macos.sh
  ```

- **Windows (x64 AVX2 CPU + optional CUDA):** run from an **x64 Native Tools
  Command Prompt for VS** (MSVC `cl`) with `lfptp` activated. Pass `cpu` to
  build only `tensor_cpu.dll`; omit `cpu` (with `CUDA_PATH` set to a CUDA
  Toolkit installation) to also build `tensor_cuda.dll`:

  ```bat
  conda activate lfptp
  src\lfptensorpipe\lfp\accelerator\build.cmd cpu
  rem Or build both CPU and CUDA libraries:
  src\lfptensorpipe\lfp\accelerator\build.cmd
  ```

- **Linux (x86-64 AVX2 CPU + optional CUDA):** requires a C++17 compiler with
  OpenMP (`g++`) and SciPy/NumPy OpenBLAS wheels in `lfptp`. Pass `cpu` to build
  `tensor_cpu.so`, `cuda` to build `tensor_cuda.so` (requires `nvcc` /
  `CUDA_HOME`), or omit the argument to build both:

  ```bash
  conda activate lfptp
  sh src/lfptensorpipe/lfp/accelerator/build_linux.sh cpu
  # Or build both CPU and CUDA libraries:
  sh src/lfptensorpipe/lfp/accelerator/build_linux.sh
  ```

Once compiled, **Build Tensor** uses the native CPU library automatically when
**GPU** is unchecked, and uses Metal (Apple Silicon) or CUDA (Windows / Linux
x86-64) when **GPU** is checked in the GUI—or when `LFPTENSORPIPE_USE_METAL=1`
(macOS) / `LFPTENSORPIPE_USE_CUDA=1` (Windows and Linux) is set for `lfptp run`.
To return to the standard Python CPU path, remove the compiled `tensor_*`
library files from `src/lfptensorpipe/lfp/accelerator/`.

### 4.4 Launch the Application

From the `lfptp` environment, run either command:

```bash
lfptensorpipe
```

```bash
lfptp
```

To execute an exported page configuration without opening the GUI, use
`lfptp run`. See [Command-line workflow](CLI.md) for the inputs, supported
pages, outputs, and error handling.

## 5. First Launch

1. Launch the application.
2. Use `Project +` to select a writable project folder.
3. Select or create a subject, then use `Record +` to import a recording.

An existing Lead-DBS project folder can be selected directly in step 2. The
application scans it and lists every subject it finds (`sub-*` folders under
`derivatives/`, `sourcedata/`, and `rawdata/`), so the whole patient cohort is
available at once. **Localize** then reuses each subject's Lead-DBS
reconstruction from `derivatives/leaddbs/<subject>/` instead of requiring it
to be imported again.

At the default 900 × 600 window size, the Available Features table uses the
space above Subset Selection and Plot Settings. Use the table's scrollbar
to reach its last row.

For localization, open the application configuration dialog:

- macOS: `LFP-TensorPipe -> Preferences...` in the system menu bar.
- Windows: `Settings -> Configs` in the application menu.

![Configs dialog](assets/app-control-reference/controlref-advance-configs-dialog.png)

Set `Lead-DBS Directory` and `MATLAB Installation Path` to the corresponding
installation folders, then click `Save`. The Localize panel reports the MATLAB
connection state. `MATLAB: Ready` confirms the runtime connection; a localization
run also requires the selected subject's anatomical inputs.

## 6. Localize Requirements

Lead-DBS atlas localization uses:

- the configured MATLAB and Lead-DBS installations;
- a subject reconstruction whose contacts match the recording channels;
- the subject's anatomical image and valid normalization transforms;
- an atlas available in the subject's target space and a selection of regions.

Use `Match -> Configure...` to map channels to contacts and `Atlas -> Configure...`
to select the atlas, region assignment method (`Representative point` or
`Contact geometry overlap`), and regions. All recording channels must be mapped before
Apply. See the [Localize tutorial](tutorial/02-localize.md) for the data layout
and workflow.

In the Atlas region list, clearing the last selection marks the list in pink.
Selecting a region restores the normal background. Reopening a saved region
selection shows the normal background immediately.

## 7. Moving a Project Between Operating Systems

Each computer needs its own application installation. Source installations
can use the same Git commit in their own `lfptp` environments. Packaged
installations need a build for their operating system that includes the
fixes. Restart the application after updating it.

A project can be moved to another computer, including between macOS, Windows,
and Linux, without importing or analyzing anything again:

1. Copy the whole project folder, including `sourcedata`, `rawdata`,
   `derivatives`, and any videos or configuration files stored inside it.
2. On the destination computer, select the copied folder with `Project +`.
3. If videos or files referenced by exported JSON configurations are stored
   outside the project folder, copy them to the destination as well. For a
   video, you can instead use `Locate` to select the file.
4. The MATLAB and Lead-DBS paths are saved on each computer, not in the
   project. If you use Localize or Contact Viewer and these paths have not
   been set on the destination computer yet, set them in the configuration
   dialog as described in [First Launch](#5-first-launch).

Results, accepted feature tables, and video annotations are restored
automatically.

### Details

**Feature tables.** Extract Features records output names and the selected
table relative to the trial, using `/` as the separator, and also reads
entries saved with Windows `\` separators. Opening a moved project restores
the accepted tables and selection under the new project location, checked
against the records written when each table was generated.

**Exported JSON configurations.** Relative paths in page and run-plan JSON
files are resolved from the folder containing that JSON. Keep referenced CSV
files, epoch selections, base page files, and preprocessing revision
companions in the same relative locations. Both `/` and `\` separators are
accepted. A path to a file outside the copied folder requires that file on
the destination.

**Videos.** Videos inside the project are registered relative to the project
folder, so Opening Video uses the copy in the current project even when the
original is still reachable. Closing the editor with unchanged settings
preserves the registry. Before playback, the player checks the file size and
video stream. Video IDs, event frames, and annotation revisions are kept when
a project is moved. For a video stored outside the project, keep its location
accessible or use `Locate` to select the file.

If an old video registration has no receipt identifying its original folder,
open Video and click `Save` in the original project before copying it. If the
project has already moved, `Locate` followed by `Save` registers the file in
the current copy.

## 8. Continue

- [Demo tutorial](APP_TUTORIAL.md): import a recording, preprocess it, build
  tensors, align epochs, and visualize extracted features.
- [Control reference](APP_CONTROL_REFERENCE.md): parameters, controls,
  availability rules, and saved results for each page.
- [Command-line workflow](CLI.md): execute exported page configurations.
