# Installation Guide

LFP-TensorPipe runs as a desktop application or from a Python source checkout.
The desktop application includes its Python runtime. A source installation also
provides the `lfptp run` command-line workflow.

## 1. Choose an Installation Method

| Method | Use it for | Requirements |
|---|---|---|
| Desktop application | Running the GUI without a Python environment | An application package for your operating system and CPU architecture |
| Source installation | Using the GUI, command-line workflow, or Python package | The source repository and the `lfptp` Conda environment |

MATLAB and Lead-DBS are external dependencies for atlas-based **Localize** and
**Contact Viewer**. User Labels requires only the imported record's channels.
Record import, preprocessing, Tensor computation, alignment, and
feature extraction do not require localization. Results can be analyzed without
location columns.

## 2. Desktop Application

### 2.1 macOS

The Apple Silicon package runs on Macs with an M-series processor.

1. Open the supplied `.dmg` file.
2. Drag `LFP-TensorPipe.app` onto the `Applications` shortcut in the installation
   window. Finder Copy/Paste into `Applications` also installs the application.
3. Eject the disk image.
4. Open `LFP-TensorPipe` from `Applications`.

The application contains its Python runtime, scientific dependencies, icons,
and default settings. It does not require a Conda installation. The local
macOS package is ad-hoc signed and is not notarized; installation remains subject
to your macOS software-security policy.

### 2.2 Windows

For a Windows desktop package:

1. Extract the supplied archive to a writable directory.
2. Keep the application folder and its bundled files together.
3. Launch `LFP-TensorPipe.exe` from that folder.

Align Run writes each candidate file beside its destination. The binary
writer uses a short temporary basename, including when the destination is
already a staged file. The completed set is promoted together.

### 2.3 External Resources

Install MATLAB and Lead-DBS separately when using Localize or Contact Viewer.
Project data, subject reconstructions, normalization transforms, and atlases
are supplied separately from the application.

The managed MATLAB bridge uses the extension for the running Python and platform
from the selected installation, including the native `.pyd` on Windows.

## 3. Source Installation

Run these commands from the repository root.

### 3.1 Create the Environment

```bash
conda env create -f envs/lfptp_py311_base.yml
conda activate lfptp
```

To synchronize an installed environment with the environment file:

```bash
conda env update -f envs/lfptp_py311_base.yml --prune
conda activate lfptp
```

### 3.2 Install the Package

```bash
python -m pip install -e ".[dev]"
```

On Windows, create and activate the `lfptp` Conda environment directly.
A Python venv created inside an existing Qt-enabled Conda environment can
load the parent's `Qt6Core.dll` and fail when importing a different PySide6.

The desktop environment includes PySide6 for the window, PyAV for frame
decoding, and pyqtgraph and MNE Qt Browser for the synchronized signal view.
The spreadsheet library openpyxl reads and writes feature workbooks.
On Ubuntu with an X11 or Xwayland desktop, install the Qt xcb dependencies:

```bash
sudo apt-get install libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libxcb-util1 libxcb-xkb1 libxkbcommon-x11-0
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

### 3.3 Launch the Application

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

## 4. First Launch

1. Launch the application.
2. Use `Project +` to select a writable project folder.
3. Select or create a subject, then use `Record +` to import a recording.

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

## 5. Localize Requirements

Lead-DBS atlas localization uses:

- the configured MATLAB and Lead-DBS installations;
- a subject reconstruction whose contacts match the recording channels;
- the subject's anatomical image and valid normalization transforms;
- an atlas available in the subject's target space and a selection of regions.

Use `Match -> Configure...` to map channels to contacts and `Atlas -> Configure...`
to select the atlas and regions. All recording channels must be mapped before
Apply. See the [Localize tutorial](APP_TUTORIAL.md#4-localize) for the data layout
and workflow.

In the Atlas region list, clearing the last selection marks the list in pink.
Selecting a region restores the normal background. Reopening a saved region
selection shows the normal background immediately.

## 6. Moving a Project Between Operating Systems

Each computer needs its own application installation. Source installations
can use the same Git commit in their own `lfptp` environments. Packaged
installations need a build for their operating system that includes the
fixes. Restart the application after updating it.

Copy the whole project folder, including `sourcedata`, `rawdata`,
`derivatives`, and any project-owned media or configuration folders. Select
the copied folder with `Project +` on the destination. Features stores output
names and the selected table relative to the trial, using `/` as the
separator. It also reads existing Windows-style
entries. Opening a moved project restores its accepted tables and selection
against the new project root, using the original generation receipts.

Relative paths in page and run-plan JSON files are resolved from the folder
containing that JSON. Keep referenced CSV files, epoch selections, base page
files and preprocessing revision companions in the same relative locations.
Nested references accept both `/` and Windows `\` separators. A path to a
file outside the copied folder requires that file on the destination.

Videos inside the project are registered relative to its root. Opening Video
uses the media in the current copy, even when the original is still online.
For an older absolute registration, the record's saved Raw or Finish output
location can identify the original project root, including the `/var` and
`/private/var` names for the same macOS directory. Closing the editor with
unchanged settings preserves the registry. The player checks the file
size and stream before playback. Moving a project preserves video IDs, event
frames and annotation revisions. For media stored outside the project, keep
the external location accessible or use `Locate` to select the file.

If an old video registration has no receipt identifying its original folder,
open Video and click `Save` in the original project before copying it. If the
project has already moved, `Locate` followed by `Save` registers the file in
the current copy.

## 7. Continue

- [Demo tutorial](APP_TUTORIAL.md): import a recording, preprocess it, build
  tensors, align epochs, and visualize extracted features.
- [Control reference](APP_CONTROL_REFERENCE.md): parameters, controls,
  availability rules, and saved results for each page.
- [Command-line workflow](CLI.md): execute exported page configurations.
