---
---

# 02\. Anatomical Localization

[← 01. Setup, Import, Sync & Reference Reset](01-setup-and-import.md) · [Tutorial Index](../APP_TUTORIAL.md) · [Next: 03. Preprocess Signal & QC →](03-preprocess-and-qc.md)

The **Localize** panel in the left column maps each bipolar channel (and every ordered/undirected channel pair) to anatomical regions so **Align Epochs → Finish** can automatically merge region membership columns (`SNr_in`, `STN_in`, `STN-STN_in`, etc.) into every aligned table.

LFP-TensorPipe supports two localization sources under **Localize → Source**:

1. **Lead-DBS atlas** (mainline workflow below) — Computes MNI representative coordinates and region membership using a representative point or contact geometry.
2. **User Labels** (Section 4) — MATLAB-free region assignment directly from a CSV table or manual checklist.

## 1. Match Bipolar Channels to Lead-DBS Contacts

With `sub-001 / gait` selected and Lead-DBS reconstruction files present in `/Volumes/Data/demo/derivatives/leaddbs/sub-001/`, click **Localize → Match → Configure...**:

1. Map each bipolar channel to its reconstructed **Recording contact** and **Reference contact** (`SceneRay SR1202 L` for `0_1..2_3` and `SceneRay SR1202 R` for `8_9..10_11`).
2. Keep **Rep. coord** set to `Midpoint` (the native midpoint mapped to MNI).
3. Click **Save**. The summary updates to `6/6 mapped`.

![Localize Match dialog mapping 6 bipolar channels](../assets/app-tutorial/10-localize-match-dialog.png)

## 2. Select Atlas & Target Regions

> **Demo atlas setup:** The `Custom_Ewert_Zhang_Middlebrooks` atlas used in this tutorial ships with the demo dataset, not with Lead-DBS. Before opening the Atlas dialog, copy the folder `/Volumes/Data/demo/dataset/atlas/Custom_Ewert_Zhang_Middlebrooks` into `<Lead-DBS directory>/templates/space/MNI152NLin2009bAsym/atlases/` (for example `/Applications/leaddbs/templates/space/MNI152NLin2009bAsym/atlases/`). LFP-TensorPipe lists only the atlases found in that folder.

Click **Localize → Atlas → Configure...**:

1. Choose **Atlas** = `Custom_Ewert_Zhang_Middlebrooks` (automatically discovered in `MNI152NLin2009bAsym`).
2. Set **Region assignment** to `Representative point` to reproduce the midpoint results below.
3. Check **SNr** and **STN** (`2/20 regions`), then click **Save**.

![Localize Atlas dialog with SNr and STN selected](../assets/app-tutorial/11-localize-atlas-dialog.png)

Back on the main window, **Localize** now displays a **yellow** indicator light (`6/6 mapped`, `2/20 regions`) and the **Apply** button is enabled, signaling that configuration is complete and ready to compute:

![Localize panel ready to run with yellow indicator](../assets/app-tutorial/11b-localize-ready-yellow.png)

## 3. Run Lead-DBS Localize & Inspect 3D Contact Viewer

Click **Apply** in the **Localize** panel. Open `derivatives/lfptensorpipe/sub-001/gait/localize/` to check these tables.

- `channel_representative_coords.csv` (`6` channels)
- `channel_pair_ordered_representative_coords.csv` (`30` directed pairs)
- `channel_pair_undirected_representative_coords.csv` (`15` undirected pairs)

Observed region memberships for `sub-001 / gait`:

| Channel | Recording contact (`anode`) | Reference contact (`cathode`) | MNI (x, y, z) | `SNr_in` | `STN_in` |
|---|---|---|---|---|---|
| `0_1` | `L_K0 (L)` | `L_K1 (L)` | `(-12.19, -16.48, -10.27)` | `True` | `False` |
| `1_2` | `L_K1 (L)` | `L_K2 (L)` | `(-12.97, -15.45, -8.44)` | `False` | `True` |
| `2_3` | `L_K2 (L)` | `L_K3 (L)` | `(-13.94, -14.41, -6.54)` | `False` | `True` |
| `8_9` | `R_K8 (R)` | `R_K9 (R)` | `(12.20, -14.56, -10.98)` | `True` | `False` |
| `9_10` | `R_K9 (R)` | `R_K10 (R)` | `(12.44, -13.21, -9.12)` | `True` | `True` |
| `10_11` | `R_K10 (R)` | `R_K11 (R)` | `(12.52, -11.83, -7.26)` | `False` | `True` |

Once finished, the **Localize** indicator light turns **green**, the status reads `Active: Lead-DBS`, and the action button changes to `Up to date`:

![Main window after Lead-DBS Localize completes green](../assets/app-tutorial/12-localize-post-run.png)

Click **Contact Viewer** to inspect the bipolar midpoints against the **STN** and **SNr** surfaces. In **Contact Display**, adjust **Radius** if the points are hard to see.

![Lead-DBS 3D Contact Viewer rendered view](../assets/app-tutorial/contact-viewer-rendered-view.png)

![Lead-DBS 3D Contact Viewer Contact Display controls (representative point mode)](../assets/app-tutorial/contact-viewer-sphere-control.png)

> Export your localization settings anytime via **Localize → Configs → Export Configs...** (saved as `/Volumes/Data/demo/dataset/configs/localize/lfptensorpipe_localize_config.json`).

### Check how much of each contact lies inside a region

1. Return to **Atlas → Configure...** and select **Contact geometry overlap** under **Region assignment**. Keep **SNr** and **STN** selected. You can keep **Midpoint** in **Match** to display the same points.
2. Click **Save**, then **Apply**. In **Contact Viewer**, toggle **Contact geometry** to compare the contact envelopes with the midpoints:

![Lead-DBS 3D Contact Viewer showing contact geometry envelopes and midpoints](../assets/app-tutorial/contact-viewer-geometry-rendered-view.png)

![Contact Viewer Contact Display dialog with Contact geometry and Opacity controls](../assets/app-tutorial/contact-viewer-geometry-control.png)

3. In `contact_region_overlap.csv`, find `L_K0 (L)` and `L_K1 (L)`. In this demo, their `STN_overlap` values are approximately `0.000` and `0.644`. In `channel_representative_coords.csv`, channel `0_1` has the mean overlap of `0.322`. Its midpoint lies outside STN, but K1 overlaps STN, so geometry mode gives `STN_in = True`.
4. For directional leads, hover over any yellow ⚠ beside **Active** and review the flagged contacts in Lead-DBS. A green light means the settings were applied successfully.

If you already extracted features, repeat **Align Epochs → Finish** and **Extract Features** to include the applied labels. You can reuse your tensors and time alignment.

## 4. Alternative: MATLAB-Free User Labels

If MATLAB or Lead-DBS is unavailable—or when anatomical labels come from external imaging pipelines—switch **Localize → Source** to `User Labels` and click **Edit / Import...**:

1. Click **Import CSV...** and load `/Volumes/Data/demo/dataset/sub-001-gait/user_labels.csv` (or edit region checkboxes directly in the grid).
2. Click **Save**, then click **Apply** in the **Localize** panel. Downstream **Align Epochs → Finish** will display `Merge Location Info: Ready · User Labels` and merge your custom regions identically to Lead-DBS.

![User Labels dialog populated from CSV](../assets/app-tutorial/13-user-labels-dialog.png)

---

[← 01. Setup, Import, Sync & Reference Reset](01-setup-and-import.md) · [Next: 03. Preprocess Signal, Video Annotation & QC →](03-preprocess-and-qc.md)
