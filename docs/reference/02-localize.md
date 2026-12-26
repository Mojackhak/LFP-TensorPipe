---
---

# 02\. Anatomical Localization Controls

[← 01. Main Window, Dataset & Import](01-main-window-and-dataset.md) · [Control Reference Index](../APP_CONTROL_REFERENCE.md) · [Next: 03. Preprocess Signal & QC →](03-preprocess-signal.md)

Localize finds out which brain regions each channel and each channel pair lies in. There are two ways to do this:

- **Lead-DBS atlas**: uses the subject's Lead-DBS electrode reconstruction and an atlas. Needs MATLAB and Lead-DBS (set them in [Configs](01-main-window-and-dataset.md#2-configs-dialog)).
- **User Labels**: you tick the regions of each channel yourself, or import them from a CSV. Needs no MATLAB.

Localize is optional. Without it, the feature tables simply have no region columns.

## 1. Localize Panel (Main Window Left Column)

![Localize panel](../assets/app-control-reference/controlref-basic-localize-panel.png)

| Control | Values (default) | What it does |
|---|---|---|
| Indicator light | `gray` / `yellow` / `green` | `gray` = nothing applied and no source ready; `yellow` = a source is ready but not applied, the settings changed since the last Apply, or the last Apply failed; `green` = the applied result matches the current settings |
| **MATLAB:** status | `Idle`, `Starting`, `Ready`, `Failed` | State of the MATLAB connection. MATLAB starts by itself when an action needs it. Hover over `Failed` to see the reason |
| **Match → Configure...** | — | Opens **Match** (section 2), which links each channel to electrode contacts. The label next to it shows `mapped/total` channels. Needs Lead-DBS and the subject's reconstruction |
| **Atlas → Configure...** | — | Opens **Configure Localize Atlas** (section 3). The label shows `selected/total regions` |
| **User Labels → Edit / Import...** | — | Opens **Channel Region Labels** (section 4). The label shows `assessed/total` channels |
| **Source** | `Lead-DBS atlas`, `User Labels` (the source applied last, else the first one whose settings are complete) | Which method the next **Apply** uses. A source is greyed out until its settings are complete; hover over it to see what is missing |
| **Active:** | `Lead-DBS`, `User`, `—` | Shows the result used by later stages. Hover over **Active** for the applied atlas and method. A yellow ⚠ beside **Lead-DBS** flags an unconfirmed contact orientation. A missing result is marked **⚠** on the label with a “not ready” tooltip. |
| **Apply** | — | Computes the regions with the selected **Source** and makes it the active result. Shows **Up to date** (and is disabled) when the active result already matches the settings |
| **Contact Viewer** | — | Opens the Lead-DBS 3D viewer with the contacts and the atlas of the last Lead-DBS result. Available after a Lead-DBS Apply |
| **Configs** → **Import Configs...** / **Export Configs...** | JSON file | Loads / saves the Match and Atlas settings, to reuse them on another record. Export needs a complete Match and an atlas with regions |

**Results.** Look in `derivatives/lfptensorpipe/<subject>/<record>/localize/` for the Lead-DBS tables and its `user_labels/` subfolder for User Labels. Each table is available as `.csv` and `.pkl`.

| File | One row per | Region columns |
|---|---|---|
| `channel_representative_coords` | Channel | `<region>_in` follows the applied assignment method. Geometry also provides `<region>_overlap` and `orientation_status`. |
| `contact_region_overlap` (geometry only) | Reconstructed physical contact, including unused contacts | `<region>_in`, `<region>_overlap` and `<region>_overlap_mm3` |
| `channel_pair_undirected_representative_coords` | Channel pair (order ignored) | `<regionA>-<regionB>_in`: `True` if one channel is in region A and the other in region B |
| `channel_pair_ordered_representative_coords` | Channel pair (in order, for TRGC and PSI) | `<regionA>-<regionB>_in`: `True` if the first channel is in region A and the second in region B |

With Lead-DBS, the tables also hold the MNI coordinates (`mni_x`, `mni_y`, `mni_z`), the atlas and the space. Extract Features copies the region columns into every feature table.

## 2. Match Dialog

Links each record channel to the two electrode contacts it was recorded between, and chooses which point represents the channel.

![Localize Match dialog](../assets/app-control-reference/controlref-advance-localize-match-dialog.png)

| Control | Values (default) | What it does |
|---|---|---|
| **Search channel** | Text | Filters the **Record Channels** list |
| **Auto Match** | — | Links channels by name. A name such as `0_1` (or `0_1_L`) is linked to contacts `0` and `1` of the same lead, when exactly one lead has both contacts (and is on the named side `L`/`R`, if given). Channels that do not fit are left for you |
| **Reset** | — | Removes all links, after a confirmation |
| **Status** | Read-only | `mapped/total` channels. All channels must be linked before **Apply** |
| **Record Channels** | — | Channels not linked yet. Click one to edit it |
| **Leads** | One column of contact buttons per lead | Click a contact to fill **Recording contact**, then a second one to fill **Reference contact** |
| **Reference only → Case** / **Ground** | — | Uses the stimulator case or ground as the reference contact (for monopolar recordings). Choose the recording contact first |
| **Selected** | Read-only | The channel being edited |
| **Recording contact** / **Reference contact** | Contact buttons | The draft contacts. Click a filled button to clear it |
| **Rep. coord** | `Recording contact`, `Reference contact`, `Midpoint` (`Midpoint`) | Sets the channel coordinate for display and spatial analysis. It decides membership only in point mode. With **Case** or **Ground**, only `Recording contact` is possible |
| **Bind/Update** | — | Saves the draft for the selected channel. The two contacts must differ |
| **Mapping Table** (**Channel**, **Recording contact**, **Reference contact**, **Rep. coord**, **Action**) | — | The linked channels. Click a row to edit it again; click **Del** to remove it |
| **Set as Default** | — | Saves the links as your default on this computer. All channels must be linked |
| **Restore Default** | — | Restores your saved links, but only when this record has exactly the same channels and the same leads |
| **Save** / **Cancel** | — | Keeps the links for this record / closes without changes |

## 3. Configure Localize Atlas Dialog

Choose how to assign channels to the regions you select.

![Localize Atlas dialog](../assets/app-control-reference/controlref-advance-localize-atlas-dialog.png)

| Control | Values (default) | What it does |
|---|---|---|
| **Atlas** | Atlases installed in Lead-DBS for the subject's template space (the saved atlas, else the first one) | The atlas to use. Changing it clears the region selection |
| **Region assignment** | `Representative point` (default), `Contact geometry overlap` | Use the Match coordinate or measure overlap of the physical contacts with each selected region. Changing methods keeps the region selection. |
| **Interested Regions** | Region checklist (none) | The regions to test. At least one is needed |
| **Select All** / **Clear** | — | Checks / unchecks every region |
| **Status** | Read-only | `selected/total` regions, and messages such as "Defaults restored." |
| **Set as Default** | — | Saves the atlas, assignment method and selected regions for this template space on this computer |
| **Restore Default** | — | Restores your default for this space. Without a saved default, the first atlas with all its regions is used |
| **Save** / **Cancel** | — | Keeps the selection for this record / closes without changes |

The template space (for example `MNI152NLin2009bAsym`) is read from the subject's Lead-DBS normalization; it cannot be chosen here.

### Reading contact overlap

Each selected region is assessed independently. A channel can belong to several regions.

| Column | Meaning |
|---|---|
| `<region>_overlap` | Fraction of the contact envelope inside the region, from 0 to 1. For bipolar channels, the mean of the two contact fractions. |
| `<region>_overlap_mm3` | Estimated contact volume inside the region in mm³. |
| `<region>_in` | True when either contact has detectable overlap. **Case** and **Ground** use only the recording contact. |
| `a_<region>_overlap`, `b_<region>_overlap` | Fractions for the two channels in a channel pair. |
| `orientation_status` | `unconfirmed` means the reconstructed direction was used but its source could not be verified. Check `orientation_method` in the contact table and review that lead in Lead-DBS. |

The fractions describe anatomical coverage. They cannot tell you how much of the recorded signal came from a region. Very small overlaps can go undetected. After switching to **Representative point**, check **Active** before using an earlier contact table.

### Contact Viewer

Open **Contact Viewer** to inspect the last applied Lead-DBS result. Closing the app or resetting MATLAB closes the viewer.

![Contact Viewer Contact Display dialog](../assets/app-control-reference/controlref-advance-localize-contact-display-dialog.png)

| Control | What it does |
|---|---|
| **Representative points** | Shows or hides the MNI coordinates chosen in **Match**. |
| **Radius** / **Pick Color** | Changes the size in mm or color of the displayed points. |
| **Contact geometry** | Shows or hides the reconstructed contact envelopes in geometry mode. |
| **Opacity** | Adjusts the transparency of the envelopes. Display settings leave the overlap results unchanged. |

## 4. Channel Region Labels Dialog (User Labels)

Sets each channel's regions by hand, without MATLAB.

![User Labels dialog](../assets/app-control-reference/controlref-user-labels.png)

| Control | Values (default) | What it does |
|---|---|---|
| **Import CSV...** | CSV file | Fills the table from a CSV (format below). Only the channels and regions in the CSV change; changed channels are shown in bold |
| **Add region...** | Region name | Adds a region column. Names must be unique |
| Table: **Channel** | Read-only | The record's channels |
| Table: **Assessed** | Checked / unchecked (unchecked) | Check it to set this channel's regions. An assessed channel with no region checked lies **outside** all listed regions; an unassessed channel stays **unknown** (empty in the feature tables) |
| Table: one column per region | Checked / unchecked (unchecked) | The channel lies in this region. Available only when **Assessed** is checked |
| **Assignment method (optional)** | Text (blank) | A note on how the labels were decided (for example `MRI review`). It is saved with the labels |
| **Save** / **Cancel** | — | Keeps the labels / closes without changes. **Save** is available after a change |

Pair columns (`<regionA>-<regionB>_in`) are built from the channel labels when you click **Apply** with **Source** set to `User Labels`.

**CSV format.** One row per channel. Columns: `channel` (required), `assignment_method` (optional, the same value in every row) and one `<region>_in` column per region (for example `STN_in`). Region cells hold `1` (inside) or `0` (outside); leave all region cells of a row empty to mark that channel unassessed. Channel names must match the record's channels.

```csv
channel,STN_in,SNr_in
0_1,0,1
1_2,1,0
2_3,,
```

---

[← 01. Main Window, Dataset & Import](01-main-window-and-dataset.md) · [Next: 03. Preprocess Signal & QC →](03-preprocess-signal.md)
