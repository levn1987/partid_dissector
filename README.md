# PartID Dissector (v3.2.2)

Fast, **100% non-destructive** hard-surface mesh segmentation and Color ID workflow for Blender (**4.2+ Extension**; tested on **4.5 LTS** and **5.3**).

Separates merged, triangulated, split-vertex, and stacked-UV meshes on the CPU (NumPy) without welding real geometry, altering custom split normals, or breaking UVs. Outputs clean geometry ready for **Substance Painter, Marmoset Toolbag, Photoshop, Krita, Unreal Engine, and Unity**.

> **Location:** `View3D > Sidebar (N) > PartID`

**Free and open source.** Provided as is, with **no support** and no warranty.
If it saves you time, you can leave a voluntary donation: [PayPal.Me/CosmicOperatingLLM](https://www.paypal.com/paypalme/CosmicOperatingLLM)

> **Low-poly meshes:** to color each face of a default cube, set `Crease Angle` below `90`, `Min Faces` to `0` and turn `Use UV` off.

> **OBJ files:** if a model imports as several objects, select them all and press `Ctrl+J` before `Analyze Mesh`.

---

## Key Features

* **Scale-Invariant Virtual Welding:** Segments across split normals/UV seams without modifying vertices, topology, or custom normals.
* **Dimensionless LCCP Convexity:** Cuts concave grooves and parallel recessed steps while preserving convex bevels across any object scale (`×0.001` to `×1000` and mirrored transforms).
* **Stacked-Safe UVs:** Uses a composite `(u, v, pos_key)` key so mirrored or overlapping UV islands never merge across opposite sides.
* **Fillet Smooth Control:** Optionally keeps smooth symmetric concave CAD fillets intact without merging `90°` joints or offset steps.
* **Floating-Safe Cleanup (`Min Faces`):** Absorbs attached micro-fragments into their dominant neighbor while never absorbing detached floating parts (degree `0`, such as bolts, pins, or rivets).
* **Distinct, Hue-Separated Colors:** Curated high-contrast base palette plus Golden Ratio HSV expansion maximizing circular hue separation between neighbors for both `Auto-ID` and `Groups` (never duplicates names or colors when deleting/creating groups or splitting by UV).
* **Fast Edit Mode Picker + `Box-Pick`:** Single-click parts or drag a box to select **complete 360° parts/groups** touched by camera-visible faces without shooting through hidden interior geometry.
* **Studio-Ready Outputs:**
  * **`Export Copy`** — `Single Vertex Color` (`PartID` at index `0`), `ID Materials` (unique flat Principled BSDF materials per group), or `Split to Objects` (named objects in a new collection).
  * **`Bake ID`** — Flat, unlit 2D `.png` Color ID texture via Cycles `EMIT` at `1 sample` with configurable UV padding, full scene state restoration, and a warning when overlapping UVs leave a part completely missing.

---

## Installation (Blender 4.2+)

1. Open **Edit → Preferences → Get Extensions**.
2. Click the **`∨`** menu (top-right) → **Install from Disk...**
3. Select **`partid_dissector_v3_2_2.zip`** and enable **PartID Dissector**.
4. Open the 3D Viewport sidebar (**`N`**) → **`PartID`** tab.

*(If updating from an older version, disable/remove the previous version and restart Blender first.)*

---

## Quick Start

1. Select a mesh object and click **`Analyze Mesh`**.
2. Click **`Activate Picker`** (enters Edit Mode in Face Select mode):
   * **`LMB` Click** picks the full piece under the cursor (or the entire group in **`Groups`** view).
   * **`LMB + Drag`** box-picks complete 360° parts from camera-visible faces only.
3. Press **`Enter`** (or click **`+ Group`**) to name and color your group. With **`Auto-Hide`** enabled, confirmed groups hide automatically so you can peel interior parts cleanly.
4. Click **`Export Copy`** (for FBX/GLB/separate objects) or **`Bake ID`** (for a flat 2D `.png` ID map).

---

## Analysis Parameters

> Adjust sliders or checkboxes and click **`Analyze Mesh`** again to recompute `Auto-ID`. Existing saved groups remain preserved.

| Control | Range / Default | Description |
|---|---|---|
| **`Crease Angle`** | `0°–180°` (default **`95.74°`**) | Maximum convex dihedral angle kept connected. Lower values (`45°–60°`) split machined planes/chamfers; `95.74°` keeps standard bevels together. |
| **`Fillet Smooth`** | `0.5°–25°` (default **`0.5°`**) | Allows smooth symmetric concave CAD fillets up to `N°` without merging parallel recessed steps or `90°` joints. |
| **`Min Faces`** | `0–64` (default **`4`**) | Absorbs attached fragments (`<= N` faces). Default `4` cleans 1–3 triangle bevel slivers on dense triangulated assets. **Set to `0` for low-poly meshes or clean CAD.** Floating parts are never absorbed. |
| **`Use UV`** | `ON` *(auto-disabled without UVs)* | Keeps **connected UV islands intact** and merges across convex seams. **Uncheck** for pure 3D angle/concavity cuts (e.g., inside a continuous cross-shaped UV net such as Blender's default Cube). |
| **`Vivid View`** | `ON` | Sets the scene `View Transform` to `Standard` (`Look: None`) and active viewport shading to `Solid + Vertex Color` to prevent `AgX` desaturation. Remains set unless reverted in Color Management. |
| **`↺` (Reset)** | — | Restores `Crease Angle = 95.74°`, `Fillet Smooth = 0.5°`, and `Min Faces = 4`. |

### Recommended Starting Recipes

| Mesh Type | `Crease Angle` | `Fillet Smooth` | `Min Faces` | `Use UV` |
|---|---|---|---|---|
| **Game assets / triangulated `.obj` with UVs** | `95.74°` | `0.5°` | `2–4` | `ON` |
| **Low-poly meshes / primitives** | `45°–90°` | `0.5°` | `0` | `OFF` (if continuous UV) |
| **CAD assemblies without UVs** (e.g. `GearboxAssy`) | `95.74°` | `8°–12°` | `12–64` | *(auto-OFF)* |
| **Individual machined CAD faces** (e.g. `fandisk`) | `45°–55°` | `4°–8°` | `0` | *(auto-OFF)* |

---

## Selection & Group Management

### `PartID Picker` Controls (Edit Mode)
* **`LMB` Click:** Select `Auto-ID` piece (in **`Groups`** view, selects the entire group if the face is grouped).
* **`LMB + Drag`:** Box-Pick complete 360° pieces/groups from camera-visible faces.
* **`Shift` + Click / Drag:** Select by real stacked-safe **UV island** (works even if `Use UV` was unchecked during analysis).
* **`Ctrl` + Click / Drag:** Subtract piece(s)/island(s) from the current selection.
* **Empty Click:** Clear selection.
* **`Enter` / `Numpad Enter`:** Open **`+ Group`** dialog.

### Buttons & Group List
* **`Auto-ID` | `Groups`:** Switch viewport preview between all detected parts and only confirmed groups.
* **`Auto-Hide`:** Automatically hide faces when creating a group or assigning with **`+`**.
* **`Replace`:** Replace selection on each click/box instead of accumulating.
* **`Box Select (Manual Cut)`:** Switch to Blender's standard Box Select (`B`) for manual face cutting.
* **`Expand`:** Expand partially selected faces, edges, or vertices into full pieces/groups.
* **`- Free`:** Remove selected faces from their group, unhide them, and restore their `Auto-ID` color.
* **`Groups (N)`:**
  * Top filters: **`All`** (reveal all), **`Free`** (isolate unassigned faces), **`X`** (clear all groups with confirmation).
  * Per row: **Color**, inline **Name**, **`(N)`** (`Click`: reveal & select; `Shift+Click`: add; `Ctrl+Click`: subtract), **`+`** (assign selection; respects target group visibility even with `Auto-Hide` off), and **Eye** icon (show/hide).
  * Bottom bar: **`Edit`**, **`Split UV`** (auto-disabled without UVs), **`Merge`** (requires `2+` groups), and **Trash** (delete active group only).

---

## Export & Bake

### `Export Copy`
Creates a clean duplicate without modifying your working mesh (unhides all geometry, strips internal `pid_*` attributes, respects Local View `/`, and avoids excluded collections).

* **Source:**
  * **`Groups (or Auto-ID)`:** Exports only confirmed groups if any exist; otherwise exports `Auto-ID`.
  * **`Auto-ID`:** Exports confirmed groups plus all remaining unassigned `Auto-ID` parts.
* **Output:**
  * **`Single Vertex Color`:** Writes **one clean `BYTE_COLOR` Color Attribute named `PartID` at index `0`** (`active` and `render`), eliminating channel-order ambiguity in FBX, GLB, Substance Painter, and Marmoset.
    * **glTF / GLB note:** in Blender's export dialog set **Data → Mesh → Use Vertex Color** to **`Active`**. With the default (`Material`), a mesh whose material does not use vertex colors gets a white `COLOR_0` and the ID colors move to `COLOR_1`.
  * **`ID Materials`:** Assigns flat **Principled BSDF** materials guaranteed unique per group `uid` (language-independent; compatible with FBX, glTF, Unreal, Unity, and Substance Material ID).
  * **`Split to Objects`:** Separates parts into named objects inside a new `Name_Parts` collection (safety cap: `300` pieces).

### `Bake ID` *(requires an active UV map)*
Bakes a flat, unlit 2D **`.png`** Color ID map via **Cycles `EMIT` at `1 sample`**, ready for Photoshop Magic Wand / Color Range, Krita, or Substance.

* **Resolution:** `1024`, `2048` *(default)*, or `4096`.
* **`Padding (px)`:** UV island bleed margin (`0–64`, default `8 px`).
* **Output path:** Saved next to the `.blend` file when saved, or on your **Desktop** (fallback: home directory) when unsaved.
* **`Open Output Folder`:** Automatically opens the destination folder after saving.
* **Overlapping UV Warning:** Warns when a part's color is completely missing from the baked PNG. Partial overlaps are **not** detected.
* Bakes a temporary copy, so your object and its material slots are not modified. Restores render engine, bake target, samples, adaptive sampling, denoising, bake settings, `View Transform`, materials, visibility, selection, and mode after finishing.

---

## Technical Notes & Limitations

* **100% Non-Destructive:** All working data is stored as Mesh attributes (`pid_auto`, `pid_uv`, `pid_grp`, `PartID_AutoID`, `PartID_Groups`).
* **Topology Changes:** Destructive operations (*Boolean, Subdivide, Decimate, Delete*) trigger a **`Topology changed — click Analyze Mesh`** notice.
* **Linked Meshes:** Read-only linked data-blocks are blocked until made local.
* **Undo / Redo:** Groups and attributes persist inside the `.blend` file; the Edit Mode synchronized `Ctrl+Z` metadata stack is kept in memory per session.
* **Best-Fit Scope:** Built for hard-surface assets (game props, vehicles, mechanical assemblies, kitbash, CAD). Not designed for smooth organic shapes without creases or `.stl` engraved Boolean text with extreme sliver triangles (90° concave lettering is separated by design; use `Box-Pick` + `+ Group` to merge if desired).
* **Overlapping UVs in 2D Bake:** A single 2D UV texture cannot hold different colors at the same overlapping UV coordinates. Parts sharing identical UV space will overwrite each other in the baked PNG (a warning appears only if a part is completely overwritten).

---

## License

Licensed under **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**.  
See the included `LICENSE.txt` file for the full license text.

---

## Changelog

**3.2.2**
* Fixed: `Bake ID` overwrote vertex colors when the scene bake target was `Vertex Colors`.
* Fixed: `Bake ID` moved object-linked materials to the mesh.
* Fixed: `Bake ID` showed a Python traceback for objects in render-disabled collections.
