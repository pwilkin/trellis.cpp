# Local mesh editing

Use a target image of the whole object from the same angle and with the same framing as the original. A close-up of just the replacement part will condition the entire object. Use the same seed when comparing regions or images.

```sh
trellis-cli -i edited-front.png -o helmet.glb -m models \
  --edit-mesh knight.glb --edit-region top:0.25 --res 1024 --edit-preserve
```

This experimental mode needs the TRELLIS.2 models for the chosen resolution and `shape_enc.gguf`. Both higher resolutions also use `shape_flow_1024.gguf`. The usual view options work. Choose a different output path from the source.

## Edit in Trellis Studio

The desktop and browser versions share these controls. Use the updated server and app together. The server needs `shape_enc.gguf` in its model directory, which some older installations omit. For 1024 and 1536, also install `shape_flow_1024.gguf`.

1. Choose **Edit existing mesh** and load the original mesh, or open a gallery result and click **Edit this model**. Drop the target view into the image area at the top. Add extra target views if available.
2. Choose an output. **Replace part · lock outside mesh** keeps the original triangles outside the selection. **Replace part · keep nearby material** projects the source GLB material onto the new surface. **Deform** keeps the topology and embedded images. **Repaint all** generates a new material everywhere. **Geometry only** skips the texture model.
3. Start with a side and percentage or a six-coordinate box. The orange area shows the selection on the source. Rotate to check the back. Scroll to zoom, Shift-drag to pan and right-drag to rotate while painting.
4. To keep one disconnected part of the selection, click **Isolate part** and then click that part. For example, choose **Top**, set **25%**, then click the knight's helmet. The sword is a separate surface above this cut even though the hand holds it below.
5. Use **Paint** to add and **Erase** to protect. The brush is a sphere centered on the visible surface. Its radius is measured in mask cells. It can reach through thin surfaces. **Clear** starts a blank mask. **Undo** restores up to 16 previous selections.
6. Set **Blend** to choose how far the transition extends into the edit. The percentage uses the model's longest dimension. **Source inversion** accepts the original view and an optional matching `.ssc` file. Clear the source image to turn inversion off. Uncheck **Reuse source attention** to use inversion alone.
7. Choose the resolution and click **Apply edit**. Use **Selection** and **Show result** to compare the preview with the output. The gallery stores the source mesh, target views, mask or region, settings and optional guide with the result, so you can reopen an edit. Choose **Edit this model** to use that output as the next source. Check the original image offered by the gallery and replace it if the edited model looks different.

The preview sends the mesh to the configured server. Use self-contained uploads. Choose **Save mask** to reuse a selection in the CLI or choose **Painted → Load mask** on another copy of the same mesh. A mask contains no mesh identifier.

### Painted masks

```sh
trellis-cli -i edited-front.png -o edit.glb -m models --res 1024 \
  --edit-mesh knight.glb --edit-mask selection.mask --edit-local-texture
```

Choose exactly one of `--edit-mask` and `--edit-region`. Studio sends named sides and boxes as analytic regions until you paint, isolate or export a mask. It previews them on a 96³ grid, so edges can differ by a cell. The file is exactly 884,736 bytes. Each cell holds 0 (protect) or 1 (edit). For source-space XYZ, use the bounding box center `c` and longest side `L`. Each cell coordinate is `floor(96 * (0.5 + 0.99999 * (position - c) / L))` clamped to 0–95. The byte index is `x + 96 * (y + 96 * z)`. The source loader applies node transforms first.

Isolation samples the selected surface on that grid, connects adjacent cells including diagonals, then assigns nearby empty cells to the closest component by grid steps. This leaves space for a changed silhouette. Surfaces within one cell can join. Erase a gap before isolating if needed. Stroke depth and connectivity depend on this grid even at 1536. The CLI samples the mask at each model grid's cell centers and blends using the inward distance in grid steps. Tiny edits may miss the coarser grids. Regular replacement can still change unselected geometry during decoding and remeshing. Choose the outside lock or deformation when unselected vertices must remain fixed.

## Replace a part and lock the outside mesh

Choose **Replace part · lock outside mesh** in Studio. Start with a region or mask that leaves a short section of the original part inside the orange area. For the showcase knight, start with the top 25%, choose **Isolate part** and click the helmet. Save the mask for reuse.

```sh
trellis-cli -m models -i assets/showcase/golem/golem.png -o joined.glb \
  --edit-mesh assets/showcase/knight/knight.glb --edit-mask helmet.mask \
  --edit-splice --edit-source-image assets/showcase/knight/knight.png \
  --res 512 --tex-res 512 --faces 20000 --tex 512 --seed 42 --steps 6
```

The generator builds a candidate as usual. The exporter keeps every source triangle that touches the protected area, including faces across the cut. For painted masks it also keeps a face if any protected cell overlaps its bounding box. It may keep additional selected triangles to find a clean join. It searches inward for closed boundary loops on both meshes, pairs nearby loops with matching winding, then triangulates the gap. It rejects a join that crosses retained triangles or folds through another part of the strip. If the rims cannot be matched, it reports an error. Try a wider selection with a simpler cut, or switch to regular replacement.

The output keeps the original positions and face winding outside the edit, plus original normals where present. It compacts and renumbers vertices. The exporter unwraps only the patch and copies the original decoded base color and metallic-roughness pixels into a larger PNG atlas without resizing them. UVs change to address the new atlas. The result uses one primitive, so you can edit it again. The face target applies to the generated candidate before cutting. The atlas setting controls only the patch.

Use a self-contained, untransformed static GLB with one single-sided opaque triangle primitive, packed float positions and matching base color and metallic-roughness textures. Use unit material factors and UVs from 0 to 1. Omit tangents, morphs, skinning, normal maps, occlusion and emissive maps. The combined atlas, including padding, must fit in 8192 × 8192. Use a smaller patch atlas if needed. WebP input needs a WebP-enabled build. The output uses PNG.

### Automatic repair

Studio, the CLI and the server repair the generated piece before baking textures. The outside lock also fixes both sides of the connecting strip during repair. The editor removes duplicate faces, closes small interior holes, separates surfaces that touch only at a vertex and contracts short edges shared by too many faces. It checks for crossing triangles after each repair and tries to resolve local crossings. If separating a pinch frees a small fragment, the editor can discard it.

A hole must have a simple boundary of at most 12 edges and span at most 1.5% of the longest side of the source bounding box. The same length limit applies to edge contractions. Loose fragments must have at most 32 faces and span at most 3%. The editor rejects a repair that would remove more than a quarter of the generated triangles. Small details inside the replacement can change. If no safe join passes the checks, try a wider selection, a higher face target or a different seed.

**Before printing**, check the complete model in your slicer. Any defects in retained source triangles remain. The editor does not check wall thickness, scale or support requirements. For fixed topology and unchanged UVs, choose **Deform**.

## HTTP editing

Use multipart `POST /jobs` with `task=edit` for long jobs. Synchronous clients can use `POST /edit`. Both accept the following fields along with the usual TRELLIS.2 image, view, resolution, seed and texture options.

| Field | Meaning |
|---|---|
| `mesh`, `image` | Source mesh and target view. Repeat `image` for multiple views. |
| `edit_region` or `edit_mask` | One side or box string, or the binary mask file. |
| `edit_preserve` | Set to `on` to deform the input GLB. Omit texture, decimation and export overrides. |
| `edit_splice` | Set to `on` to replace the interior and keep the original outer triangles. Includes material transfer. |
| `edit_local_texture` | Set to `on` to transfer the GLB material during regeneration. |
| `edit_blend` | Fraction from 0 to 0.5. Studio shows this as a percentage. |
| `edit_source_image`, `edit_source_ss` | Original image and optional 131,072-byte structure guide. |
| `edit_no_kv` | Set to `on` to skip attention reuse. Requires the source image. |
| `steps` | Optional integer from 1 to 100. |

```sh
curl -F task=edit -F mesh=@knight.glb -F image=@edited-front.png \
  -F edit_mask=@selection.mask -F edit_local_texture=on \
  -F resolution=1024 http://127.0.0.1:8080/jobs
```

Poll `GET /jobs/{id}` until it reports `done`, then fetch `GET /jobs/{id}/result`. The top-level `editing` flag in `/capabilities` identifies the API. The top-level `edit_splice` flag confirms support for locked replacement. The `edit_repair` capability indicates that the server repairs the replacement automatically. `models.editing` checks the base shape weights and encoder. `models.edit_high` checks for the higher-resolution shape flow. Studio uses `POST /edit/preview` with `mesh` and `output` (splice, local, preserve, global or clay) to load source geometry on the CPU. The binary response starts with two little-endian uint32 counts (vertices, triangles), followed by XYZ float32 triples and triangle index uint32 triples. The preview accepts up to five million vertices and five million triangles.

## Choose a resolution

| Geometry | Selection grid | Maximum vertex movement with `--edit-preserve` |
|---|---|---|
| `--res 512` | 32³ | 1.56% of the longest side |
| `--res 1024` (default) | 64³ | 0.78% |
| `--res 1536` | 96³ | 0.52% |

Higher resolutions let you select smaller features. They cost another source encode and shape pass. Preservation moves the original vertices, so it cannot add surface detail where the mesh has too few vertices. Use regeneration to create new geometry. For example, this command requests a fine mesh with a lighter texture pass.

```sh
trellis-cli -i edited-front.png -o new-helmet.glb -m models \
  --edit-mesh knight.glb --edit-region top:0.25 --res 1536 --tex-res 512
```

The cascade counts protected and generated cells together. Starting at 1536, it lowers the resolution by 128 when the merged count reaches `--max-tokens` (default 49,152). As in ordinary generation, it stops at 1024 even if that still exceeds the budget. The log shows the final grid. The movement limit scales with the actual grid. The texture atlas size is independent of geometry resolution.

## Choose the output

- **Keep the original surface** with `--edit-preserve`. This suits small changes to a textured model. A smooth displacement field moves vertices within the selection toward the decoded surface. It leaves the original triangle indices, UVs and embedded images intact, including inside the edit. The material stretches with the surface. This mode cannot add a disconnected part, cut a hole or repaint a texture.
- **Lock the outside mesh** with `--edit-splice`. The selection can gain or lose triangles. The rest of the mesh keeps its original geometry.
- **Regenerate the whole mesh** by omitting both `--edit-preserve` and `--edit-splice`. This allows the model to change topology. The decoder reconstructs the whole mesh, so thin details outside the region can move or disappear. The default texture pass generates new materials and remeshes the whole surface. Use `--no-texture` for raw geometry. This path accepts GLB, glTF, OBJ and PLY inputs.

Preservation supports self-contained, static GLBs such as the repository's showcase models. Use one untransformed triangle primitive with packed float32 positions and optional packed float32 normals. Export without skinning, animation, morph targets, tangent attributes or geometry compression. The command keeps the source metadata, including any original generation seed. It writes one GLB without a PLY sidecar.

## Keep the material around a replacement

Use `--edit-local-texture` to regenerate geometry while keeping the original surface colors and finish around the edit.

```sh
trellis-cli -m models -i assets/showcase/golem/golem.png -o golem-knight.glb \
  --edit-mesh assets/showcase/knight/knight.glb --edit-region top:0.25 \
  --edit-source-image assets/showcase/knight/knight.png \
  --edit-local-texture --edit-blend 0.10 --res 1024 --atlas 2048
```

The texture model still runs on the whole mesh. During export, the editor finds the closest original triangle for each pixel outside the selection and in the blend band. It uses that triangle's UV coordinates to sample the original base color, metallic and roughness. It blends color in linear light and applies the same falloff as the geometry edit. Beyond the band the generated material stays untouched. The log counts pixels from the source, the blend and the replacement before filling the gaps between UV islands.

Use a self-contained, static GLB with one triangle primitive and an opaque metallic-roughness material. You can use constant factors or embedded PNG, JPEG or WebP textures with untransformed `TEXCOORD_0`. WebP input needs a build with `TRELLIS_WEBP=ON` unless the GLB provides a fallback. The editor rejects vertex colors, skinning, animation and morph targets. It skips source normal, occlusion and emissive maps. Use `--normal-map on` to bake fresh normals from the regenerated surface.

The new surface and UV layout can soften details, especially with a smaller atlas. On thin or overlapping parts the closest triangle can lie on the other side. Inspect the result from both sides. Use `--edit-preserve` instead when you need the exact original images and topology.

This option requires textured regeneration. Omit `--edit-preserve` and `--no-texture`. The CLI writes a GLB and a base color PNG, plus a normal PNG if baked. It skips the vertex-colored PLY. The GLB uses lossless PNG by default. Choose `--webp on` for a smaller file with lossy compression.

## Select the area

- `top:0.25` selects the upper quarter of the source bounding box. The default fraction is 0.3. The other sides are `bottom`, `left` (−X), `right` (+X), `front` (+Z) and `back` (−Z). Y points up. These names follow the [default multiview camera](30-multiview.md#axis-convention). PR #83 used the opposite front and back labels.
- For a box, give `xmin,ymin,zmin,xmax,ymax,zmax` in the source mesh's coordinates, for example `--edit-region "-0.15,0.24,-0.2,0.15,0.55,0.2"`. The source fixes the grid scale. A box extending past the grid cannot enlarge it.

The sampler selects cell centers on each grid. A small box can first take effect on the finer grid. Enlarge it if it misses the final grid, particularly after a resolution change. A named side spans both other axes, leaving room for a different silhouette. Keep some source tokens outside the selection. The model may regrow a feature that the target image omits.

## Blend the join

Regeneration uses `--edit-blend 0.10` by default. It feathers the join **inside** the selection over 10% of the longest side of the source bounding box. Set it to `0` for the previous hard cut. Values from 0 to 0.5 are valid. A wider band keeps more of the source. Reduce it to give the replacement more room. The editor caps the width on each grid so even a thin selection has a free layer.

Preservation defaults to `--edit-blend 0` because its vertex deformation already fades at the boundary. An explicit width also blends the shape that drives this deformation.

## Use the source image

For changes that need the original context, give `--edit-source-image` a view of the **original** mesh. Keep the **target** image in `-i` or `--view`. The two images should have similar framing. The editor inverts the source shape at each resolution and reuses its self-attention keys and values. This costs extra model passes and memory. It needs no additional weights for the shape stage.

```sh
trellis-cli -m models -i edited-front.png -o result.glb --res 1024 \
  --edit-mesh knight.glb --edit-region top:0.25 --edit-source-image front.png
```

To invert the coarse structure as well, encode the same mesh once. Install `numpy`, `trimesh` and `onnxruntime` in your Python environment. Supply a local [SS encoder from @fernandotonon](https://huggingface.co/fernandotonon/QtMeshEditor-trellis-ss-encoder-onnx/blob/49bda74cfb03cbdd8c1fc3c0d9d9729b00814a56/ss_encoder.onnx), also used by [PR #64](https://github.com/pwilkin/trellis.cpp/pull/64). The tested file has SHA-256 `904d66260f36d4922b891d366abddfaa48f76adafbda80126137119f6e77e8c0`. The script uses the CPU and never downloads a model.

```sh
python tools/encode_edit_source.py knight.glb --encoder ss_encoder.onnx -o knight.ssc
trellis-cli -m models -i edited-front.png -o result.glb --res 1024 \
  --edit-mesh knight.glb --edit-region top:0.25 --edit-blend 0.10 \
  --edit-source-image front.png --edit-source-ss knight.ssc
```

The guide contains 4,096 rows of eight native float32 values in X, Y, Z order with Z varying fastest. Regenerate it after any change to the mesh or its orientation. The CLI checks length and finiteness. It cannot tell which mesh produced the file. Use a single static mesh so the Python and C++ loaders see the same geometry.

Start with the default sampler settings. In a knight-to-golem test, two steps at guidance 1 lost the top of the helmet. Six steps at guidance 7.5 generated a complete head. If the replacement disappears, try more steps or omit `--edit-source-ss`. Use `--edit-no-kv` to compare inversion alone at the same seed. A box selects **everything** inside it, including nearby props. In the example the top quarter also contains the sword tip. Use a tighter box or isolate the helmet in Studio to exclude the blade.

## How it works

The parser, coordinate merge and sampler tests build on [PR #83 by @fernandotonon](https://github.com/pwilkin/trellis.cpp/pull/83) at `39b2442`. The shape encoder maps the source mesh to normalized features at 512. The target image guides coarse occupancy. At higher resolutions, the cascade upsamples the coarse result and encodes the original mesh again. Each grid gets a new coordinate map and weights.

Outside the selection, the sampler keeps the source cells. Inside the transition band, it retains source cells with a smoothstep weight that falls from one to zero. A distance transform limits how far the generated surface can expand from the source near the cut. In the remaining interior, generated occupancy determines which cells exist. With no source image, the sampler blends toward `t * initial_noise + (1 - t) * normalized_source` after each shape step. At the final step the fully protected features equal the normalized source.

The optional inversion path adapts [VoxHammer, sections 3.2 and 3.3](https://arxiv.org/pdf/2508.19247) to TRELLIS.2.

1. Integrate the source from clean to noise with explicit midpoint steps on the stage's rescaled timeline. Use TRELLIS.2's guidance interval and keep one source state per time point.
2. Start matched cells from the inverted noise. Sample fresh noise for new coordinates. After each Euler step, restore the protected rows from the matching source state and blend transition rows by weight.
3. At each layer, recompute source keys and values from that step's state in a second stream of the same graph. This avoids storing every layer's attention tensors for all steps. After rotary position encoding, gather matching rows and mix them by the same weight. Target queries and image cross-attention stay independent. The negative guidance pass uses the empty image condition for both streams.
4. Apply this to the 16³ structure grid only when a guide is present, and to each shape grid whenever a source image is present. Material transfer runs separately during export. This implementation does not invert texture or guarantee a watertight join.

For preservation, each selected source vertex looks for a decoded triangle within three grid cells. We average offsets on a lattice and interpolate them at the original positions so UV seam duplicates move together. The edit fades over one cell at the boundary. The movement limit is half a cell on the final grid. If a triangle would collapse or turn by 90° or more, the exporter halves the movement at its corners and their UV seam copies. It rechecks all triangles after each pass and stops with an error if 12 passes do not resolve the problem. Check for self-intersections and texture stretching before production use.

## Checks

Build and run `trellis-test-edit` for the CPU tests. They cover mask validation and deformation, region parsing, coordinate conversion, source index mapping, token counts on each cascade grid, soft weights, midpoint inversion, source replay, key/value row selection, multiview blending, option conflicts and a textured GLB round trip across a UV seam. Material tests check color blending, roughness, metallic, unchanged replacement pixels and all three UV layouts. These tests use no model weights.

## Prepare for printing

Open **Prepare for printing…** in Studio. Use the displayed result or choose a separate Y-up GLB or OBJ. Set the finished height and wall warning threshold in millimetres. Choose **Prepare STL**, review the measurements and choose **Save STL…**. Use **Save GLB…** for the original textured model. The same export works from the command line without model weights.

```sh
cmake --build build --target trellis-print trellis-test-print
build/trellis-test-print
build/trellis-print edited.glb edited-print.stl --height-mm 120 --wall-mm 1.2 --grid 256 --close-radius 1
build/trellis-print edited.glb edited-detail.stl --height-mm 120 --wall-mm 1.2 --grid 384 --preserve-detail
build/trellis-print edited.glb edited-local.stl --height-mm 120 --wall-mm 1.2 --reinforce-thin --smooth 3
```

The exporter rebuilds the entire surface. It samples triangles on a padded grid, expands the surface by the closing radius, fills everything exterior air cannot reach through shared cell faces, then shrinks the solid back. This removes internal shells and closes small gaps. Large openings can leave a hollow body with a closed skin. Inspect the cross sections in your slicer. Marching cubes produces binary STL triangles in millimetres, Z up, with the bottom at Z = 0. STL carries no texture or unit metadata.

- **Grid** sets the number of cells across the longest dimension (64–384, default 256). Finer grids preserve smaller details and make each closing step smaller. Both reconstruction and sampling can miss details below the grid spacing.
- **Closing radius** ranges from 0 to 5 cells. Increase it to seal larger gaps. Decrease it to preserve slots and separate parts. Enclosed cavities always fill, even at zero.
- **Reinforcement → Preserve detail** (`--preserve-detail`) strengthens thin areas and fits the rest of the surface back to the original. Try this for armour seams, grooves and raised edges. It takes longer than the other modes. See [Preserve detail](#preserve-detail).
- **Reinforcement → Thin areas only** (`--reinforce-thin`) adds material around grid samples below the wall target. Each round adds one cell in all directions around those samples, fills any newly sealed cavities and measures again. Grid reinforcement stops after three rounds, when the target is met, or when no material can be added. Studio then checks the surface after any smoothing and adjusts thin spots as described below. The original scale and height stay fixed. Width and depth may grow, and adjacent features can merge. This mode runs after optional removal of smaller parts.
- **Surface smoothing** (`--smooth 0` through `5`) averages each vertex with its neighbours. Studio offers Off, Light (1), Moderate (3) and Strong (5). Smoothing moves a vertex by at most 0.34 grid cells before surface repair. Top and bottom vertices keep their height. The exporter checks the direction and area of each triangle and restores corners where faces would fold. Smoothing preserves the triangle connections but can round edges and narrow fine features.
- **Reinforcement → All surfaces** (`--reinforce`) adds a layer of material on all exposed surfaces and fills any new enclosed cavities. It rescales the result to the requested height. Check clearances and mating surfaces again.
- **Keep only the largest connected part** (`--largest-only`) discards every other solid by voxel count. Leave it off for assemblies. The report counts retained and removed parts.
- **Height** ranges from 1 to 5000 mm. **Wall target** ranges from 0.01 to 100 mm. The check estimates thickness along the local inward direction at exposed grid samples. It counts chords shorter than the threshold and reports one flagged XYZ location in print coordinates. Edges and tips can trigger warnings. A threshold under two cells is poorly resolved. Check thin features, scale, support and bed contact in your slicer even with zero warnings.

Reinforcement defaults to **None**. Choose one mode. Start with **Preserve detail** and **Moderate** smoothing for a figurine. Use **All surfaces** if strengthening broad regions matters more than preserving clearances.

### Preserve detail

Set the finished height and wall target first. The exporter uses the longest side to space its samples, even if the object is wider than it is tall. Try 256 cells for a preview or 384 for small details. The CLI and HTTP endpoint use three smoothing passes in this mode unless you specify a value. Studio selects Moderate when you enter this mode unless you have already chosen a smoothing level. Off (`--smooth 0`) skips surface smoothing but still blends the local adjustments.

The exporter measures the distance to the input triangles and closes gaps with a temporary outer shell. Even at closing radius zero, sampling the input needs a thin skin. It fills enclosed space, removes most of the offset and measures thin regions. It spreads the required growth over nearby cells and places surface vertices between grid points. It then keeps the requested parts and scales the model to the specified height.

After repair, the exporter moves the surface towards the source where the walls allow it. It holds thin regions in place, checks for folds and intersections and checks ten positions on each triangle. It reduces or cancels local adjustments that fail these checks. If it cannot find a safe fit, Studio keeps the reinforced mesh. This process can round sharp corners or fill recesses. Check dimensions and clearances again before printing.

This mode supports up to two million triangles per reconstructed surface and a wall target up to eight initial cells thick. Choose a coarser grid if you exceed either limit. If your target spans less than two cells, choose a finer grid where possible.

In the JSON result, `detail` identifies this mode and `detail_fitted` reports whether the fit moved any vertices. Read `surface_thin` out of `surface_probes` for the final centre checks. `detail_thin` counts short paths at nine additional positions per triangle when the fit checks completed. The repair uses an extra one-twelfth of the target as an allowance, so `surface_thin_before` uses that higher threshold. The final counts use the requested target. This mode reports no grid samples.

### Wall thickness heatmap

**Prepare STL** opens a 3D preview beside the print settings. It uses the triangles in the finished STL, including any smoothing, repairs and detail adjustments. The preview shows the shortest detected path below the target on each face. Several paths can flag a single face.

- **Red** means less than 75% of the target. **Amber** means at least 75% but still below target. **Blue** means no sample detected a short path. It gives no exact thickness above the target.
- **Markers** include hidden faces. Where markers overlap, Studio groups them in screen tiles and shows the shortest path per tile. Turn markers off to see just the visible surface colours.
- Click a marker or **Thinnest** to zoom to a face. The arrows visit flagged faces in order of increasing thickness. Use **Cutaway** to hide geometry in front of the selected face. **Reset view** returns to the overview.
- Point at a face to read its result and centre coordinates in millimetres. The shortest sample may be off-centre. Drag to rotate, Shift-drag to pan and scroll to zoom.
- **Preserve detail** checks ten points per face when the fit checks complete. If the fit fails to converge, Studio reports the centre check only. The other modes use one centre sample per face. The viewer can request this check even with smoothing off.

The preview never changes the STL. Changing a print setting clears the preview and disables saving until you prepare a new STL. An older server or a mesh outside the surface check limits can still return a plain STL without a map.

### Reading the wall checks

The grid check reports `thin` out of `probes` after reinforcement and before smoothing. Thin areas only also reports `thin_before`, `probes_before` and `layers_added`. Grid counts change as material is added. A zero count can miss diagonal walls and sharp tips.

Smoothing, selective reinforcement or a heatmap request adds a second check on the finished surface. From each triangle centre the exporter traces an inward ray up to the wall target. It counts a short exit if the opposite face normal is within 60° of the ray. This rejects grazing hits. The result gives `surface_thin` out of `surface_probes` and the first example in `surface_xyz` (mm). A zero probe count means the check did not run. To bound CPU and memory use it runs on up to one million triangles and targets up to eight grid cells. The smoothing and selective surface paths support up to three million indexed vertices. Check the finished STL in your slicer even if both estimates show zero warnings.

### Surface repair

**Thin areas only** uses the surface check automatically, even if the grid has no warnings. For each short ray, the exporter shares the missing thickness between the two triangles it hits. It moves their vertices outward along averaged surface normals and tapers the adjustment across the immediately adjacent vertices. It keeps the triangle connections and holds the top and bottom at their original heights.

Each pass moves a vertex by at most 0.25 cells, with a total limit of 0.45 cells from the surface before repair. The exporter restores corners of triangles that would fold or intersect and checks their neighbours again. It drops a pass if conflicts persist or if either the number or the total area of flagged triangles fails to decrease. Up to three passes can run. This can narrow clearances. Neither check guarantees a minimum wall thickness.

The JSON field `surface_thin_before` counts short rays before the first surface adjustment. `surface_passes` counts accepted passes. `surface_thin` and `surface_xyz` describe the saved STL. Surface repair shares the triangle and wall limits above. When `surface_probes` is zero, the grid result stands without a surface check or adjustment. Smoothing alone still reports warnings without repairing them.

### Reinforce selected regions

A region connects flagged triangles that share a vertex in the STL. Two markers can overlap on screen and still belong to separate regions. Studio adds up the surface areas of the flagged triangles in mm². This estimates the affected area because even one short sample counts the entire triangle.

1. Click a marker or a thin face, or choose **Largest** and step through regions by area. Studio focuses on the shortest path in each region.
2. Choose **Select region** to mark it in turquoise. Select more regions individually or use **Select largest 10** or **All**. **Clear** resets the selection.
3. Set **Strength** or check **Auto per region**, then choose **Reinforce selected**. At 100%, Studio moves each vertex outward by up to a quarter of a grid cell. The slider scales the requested movement and its limit together, from 20% (0.05 cells) to 180% (0.45 cells). Studio shows the limit in millimetres. It tapers the change into neighbouring faces and holds unselected flagged triangles and print height fixed.
4. Switch between **Before** and **After** to compare the same spot. **Displacement** shows the largest movement of any vertex on each triangle. Cyan marks movement within the 100% limit, pink marks larger movement and grey marks stationary faces. Use **Most moved** to find the peak. Hover over a face to read its displacement in millimetres.
5. Adjust strength again to recheck the original selection. Studio keeps the previous preview on screen and disables saving until the check finishes. Stronger settings can trigger more local corrections and leave more warnings. **Reset to 100%** restores the default strength.
6. **Save STL** always saves the checked **After** mesh, even while viewing **Before**. Choose **Undo reinforcement** to restore the previous STL and selection. Changing print settings or the source clears the preview.

**Auto per region** tests 20% through 180% in steps of 20. Regions that share vertices in the transition to the surrounding mesh get one setting together. Studio favours the setting that clears the most selected faces, then the one with the least total squared vertex movement. It skips groups where no trial clears a warning. It checks the combined surface again and can reduce or cancel moves. The percentages describe the chosen trials. Use **Displacement** to see how far the vertices actually moved. Turn Auto off to return to the slider.

An improved face has a longer shortest detected path or no remaining warning. A cleared face has no remaining warning. Moving the opposite side of a wall can improve a reading on a stationary face. Studio checks for folds and intersections and repeats the surface measurements. It keeps the original STL if no selected face improves without adding a warning or shortening a flagged face’s minimum path.

These checks sample the surface. They can miss thin features between samples. Inspect the result in your slicer.

### Command-line comparison

Both `trellis-print` and `trellis-cli print` run locally without model weights. Add `--server http://127.0.0.1:8080` to send the same job to a running Studio server. The client uploads the mesh and writes results locally. Use a trusted endpoint. The connection uses plain HTTP.

```sh
build/trellis-cli print edited.glb after.stl --preserve-detail \
  --regions top:10 --region-strength auto --before before.stl \
  --regions-json regions.json --faces-csv faces.csv --displacement-ply shift.ply
```

- Omit `--regions` and `--region-strength` to inspect the prepared surface first. Read `--regions-json`, then repeat with the same input and settings. Select `all`, `largest`, `top:N` or comma-separated ranks such as `1,3,7`. Ranks start at 1 in descending order of flagged area. A larger N selects all available regions. Alternatively, supply `--region-base preview.stl --region-mask faces.bin` as described below.
- For a fixed limit use `--region-strength 100` or any integer from 20 to 180. Each run starts from the original mesh. Keep Before and After in separate files so you can switch between them or discard a change.
- `--faces-csv` gives the zero-based face index, original region ID, short paths before and after, and maximum corner movement in millimetres. Zero in a path column means no detected short path. The coloured PLY repeats vertices per face for flat colours and stores this movement as `displacement_mm`. Print the STL.
- `--wall-map` and `--before-map` write the two wall maps. `--comparison` writes the full comparison body below. The CLI writes JSON statistics to standard output.

### HTTP export

`POST /print` takes multipart `mesh`, optional `height_mm`, `wall_mm`, `grid`, `close_radius`, `reinforce`, `largest_only` and `smooth` (0–5). Use `reinforce=off`, `detail`, `thin` or `on` and `largest_only=on` or `off`. Use self-contained files. The default response is `model/stl` with the same JSON measurements as the CLI in `X-Print-Stats`. One CPU export can run alongside generation. A second simultaneous print request gets HTTP 429. Input and output have a five-million-triangle limit. Excessive raster work also fails with a request to simplify the input.

#### Optional wall map for `POST /print`

Send `Accept: application/vnd.trellis.wall-map` to request the preview. Check the response type. For `model/stl` the entire body is the STL. For `application/vnd.trellis.wall-map` read the little-endian uint32 triangle count `n` at byte 80. The first `84 + 50 * n` bytes are the original binary STL. Only save these bytes. The remaining `4 * n` bytes contain one little-endian float32 per triangle in STL order. A positive value records the shortest detected path below target in millimetres. Zero means no short path detected. The map uses the same surface limits as the checks above.

#### Reinforce a selection

Check `GET /capabilities` for `print_auto` and `print_comparison`. For a single request send `regions=all`, `largest`, `top:10` or a list such as `1,3`. You can request the final STL, wall map or full comparison.

```sh
curl -fsS -D stats.txt -o pair.bin -H 'Accept: application/vnd.trellis.print-comparison' \
  -F mesh=@edited.glb -F reinforce=detail -F regions=all -F region_strength=auto \
  http://127.0.0.1:8080/print
```

For a custom selection, omit `regions`. Repeat the wall map request with the same mesh and settings. Add two binary multipart fields. Send the exact prepared STL without the measurements as `region_base` and one byte per triangle in STL order as `region_mask`. Use 1 for selected flagged triangles and 0 elsewhere. Select at least one face. The server regenerates the preview and rejects a mismatched STL or invalid selection.

Optionally send `region_strength=auto` or specify an integer percentage from 20 to 180 with the selection. The default is 100. To compare several strengths, repeat the same request with the original `region_base` and `region_mask`. Each result keeps the same triangle and corner order. Compare corresponding vertex positions to measure displacement.

Read the new STL and measurements in the same format. Check that the returned `region_strength` matches the request. `X-Print-Stats` adds face counts for `region_selected`, `region_improved` (including cleared faces), `region_resolved` (cleared faces) and `region_changed` (all moved faces, including neighbours). Zero changed faces means the server kept the prepared STL.

#### Full comparison

With `Accept: application/vnd.trellis.print-comparison`, read the little-endian triangle count `n` at byte 80. The response contains, in order,

1. After wall map, including the STL (`84 + 54*n` bytes).
2. Before wall map of the same size, with the same face and corner order.
3. `n` little-endian float32 displacements in mm, one maximum corner shift per face.
4. `n` little-endian uint32 original region IDs, with 0 for unflagged faces.
5. A UTF-8 JSON array of regions, each with `id`, `area_mm2`, `faces`, `first_face` (zero-based face with the shortest measured path), `min_mm`, counts `selected` and `cleared`, and `strength` (0 for skipped or unselected).

`X-Print-Stats` includes `flagged_before`, `flagged_after` and `peak_mm`. In automatic mode, `strength_counts` counts selected regions at 0 (skipped), 20, 40, …, 180%. The comparison requires surface measurements. Reduce grid resolution or the wall target if the server reports unavailable measurements.

## Repeated source edits

A loopback Studio server keeps one source inversion per stage in worker memory (up to 64 MiB each for structure, coarse shape and fine shape). It checks source features, coordinates, conditioning, schedule, backend, precision and the model path, size and modification time. Changing the target, seed or selection alone can reuse these states. Sampling and material transfer run again. Set `TRELLIS_NO_EDIT_CACHE=1` before starting the server to disable retention. Restart the server after replacing weights in place, especially if file timestamps and sizes are preserved.
