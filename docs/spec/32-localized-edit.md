# 32 - Localized edit (`--edit-mesh` / `--edit-region`)

Change one part of an existing mesh from an image and leave the rest as it was
(the idea of VoxHammer / Nano3D: edit in latent space, keep the unedited region's latents).

```
trellis-cli -i edited_front.png --edit-mesh model.glb --edit-region top:0.25 -o out.glb --res 512 --no-texture
```

`--edit-region` is `minx,miny,minz,maxx,maxy,maxz` in the mesh's own coordinates, or
`top|bottom|left|right|front|back[:fraction]` (fraction of the bounding box, default 0.3; Y up,
left = -X, front = -Z). `--edit-margin F` (0..0.5) grows the free region by a fraction of the object.

## Pipeline

1. Load the mesh and normalise it like `--refine-mesh` (`normalize_mesh_trellis`). The region box
   is carried through the same transform; the box corners take part in the bounding box, so an
   explicit box that reaches past the mesh has room to grow.
2. Voxelize at 512 (dual grid) and run the **shape encoder** (`shape_enc.gguf`) -> the source's
   shape SLAT at res 32 (`ShapeLatent`, raw posterior means).
3. **Sparse-structure flow** runs as usual with the usual image conditioning. With `--ss-control`
   (the source's SS latent, same layout as the shape guide) the 16^3 tokens whose cell is outside
   the region are pinned to it; without it the structure is generated freely and only the
   merge below protects the source.
4. **Structure merge**: the final 32^3 structure is the source's voxels outside the region plus the
   generated voxels inside it (`merge_edit_structure`).
5. **Shape SLAT flow** with pinned tokens: the voxels that came from the source are held to the
   source latent (normalised with the shape mean/std).
6. Decode, extract and write; the input transform is restored (`--refine-restore-transform`
   behaviour), so the result lands where the source was.

## The pin (`SamplerParams::pin_mask / pin_x0 / pin_tokens`)

RePaint-style latent replacement inside `euler_loop`. `pin_eps` is the starting noise. Before the
loop and after every Euler step the pinned tokens are re-placed on the *forward path* of the known
clean latent: `x = t * pin_eps + (1 - t) * pin_x0`. At `t = 0` they equal `pin_x0` exactly; free
tokens are denoised normally and attend to all tokens, so the new part blends with the old one.

## What this is not

This is not flow inversion and does not replace attention keys/values, so it is lighter than
VoxHammer's full recipe; the edit is as coarse as the latents (res-32 tokens). Geometry only
(`--no-texture`), single view, non-cascade (`--res 512`). The model may refuse a removal: with an
image that shows one arm missing from a T-pose figure, the region grew an arm anyway.

## Measured (Apple M-series, Metal, ~220 s per edit, Rumba Dancing OBJ, 10k triangles)

| edit | kept part vs source (mean / max, % of bbox diagonal) |
|------|-------|
| `top:0.2` (head) | 0.084 % / 0.37 % |
| `right:0.25` / `left:0.25` | 0.085 % / 0.36 % |

(0.08 % is the encode/decode quantisation of a res-512 grid: the source re-decoded with no edit.)

Tests: `trellis-test-edit` (region parsing, frame mapping, structure merge, sampler pinning).
