// STL repeats vertices. Join flagged faces only at exactly matching positions,
// before normalising for display. Nearby surfaces can belong to separate parts.
export function wallRegions(v: Float32Array, ranked: Uint32Array) {
  const count = ranked.length;
  const parent = Uint32Array.from(ranked, (_, i) => i);
  const size = new Uint32Array(count).fill(1);
  function root(i: number) {
    while (i !== parent[i]) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  }

  // Open addressing keeps a dense map bounded even on a large thin sheet.
  const bits = new Uint32Array(v.buffer, v.byteOffset, v.length);
  const slots = new Uint32Array(5 * count + 1);
  const area = new Float64Array(count);
  for (let i = 0; i < count; ++i) {
    const a = 9 * ranked[i];
    const x = v[a + 3] - v[a],
      y = v[a + 4] - v[a + 1],
      z = v[a + 5] - v[a + 2];
    const u = v[a + 6] - v[a],
      w = v[a + 7] - v[a + 1],
      t = v[a + 8] - v[a + 2];
    area[i] = Math.hypot(y * t - z * w, z * u - x * t, x * w - y * u) / 2;
    for (let j = 0; j < 3; ++j) {
      const p = a + 3 * j;
      let h = 0;
      for (let k = p; k < p + 3; ++k) h = Math.imul(h ^ (v[k] === 0 ? 0 : bits[k]), 0x9e3779b1);
      let slot = ((h ^ (h >>> 16)) >>> 0) % slots.length;
      while (slots[slot]) {
        const id = slots[slot] - 1;
        const q = 9 * ranked[Math.floor(id / 3)] + 3 * (id % 3);
        if (v[p] === v[q] && v[p + 1] === v[q + 1] && v[p + 2] === v[q + 2]) {
          let r = root(i),
            s = root(Math.floor(id / 3));
          if (r !== s) {
            if (size[r] < size[s]) [r, s] = [s, r];
            parent[s] = r;
            size[r] += size[s];
            area[r] += area[s];
          }
          break;
        }
        slot = (slot + 1) % slots.length;
      }
      if (!slots[slot]) slots[slot] = 3 * i + j + 1;
    }
  }

  const region = new Uint32Array(v.length / 9);
  const first = new Uint32Array(count);
  let total = 0;
  for (let i = 0; i < count; ++i) {
    const r = root(i);
    region[ranked[i]] = r;
    if (r === i) ++total;
  }
  // ranked starts at the shortest path. Save that representative for each region.
  for (let i = count - 1; i >= 0; --i) first[parent[i]] = i;
  const largest = new Uint32Array(total);
  for (let i = 0, j = 0; i < count; ++i) if (parent[i] === i) largest[j++] = i;
  largest.sort((a, b) => area[b] - area[a]);
  const order = new Uint32Array(count);
  largest.forEach((r, i) => (order[r] = i));
  return { region, size, area, largest, first, order };
}
