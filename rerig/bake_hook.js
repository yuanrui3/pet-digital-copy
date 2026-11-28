    if (qs.has("bake")) {  // local before/after only (rerig/bake.py): the re-rigged cat's baked points replace the page's
      // own skinning on one walk's stretch of steps; everything else (place, facing, floor, shadow) stays the page's
      const meta = await get("data/rerig_bake.json", "json");
      const raw = new Uint16Array(await (await fetch("data/rerig_bake.bin")).arrayBuffer());
      const a = home.a2s, per = 3 * (meta.body + meta.graft);
      const kb = home.tracks.findIndex((x) => x.kind === "copy" && a.walkStart[x.walk] === meta.base);
      let cur = null, used = 0;
      const placeOrig = placeCat, skinOrig = skinMesh;
      placeCat = function (t, sub) { cur = [home.k, t, sub || 0]; return placeOrig(t, sub); };
      skinMesh = function (bf, rest, idx, w, V, mesh) {
        const s = cur && cur[0] === kb ? (cur[1] - meta.t0) * 3 + cur[2] : -1;
        if (s < 0 || s >= meta.steps || (V !== meta.body && V !== meta.graft)) return skinOrig(bf, rest, idx, w, V, mesh);
        const out = mesh.geometry.attributes.position.array, o = s * per + (V === meta.body ? 0 : 3 * meta.body);
        for (let i = 0; i < 3 * V; i++) out[i] = half(raw[o + i]);
        mesh.geometry.attributes.position.needsUpdate = true;
        mesh.geometry.computeVertexNormals();
        used++;
      };
      placeCat(home.t, 0);  // the address's t was placed before this hook: place it again with the baked points
      document.body.dataset.bake = String(kb);
      window.__bake = { track: kb, used: () => used };
    }
