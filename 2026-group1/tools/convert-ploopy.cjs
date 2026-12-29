/* Convert the licensed STEP assembly into a GLB with a movable node per part. */
const fs = require('node:fs');
const path = require('node:path');
const [input, output, importer] = process.argv.slice(2);

async function main() {
  const occt = await require(path.resolve(importer))();
  const assembly = occt.ReadStepFile(fs.readFileSync(input), {
    linearUnit: 'millimeter',
    linearDeflectionType: 'absolute_value',
    linearDeflection: 0.2,
    angularDeflection: 0.45,
  });
  if (!assembly.success || !assembly.meshes.length) throw Error('STEP import failed');

  const gltf = {
    asset: {version: '2.0', generator: 'occt-import-js 0.0.23 / Cobza asset prep',
      copyright: 'Ploopy Corporation — CERN-OHL-S-2.0'},
    scene: 0, scenes: [{nodes: []}], nodes: [], meshes: [], materials: [],
    bufferViews: [], accessors: [], buffers: [],
  };
  const chunks = [];
  let byteOffset = 0;
  function accessor(values, componentType, type, target, min, max) {
    const bytes = Buffer.from(values.buffer, values.byteOffset, values.byteLength);
    const view = gltf.bufferViews.push({
      buffer: 0, byteOffset, byteLength: bytes.length, target,
    }) - 1;
    chunks.push(bytes);
    byteOffset += bytes.length;
    return gltf.accessors.push({
      bufferView: view, componentType, type, count: values.length / (type === 'VEC3' ? 3 : 1),
      ...(min ? {min, max} : {}),
    }) - 1;
  }

  const names = new Map();
  function label(node) {
    for (const id of node.meshes || []) names.set(id, node.name);
    for (const child of node.children || []) label(child);
  }
  label(assembly.root);
  const partList = [];
  for (const [i, mesh] of assembly.meshes.entries()) {
    const positions = new Float32Array(mesh.attributes.position.array);
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    for (let j = 0; j < positions.length; j++) {
      const a = j % 3;
      low[a] = Math.min(low[a], positions[j]);
      high[a] = Math.max(high[a], positions[j]);
    }
    const center = low.map((x, a) => (x + high[a]) / 2);
    for (let j = 0; j < positions.length; j++) positions[j] -= center[j % 3];

    const name = (names.get(i) || mesh.name || 'Part') + '-' + String(i + 1).padStart(2, '0');
    const color = mesh.color || [0.42, 0.44, 0.47];
    const material = gltf.materials.push({
      pbrMetallicRoughness: {baseColorFactor: [...color, 1], metallicFactor: 0.12,
        roughnessFactor: 0.62},
    }) - 1;
    const attributes = {POSITION: accessor(positions, 5126, 'VEC3', 34962,
      low.map((x, a) => x - center[a]), high.map((x, a) => x - center[a]))};
    if (mesh.attributes.normal?.array?.length === positions.length) {
      attributes.NORMAL = accessor(new Float32Array(mesh.attributes.normal.array), 5126, 'VEC3', 34962);
    }
    const index = new Uint32Array(mesh.index.array);
    const indices = accessor(index, 5125, 'SCALAR', 34963);
    const meshId = gltf.meshes.push({name, primitives: [{attributes, indices, material}]}) - 1;
    gltf.scenes[0].nodes.push(gltf.nodes.push({name, mesh: meshId, translation: center}) - 1);
    partList.push({name, sourceName: mesh.name, center, low, high, triangles: index.length / 3});
  }

  gltf.buffers.push({byteLength: byteOffset});
  const raw = Buffer.from(JSON.stringify(gltf));
  const json = Buffer.concat([raw, Buffer.alloc((4 - raw.length % 4) % 4, 32)]);
  const header = Buffer.alloc(12);
  header.write('glTF'); header.writeUInt32LE(2, 4);
  header.writeUInt32LE(12 + 8 + json.length + 8 + byteOffset, 8);
  const chunk = (size, kind) => {
    const b = Buffer.alloc(8);
    b.writeUInt32LE(size); b.writeUInt32LE(kind, 4);
    return b;
  };
  fs.writeFileSync(output, Buffer.concat([header, chunk(json.length, 0x4e4f534a), json,
    chunk(byteOffset, 0x004e4942), ...chunks]), {flag: 'wx'});
  fs.writeFileSync(output + '.parts.json', JSON.stringify({units: 'mm', parts: partList}, null, 2), {flag: 'wx'});
  console.log(JSON.stringify({parts: partList.length, triangles: partList.reduce((n, p) => n + p.triangles, 0)}));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
