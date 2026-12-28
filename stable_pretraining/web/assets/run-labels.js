// Short IDs can collide across directories or share the same eight-character prefix.
function runLabels(runs) {
  const names = new Map();
  const suffixes = new Map();
  const entries = runs.map(({ run_id: id, display_name }) => {
    const name = display_name || id;
    const short = id.split(/[\\/]/).pop().slice(0, 8);
    const label = `${name} (${short})`;
    names.set(name, (names.get(name) || 0) + 1);
    suffixes.set(label, (suffixes.get(label) || 0) + 1);
    return { id, name, label };
  });
  const labels = new Map();
  for (const { id, name, label } of entries) {
    if (names.get(name) === 1) labels.set(id, name);
    else labels.set(id, suffixes.get(label) > 1 ? `${name} (${id})` : label);
  }
  return labels;
}
