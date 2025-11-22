from __future__ import annotations

import udc


basis = udc.get_default_basis()
databases = udc.load_all_sig()


text_sample = "Witness: The blue sedan crashed into a silver car at the intersection. Skid marks visible."
items = [
    ('text_sample', text_sample),
]
signatures = {}
for label, data in items:
    sig, info, basis = udc.signature(data, k=16, svd_basis=basis)  # reuse basis for consistency
    signatures[label] = {'sig': sig, 'info': info}
    udc.save(label, sig, basis)

    nearest = udc.find_nearest(databases, sig, top_k=5) if len(databases) else {}

print("Signatures computed:")
for label, entry in signatures.items():
    print(f"Item: {label}")
    for k, v in entry['info'].items():
        print(f"  {k}: {v}")
