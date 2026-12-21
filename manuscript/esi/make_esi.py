"""Regenerates every table, figure and number of the ESI (run from anywhere).

    python esi/make_esi.py            # all sections
    python esi/make_esi.py s2 s5      # selected sections

Missing checkpoints and CLI outputs are recreated (first run: about 30 min for the trainings);
afterwards the run takes a few minutes. Then build the PDF with `pdflatex ESI.tex` (twice).
"""

import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
SECTIONS = ["s1_datasets", "s2_temperature_curves", "s3_hyperparameters", "s4_temperature_heads",
            "s5_external", "s6_per_solvent", "s7_examples", "s8_data_files"]

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for name in SECTIONS:
        if wanted and name.split("_")[0] not in wanted:
            continue
        t0 = time.perf_counter()
        print(f"[{name}]")
        mod = importlib.import_module(name)
        if hasattr(mod, "main"):
            mod.main()
        else:   # s1 has separate steps
            mod.source_table(); mod.solvent_table(); mod.umap_settings(); mod.leak_table(); mod.V.write()
        print(f"  done in {time.perf_counter() - t0:.0f} s")
