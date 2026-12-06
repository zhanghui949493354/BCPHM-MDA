"""Select the full BCPHM-MDA configuration for one HMDD dataset."""

import argparse
import importlib.util
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("3.2", "4.0"))
    options = parser.parse_args()

    project = Path(__file__).resolve().parent
    version = "3.2" if options.dataset == "3.2" else "4"
    files = [project.parent / "dataset" / version / name
             for name in ("mi_final.csv", "di_final.csv", "MDA.csv")]
    lnc = project.parent / "dataset" / "lncRNA"
    files.extend(lnc / version / name for name in
                 ("6-lncRNA_disease_association_matrix.csv", "6-miRNA_lncRNA_association_matrix.csv"))
    files.append(lnc / "data4 similarity network" / "LCS.csv")
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        parser.error("missing required dataset files:\n" + "\n".join(missing))

    filename = "n1-0.25.py" if version == "3.2" else "n1-4-0.25.py"
    os.chdir(project)
    sys.argv = [sys.argv[0]]
    spec = importlib.util.spec_from_file_location("bcphm_model_driver", project / filename)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.get_all_configs = lambda: [driver.configure_config3]
    result = driver.run_all_experiments()
    return 0 if result["experiment"]["successful_configs"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
