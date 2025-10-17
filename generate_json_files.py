from pathlib import Path
import json
import itertools

def load_experiment_plan(path):
    with open(path, "r") as f:
        plan = json.load(f)
    plan["CRITERIA_THAT_USE_INTERVAL"] = set(plan.get("CRITERIA_THAT_USE_INTERVAL", []))
    return plan

def sanitize_name(value):
    if isinstance(value, list):
        return "-".join(value) if value else "none"
    return str(value).replace("/", "_").replace(" ", "_")

def generate_json_files(plan, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configs = []
    for dataset, fairness_criteria, include_protected in itertools.product(
        plan["DATASETS"], plan["FAIRNESS_SETS"], plan["INCLUDE_PROTECTED"]
    ):
        if any(c in plan["CRITERIA_THAT_USE_INTERVAL"] for c in fairness_criteria):
            for interval_nb in plan["INTERVAL_NB_VALUES"]:
                configs.append({
                    "dataset": dataset,
                    "fairness_criteria": fairness_criteria,
                    "include_protected": include_protected,
                    "interval_nb": interval_nb,
                    **plan["BASE_CONFIG"],
                })
        else:
            configs.append({
                "dataset": dataset,
                "fairness_criteria": fairness_criteria,
                "include_protected": include_protected,
                "interval_nb": None,
                **plan["BASE_CONFIG"],
            })
    for i, cfg in enumerate(configs):
        dataset_name = sanitize_name(cfg["dataset"])
        fairness_name = sanitize_name(cfg["fairness_criteria"])
        prot_flag = "PV" if cfg["include_protected"] else "NPV"
        filename = "auto"
        if cfg["interval_nb"]:
            interval_tag = f"{cfg['interval_nb']}"
            filename = f"{i:03d}_{dataset_name}_{fairness_name}_{prot_flag}_{interval_tag}"
        else:
            filename = f"{i:03d}_{dataset_name}_{fairness_name}_{prot_flag}"
        if cfg["folder"]=="auto":
            cfg["folder"] = filename
        filepath = output_dir / (filename + ".json")
        with open(filepath, "w") as f:
            json.dump(cfg, f, indent=4)

    print(f"\nSaved {len(configs)} JSON files in \"{output_dir}\" folder")

if __name__ == "__main__":
    config_path = Path("experiments_plan.json")
    plan = load_experiment_plan(config_path)
    generate_json_files(plan, "configuration_files")