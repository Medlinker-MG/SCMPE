import argparse
from pathlib import Path
from jinja2 import Template
from concurrent.futures import ThreadPoolExecutor, as_completed

from patient_doctor_common import (
    load_config,
    get_model_cfg,
    build_chat_caller,
    read_records,
    write_output,
)
from qa_agent import generate_qa_evaluations

try:
    from rich.progress import (
        Progress,
        BarColumn,
        TimeRemainingColumn,
        SpinnerColumn,
        TextColumn,
    )

    _RICH_AVAILABLE = True
except Exception:
    _RICH_AVAILABLE = False


def run_treatment_plan(
    doctor_model,
    prompt: str,
):
    messages = [
        {"role": "user", "content": prompt},
    ]
    return doctor_model(messages)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to config file"
    )
    parser.add_argument("--model", type=str, help="Override doctor model")
    parser.add_argument("--eval", action="store_true", help="Only run evaluation")
    parser.add_argument("--fix", action="store_true", help="Fix (placeholder)")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Check for direct_treatment section
    pd = cfg.get("direct_treatment")
    if not pd:
        print("Config does not contain 'direct_treatment' section.")
        return

    if args.model:
        pd["doctor_model"] = args.model
        # Update output path to include model name if not present
        out_str = pd.get("out", "")
        if out_str:
            p_out = Path(out_str)
            if args.model not in p_out.name:
                new_name = f"{p_out.stem}_{args.model}{p_out.suffix}"
                pd["out"] = str(p_out.with_name(new_name))
                print(f"Output path updated to: {pd['out']}")

    if args.eval:
        pd["eval_enabled"] = True

    # Setup basic paths and params
    data_path = Path(pd.get("data", ""))
    out_path = Path(pd.get("out", ""))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = read_records(data_path)
    if not records:
        print(f"No records found in {data_path}")
        return

    # Check if we need to run generation
    write_key = str(pd.get("write_key", "treatment_plan")).strip() or "treatment_plan"
    regenerate = bool(pd.get("regenerate_if_exists", False))

    # Setup Model
    doctor_model_name = pd.get("doctor_model")
    if not doctor_model_name:
        print("doctor_model not specified in direct_treatment config")
        return

    doctor_model_cfg = get_model_cfg(cfg, doctor_model_name)
    doctor_params = pd.get("doctor_params", {})
    doctor_caller = build_chat_caller(
        doctor_model_cfg, doctor_model_name, doctor_params
    )

    # Setup Template
    template_root = Path(pd.get("template_root", "./template"))
    template_basename = pd.get("template_basename", "direct_treatment_plan.jinja")
    template_langs = pd.get("template_langs", ["en"])
    default_language = str(pd.get("default_language", "en")).strip() or "en"

    case_key = str(pd.get("case_key", "patient_case")).strip() or "patient_case"
    max_workers = int(pd.get("max_workers", 5))
    verbose = bool(pd.get("verbose", False))

    # Load existing results to resume/merge
    existing_results = {}
    if out_path.exists():
        try:
            ex_recs = read_records(out_path)
            for r in ex_recs:
                # Use doc_id as unique identifier if present
                if "doc_id" in r:
                    existing_results[r["doc_id"]] = r
                # Also try to match by case content if no doc_id?
                # Ideally doc_id should be present.
        except Exception as e:
            print(f"Error reading existing output: {e}")

    # Update records with existing results
    for i, r in enumerate(records):
        did = r.get("doc_id")
        if did and did in existing_results:
            ex = existing_results[did]
            # Merge fields
            if write_key in ex:
                r[write_key] = ex[write_key]

            eval_key = str(pd.get("eval_write_key", "model_evaluation"))
            if eval_key in ex:
                r[eval_key] = ex[eval_key]

    total = len(records)

    # Identify tasks
    tasks = []
    for idx, r in enumerate(records):
        # Check if result exists
        has_result = (write_key in r) and r[write_key]
        should_gen = False

        if not args.eval:
            # Normal generation mode: generate if missing or regenerate forced
            if regenerate or not has_result:
                should_gen = True
        elif args.fix:
            # Fix mode: only generate if missing
            if not has_result:
                should_gen = True

        if should_gen:
            tasks.append(idx)

    print(f"Total records: {total}, To process: {len(tasks)}")

    use_rich = (not verbose) and _RICH_AVAILABLE
    if use_rich:
        progress = Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeRemainingColumn(),
        )
        progress.start()
        task_id = progress.add_task("Generating Plans", total=len(tasks))

    def process_one(idx):
        rec = records[idx]
        lang = str(rec.get("language", default_language)).strip().lower()
        if lang not in template_langs:
            lang = default_language

        tpl_path = template_root / lang / template_basename
        # Fallback
        if not tpl_path.exists():
            tpl_path = template_root / "en" / template_basename

        if not tpl_path.exists():
            return idx, None, f"Template not found: {tpl_path}"

        try:
            with tpl_path.open("r", encoding="utf-8") as f:
                tpl = Template(f.read())

            p_case = rec.get(case_key, "")
            prompt = tpl.render(patient_case=p_case)

            resp = run_treatment_plan(doctor_caller, prompt)
            return idx, resp, None
        except Exception as e:
            return idx, None, str(e)

    if tasks:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_one, idx): idx for idx in tasks}

            completed_count = 0
            for future in as_completed(futures):
                idx, resp, err = future.result()
                if use_rich:
                    progress.advance(task_id)

                if resp:
                    records[idx][write_key] = resp
                elif verbose or err:
                    print(f"Error record {idx}: {err}")

                completed_count += 1
                # Save every 10 items
                if completed_count % 10 == 0:
                    write_output(records, out_path, out_type=pd.get("out_type", "json"))

        if use_rich:
            progress.stop()

    # Save Final Generation Results
    write_output(records, out_path, out_type=pd.get("out_type", "json"))

    # Evaluation
    if pd.get("eval_enabled", False):
        print("Starting Evaluation...")
        records = generate_qa_evaluations(
            cfg=cfg,
            pd=pd,
            records=records,
            answer_key=write_key,
            question_key=case_key,  # Use case as question context
            case_key=case_key,
            regenerate=pd.get("eval_regenerate_if_exists", False),
        )
        write_output(records, out_path, out_type=pd.get("out_type", "json"))
        print(f"Evaluation completed. Results saved to {out_path}")


if __name__ == "__main__":
    main()
