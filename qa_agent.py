import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List
from jinja2 import Template
from concurrent.futures import ThreadPoolExecutor, as_completed

from patient_doctor_common import (
    load_config,
    get_model_cfg,
    build_chat_caller,
    read_records,
    write_output,
    json_from_text,
    load_criteria_source,
    criteria_for_record,
    search_rag,
)
from patient_doctor_conversation_agent import (
    _normalize_judge,
    _get_eval_caller_for_language,
    _render_eval_prompt,
)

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


def run_qa(
    answer_model,
    question: str,
):
    messages = [
        {"role": "user", "content": question},
    ]
    # print(messages)
    return answer_model(messages)


def generate_qa_evaluations(
    cfg: Dict[str, Any],
    pd: Dict[str, Any],
    records: List[Dict[str, Any]],
    answer_key: str,
    question_key: str,
    case_key: str,
    regenerate: bool = False,
) -> List[Dict[str, Any]]:
    if (not bool(pd.get("eval_enabled", False))) or (not records):
        return records

    eval_template_root = Path(pd.get("template_root", "./template"))
    eval_tpl_name = str(pd.get("eval_template_basename", "eval_qa.jinja"))
    eval_template_langs = pd.get("template_langs", ["en"])
    eval_default_language = str(pd.get("default_language", "en")).strip() or "en"
    eval_write_key = (
        str(pd.get("eval_write_key", "model_evaluation")).strip() or "model_evaluation"
    )
    eval_model_default = str(
        pd.get("eval_model_default", pd.get("answer_model", ""))
    ).strip() or pd.get("answer_model", "")
    eval_models_by_lang = (
        pd.get("eval_models_by_lang", {})
        if isinstance(pd.get("eval_models_by_lang", {}), dict)
        else {}
    )
    eval_params = (
        pd.get("eval_params", {}) if isinstance(pd.get("eval_params", {}), dict) else {}
    )
    if "max_tokens" not in eval_params:
        eval_params["max_tokens"] = 8192

    criteria_source_path = (
        Path(str(pd.get("criteria_source", "")).strip())
        if pd.get("criteria_source")
        else None
    )
    criteria_key = str(pd.get("criteria_key", "criteria")).strip() or "criteria"
    verbose = bool(pd.get("verbose", True))

    cached_criteria_source = load_criteria_source(criteria_source_path)
    eval_callers_by_model: Dict[str, Any] = {}

    out_records = records
    default_language = str(pd.get("default_language", "en")).strip() or "en"
    total = len(out_records)
    done = 0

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
        task = progress.add_task("Evaluations", total=total)

    for r in out_records:
        # Check if evaluation already exists and is valid
        if (
            eval_write_key in r
            and isinstance(r[eval_write_key], dict)
            and "criteria_results" in r[eval_write_key]
        ):
            if not regenerate:
                continue

        lang = str(r.get("language", default_language)).strip().lower()
        if lang not in eval_template_langs:
            lang = eval_default_language

        case_val = r.get(case_key) if case_key else pd.get("case", "")

        crit_list = criteria_for_record(r, criteria_key, cached_criteria_source)
        crit_map = {}
        for it in crit_list or []:
            cid = str(it.get("criteria_id") or it.get("knowledge_points_id") or "")
            if cid:
                crit_map[cid] = it

        question_val = r.get(question_key)
        answer_val = r.get(answer_key)

        if not answer_val:
            r[eval_write_key] = {"error": "no_answer_to_eval"}
            continue

        eval_obj: Dict[str, Any] = {"criteria_results": []}
        workers = 1
        try:
            workers = int(pd.get("eval_criteria_workers", 4))
        except Exception:
            workers = 4

        def eval_one(index: int, crit: Dict[str, Any]):
            ctx = {
                "case": case_val,
                "question": question_val,
                "answer": answer_val,
                "criteria_item": crit,
            }
            prompt = _render_eval_prompt(
                eval_template_root,
                eval_template_langs,
                eval_tpl_name,
                eval_default_language,
                lang,
                ctx,
            )

            caller = _get_eval_caller_for_language(
                cfg,
                lang,
                eval_models_by_lang,
                eval_model_default,
                eval_params,
                eval_callers_by_model,
            )

            max_retries = 3
            resp = None
            parsed = None
            for attempt in range(max_retries):
                resp = caller([{"role": "user", "content": prompt}])
                parsed = json_from_text(resp)
                if isinstance(parsed, dict) and (
                    "model_evaluation" in parsed
                    or "model_evaluations" in parsed
                    or "judge_result" in parsed
                ):
                    break
                time.sleep(0.6)

            result_items: List[Dict[str, Any]] = []
            if isinstance(parsed, dict):
                if "judge_result" in parsed:
                    item = dict(parsed)
                    if not isinstance(item.get("judge_result"), list):
                        item["judge_result"] = [item.get("judge_result")]
                    item.setdefault(
                        "criteria_id",
                        str(crit.get("criteria_id") or crit.get("knowledge_points_id") or ""),
                    )
                    item.setdefault(
                        "scoring_type", str(crit.get("scoring_type", "")).lower()
                    )
                    result_items.append(_normalize_judge(item, crit_map))
                elif "model_evaluation" in parsed and isinstance(
                    parsed["model_evaluation"], dict
                ):
                    res = parsed["model_evaluation"]
                    for it in res.get("criteria_results") or []:
                        if isinstance(it, dict):
                            it.setdefault(
                                "criteria_id",
                                str(
                                    crit.get("criteria_id")
                                    or crit.get("knowledge_points_id")
                                    or ""
                                ),
                            )
                            it.setdefault(
                                "scoring_type",
                                str(crit.get("scoring_type", "")).lower(),
                            )
                            result_items.append(_normalize_judge(it, crit_map))
                elif "model_evaluations" in parsed and isinstance(
                    parsed["model_evaluations"], dict
                ):
                    for _, res in parsed["model_evaluations"].items():
                        for it in res.get("criteria_results") or []:
                            if isinstance(it, dict):
                                it.setdefault(
                                    "criteria_id",
                                    str(
                                        crit.get("criteria_id")
                                        or crit.get("knowledge_points_id")
                                        or ""
                                    ),
                                )
                                it.setdefault(
                                    "scoring_type",
                                    str(crit.get("scoring_type", "")).lower(),
                                )
                                result_items.append(_normalize_judge(it, crit_map))
            return index, result_items

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(eval_one, i, c) for i, c in enumerate(crit_list or [])]
            gathered: Dict[int, List[Dict[str, Any]]] = {}
            for fu in as_completed(futs):
                idx, items = fu.result()
                gathered[idx] = items or []

        for i in range(len(crit_list or [])):
            for it in gathered.get(i, []):
                eval_obj["criteria_results"].append(it)

        r[eval_write_key] = eval_obj
        done += 1
        if use_rich:
            progress.advance(task, 1)
        elif not verbose:
            bar_len = 20
            filled = int(bar_len * done / total) if total else bar_len
            bar = "#" * filled + "." * (bar_len - filled)
            print(f"Eval [{bar}] {done}/{total}")

    if use_rich:
        progress.stop()
    return out_records


def main():
    p = argparse.ArgumentParser(description="Simple QA Agent")
    p.add_argument("--config", type=Path, required=False, default="./config.yaml")
    p.add_argument("--fix", action="store_true", help="Fix empty answers")
    p.add_argument(
        "--eval", action="store_true", help="Only run evaluation, skip QA generation"
    )
    p.add_argument(
        "--only-fix", action="store_true", help="Only run evaluation for fixed answers"
    )
    p.add_argument("--rag", action="store_true", help="Enable RAG")
    p.add_argument("--wak", action="store_true", help="Enable WAK config")
    p.add_argument("--model", type=str, help="Override answer model in config")
    a = p.parse_args()

    cfg = load_config(a.config)
    pd = cfg.get("qa_agent", {})

    if a.rag:
        rag_cfg = cfg.get("qa_agent_rag", {})
        if rag_cfg:
            pd.update(rag_cfg)
            print("Loaded qa_agent_rag config")

    if a.wak:
        wak_cfg = cfg.get("qa_agent_wak", {})
        if wak_cfg:
            pd.update(wak_cfg)
            print("Loaded qa_agent_wak config")

    if a.model:
        pd["answer_model"] = a.model
        # Auto-update output filename/dirname to include model name
        out_f = pd.get("output_file")
        if out_f:
            p_out = Path(out_f)
            # Check if it looks like a directory
            is_directory = str(out_f).strip().endswith(("/", "\\")) or p_out.is_dir()

            if is_directory:
                # For directories, append model to the directory name
                # e.g. path/to/dir/ -> path/to/dir_model/
                name = p_out.name
                if not name.endswith(f"_{a.model}"):
                    new_name = f"{name}_{a.model}"
                    new_path = p_out.parent / new_name
                    # Preserve trailing slash style if present
                    sep = "/" if "/" in str(out_f) else os.sep
                    pd["output_file"] = str(new_path) + (
                        sep if str(out_f).endswith(sep) else ""
                    )
                    print(f"Output directory auto-updated to: {pd['output_file']}")
            else:
                # For files, append model to the stem
                # e.g. path/to/file.json -> path/to/file_model.json
                stem = p_out.stem
                suffix = p_out.suffix
                if not stem.endswith(f"_{a.model}"):
                    new_name = f"{stem}_{a.model}{suffix}"
                    pd["output_file"] = str(p_out.with_name(new_name))
                    print(f"Output file auto-updated to: {pd['output_file']}")

    fix_mode = a.fix
    only_eval = a.eval
    only_fix = a.only_fix
    use_rag = a.rag

    answer_model_name = pd.get("answer_model")
    if not answer_model_name:
        print("Error: answer_model not specified in config")
        return

    doctor_cfg = get_model_cfg(cfg, answer_model_name)
    doctor_params = pd.get("doctor_params", {})
    # Ensure max_tokens is set
    if "max_tokens" not in doctor_params:
        doctor_params["max_tokens"] = 8192

    answer_model = build_chat_caller(doctor_cfg, answer_model_name, doctor_params)

    input_file = Path(pd.get("input_file", "open_qa.cleaned.json"))
    output_file_param = pd.get("output_file", "qa_result.jsonl")
    output_path = Path(output_file_param)

    # Logic to handle directory vs single file output
    # Similar to patient_doctor_conversation_agent.py

    raw_out = str(output_file_param)
    is_out_dir = output_path.is_dir() or raw_out.strip().endswith(("/", "\\"))

    out_type = pd.get("out_type", "json")
    verbose = bool(pd.get("verbose", True))
    max_workers = pd.get("max_workers", 1)

    def process_one_file(input_path: Path, out_path: Path):
        # Check if output file exists and load existing records if any
        existing_records = []
        if out_path.exists():
            try:
                existing_records = read_records(out_path)
            except Exception:
                pass

        # Load input records
        records = read_records(input_path)
        print(f"Loaded {len(records)} records from {input_path}")

        # Merge existing records
        if existing_records:
            for i, r in enumerate(records):
                if i < len(existing_records):
                    er = existing_records[i]
                    if "generated_answer" in er:
                        r["generated_answer"] = er["generated_answer"]
                    if (
                        "conversation" in er
                        and isinstance(er["conversation"], dict)
                        and "answer" in er["conversation"]
                    ):
                        if isinstance(r.get("conversation"), dict):
                            r["conversation"]["answer"] = er["conversation"]["answer"]
                        else:
                            r["conversation"] = er["conversation"]

                    eval_write_key = (
                        str(pd.get("eval_write_key", "model_evaluation")).strip()
                        or "model_evaluation"
                    )
                    if eval_write_key in er:
                        r[eval_write_key] = er[eval_write_key]

        template_root = Path(pd.get("template_root", "./template"))
        rag_template_basename = str(pd.get("rag_template_basename", "rag.jinja"))
        template_langs = pd.get("template_langs", ["en"])
        default_language = str(pd.get("default_language", "en")).strip() or "en"

        use_rich = (not verbose) and _RICH_AVAILABLE

        # Determine which records need QA generation
        indices_to_process = []
        for i, r in enumerate(records):
            has_answer = False
            ans = r.get("generated_answer")
            if ans and str(ans).strip():
                has_answer = True

            conv = r.get("conversation")
            if isinstance(conv, dict):
                ans_conv = conv.get("answer")
                if ans_conv and str(ans_conv).strip():
                    has_answer = True

            if not has_answer and r.get("_temp_answer"):
                has_answer = True

            if only_eval:
                if fix_mode and not has_answer:
                    indices_to_process.append(i)
            else:
                if fix_mode:
                    if not has_answer:
                        indices_to_process.append(i)
                else:
                    if not has_answer:
                        indices_to_process.append(i)

        if use_rich and indices_to_process:
            progress = Progress(
                SpinnerColumn(),
                TextColumn("{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeRemainingColumn(),
            )
            progress.start()
            task = progress.add_task("QA Generation", total=len(indices_to_process))

        def process_record(index: int, r: Dict[str, Any]):
            question = ""
            conv = r.get("conversation")
            if isinstance(conv, dict):
                question = conv.get("question", "")
            elif isinstance(conv, list):
                pass

            if not question:
                question = r.get("question", "")

            if not question:
                if verbose:
                    print(f"Warning: No question found for record {r.get('id')}")
                return index, r

            final_question = question

            if use_rag:
                # Data redaction: Please use ./test_data/qa_chunk.json to build your own vector store service
                rag_content = search_rag(
                    question,
                    "http://localhost:8000/api/search",
                    "your_db_name",
                    "your_collection_name",
                    0.6,
                    2,
                )
                # print(rag_content)
                if rag_content:
                    lang = str(r.get("language", default_language)).strip().lower()
                    if lang not in template_langs:
                        lang = default_language

                    tpl_path = template_root / lang / rag_template_basename
                    if tpl_path.exists():
                        with tpl_path.open("r", encoding="utf-8") as f:
                            tpl = Template(f.read())
                            final_question = tpl.render(
                                content="\n\n".join(rag_content), question=question
                            )
                    else:
                        if verbose:
                            print(f"Warning: RAG template not found at {tpl_path}")

            answer = run_qa(answer_model, final_question)

            if isinstance(r.get("conversation"), dict):
                r["conversation"]["answer"] = answer
            elif not r.get("conversation"):
                r["conversation"] = {"question": question, "answer": answer}

            r["_temp_answer"] = answer
            r["_temp_question"] = question

            if verbose:
                print(f"Q: {question}\nA: {answer}\n---")

            return index, r

        changed_indices = set(indices_to_process)

        if indices_to_process:
            if max_workers > 1:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [
                        executor.submit(process_record, i, records[i])
                        for i in indices_to_process
                    ]
                    for future in as_completed(futures):
                        idx, res = future.result()
                        records[idx] = res
                        if use_rich:
                            progress.advance(task, 1)
            else:
                for i in indices_to_process:
                    process_record(i, records[i])
                    if use_rich:
                        progress.advance(task, 1)

        if use_rich and indices_to_process:
            progress.stop()

        # Eval Logic
        eval_write_key = (
            str(pd.get("eval_write_key", "model_evaluation")).strip()
            or "model_evaluation"
        )

        if only_fix:
            for i in changed_indices:
                if eval_write_key in records[i]:
                    del records[i][eval_write_key]

        eval_regenerate_local = False
        if only_eval:
            eval_regenerate_local = True
        if only_fix:
            eval_regenerate_local = False

        for r in records:
            if "_temp_answer" not in r:
                ans = r.get("generated_answer")
                q = r.get("question_text")

                if not ans and isinstance(r.get("conversation"), dict):
                    ans = r["conversation"].get("answer")
                    q = r["conversation"].get("question")

                if not q:
                    q = r.get("question")

                if ans:
                    r["_temp_answer"] = ans
                if q:
                    r["_temp_question"] = q

        records = generate_qa_evaluations(
            cfg,
            pd,
            records,
            answer_key="_temp_answer",
            question_key="_temp_question",
            case_key="content",
            regenerate=eval_regenerate_local,
        )

        for r in records:
            r.pop("_temp_answer", None)
            r.pop("_temp_question", None)
            r.pop("generated_answer", None)
            r.pop("question_text", None)

        write_output(records, out_path, out_type=out_type)
        print(f"Saved results to {out_path}")

    # Dispatch logic
    if is_out_dir:
        output_path.mkdir(parents=True, exist_ok=True)
        if "out_times" in pd:
            cnt = int(pd.get("out_times") or 1)
            for i in range(1, cnt + 1):
                if out_type == "jsonl":
                    fname = f"{i}.jsonl"
                elif out_type == "json":
                    fname = f"{i}.json"
                else:
                    fname = f"{i}.csv"

                target_file = output_path / fname

                if verbose or not _RICH_AVAILABLE:
                    print(f"[{i}/{cnt}] Processing {fname}")
                else:
                    print(f"[{i}/{cnt}] Processing {fname}")

                process_one_file(input_file, target_file)
        else:
            # Default single file in directory
            # Using input filename or default?
            # If out is dir but no out_times, we probably want to save to a specific file inside?
            # Or behavior like conversation agent: output_path / data_path.name
            out_file = output_path / input_file.name
            process_one_file(input_file, out_file)
    else:
        process_one_file(input_file, output_path)


if __name__ == "__main__":
    main()
