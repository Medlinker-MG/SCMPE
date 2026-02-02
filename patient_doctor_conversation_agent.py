import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from jinja2 import Template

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


def run_conversation(
    patient_model,
    doctor_model,
    doctor_system: str,
    patient_system: str,
    max_rounds: int,
    opening: str,
    verbose: bool = True,
    doctor_model_name: Optional[str] = None,
    use_rag: bool = False,
    rag_params: Optional[Dict[str, Any]] = None,
    template_root: Optional[Path] = None,
    language: str = "en",
):
    h_doctor = [
        {"role": "system", "content": doctor_system},
        {"role": "assistant", "content": opening},
    ]

    dmn = str(doctor_model_name or "").lower()
    if "claude" in dmn:
        h_doctor = [
            {"role": "user", "content": doctor_system},
            {"role": "assistant", "content": opening},
        ]

    if "moe" in dmn:
        h_doctor = [
            {"role": "user", "content": doctor_system},
            {"role": "assistant", "content": opening},
        ]

    h_patient = [
        {"role": "system", "content": patient_system},
        {"role": "user", "content": opening},
    ]
    while True:
        rp = patient_model(h_patient)
        if rp is None:
            break
        if verbose:
            print(f"Patient: {rp}")

        doctor_input_content = rp
        if use_rag and rag_params:
            try:
                rag_content = search_rag(
                    rp,
                    rag_params.get("api_url", ""),
                    rag_params.get("db_name", ""),
                    rag_params.get("collection_name", ""),
                    rag_params.get("threshold", 0.6),
                    rag_params.get("limit", 2),
                )
                print(f"RAG Output: {rag_content}")
                if rag_content:
                    tpl_name = rag_params.get("template_basename", "rag.jinja")
                    if template_root:
                        tpl_path = template_root / language / tpl_name
                        # Fallback to default language if not found
                        if not tpl_path.exists():
                            tpl_path = template_root / "en" / tpl_name

                        if tpl_path.exists():
                            with tpl_path.open("r", encoding="utf-8") as f:
                                tpl = Template(f.read())
                                doctor_input_content = tpl.render(
                                    content="\n\n".join(rag_content), question=rp
                                )

                            if verbose:
                                print(f"RAG Augmented Input: {doctor_input_content}")
            except Exception as e:
                print(f"RAG Error: {e}")

        h_doctor.append({"role": "user", "content": doctor_input_content})
        h_patient.append({"role": "assistant", "content": rp})

        rd = doctor_model(h_doctor)
        if rd is None:
            break
        if verbose:
            print(f"Doctor: {rd}")
        h_doctor.append({"role": "assistant", "content": rd})
        h_patient.append({"role": "user", "content": rd})
        # Check for final treatment
        if ("Final Treatment" in rd) or ("最终治疗" in rd):
            break
    return h_doctor, h_patient


def transcript_pairs(h_doctor):
    pairs = []
    for i in range(2, len(h_doctor), 2):
        user = h_doctor[i]["content"]
        assistant = h_doctor[i + 1]["content"] if i + 1 < len(h_doctor) else ""
        pairs.append({"patient": user, "doctor": assistant})
    return pairs


def _normalize_judge(
    result_item: Dict[str, Any], criteria_map: Dict[str, Any]
) -> Dict[str, Any]:
    sid = str(result_item.get("criteria_id", ""))
    st = str(result_item.get("scoring_type", "")).lower()
    jr = result_item.get("judge_result")
    if not isinstance(jr, list):
        jr = [jr] if jr is not None else []
    jr = [str(x).strip().lower() for x in jr]
    jr = ["yes" if x == "yes" else "no" for x in jr]
    if st == "binary":
        jr = jr[:1] if jr else ["no"]
    elif st == "dynamic":
        expect = None
        if sid in criteria_map:
            rules = criteria_map[sid].get("rule_criteria_list")
            if isinstance(rules, list):
                expect = len(rules)
        if expect is not None:
            if len(jr) < expect:
                jr = jr + ["no"] * (expect - len(jr))
            else:
                jr = jr[:expect]
    result_item["judge_result"] = jr
    return result_item


def _get_eval_caller_for_language(
    cfg: Dict[str, Any],
    lang: str,
    eval_models_by_lang: Dict[str, Any],
    eval_model_default: str,
    eval_params: Dict[str, Any],
    eval_callers_by_model: Dict[str, Any],
):
    mn = (
        str(eval_models_by_lang.get(lang, eval_model_default)).strip()
        or eval_model_default
    )
    if mn not in eval_callers_by_model:
        cfg_n = get_model_cfg(cfg, mn)
        eval_callers_by_model[mn] = build_chat_caller(cfg_n, mn, eval_params)
    return eval_callers_by_model[mn]


def _render_eval_prompt(
    eval_template_root: Path,
    eval_template_langs: List[str],
    eval_tpl_name: str,
    eval_default_language: str,
    lang: str,
    ctx: Dict[str, Any],
) -> str:
    if lang not in eval_template_langs:
        lang = eval_default_language
    pth = eval_template_root / lang / eval_tpl_name
    tpl = Template(pth.read_text(encoding="utf-8"))
    return tpl.render(**ctx, cfg=ctx)


def generate_evaluations(
    cfg: Dict[str, Any],
    pd: Dict[str, Any],
    records: List[Dict[str, Any]],
    write_map_by_model: bool,
    write_key: str,
    case_key: str,
    regenerate: bool = False,
) -> List[Dict[str, Any]]:
    if (not bool(pd.get("eval_enabled", False))) or (not records):
        return records

    eval_template_root = Path(pd.get("template_root", "./template"))
    eval_tpl_name = str(pd.get("eval_template_basename", "eval.jinja"))
    eval_template_langs = pd.get("template_langs", ["en"])
    eval_default_language = str(pd.get("default_language", "en")).strip() or "en"
    eval_write_key = (
        str(pd.get("eval_write_key", "model_evaluation")).strip() or "model_evaluation"
    )
    eval_model_default = str(
        pd.get("eval_model_default", pd.get("patient_model", ""))
    ).strip() or pd.get("patient_model", "")
    eval_models_by_lang = (
        pd.get("eval_models_by_lang", {})
        if isinstance(pd.get("eval_models_by_lang", {}), dict)
        else {}
    )
    eval_params = (
        pd.get("eval_params", {}) if isinstance(pd.get("eval_params", {}), dict) else {}
    )
    criteria_source_path = (
        Path(str(pd.get("criteria_source", "")).strip())
        if pd.get("criteria_source")
        else None
    )
    criteria_key = str(pd.get("criteria_key", "criteria")).strip() or "criteria"
    verbose = bool(pd.get("verbose", True))

    cached_criteria_source = load_criteria_source(criteria_source_path)
    eval_callers_by_model: Dict[str, Any] = {}

    # Identify which models to evaluate
    doctor_models_raw = pd.get("doctor_models")
    doctor_model_name = pd.get("doctor_model")
    target_model_names = []
    if isinstance(doctor_models_raw, (list, tuple)):
        target_model_names = [str(x) for x in doctor_models_raw if str(x)]
    elif doctor_model_name:
        target_model_names = [str(doctor_model_name)]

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
            # If exists, we skip ONLY IF we are not regenerating everything.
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

        # Single model mode: directly read conversation list
        conv_list = r.get(write_key) if isinstance(r.get(write_key), list) else []
        if not conv_list:
            r[eval_write_key] = {"error": "no_conversation_to_eval"}
            continue

        # Concurrent evaluation of criteria, aggregating results in original order
        eval_obj: Dict[str, Any] = {"criteria_results": []}
        workers = 1
        try:
            workers = int(pd.get("eval_criteria_workers", 4))
        except Exception:
            workers = 4
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def eval_one(index: int, crit: Dict[str, Any]):
            ctx = {
                "case": case_val,
                "conversation": conv_list,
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
    p = argparse.ArgumentParser(
        description="Patient-Doctor Conversation Agent (YAML Config)"
    )
    p.add_argument("--config", type=Path, required=False, default="./config.yaml")
    p.add_argument("--fix", action="store_true", help="Fix empty conversations")
    p.add_argument(
        "--eval",
        action="store_true",
        help="Only run evaluation, skip conversation generation",
    )
    p.add_argument(
        "--only-fix",
        action="store_true",
        help="Only run evaluation for fixed conversations",
    )
    p.add_argument("--rag", action="store_true", help="Enable RAG")
    p.add_argument("--wak", action="store_true", help="Enable WAK config")
    p.add_argument("--model", type=str, help="Override doctor model in config")
    a = p.parse_args()

    fix_mode = a.fix
    only_eval = a.eval
    only_fix = a.only_fix
    use_rag = a.rag
    cfg = load_config(a.config)
    pd = cfg.get("patient_doctor", {})

    if a.rag:
        rag_cfg = cfg.get("patient_doctor_rag", {})
        if rag_cfg:
            pd.update(rag_cfg)
            print("Loaded patient_doctor_rag config")

    if a.wak:
        wak_cfg = cfg.get("patient_doctor_wak", {})
        if wak_cfg:
            pd.update(wak_cfg)
            print("Loaded patient_doctor_wak config")

    if a.model:
        pd["doctor_model"] = a.model
        pd["doctor_models"] = None  # Disable list if single model override

        # Auto-update output filename/dirname to include model name
        out_f = pd.get("out")
        if out_f:
            p_out = Path(out_f)
            # Check if it looks like a directory
            is_directory = str(out_f).strip().endswith(("/", "\\")) or p_out.is_dir()

            if is_directory:
                # For directories, append model to the directory name
                name = p_out.name
                if not name.endswith(f"_{a.model}"):
                    new_name = f"{name}_{a.model}"
                    new_path = p_out.parent / new_name
                    sep = "/" if "/" in str(out_f) else os.sep
                    pd["out"] = str(new_path) + (
                        sep if str(out_f).endswith(sep) else ""
                    )
                    print(f"Output directory auto-updated to: {pd['out']}")
            else:
                # For files, append model to the stem
                stem = p_out.stem
                suffix = p_out.suffix
                if not stem.endswith(f"_{a.model}"):
                    new_name = f"{stem}_{a.model}{suffix}"
                    pd["out"] = str(p_out.with_name(new_name))
                    print(f"Output file auto-updated to: {pd['out']}")

    # RAG params
    rag_params = pd.get("rag_params", {})
    if not rag_params:
        # Fallback defaults if not in config
        # Data redaction: Please use ./test_data/conv_chunk.jsonl to build your own vector store service
        rag_params = {
            "api_url": "http://localhost:8000/api/search",
            "db_name": "your_db_name",
            "collection_name": "your_collection_name",
            "threshold": 0.6,
            "limit": 2,
            "template_basename": "rag.jinja",
        }
    doctor_model_name = pd.get("doctor_model")
    doctor_models_raw = pd.get("doctor_models")
    patient_model_name = pd.get("patient_model")
    doctor_model_names = []
    if isinstance(doctor_models_raw, (list, tuple)):
        doctor_model_names = [str(x) for x in doctor_models_raw if str(x)]
    elif doctor_model_name:
        doctor_model_names = [doctor_model_name]
    if len(doctor_model_names) > 1:
        doctor_model_names = [doctor_model_names[0]]
    if not doctor_model_names or not patient_model_name:
        raise RuntimeError(
            "patient_doctor.patient_model or doctor model list not specified in config"
        )
    # language-aware templates and openings
    template_root = Path(pd.get("template_root", "./template"))
    tpl_name_doc = str(pd.get("template_basename_doctor", "doctor_system.jinja"))
    tpl_name_pat = str(pd.get("template_basename_patient", "patient_system.jinja"))
    template_langs = pd.get("template_langs", ["en"]) or ["en"]
    max_rounds = int(pd.get("max_rounds", 8))
    out_path = Path(pd.get("out", "patient_doctor_output.jsonl"))
    out_type = str(pd.get("out_type", "jsonl")).lower()
    if out_type not in {"jsonl", "json", "csv"}:
        raise RuntimeError("patient_doctor.out_type only supports jsonl/json/csv")
    write_key = pd.get("write_key", "conversation")
    data_path = Path(pd.get("data", "")) if pd.get("data") else None
    case_key = pd.get("case_key")
    specialty_key = pd.get("specialty_key")
    exclude_raw = pd.get("out_exclude_key")
    if isinstance(exclude_raw, str):
        exclude = [k.strip() for k in exclude_raw.split(",") if k.strip()]
    elif isinstance(exclude_raw, (list, tuple)):
        exclude = [str(k) for k in exclude_raw]
    else:
        exclude = []

    patient_cfg = get_model_cfg(cfg, patient_model_name)
    doctor_params_raw = pd.get("doctor_params", {})
    patient_params = pd.get("patient_params", {})
    doctor_params = doctor_params_raw if isinstance(doctor_params_raw, dict) else {}
    cfg_doctor = get_model_cfg(cfg, doctor_model_names[0])
    doctor_caller = build_chat_caller(cfg_doctor, doctor_model_names[0], doctor_params)
    patient_model = build_chat_caller(patient_cfg, patient_model_name, patient_params)

    max_workers = int(pd.get("max_workers", cfg.get("run", {}).get("max_workers", 1)))
    regen_raw = pd.get("conversation_regenerate_if_exists", False)
    if isinstance(regen_raw, bool):
        conversation_regenerate_all = regen_raw
        regen_models = set()
    elif isinstance(regen_raw, (list, tuple)):
        conversation_regenerate_all = False
        regen_models = {str(x) for x in regen_raw if str(x)}
    elif isinstance(regen_raw, dict):
        conversation_regenerate_all = bool(regen_raw.get("all", False))
        models_list = regen_raw.get("models", [])
        if isinstance(models_list, (list, tuple)):
            regen_models = {str(x) for x in models_list if str(x)}
        else:
            regen_models = set()
    else:
        conversation_regenerate_all = False
        regen_models = set()
    eval_regenerate = bool(pd.get("eval_regenerate_if_exists", False))
    resume = bool(pd.get("resume", True))
    if not resume:
        conversation_regenerate_all = True
        eval_regenerate = True

    if only_eval:
        eval_regenerate = True

    if only_fix:
        # If only_fix is enabled, we don't force regenerate all evals.
        # We will manually handle which ones need eval regeneration based on whether they were fixed.
        eval_regenerate = False

    write_map_by_model = False
    verbose = bool(pd.get("verbose", True))
    default_language = str(pd.get("default_language", "en")).strip() or "en"
    opening_by_lang = pd.get("opening_by_lang", {})
    # Single model mode, no need for doctor parallel and per-model workers config

    out_merged = bool(pd.get("out_merged", False))
    merged_name = str(pd.get("merged_name", "merged")).strip() or "merged"

    if out_type == "jsonl":
        merged_ext = ".jsonl"
    elif out_type == "json":
        merged_ext = ".json"
    else:
        merged_ext = ".csv"

    csv_key_sep = str(pd.get("csv_key_sep", "."))
    csv_list_sep = str(pd.get("csv_list_sep", "|"))
    csv_array_object_indexed = bool(pd.get("csv_array_object_indexed", True))

    def make_context(rec: Dict[str, Any]) -> Dict[str, Any]:
        sp = (
            rec.get(specialty_key)
            if specialty_key
            else pd.get("specialty", "dentistry")
        )
        cs = rec.get(case_key) if case_key else pd.get("case", "")
        lang = str(rec.get("language", default_language)).strip().lower()
        if lang not in template_langs:
            lang = default_language
        opn = str(
            opening_by_lang.get(
                lang, opening_by_lang.get(default_language, "Hi! What's your problem?")
            )
        )
        return {
            "specialty": sp,
            "case": cs,
            "opening": opn,
            "max_rounds": max_rounds,
            "language": lang,
        }

    # Single model conversation generation: generate doctor-patient pairs in record order

    def generate_for_models(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if only_eval and not fix_mode:
            return records
        if not records:
            return []
        need_indices: List[int] = []
        for i, r in enumerate(records):
            existing = r.get(write_key)
            exists = isinstance(existing, list) and bool(existing)

            # Check for bad data (empty strings, empty dict values, etc.)
            has_empty_content = False
            if isinstance(existing, list):
                if len(existing) == 0:
                    # Empty list is bad if we expect content
                    has_empty_content = True
                else:
                    for item in existing:
                        # Case 1: item is empty string
                        if isinstance(item, str) and not item.strip():
                            has_empty_content = True
                            break
                        # Case 2: item is dict but has empty patient/doctor content
                        if isinstance(item, dict):
                            # Check patient or doctor content is empty string
                            p_val = item.get("patient")
                            d_val = item.get("doctor")
                            if (p_val is None or str(p_val) == "") or (
                                d_val is None or str(d_val) == ""
                            ):
                                has_empty_content = True
                                break

            should_regen = conversation_regenerate_all

            # If fix_mode is on, treat bad data as non-existent
            if fix_mode and has_empty_content:
                exists = False

            # If only_eval is on, we skip UNLESS we need to fix bad data
            if only_eval:
                if exists:  # Means data is good (or fix_mode is off/not triggered)
                    continue
                # If !exists, it means either data missing or bad data + fix_mode.
                # In only_eval mode, we proceed to regenerate only these cases.
            else:
                # Normal mode: skip if exists and no forced regen
                if exists and (not should_regen):
                    continue

            need_indices.append(i)

        def gen_one(i: int):
            rec = records[i]
            ctx = make_context(rec)
            lang = ctx.get("language", default_language)
            doc_path = template_root / lang / tpl_name_doc
            pat_path = template_root / lang / tpl_name_pat
            doctor_system = Template(doc_path.read_text(encoding="utf-8")).render(
                **ctx, cfg=ctx
            )
            patient_system = Template(pat_path.read_text(encoding="utf-8")).render(
                **ctx, cfg=ctx
            )
            pairs = transcript_pairs(
                run_conversation(
                    patient_model,
                    doctor_caller,
                    doctor_system,
                    patient_system,
                    max_rounds,
                    ctx.get("opening", ""),
                    verbose,
                    doctor_model_names[0],
                    use_rag=use_rag,
                    rag_params=rag_params,
                    template_root=template_root,
                    language=lang,
                )[0]
            )
            return i, pairs

        if (not verbose) and _RICH_AVAILABLE and need_indices:
            with Progress(
                SpinnerColumn(),
                TextColumn("{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeRemainingColumn(),
            ) as progress:
                task = progress.add_task("Conversations", total=len(need_indices))

                if max_workers > 1:
                    from concurrent.futures import ThreadPoolExecutor, as_completed

                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        futures = [executor.submit(gen_one, i) for i in need_indices]
                        for future in as_completed(futures):
                            i, pairs = future.result()
                            records[i][write_key] = pairs
                            progress.advance(task, 1)
                else:
                    for i in need_indices:
                        _, pairs = gen_one(i)
                        records[i][write_key] = pairs
                        progress.advance(task, 1)
        else:
            if max_workers > 1:
                from concurrent.futures import ThreadPoolExecutor, as_completed

                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [executor.submit(gen_one, i) for i in need_indices]
                    for future in as_completed(futures):
                        i, pairs = future.result()
                        records[i][write_key] = pairs
            else:
                for i in need_indices:
                    _, pairs = gen_one(i)
                    records[i][write_key] = pairs
        return records

    def _save(records: List[Dict[str, Any]], output_file: Path):
        write_output(
            records,
            output_file,
            out_type=out_type,
            exclude=exclude,
            key_sep=csv_key_sep,
            list_sep=csv_list_sep,
            array_object_indexed=csv_array_object_indexed,
        )

    def process_one_file(input_file: Path, output_file: Path):
        records = read_records(input_file)
        eval_write_key = (
            str(pd.get("eval_write_key", "model_evaluation")).strip()
            or "model_evaluation"
        )
        out_records = []
        if output_file.exists():
            try:
                out_records = read_records(output_file) or []
            except Exception:
                out_records = []
        # Pre-merge: merge existing conversation/evaluation in output into records as baseline
        if out_records:
            for i, r in enumerate(records):
                if i < len(out_records):
                    orc = out_records[i]
                    conv_out = orc.get(write_key)
                    if write_map_by_model and isinstance(conv_out, dict):
                        r[write_key] = conv_out
                    elif (not write_map_by_model) and isinstance(conv_out, list):
                        r[write_key] = conv_out
                    emap_out = orc.get(eval_write_key)
                    if isinstance(emap_out, dict):
                        r[eval_write_key] = emap_out

        # 1. Generate Conversation

        # Record conversation before generation, used to judge if change occurred
        import json as _json

        conv_before = [r.get(write_key) for r in records]
        updated = generate_for_models(records)

        # Identify which records actually changed (were fixed/regenerated)
        changed_indices = set()
        for i in range(len(updated)):
            if _json.dumps(
                updated[i].get(write_key), sort_keys=True, ensure_ascii=False
            ) != _json.dumps(conv_before[i], sort_keys=True, ensure_ascii=False):
                changed_indices.add(i)

        # 2. Generate Evaluation

        # If only_fix is True, we only regenerate eval for changed_indices.
        # For others, we keep existing eval if present, or generate if missing (standard logic).
        # Actually, if only_fix is True, user likely implies: "don't touch eval for unchanged ones unless missing".
        # But if `eval_regenerate` was False (which we set above for only_fix), then standard logic applies:
        # "need_eval = conv_changed or (not has_eval) or (not _eval_full)".
        # This standard logic ALREADY covers "conv_changed".
        # So if conv changed (fixed), need_eval becomes True for that record?
        # Wait, generate_evaluations processes ALL records. We need to selectively clear eval for fixed ones so they get regenerated.

        if only_fix:
            # For changed records, clear their existing evaluation so they are forced to be re-evaluated
            for i in changed_indices:
                if eval_write_key in updated[i]:
                    del updated[i][eval_write_key]

        # Check if we need to regenerate evaluation
        # The standard logic below will pick up missing evals (cleared above) or truly missing ones.
        # If eval_regenerate is True (e.g. --eval without --only-fix), it regenerates everything.
        # If eval_regenerate is False (e.g. --only-fix), it checks existing.

        has_eval = any(bool(r.get(eval_write_key)) for r in updated)
        conv_changed = bool(changed_indices)
        need_eval = True
        if not eval_regenerate:

            def _eval_full(rs: List[Dict[str, Any]]) -> bool:
                if len(doctor_model_names) <= 1:
                    for r in rs:
                        emap = r.get(eval_write_key)
                        if not isinstance(emap, dict):
                            return False
                        if not isinstance(emap.get("criteria_results"), list):
                            return False
                    return True
                for r in rs:
                    emap = r.get(eval_write_key)
                    if not isinstance(emap, dict):
                        return False
                    for dn in doctor_model_names:
                        if dn not in emap or not isinstance(emap.get(dn), dict):
                            return False
                return True

            # For only_fix, we want to eval if:
            # 1. It was fixed (eval cleared above -> not has_eval for that record -> wait, has_eval is any()... logic is global)
            # The logic below `need_eval = ...` is a global switch for the whole batch.
            need_eval = conv_changed or (not has_eval) or (not _eval_full(updated))

        if only_fix and changed_indices:
            need_eval = True

        if need_eval:
            updated = generate_evaluations(
                cfg,
                pd,
                updated,
                write_map_by_model,
                write_key,
                case_key,
                regenerate=eval_regenerate,
            )

        _save(updated, output_file)
        print(str(output_file.resolve()))

    if data_path and data_path.is_dir():
        in_files = sorted([p for p in data_path.glob("*.jsonl") if p.is_file()])
        if out_path.exists() and out_path.is_file():
            raise RuntimeError(
                "When patient_doctor.data is a directory, patient_doctor.out must be a directory path"
            )
        out_path.mkdir(parents=True, exist_ok=True)
        if out_merged:
            all_records: List[Dict[str, Any]] = []
            if max_workers and max_workers > 1:
                from concurrent.futures import ThreadPoolExecutor, as_completed

                tasks = []
                with ThreadPoolExecutor(max_workers=max_workers) as ex:
                    for inp in in_files:
                        tasks.append(ex.submit(read_records, inp))
                    for t in as_completed(tasks):
                        recs = t.result() or []
                        all_records.extend(recs)
            else:
                for inp in in_files:
                    all_records.extend(read_records(inp))

            # Merged processing
            updated = generate_for_models(all_records)

            # Eval for merged
            eval_write_key = (
                str(pd.get("eval_write_key", "model_evaluation")).strip()
                or "model_evaluation"
            )
            has_eval = any(bool(r.get(eval_write_key)) for r in updated)
            if not ((not eval_regenerate) and has_eval):
                updated = generate_evaluations(
                    cfg,
                    pd,
                    updated,
                    write_map_by_model,
                    write_key,
                    case_key,
                    regenerate=eval_regenerate,
                )

            merged_file = out_path / f"{merged_name}{merged_ext}"
            _save(updated, merged_file)
            print(str(merged_file.resolve()))
        else:
            if max_workers and max_workers > 1:
                from concurrent.futures import ThreadPoolExecutor, as_completed

                tasks = []
                with ThreadPoolExecutor(max_workers=max_workers) as ex:
                    for inp in in_files:
                        if out_type == "jsonl":
                            out_name = inp.name
                        elif out_type == "json":
                            out_name = inp.stem + ".json"
                        else:
                            out_name = inp.stem + ".csv"
                        tasks.append(
                            ex.submit(process_one_file, inp, out_path / out_name)
                        )
                for t in as_completed(tasks):
                    t.result()
            else:
                for inp in in_files:
                    if out_type == "jsonl":
                        out_name = inp.name
                    elif out_type == "json":
                        out_name = inp.stem + ".json"
                    else:
                        out_name = inp.stem + ".csv"
                    process_one_file(inp, out_path / out_name)
        return

    if not data_path:
        rec = {
            "specialty": pd.get("specialty", "dentistry"),
            "case": pd.get("case", ""),
        }
        updated = generate_for_models([rec])
        # Eval
        eval_write_key = (
            str(pd.get("eval_write_key", "model_evaluation")).strip()
            or "model_evaluation"
        )
        has_eval = any(bool(r.get(eval_write_key)) for r in updated)
        if not ((not eval_regenerate) and has_eval):
            updated = generate_evaluations(
                cfg,
                pd,
                updated,
                write_map_by_model,
                write_key,
                case_key,
                regenerate=eval_regenerate,
            )

        if out_path.is_dir():
            out_path.mkdir(parents=True, exist_ok=True)
            if out_merged:
                out_file = out_path / f"{merged_name}{merged_ext}"
            else:
                out_file = out_path / "patient_doctor_output.jsonl"
        else:
            out_file = out_path
        _save(updated, out_file)
        print(str(out_file.resolve()))
        return

    # Case where data_path is a file
    raw_out = str(pd.get("out", ""))
    is_out_dir = out_path.is_dir() or raw_out.strip().endswith(("/", "\\"))

    if is_out_dir:
        out_path.mkdir(parents=True, exist_ok=True)
        if "out_times" in pd:
            cnt = int(pd.get("out_times") or 1)
            for i in range(1, cnt + 1):
                if out_type == "jsonl":
                    fname = f"{i}.jsonl"
                elif out_type == "json":
                    fname = f"{i}.json"
                else:
                    fname = f"{i}.csv"

                target_file = out_path / fname

                if verbose or not _RICH_AVAILABLE:
                    print(f"[{i}/{cnt}] Processing {fname}")
                else:
                    # If using rich, we might want to print a simple message above the progress bar
                    # or just let process_one_file handle its own progress bar.
                    # Since process_one_file has its own progress bar for items inside,
                    # we can just print a header line.
                    print(f"[{i}/{cnt}] Processing {fname}")

                process_one_file(data_path, target_file)
        else:
            if out_merged:
                out_file = out_path / f"{merged_name}{merged_ext}"
            else:
                out_file = out_path / data_path.name
            process_one_file(data_path, out_file)
    else:
        out_file = out_path
        process_one_file(data_path, out_file)


if __name__ == "__main__":
    main()
