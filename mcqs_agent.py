#!/usr/bin/env python3
import argparse
import asyncio
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Callable

import aiofiles
import aiohttp
from jinja2 import Template
from sklearn.metrics import accuracy_score, f1_score
from rouge_score import rouge_scorer
from tabulate import tabulate
import numpy as np

try:
    from rich.progress import (
        Progress,
        BarColumn,
        TimeRemainingColumn,
        SpinnerColumn,
        TextColumn,
    )

    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise RuntimeError(f"Config file does not exist: {path}")
    with path.open("r", encoding="utf-8") as f:
        import yaml

        cfg = yaml.safe_load(f) or {}

    if "include" in cfg:
        include_val = cfg.pop("include")
        includes = [include_val] if isinstance(include_val, str) else include_val

        base_cfg = {}
        for inc in includes:
            inc_path = path.parent / inc
            if inc_path.exists():
                with inc_path.open("r", encoding="utf-8") as f:
                    inc_data = yaml.safe_load(f) or {}
                    base_cfg.update(inc_data)
            else:
                print(f"Warning: Included config not found: {inc_path}")

        base_cfg.update(cfg)
        return base_cfg

    return cfg


def get_model_cfg(cfg: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    models = cfg.get("models", {})
    if model_name not in models:
        raise RuntimeError(f"Model not declared in config: {model_name}")
    return models[model_name]


def read_records(data_path: Optional[Path]) -> List[Dict[str, Any]]:
    if not data_path:
        return [
            {
                "doc_id": "1",
                "chunk_id": "1",
                "chunk_text": "Sample text",
            }
        ]
    suffix = data_path.suffix.lower()
    if suffix == ".jsonl":
        out: List[Dict[str, Any]] = []
        with data_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                out.append(json.loads(line))
        return out
    if suffix == ".json":
        with data_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            return [data]
    if suffix == ".csv":
        out: List[Dict[str, Any]] = []
        with data_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                out.append(row)
        return out
    with data_path.open("r", encoding="utf-8") as f:
        text = f.read()
    return [{"text": text}]


def build_prompt(
    tpl: Template, record: Dict[str, Any], keys: Optional[List[str]]
) -> str:
    ctx = {k: record.get(k) for k in keys} if keys else record
    return tpl.render(**ctx, record=record)


async def call_model(
    session: aiohttp.ClientSession,
    model_cfg: Dict[str, Any],
    model_name: str,
    prompt: str,
    extra_params: Optional[Dict[str, Any]] = None,
) -> str:
    base_url = model_cfg.get("base_url", "").rstrip("/")
    path = model_cfg.get("path", "/v1/chat/completions")
    url = f"{base_url}{path}"
    api_key = model_cfg.get("api_key")
    api_key_env = model_cfg.get("api_key_env")
    if not api_key and api_key_env:
        api_key = os.getenv(api_key_env, "")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }

    if extra_params:
        payload.update(extra_params)

    max_retries = 5
    for attempt in range(max_retries):
        try:
            # Set explicit timeout for each request
            # Connect: 10s, Total: 180s (3 min)
            req_timeout = aiohttp.ClientTimeout(
                total=180, connect=10, sock_connect=10, sock_read=180
            )

            async with session.post(
                url, json=payload, headers=headers, timeout=req_timeout
            ) as resp:
                if resp.status != 200:
                    if resp.status >= 500:  # Server error, retry
                        if attempt < max_retries - 1:
                            await asyncio.sleep(2 * (attempt + 1))
                            continue
                    return f"HTTP {resp.status}"

                data = await resp.json()

                try:
                    return data["choices"][0]["message"]["content"].strip()
                except Exception:
                    return json.dumps(data, ensure_ascii=False)

        except (asyncio.TimeoutError, aiohttp.ClientError, asyncio.CancelledError) as e:
            if attempt < max_retries - 1:
                await asyncio.sleep(2 * (attempt + 1))
                continue
            return f"Error: {str(e)}"
        except Exception as e:
            return f"Error: {str(e)}"

    return "Error: Max retries exceeded"


def extract_json_text(s: str) -> Optional[str]:
    t = s.strip()
    if t.startswith("```"):
        t = t[3:]
        t = t.lstrip("json").lstrip("JSON").lstrip().replace("\r", "")
        if "```" in t:
            t = t.split("```", 1)[0]
    start_obj = t.find("{")
    start_arr = t.find("[")
    candidates: List[int] = [i for i in [start_obj, start_arr] if i != -1]
    if not candidates:
        return None
    start = min(candidates)
    end_obj = t.rfind("}")
    end_arr = t.rfind("]")
    ends: List[int] = [i for i in [end_obj, end_arr] if i != -1]
    if not ends:
        return None
    end = max(ends) + 1
    return t[start:end]


def to_json_value(s: str) -> Union[Dict[str, Any], List[Any], Any]:
    j = None
    try:
        j = json.loads(s)
        return j
    except Exception:
        pass
    t = extract_json_text(s)
    if t is not None:
        try:
            return json.loads(t)
        except Exception:
            pass
    return {"_parse_error": True, "_raw": s}


def parse_write_mappings(s: str) -> Optional[List[List[List[str]]]]:
    if ":" not in s:
        return None
    items = [x.strip() for x in s.split(",") if x.strip()]
    out: List[List[List[str]]] = []
    for it in items:
        if ":" not in it:
            continue
        dest, src = it.split(":", 1)
        if ':""' in src:
            src = src.split(':""', 1)[0].strip()
        if ":+valid" in src:
            src = src.split(":+valid", 1)[0].strip()
        dest_parts = [p.strip() for p in dest.split(".") if p.strip()]
        src_parts = [p.strip() for p in src.split(".") if p.strip()]
        if dest_parts and src_parts:
            out.append([dest_parts, src_parts])
    return out if out else None


async def process_record(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    tpl: Optional[Template],
    tpl_text: Optional[str],
    tpl_func: Optional[Callable[[str, Dict[str, Any]], str]],
    record: Dict[str, Any],
    keys: Optional[List[str]],
    model_cfg: Dict[str, Any],
    model_name: str,
    write_key: str,
    write_mappings: Optional[List[List[List[str]]]],
    validation_rules: Optional[List[List[Any]]],
    write_type: Optional[str],
    dry_run: bool,
    extra_params: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    async with semaphore:
        if tpl_func and tpl_text is not None:
            prompt = tpl_func(tpl_text, record)
        else:
            prompt = build_prompt(tpl if tpl else Template(""), record, keys)
        if not str(prompt).strip():
            return None
        if dry_run:
            if write_mappings and len(write_mappings) > 0:
                dest = write_mappings[0][0]

                def _set_path(
                    obj: Dict[str, Any], parts: List[str], value: Any
                ) -> None:
                    cur = obj
                    for i, p in enumerate(parts):
                        if i == len(parts) - 1:
                            cur[p] = value
                        else:
                            if p not in cur or not isinstance(cur[p], dict):
                                cur[p] = {}
                            cur = cur[p]

                _set_path(record, dest, f"DRY_RUN: {prompt[:200]}")
            else:
                record[write_key] = f"DRY_RUN: {prompt[:200]}"
            return record
        max_retries = 0
        if validation_rules:
            max_retries = (
                max([int(v[2]) for v in validation_rules]) if validation_rules else 0
            )
        attempts = 0
        resp = None

        def _is_empty(x: Any) -> bool:
            if x is None:
                return True
            if isinstance(x, str):
                return x.strip() == ""
            if isinstance(x, list):
                if len(x) == 0:
                    return True
                for item in x:
                    if _is_empty(item):
                        return True
                return False
            if isinstance(x, dict):
                if len(x) == 0:
                    return True
                for _, val in x.items():
                    if _is_empty(val):
                        return True
                return False
            return False

        while True:
            answer = await call_model(
                session, model_cfg, model_name, prompt, extra_params
            )
            if write_mappings:
                resp = to_json_value(answer)
                if validation_rules:
                    all_valid = True

                    def _get_path(obj: Any, parts: List[str]) -> Any:
                        cur = obj
                        for p in parts:
                            if isinstance(cur, dict) and p in cur:
                                cur = cur.get(p)
                            else:
                                return None
                        return cur

                    for _, src_parts, _ in validation_rules:
                        val = _get_path(resp, src_parts)
                        if _is_empty(val):
                            all_valid = False
                            break
                    if all_valid:
                        break
                else:
                    break
            else:
                break
            if attempts >= max_retries:
                return None
            attempts += 1
        if write_mappings:

            def _get_path(obj: Any, parts: List[str]) -> Any:
                cur = obj
                for p in parts:
                    if isinstance(cur, dict) and p in cur:
                        cur = cur.get(p)
                    else:
                        return None
                return cur

            def _set_path(obj: Dict[str, Any], parts: List[str], value: Any) -> None:
                cur = obj
                for i, p in enumerate(parts):
                    if i == len(parts) - 1:
                        cur[p] = value
                    else:
                        if p not in cur or not isinstance(cur[p], dict):
                            cur[p] = {}
                        cur = cur[p]

            guarded_dests: List[List[str]] = []
            if validation_rules:
                guarded_dests = [vr[0] for vr in validation_rules]
            for dest_parts, src_parts in write_mappings:
                val = _get_path(resp, src_parts)
                if guarded_dests and any(dest_parts == gd for gd in guarded_dests):
                    if _is_empty(val):
                        return None
                _set_path(record, dest_parts, val)
        else:
            if write_type == "json":
                record[write_key] = to_json_value(answer)
            else:
                record[write_key] = answer
        return record


def calculate_metrics(
    records: List[Dict[str, Any]], metrics_cfg: List[Dict[str, str]], title: str
) -> List[Any]:
    if not records:
        return []

    results = {}

    # Extract keys from metrics_cfg
    # format: {metric_name: "target_key:pred_key"}

    for m in metrics_cfg:
        for metric_name, mapping in m.items():
            if ":" not in mapping:
                continue
            target_key, pred_key = mapping.split(":", 1)

            targets = []
            preds = []

            for r in records:
                t = r.get(target_key, "")
                p = r.get(pred_key, "")
                if t is None:
                    t = ""
                if p is None:
                    p = ""
                targets.append(str(t).lower().strip())
                preds.append(str(p).lower().strip())

            if metric_name == "accuracy":
                score = accuracy_score(targets, preds)
                results["Accuracy"] = score
            elif metric_name == "macro_f1":
                score = f1_score(targets, preds, average="macro", zero_division=0)
                results["macroF1"] = score
            elif metric_name == "rouge-l":
                scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
                scores = [
                    scorer.score(t, p)["rougeL"].fmeasure
                    for t, p in zip(targets, preds)
                ]
                results["ROUGE-L"] = np.mean(scores) if scores else 0.0

    # Return as list for tabulate
    row = [title]
    row.append(f"{results.get('Accuracy', 0):.4f}")
    row.append(f"{results.get('macroF1', 0):.4f}")
    row.append(f"{results.get('ROUGE-L', 0):.4f}")
    return row


async def main():
    parser = argparse.ArgumentParser(
        description="Template rendering and model calling script"
    )
    parser.add_argument("--config", type=Path, required=False, default="./config.yaml")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output file and temporary files",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Only evaluate metrics from existing output file without running inference",
    )
    parser.add_argument("--wak", action="store_true", help="Use WAK configuration")
    parser.add_argument("--model", type=str, help="Override model name")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.wak:
        wak_cfg = cfg.get("run_wak", {})
        if wak_cfg:
            cfg.setdefault("run", {}).update(wak_cfg)
            print("Loaded run_wak config")

    run_cfg = cfg.get("run", {})

    if args.model:
        run_cfg["model"] = args.model
        # Auto-update output paths
        for key in ["out", "metrics_out", "metrics_detail_out"]:
            val = run_cfg.get(key)
            if not val:
                continue

            p = Path(val)
            raw_val = str(val)
            is_dir = p.is_dir() or raw_val.strip().endswith(("/", "\\"))

            if is_dir:
                name = p.name
                if not name.endswith(f"_{args.model}"):
                    new_name = f"{name}_{args.model}"
                    new_path = p.parent / new_name
                    sep = "/" if "/" in raw_val else os.sep
                    run_cfg[key] = str(new_path) + (
                        sep if raw_val.endswith(sep) else ""
                    )
            else:
                stem = p.stem
                suffix = p.suffix
                if not stem.endswith(f"_{args.model}"):
                    new_name = f"{stem}_{args.model}{suffix}"
                    run_cfg[key] = str(p.with_name(new_name))

        print(f"Model overridden to {args.model}, output paths updated.")

    model_name = run_cfg.get("model")
    if not model_name:
        raise RuntimeError("run.model not specified in config")
    model_cfg = get_model_cfg(cfg, model_name)

    # Handle multiple datasets
    datasets = run_cfg.get("datasets", [])
    # Backward compatibility
    if not datasets:
        t_path = run_cfg.get("template")
        d_path = run_cfg.get("data")
        if t_path and d_path:
            datasets.append({"template": t_path, "data": d_path, "lang": "unknown"})

    write_key_raw = run_cfg.get("write_key", "answer")
    write_type = run_cfg.get("write_type")
    out_path = Path(run_cfg.get("out", "output.jsonl"))
    out_type = str(run_cfg.get("out_type", "jsonl")).lower()

    max_workers = int(run_cfg.get("max_workers", 8))
    dry_run = bool(run_cfg.get("dry_run", False))
    params = run_cfg.get("params") or {}
    keys_raw = run_cfg.get("keys")
    tpl_func_name = run_cfg.get("template_func")
    exclude_raw = run_cfg.get("out_exclude_key")

    if isinstance(keys_raw, str):
        keys = [k.strip() for k in keys_raw.split(",") if k.strip()]
    else:
        keys = list(keys_raw) if keys_raw else None

    if isinstance(exclude_raw, str):
        exclude = [k.strip() for k in exclude_raw.split(",") if k.strip()]
    elif isinstance(exclude_raw, (list, tuple)):
        exclude = [str(k) for k in exclude_raw]
    else:
        exclude = []

    # Check output directory mode
    raw_out = str(run_cfg.get("out", ""))
    is_out_dir = out_path.is_dir() or raw_out.strip().endswith(("/", "\\"))
    out_times = int(run_cfg.get("out_times") or 1) if "out_times" in run_cfg else None

    # Parse write mappings
    write_mappings = None
    write_key = "answer"
    skip_empty_keys: List[str] = []
    validation_rules: List[List[Any]] = []

    if isinstance(write_key_raw, str):
        m = parse_write_mappings(write_key_raw)
        if m:
            write_mappings = m
            write_key = "answer"
        else:
            write_key = write_key_raw

        # Validation rules parsing (same as original)
        items = [x.strip() for x in write_key_raw.split(",") if x.strip()]
        for it in items:
            if ":" not in it:
                continue
            dest, src = it.split(":", 1)
            if '":""' in src or ':""' in src:
                dest_key = dest.strip().split(".")[-1]
                if dest_key:
                    skip_empty_keys.append(dest_key)
            if ":+valid" in src:
                left, right = src.split(":+valid", 1)
                n = 3
                if right.startswith("_"):
                    try:
                        n = int(right[1:].strip())
                    except:
                        n = 3
                dest_parts = [p.strip() for p in dest.split(".") if p.strip()]
                src_parts = [p.strip() for p in left.split(".") if p.strip()]
                if dest_parts and src_parts:
                    validation_rules.append([dest_parts, src_parts, n])

    # Resume Logic: Load existing results

    async def process_and_save_one_output(target_out_path: Path):
        existing_lookup: Dict[str, Dict[str, Any]] = {}
        tmp_out_path = target_out_path.with_name(target_out_path.name + ".tmp.jsonl")

        if args.resume:
            existing_records = []
            # Only load temporary file for resume, as main output file is only written on successful completion
            if tmp_out_path.exists():
                print(f"Resuming: Loading temporary output from {tmp_out_path}")
                try:
                    with tmp_out_path.open("r", encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                try:
                                    existing_records.append(json.loads(line))
                                except:
                                    pass
                except Exception as e:
                    print(f"Warning: Failed to load temporary output file: {e}")

            # Build lookup table
            # Key: (lang, id) or (lang, question) or (lang, hash(str(record)))
            for r in existing_records:
                lang_key = r.get("_lang", "unknown")
                unique_id = r.get("id") or r.get("question") or r.get("text")
                if unique_id:
                    existing_lookup[f"{lang_key}|{str(unique_id).strip()}"] = r

        semaphore = asyncio.Semaphore(max_workers)
        all_results = []
        file_lock = asyncio.Lock()

        # If --eval is set, skip inference and just load the output file
        if args.eval:
            if not target_out_path.exists():
                # If directory mode, we might want to skip missing files or error out?
                # If we are looping, we probably want to skip or just warn.
                print(f"Cannot evaluate: Output file not found: {target_out_path}")
                return []
            print(f"Evaluation mode: Loading results from {target_out_path}")

            if out_type == "jsonl":
                with target_out_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            try:
                                all_results.append(json.loads(line))
                            except:
                                pass
            elif out_type == "json":
                with target_out_path.open("r", encoding="utf-8") as f:
                    all_results = json.load(f)
        else:
            async with aiohttp.ClientSession() as session:
                for ds in datasets:
                    d_path = Path(ds["data"])
                    t_path = Path(ds["template"])
                    lang = ds.get("lang", "unknown")

                    if not d_path.exists():
                        print(f"Warning: Data file not found: {d_path}")
                        continue

                    with t_path.open("r", encoding="utf-8") as f:
                        tpl_text = f.read()
                    tpl = Template(tpl_text)

                    recs = read_records(d_path)

                    # Normalize keys for Chinese data if needed
                    if lang == "zh":
                        for r in recs:
                            if "标准答案" in r:
                                r["correct_answer"] = r["标准答案"]
                            if "解析" in r:
                                r["exp"] = r["解析"]
                            if "问题" in r:
                                r["question"] = r["问题"]

                    # Filter already processed records
                    to_process = []
                    ds_existing = []

                    for r in recs:
                        unique_id = r.get("id") or r.get("question") or r.get("text")
                        lookup_key = (
                            f"{lang}|{str(unique_id).strip()}" if unique_id else None
                        )

                        if lookup_key and lookup_key in existing_lookup:
                            ds_existing.append(existing_lookup[lookup_key])
                        else:
                            to_process.append(r)

                    if ds_existing:
                        print(
                            f"Skipping {len(ds_existing)} records for {d_path.name} ({lang})"
                        )

                    # Wrapper to save incrementally
                    async def _process_and_save(record):
                        res = await process_record(
                            session,
                            semaphore,
                            tpl,
                            tpl_text,
                            None,
                            record,
                            keys,
                            model_cfg,
                            model_name,
                            write_key,
                            write_mappings,
                            validation_rules,
                            write_type,
                            dry_run,
                            params,
                        )
                        if res:
                            res["_lang"] = lang
                            async with file_lock:
                                async with aiofiles.open(
                                    tmp_out_path, "a", encoding="utf-8"
                                ) as f:
                                    await f.write(
                                        json.dumps(res, ensure_ascii=False) + "\n"
                                    )
                        return res

                    tasks = []
                    if _RICH_AVAILABLE:
                        with Progress(
                            SpinnerColumn(),
                            TextColumn("{task.description}"),
                            BarColumn(),
                            TextColumn("{task.completed}/{task.total}"),
                            TimeRemainingColumn(),
                        ) as progress:
                            p_task = progress.add_task(
                                f"Processing {d_path.name} ({lang})",
                                total=len(to_process),
                            )

                            async def _wrap_process(r):
                                res = await _process_and_save(r)
                                progress.advance(p_task, 1)
                                return res

                            if to_process:
                                tasks = [_wrap_process(r) for r in to_process]
                                ds_new_results = await asyncio.gather(*tasks)
                            else:
                                ds_new_results = []
                    else:
                        if to_process:
                            tasks = [_process_and_save(r) for r in to_process]
                            ds_new_results = await asyncio.gather(*tasks)
                        else:
                            ds_new_results = []

                    ds_new_results = [r for r in ds_new_results if r is not None]

                    # Combine existing and new
                    ds_results = ds_existing + ds_new_results

                    # Ensure _lang is set (already set in _process_and_save but good for safety)
                    for r in ds_results:
                        r["_lang"] = lang

                    all_results.extend(ds_results)

            # Remove temporary file if successful
            if tmp_out_path.exists() and not dry_run:
                try:
                    tmp_out_path.unlink()
                except:
                    pass

            # Output writing logic
            if skip_empty_keys:

                def _should_keep(rec: Dict[str, Any]) -> bool:
                    for k in skip_empty_keys:
                        v = rec.get(k)
                        if v is None:
                            return False
                        if isinstance(v, str) and v.strip() == "":
                            return False
                    return True

                all_results = [r for r in all_results if _should_keep(r)]

            filtered = [
                {k: v for k, v in r.items() if k not in exclude} if exclude else r
                for r in all_results
            ]

            if target_out_path.parent:
                target_out_path.parent.mkdir(parents=True, exist_ok=True)

            if out_type == "jsonl":
                async with aiofiles.open(target_out_path, "w", encoding="utf-8") as f:
                    for rec in filtered:
                        await f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            elif out_type == "json":
                async with aiofiles.open(target_out_path, "w", encoding="utf-8") as f:
                    await f.write(json.dumps(filtered, ensure_ascii=False, indent=2))

            print(f"Output saved to: {target_out_path.resolve()}")

        # Metrics Calculation
        metrics_cfg = run_cfg.get("metrics")
        if metrics_cfg and all_results:
            print(f"\nCalculating Metrics for {target_out_path.name}...")
            table_headers = ["Dataset", "Accuracy", "macroF1", "ROUGE-L"]
            table_data = []

            # Total
            table_data.append(calculate_metrics(all_results, metrics_cfg, "Total"))

            # By Language
            langs = set(r.get("_lang") for r in all_results if r.get("_lang"))
            for lang in sorted(langs):
                lang_recs = [r for r in all_results if r.get("_lang") == lang]
                table_data.append(
                    calculate_metrics(lang_recs, metrics_cfg, f"Lang: {lang}")
                )

            print(tabulate(table_data, headers=table_headers, tablefmt="grid"))

            metrics_out = Path(run_cfg.get("metrics_out", "metrics.json"))
            # Adjust metrics output path if in loop mode
            if is_out_dir:
                # If output is directory, save metrics inside it or alongside?
                # If out_times is used, we have 1.json, 2.json.
                # Metrics should probably be 1_metrics.json, 2_metrics.json inside the dir?
                # Or just use the configured metrics_out if it's a file?
                # If user configured metrics_out as a file, and we run multiple times, we overwrite it?
                # Let's try to infer a metrics path based on target_out_path
                metrics_out = target_out_path.with_name(
                    target_out_path.stem + "_metrics.json"
                )

            metrics_dict = {}
            for row in table_data:
                metrics_dict[row[0]] = {
                    "Accuracy": row[1],
                    "macroF1": row[2],
                    "ROUGE-L": row[3],
                }

            with metrics_out.open("w", encoding="utf-8") as f:
                json.dump(metrics_dict, f, ensure_ascii=False, indent=2)
            print(f"Metrics saved to: {metrics_out.resolve()}")

            # Metrics Detail
            metrics_detail_out_path = run_cfg.get("metrics_detail_out")
            if metrics_detail_out_path:
                metrics_detail_out = Path(metrics_detail_out_path)
                if is_out_dir:
                    metrics_detail_out = target_out_path.with_name(
                        target_out_path.stem + "_metrics_detail.json"
                    )

                detailed_results = []
                scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

                for r in all_results:
                    # Base info
                    item = {
                        k: r.get(k)
                        for k in [
                            "id",
                            "_lang",
                            "question",
                            "correct_answer",
                            "pred_answer",
                            "exp",
                            "pred_explanation",
                        ]
                        if k in r
                    }
                    item["metrics"] = {}

                    for m in metrics_cfg:
                        for metric_name, mapping in m.items():
                            if ":" not in mapping:
                                continue
                            target_key, pred_key = mapping.split(":", 1)

                            t = str(r.get(target_key, "") or "").lower().strip()
                            p = str(r.get(pred_key, "") or "").lower().strip()

                            if metric_name == "accuracy":
                                item["metrics"]["Accuracy"] = 1 if t == p else 0
                            elif metric_name == "rouge-l":
                                try:
                                    score = scorer.score(t, p)["rougeL"].fmeasure
                                except:
                                    score = 0.0
                                item["metrics"]["ROUGE-L"] = score

                    detailed_results.append(item)

                with metrics_detail_out.open("w", encoding="utf-8") as f:
                    json.dump(detailed_results, f, ensure_ascii=False, indent=2)
                print(f"Metrics detail saved to: {metrics_detail_out.resolve()}")

        return all_results

    if is_out_dir:
        out_path.mkdir(parents=True, exist_ok=True)
        if out_times:
            for i in range(1, out_times + 1):
                if out_type == "jsonl":
                    fname = f"{i}.jsonl"
                elif out_type == "json":
                    fname = f"{i}.json"
                else:
                    fname = f"{i}.csv"
                target = out_path / fname
                print(f"[{i}/{out_times}] Processing {target.name}")
                await process_and_save_one_output(target)
        else:
            target = out_path / "output.json"
            await process_and_save_one_output(target)
    else:
        await process_and_save_one_output(out_path)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted")
