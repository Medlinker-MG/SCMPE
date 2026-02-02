import os
import json
import time
import requests
import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise RuntimeError(f"Config file does not exist: {path}")
    import yaml

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Handle includes
    if config and "include" in config:
        includes = config.pop("include")
        if isinstance(includes, str):
            includes = [includes]

        for inc_file in includes:
            inc_path = path.parent / inc_file
            if inc_path.exists():
                with inc_path.open("r", encoding="utf-8") as f_inc:
                    inc_config = yaml.safe_load(f_inc)
                    if inc_config:
                        for k, v in inc_config.items():
                            if k not in config:
                                config[k] = v
                            elif isinstance(config[k], dict) and isinstance(v, dict):
                                for sub_k, sub_v in v.items():
                                    if sub_k not in config[k]:
                                        config[k][sub_k] = sub_v

    return config


def get_model_cfg(cfg: Dict[str, Any], name: str) -> Dict[str, Any]:
    models = cfg.get("models", {})
    if name not in models:
        raise RuntimeError(f"Model not declared in config: {name}")
    return models[name]


def build_chat_caller(
    model_cfg: Dict[str, Any], model_name: str, extra_params: Dict[str, Any]
):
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

    def _call(messages, depth: int = 0):
        try:
            payload = {"model": model_name, "messages": messages, "stream": False}
            if extra_params:
                payload.update(extra_params)
            r = requests.post(url, headers=headers, json=payload, timeout=3600)
            j = r.json()

            return j["choices"][0]["message"]["content"]
        except Exception:
            if depth < 5:
                time.sleep(2)
                return _call(messages, depth + 1)
            return None

    return _call


def read_records(data_path: Path) -> List[Dict[str, Any]]:
    if not data_path.exists():
        return []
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
            return data if isinstance(data, list) else [data]
    return []


def _flatten_value(
    prefix: str,
    value: Any,
    out: Dict[str, Any],
    key_sep: str = ".",
    list_sep: str = "|",
    array_object_indexed: bool = True,
) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            new_key = f"{prefix}{key_sep}{k}" if prefix else str(k)
            _flatten_value(new_key, v, out, key_sep, list_sep, array_object_indexed)
        return
    if isinstance(value, list):
        if all(not isinstance(x, (dict, list)) for x in value):
            out[prefix] = list_sep.join(str(x) if x is not None else "" for x in value)
            return
        if array_object_indexed:
            for idx, item in enumerate(value):
                _flatten_value(
                    f"{prefix}{key_sep}{idx}",
                    item,
                    out,
                    key_sep,
                    list_sep,
                    array_object_indexed,
                )
            return
        out[prefix] = json.dumps(value, ensure_ascii=False)
        return
    out[prefix] = value


def flatten_record(
    rec: Dict[str, Any],
    key_sep: str = ".",
    list_sep: str = "|",
    array_object_indexed: bool = True,
) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for k, v in rec.items():
        _flatten_value(str(k), v, flat, key_sep, list_sep, array_object_indexed)
    return flat


def write_output(
    records: List[Dict[str, Any]],
    output_file: Path,
    out_type: str = "jsonl",
    exclude: Optional[List[str]] = None,
    key_sep: str = ".",
    list_sep: str = "|",
    array_object_indexed: bool = True,
) -> None:
    if output_file.parent:
        output_file.parent.mkdir(parents=True, exist_ok=True)
    filtered = [
        {k: v for k, v in r.items() if k not in exclude} if exclude else r
        for r in records
    ]
    if out_type == "jsonl":
        with output_file.open("w", encoding="utf-8") as f:
            for rec in filtered:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return
    if out_type == "json":
        with output_file.open("w", encoding="utf-8") as f:
            f.write(json.dumps(filtered, ensure_ascii=False, indent=2))
        return
    flat_records = [
        flatten_record(r, key_sep, list_sep, array_object_indexed) for r in filtered
    ]
    headers: List[str] = []
    seen = set()
    for fr in flat_records:
        for k in fr.keys():
            if k not in seen:
                seen.add(k)
                headers.append(k)
    with output_file.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for fr in flat_records:
            row = {h: fr.get(h, "") for h in headers}
            writer.writerow(row)


def json_from_text(text: str) -> Any:
    if text is None:
        return None
    s = text.strip()
    s = re.sub(r"^```[a-zA-Z]*", "", s)
    s = re.sub(r"```$", "", s)
    m1 = re.search(r"\{", s)
    m2 = re.search(r"\}[^\}]*$", s)
    if m1 and m2:
        s = s[m1.start() : m2.end()]
    try:
        return json.loads(s)
    except Exception:
        return None


def load_criteria_source(criteria_source_path: Optional[Path]) -> List[Dict[str, Any]]:
    if criteria_source_path and criteria_source_path.exists():
        try:
            with criteria_source_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []
    return []


def criteria_for_record(
    rec: Dict[str, Any], criteria_key: str, cached_criteria_source: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    c = rec.get(criteria_key)
    if isinstance(c, list) and c:
        return c
    return cached_criteria_source


def search_rag(
    question: str,
    api_url: str,
    db_name: str,
    collection_name: str,
    threshold: float,
    limit: int,
) -> List[str]:
    try:
        payload = {
            "db_name": db_name,
            "collection_name": collection_name,
            "search_content": question,
            "threshold": threshold,
            "limit": limit,
        }
        headers = {"Content-Type": "application/json"}
        response = requests.post(api_url, json=payload, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()

        contents = []
        if data.get("code") == 200 and "data" in data:
            for item in data["data"]:
                if "content" in item:
                    contents.append(item["content"])
        return contents
    except Exception as e:
        print(f"RAG search error: {e}")
        return []
