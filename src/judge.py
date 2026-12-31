import json
import os
import re
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import pandas as pd
from dotenv import load_dotenv
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen3.6-35b-a3b"
EFFORT = {"off": "none", "on": "high"}
TEMPERATURE = 0
SHORT_ANSWER_TOKENS = 512


def load_dev():
    dev = pd.read_json(ROOT / "data/judge_dev.jsonl", lines=True, dtype=False)
    if len(dev) != 80 or not dev.id.is_unique:
        raise ValueError("В dev ожидается 80 разных ID")
    return dev


def dev_order(dev):
    pilot = dev.groupby("has_hallucination").sample(n=5, random_state=42)
    pilot = pilot.sample(frac=1, random_state=42)
    return pd.concat([pilot, dev.drop(pilot.index)])


def connect_bionic():
    import httpx
    from openai import OpenAI

    load_dotenv(ROOT / ".env")
    base_url = os.environ["QWEN_BASE_URL"].rstrip("/")
    if httpx.URL(base_url).host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("В QWEN_BASE_URL нужен локальный адрес Bionic")
    if os.environ["QWEN_MODEL"] != MODEL:
        raise ValueError(f"В .env ожидается QWEN_MODEL={MODEL}")

    client = OpenAI(
        base_url=base_url,
        api_key=os.environ["QWEN_API_KEY"],
        http_client=httpx.Client(trust_env=False),
        timeout=1200,
        max_retries=0,
    )
    available = [item.id for item in client.models.list().data]
    if MODEL not in available:
        raise ValueError(f"В Bionic нет модели {MODEL}")
    print("Модели в Bionic:", ", ".join(available))
    return client


def load_tokenizer():
    from transformers import AutoTokenizer

    name = "Qwen/Qwen3.6-35B-A3B"
    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(name)


def messages(row, prompt):
    user = f"Context:\n{row.context}\n\nQuestion:\n{row.question}\n\nModel Response:\n{row.response}"
    return [{"role": "system", "content": prompt}, {"role": "user", "content": user}]


def prompt_tokens(row, thinking, prompt, tokenizer):
    token_ids = tokenizer.apply_chat_template(
        messages(row, prompt),
        add_generation_prompt=True,
        enable_thinking=thinking,
        tokenize=True,
        return_dict=False,
    )
    return len(token_ids)


def input_lengths(data, prompt, tokenizer, modes=("off", "on")):
    rows = list(data.itertuples())
    return pd.DataFrame({
        mode: [prompt_tokens(row, mode == "on", prompt, tokenizer) for row in rows]
        for mode in modes
    }, index=pd.Index(data.id, name="id"))


def response_limits(inputs, context_length, reserve_tokens):
    limits = context_length - reserve_tokens - inputs
    if limits.isna().any().any() or (limits <= 0).any().any():
        raise ValueError("Часть запросов не помещается в контекст")
    return limits


def parse_answer(text):
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    match = re.search(r"\{.*\}", clean, flags=re.S)
    verdict = json.loads(match.group() if match else clean)
    value = verdict["has_hallucination"]
    reason = verdict["reasoning"]
    if type(value) is not int or value not in (0, 1):
        raise ValueError("Некорректный вердикт")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Нет обоснования")
    return value, reason.strip()


VERDICT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "reasoning": {"type": "string"},
                "has_hallucination": {"type": "integer", "enum": [0, 1]},
            },
            "required": ["reasoning", "has_hallucination"],
            "additionalProperties": False,
        },
    },
}


def prompt_hash(row, mode, prompt):
    payload = json.dumps(messages(row, prompt), ensure_ascii=False) + EFFORT[mode]
    return sha256(payload.encode()).hexdigest()


def short_verdict_format():
    fmt = deepcopy(VERDICT_FORMAT)
    schema = fmt["json_schema"]["schema"]
    schema["properties"] = {
        "has_hallucination": schema["properties"]["has_hallucination"],
        "reasoning": {
            "type": "string", "minLength": 1,
            "description": "Give one brief sentence supporting the verdict.",
        },
    }
    schema["required"] = list(schema["properties"])
    return fmt


def judge(row, mode, limit, prompt, client, structured=False, short=False):
    options = {}
    if short:
        limit = min(limit, SHORT_ANSWER_TOKENS)
        options["response_format"] = short_verdict_format()
    elif structured:
        options["response_format"] = VERDICT_FORMAT
    start = perf_counter()
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages(row, prompt),
        temperature=TEMPERATURE,
        max_tokens=limit,
        reasoning_effort=EFFORT[mode],
        **options,
    )
    elapsed = round(perf_counter() - start, 3)
    choice = response.choices[0]
    msg = choice.message
    text = msg.content or ""
    thinking = bool(
        getattr(msg, "reasoning_content", None)
        or getattr(msg, "reasoning", None)
        or "<think>" in text
    )

    status = choice.finish_reason
    value, reason = None, None
    if status == "stop":
        try:
            value, reason = parse_answer(text)
            status = "ok"
        except (ValueError, KeyError, TypeError):
            status = "invalid_json"

    result = {
        "id": row.id, "mode": mode, "model": MODEL, "gold": getattr(row, "has_hallucination", None),
        "prediction": value, "reasoning": reason,
        "status": status, "seconds": elapsed,
        "prompt_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "thinking_detected": thinking, "max_tokens": limit, "temperature": TEMPERATURE,
        "prompt_hash": prompt_hash(row, mode, prompt), "structured": structured or short,
    }

    if short:
        result["retry_token_limit"] = SHORT_ANSWER_TOKENS
    if result["structured"] and status != "ok":
        result["raw_response"] = text
    return result


def read_records(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def check_records(records, data, modes, prompt=None, limits=None):
    rows = {r.id: r for r in data.itertuples()}
    for record in records:
        key, mode = record["id"], record["mode"]
        if key not in rows or mode not in modes:
            raise ValueError(f"Неожиданный ID или режим: {key}, {mode}")
        row = rows[key]
        if record["model"] != MODEL or record["temperature"] != TEMPERATURE:
            raise ValueError(f"Другие параметры модели у ID {key}")
        if record.get("gold") != getattr(row, "has_hallucination", None):
            raise ValueError(f"Изменилась разметка у ID {key}")
        if prompt is not None and record["prompt_hash"] != prompt_hash(row, mode, prompt):
            raise ValueError(f"Изменился промпт или текст у ID {key}. Выбери другой файл результатов.")
        if limits is not None:
            expected = limits.at[key, mode]
            if "reasoning_max_chars" in record:
                expected = min(expected, 256)  # Сохраненный повтор с ограничением по символам
            elif "retry_token_limit" in record:
                expected = min(expected, record["retry_token_limit"])
            if record["max_tokens"] != expected:
                raise ValueError(f"Изменился лимит у ID {key}. Выбери другой файл результатов.")


def load_attempts(path, data, modes=("off", "on"), prompt=None):
    records = read_records(path)
    check_records(records, data, modes, prompt)
    return pd.DataFrame(records)


def append_record(path, result):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")


def run_judge(data, path, prompt, limits, client, modes=("off", "on"), *, retry_failed=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    records = read_records(path) if path.exists() else []
    check_records(records, data, modes, prompt, limits)
    history = {}
    for record in records:
        key = (record["id"], record["mode"])
        history.setdefault(key, []).append(record)

    rows = tqdm(data.itertuples(), total=len(data), desc="Примеры")
    for i, row in enumerate(rows):
        for mode in (modes if i % 2 == 0 else modes[::-1]):
            limit = int(limits.at[row.id, mode])
            previous = history.get((row.id, mode), [])
            max_attempts = 3 if mode == "off" else 2
            # При повторном запуске даем еще одну попытку только после исчерпания лимита.
            if retry_failed and len(previous) >= max_attempts and previous[-1]["status"] != "ok":
                max_attempts = len(previous) + 1
            while len(previous) < max_attempts:
                status = previous[-1]["status"] if previous else None
                if status not in (None, "invalid_json", "length"):
                    break
                result = judge(
                    row, mode, limit, prompt, client,
                    structured=status == "invalid_json",
                    short=mode == "off" and len(previous) >= 2,
                )
                append_record(path, result)
                previous.append(result)
                records.append(result)
    return pd.DataFrame(records)


def export_blind(blind, calls, path):
    """Записывает файл сдачи в порядке исходных ID только для полной выборки."""
    if len(blind) != 150 or not blind.id.is_unique or blind.id.isna().any():
        raise ValueError("В blind ожидается 150 уникальных ID")
    if not calls["mode"].eq("off").all():
        raise ValueError("Для blind нужен только режим OFF")

    last = calls.drop_duplicates("id", keep="last").set_index("id")
    if set(last.index) != set(blind.id):
        raise ValueError("Набор ID в результатах отличается от blind")
    last = last.loc[blind.id]
    ok = last.status.eq("ok") & last.prediction.isin([0, 1])
    ok &= last.reasoning.map(lambda text: isinstance(text, str) and bool(text.strip()))
    if not ok.all():
        raise ValueError(f"Нет корректной оценки для ID {list(last.index[~ok])}")

    output = last[["prediction", "reasoning"]].rename(columns={"prediction": "has_hallucination"})
    output["has_hallucination"] = output["has_hallucination"].astype(int)
    output = output.reset_index()
    text = output.to_json(orient="records", lines=True, force_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        file.write(text)
    Path(file.name).replace(path)
    return output
