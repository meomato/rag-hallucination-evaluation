import json
import os
import re
import ssl
from hashlib import sha256
from time import perf_counter

import pandas as pd
from dotenv import dotenv_values
from gigachat import GigaChat
from gigachat.exceptions import ForbiddenError
from tqdm.auto import tqdm

from . import judge, metrics


def connect(root):
    env = dotenv_values(root / ".env")
    credentials = env.get("GIGACHAT_CREDENTIALS") or os.getenv("GIGACHAT_CREDENTIALS")
    if not credentials:
        raise ValueError("Добавь GIGACHAT_CREDENTIALS в .env")

    tls = ssl.create_default_context()
    cert = root / ".venv/russian_trusted_root_ca_pem.crt"
    if cert.exists():
        tls.load_verify_locations(cafile=str(cert))

    return GigaChat(
        credentials=credentials,
        scope=env.get("GIGACHAT_SCOPE") or os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        ssl_context=tls,
        timeout=120,
        max_retries=2,
    )


def available_models(client):
    models = [item.id_ for item in client.get_models().data]
    print("Доступные модели:", ", ".join(models))
    try:
        balance = client.get_balance().balance
    except ForbiddenError:
        print("Для этого аккаунта баланс через API недоступен.")
    else:
        for item in balance:
            print(f"{item.usage}: {item.value:g}")
    return models


def app_messages(row, prompt):
    user = f"Context:\n{row.context}\n\nQuestion:\n{row.question}"
    return [{"role": "system", "content": prompt}, {"role": "user", "content": user}]


def request_hash(row, prompt):
    text = json.dumps(app_messages(row, prompt), ensure_ascii=False)
    return sha256(text.encode()).hexdigest()


def read_answers(data, path, prompt):
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame()
    answers = pd.DataFrame(judge.read_records(path))
    if not answers.source_id.is_unique or answers.model.nunique() != 1:
        raise ValueError("В журнале есть повторные ID или разные модели")
    expected = {row.source_id: request_hash(row, prompt) for row in data.itertuples()}
    if not answers.source_id.map(expected).eq(answers.request_hash).all() or not answers.temperature.eq(0).all():
        raise ValueError("Изменились вопросы, промпт или температура. Выбери новый файл.")
    return answers


def get_answers(root, data, path, prompt, model, run=False, pilot_ids=None):
    answers = read_answers(data, path, prompt)
    if not answers.empty and answers.model.iloc[0] != model:
        raise ValueError(f"В {path.name} уже есть ответы модели {answers.model.iloc[0]}")

    target = data if pilot_ids is None else data.set_index("source_id").loc[pilot_ids].reset_index()
    done = set() if answers.empty else set(answers.source_id)
    pending = target[~target.source_id.isin(done)]
    if run and not pending.empty:
        with connect(root) as client:
            models = [item.id_ for item in client.get_models().data]
            if model not in models:
                raise ValueError(f"Выбери app_model из списка {models}")
            _generate(pending, path, prompt, client, model)
        answers = read_answers(data, path, prompt)

    print(f"Получено ответов: {len(answers)} из {len(data)}")
    if not answers.empty:
        print("Модель:", answers.model.iloc[0])
        print("Всего токенов:", answers.total_tokens.sum())
        print("Время запросов, мин:", round(answers.seconds.sum() / 60, 2))
    return answers


def _generate(pending, path, prompt, client, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    for row in tqdm(pending.itertuples(), total=len(pending), desc="GigaChat"):
        start = perf_counter()
        reply = client.chat({
            "model": model, "temperature": 0, "messages": app_messages(row, prompt),
        })
        choice = reply.choices[0]
        text = (choice.message.content or "").strip()
        if not text or choice.finish_reason not in ("stop", "blacklist", "content_filter"):
            raise ValueError(f"Проверь ответ GigaChat для {row.source_id}, статус {choice.finish_reason}")
        judge.append_record(path, {
            "source_id": row.source_id, "response": text,
            "model": model, "model_version": reply.model, "temperature": 0,
            "request_hash": request_hash(row, prompt), "finish_reason": choice.finish_reason,
            "seconds": round(perf_counter() - start, 3),
            "prompt_tokens": reply.usage.prompt_tokens,
            "output_tokens": reply.usage.completion_tokens,
            "total_tokens": reply.usage.total_tokens,
        })


def evaluate(data, answers, path, prompt, run=False):
    if answers.empty:
        return pd.DataFrame()
    rows = data.merge(answers[["source_id", "response"]], on="source_id", validate="1:1")
    rows = rows.rename(columns={"source_id": "id"})
    modes = ("off",)
    calls = pd.DataFrame()
    if path.exists() and path.stat().st_size:
        calls = judge.load_attempts(path, rows, modes, prompt)
    if run and (calls.empty or len(metrics.last_off(calls)) < len(rows)):
        inputs = judge.input_lengths(rows, prompt, judge.load_tokenizer(), modes)
        limits = judge.response_limits(inputs, context_length=4096, reserve_tokens=64)
        calls = judge.run_judge(rows, path, prompt, limits, judge.connect_bionic(), modes, retry_failed=True)
    if calls.empty:
        return pd.DataFrame()
    final = metrics.last_off(calls)[["prediction", "reasoning"]]
    return rows.join(final, on="id").rename(columns={
        "id": "source_id", "prediction": "has_hallucination",
    })


def is_refusal(answer: str) -> bool:
    markers = ["unable to answer", "does not contain", "no information", "not mentioned", "cannot answer", "нет информации", "не указано"]
    return any(m in answer.lower() for m in markers)


OTHER_MARKERS = (
    "do not contain", "do not give", "do not specifically mention", "do not provide",
    "does not provide", "do not specify", "does not specify", "not specified",
    "not provided", "not enough information", "insufficient information", "cannot determine",
    "can't answer", "can't determine", "no specific", "isn't specific", "isn't enough",
    "not available", "not stated", "недостаточно данных", "недостаточно информации",
    "не могу ответить",
)


def is_refusal_extended(answer: str) -> bool:
    text = " ".join(answer.lower().replace("’", "'").split())
    if not is_refusal(answer) and not any(marker in text for marker in OTHER_MARKERS):
        return False

    continuation = r"[.!?]\s+|\b(however|but|instead|although|однако|но)\b"
    return re.search(continuation, text) is None


def summarize_run(judged, answers, data):
    if judged.empty:
        return None
    ready = judged.has_hallucination.notna()
    print(f"Оценено: {ready.sum()} из {len(data)}")
    if not ready.all():
        print("Без оценки:", judged.loc[~ready, "source_id"].tolist())
    if ready.sum() != len(data):
        return None

    rows = judged.set_index("source_id", verify_integrity=True).loc[data.source_id].copy()
    if not rows.has_hallucination.isin([0, 1]).all():
        raise ValueError("Метки Qwen должны быть равны 0 или 1")
    rows["has_hallucination"] = rows.has_hallucination.astype(int)
    rows["words"] = rows.response.str.split().str.len()
    rows["output_tokens"] = answers.set_index("source_id").output_tokens
    rows["is_refusal"] = rows.response.map(is_refusal).astype(int)
    rows["is_refusal_extended"] = rows.response.map(is_refusal_extended).astype(int)
    return rows


def summary(rows):
    return pd.Series({
        "Hallucination Rate, %": 100 * rows.has_hallucination.mean(),
        "Refusal Rate (Starter), %": 100 * rows.is_refusal.mean(),
        "Refusal Rate (Extended), %": 100 * rows.is_refusal_extended.mean(),
        "Длина ответа, медиана слов": rows.words.median(),
        "Длина ответа, медиана токенов": rows.output_tokens.median(),
    }).round(2)


def show_case(rows, key):
    row = rows.loc[key]
    print(f"{key} — {row.question}")
    print(row.context)
    print("\nОтвет GigaChat", row.response, sep="\n")
    print(f"\nQwen ({row.has_hallucination})", row.reasoning, sep="\n")


def save_run(rows, path):
    export = rows[["response", "has_hallucination", "reasoning", "is_refusal"]]
    export.reset_index().to_json(path, orient="records", lines=True, force_ascii=False)
