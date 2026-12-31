import pandas as pd
from sklearn.metrics import (
    cohen_kappa_score, confusion_matrix, f1_score, precision_score, recall_score
)


def valid_verdicts(final):
    return final[final.status.eq("ok") & final.prediction.isin([0, 1])]


def last_off(attempts):
    calls = attempts[attempts["mode"] == "off"]
    return valid_verdicts(calls.drop_duplicates("id", keep="last")).set_index("id")


def scores(y, pred):
    y = y.astype(int)
    pred = pred.astype(int)
    return {
        "Примеров": len(y),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "Cohen's Kappa": cohen_kappa_score(y, pred),
    }


def summarize(mode, attempts, matched, pilot_ids, n_dev):
    keys = ["id", "mode"]
    first = attempts.drop_duplicates(keys, keep="first")
    valid = valid_verdicts(attempts.drop_duplicates(keys, keep="last"))
    calls = attempts[attempts["mode"] == mode]
    sample = first[(first["mode"] == mode) & first.id.isin(pilot_ids)]
    verdicts = valid[valid["mode"] == mode]
    correct = int(verdicts.prediction.eq(verdicts.gold).sum())
    seconds = calls.seconds.sum()
    tokens_in = calls.prompt_tokens.sum()
    tokens_out = calls.output_tokens.sum()
    gold = matched["Разметка"]
    _, fp, fn, _ = confusion_matrix(gold, matched[mode], labels=[0, 1]).ravel()

    groups = {
        "Пилот": {
            "Верных из 10": sample.prediction.eq(sample.gold).sum(),
            "Без метки": sample.status.ne("ok").sum(),
        },
        "Dev": {
            "Верных": correct,
            "Ошибок": len(verdicts) - correct,
            "Без метки": n_dev - len(verdicts),
            "Ответов с меткой, %": 100 * len(verdicts) / n_dev,
        },
    }

    if len(matched) < n_dev:
        groups["Все вердикты"] = scores(verdicts.gold, verdicts.prediction)

    section = "Общие ID" if len(matched) < n_dev else "Качество"
    groups[section] = {
        **scores(gold, matched[mode]),
        "Ложные срабатывания": fp,
        "Пропущенные галлюцинации": fn,
    }
    groups["Запросы"] = {
        "Всего": len(calls),
        "Повторы": len(calls) - n_dev,
        "Обрывы по лимиту": calls.status.eq("length").sum(),
        "Ошибки формата": calls.status.eq("invalid_json").sum(),
        "Общее время, мин": seconds / 60,
        "Медиана времени, с": calls.seconds.median(),
    }
    groups["Токены"] = {
        "Вход": tokens_in,
        "Выход": tokens_out,
        "Всего": tokens_in + tokens_out,
    }
    groups["На верную оценку"] = {
        "Секунд": seconds / correct if correct else None,
        "Токенов": (tokens_in + tokens_out) / correct if correct else None,
    }
    return pd.concat({name: pd.Series(values) for name, values in groups.items()})


def run_metrics(gold, pred, history):
    _, fp, fn, _ = confusion_matrix(gold, pred, labels=[0, 1]).ravel()
    return {
        **scores(gold, pred),
        "FP": fp, "FN": fn,
        "Верных": pred.eq(gold).sum(),
        "Повторы": len(history) - len(gold),
        "Время, мин": history.seconds.sum() / 60,
        "Входные токены": history.prompt_tokens.sum(),
        "Выходные токены": history.output_tokens.sum(),
        "Всего токенов": (history.prompt_tokens + history.output_tokens).sum(),
    }


def format_row(row):
    section, metric = row.name if isinstance(row.name, tuple) else ("", row.name)
    if metric in {"Precision", "Recall", "F1", "Cohen's Kappa"}:
        digits = 4
    elif section == "На верную оценку" or metric.endswith((", мин", ", с", ", %")):
        digits = 2
    else:
        digits = 0
    return row.map(lambda x: f"{x:,.{digits}f}".replace(",", " ").replace(".", ",") if pd.notna(x) else "—")
