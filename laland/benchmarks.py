"""Adapters for local JSONL exports. These use explicit research scoring rules."""

import re


def boxed(text):
    marker = r"\boxed{"
    if marker not in text:
        return text.strip()
    body = text.rsplit(marker, 1)[1]
    depth = 1
    for i, char in enumerate(body):
        depth += (char == "{") - (char == "}")
        if not depth:
            return body[:i].strip()
    return text.strip()


def adapt(row):
    suite = row["suite"].lower().replace("-", "")
    if "prompt" in row:
        return row
    case = {"suite": row["suite"]}
    if suite == "hellaswag":
        case.update(
            prompt=row["ctx"], choices=[" " + x for x in row["endings"]], answer=int(row["label"])
        )
    elif suite.startswith("arc"):
        ch = row["choices"]
        case.update(
            prompt=row["question"] + "\nAnswer:",
            choices=[" " + x for x in ch["text"]],
            answer=ch["label"].index(row["answerKey"]),
        )
    elif suite in ("mmlu", "ceval"):
        choices = row["choices"] if suite == "mmlu" else [row[key] for key in "ABCD"]
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(choices)]
        options = "\n".join(f"{k}. {v}" for k, v in zip(labels, choices))
        prompt = (
            row["question"] + "\n" + options + ("\n答案：" if suite == "ceval" else "\nAnswer:")
        )
        label = str(row["answer"])
        case.update(
            prompt=prompt,
            choices=list(labels),
            answer=labels.index(label) if label in labels else int(label),
        )
    elif suite in ("gsm8k", "cmath", "math"):
        problem = row["problem"] if suite == "math" else row["question"]
        answer = row.get("answer", row.get("solution"))
        if answer is None:
            raise ValueError("Missing math answer")
        case.update(
            prompt=problem + "\n",
            answer=str(answer),
            max_tokens=row.get("max_tokens", 512),
            scoring="boxed" if suite == "math" else "number",
        )
    elif suite in ("ruler", "babilong", "nolima"):
        prompt = row.get("input", row.get("context", ""))
        if "question" in row:
            prompt += "\n" + row["question"]
        answer = row.get("outputs", row.get("target", row.get("answer")))
        if not prompt or not answer:
            raise ValueError("Long-context case needs an input and accepted answer")
        case.update(
            prompt=prompt,
            answer=answer,
            scoring="all" if suite == "ruler" else "exact",
            max_tokens=row.get("max_tokens", 128),
        )
    else:
        raise ValueError("Provide a normalized prompt for " + suite)
    return case


def correct(text, item):
    text = text.strip()
    if item.get("delimiter"):
        text = text.split(item["delimiter"])[-1].strip()
    answer = item["answer"]
    refs = [str(x).strip() for x in answer] if isinstance(answer, list) else [str(answer).strip()]
    mode = item.get("scoring", "exact")
    if mode == "number":

        def last(s):
            matches = re.findall(r"[-+]?(?:\d*\.)?\d+(?:/\d+)?", s.replace(",", ""))
            return matches[-1] if matches else None

        return bool(last(text)) and any(last(text) == last(r) for r in refs)
    if mode == "boxed":
        return any(boxed(text) == boxed(r) for r in refs)
    if mode == "all":
        return all(r and re.search(r"(?<!\w)" + re.escape(r) + r"(?!\w)", text, re.I) for r in refs)
    if mode != "exact":
        raise ValueError(mode)
    return text in refs
