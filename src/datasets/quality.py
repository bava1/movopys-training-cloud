"""Conservative matching keys; content and clinical wording are never rewritten."""

import hashlib
import json
import re
import unicodedata
from collections import defaultdict


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def question_key(record):
    return normalize(record["question"]).casefold()


def content_key(record):
    return digest([question_key(record), record["options"], record["context"], record["reference_answer"]])


def topic_matches(record, patterns):
    # Do not let an answer mentioning a topic classify the question as topical.
    text = " ".join([record["question"], *map(str, record.get("topics", []))])
    return [label for label, rules in patterns.items()
            if any(re.search(rule, text, re.IGNORECASE) for rule in rules)]


def shingles(record):
    tokens = re.findall(r"\w+", question_key(record))
    return {tuple(tokens[i:i+3]) for i in range(len(tokens)-2)} if len(tokens) >= 8 else set()


def cluster(records, threshold=0.85, candidate_limit=2000):
    """Union source documents, identical questions, and practical near-duplicates.

    A bounded inverted shingle index avoids unbounded all-pairs comparisons.
    Truncation is explicitly reported; short questions receive exact checks only.
    """
    if not 0 < threshold <= 1 or candidate_limit < 1:
        raise ValueError("Invalid near-duplicate settings")
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        parent[find(a)] = find(b)
    keys, index, sets = {}, defaultdict(list), []
    risks, truncated = [], 0
    for i, record in enumerate(records):
        relations = [("question", question_key(record))]
        if record.get("document_id"):
            document = record["document_id"]
            if record["adapter"] == "medquad_xml":
                document = record["source_file"]
            relations.append(("document", record["source"], document))
        if record.get("source_url"):
            relations.append(("url", record["source_url"].rstrip("/")))
        for key in relations:
            if key in keys:
                union(i, keys[key])
                risks.append({"kind": key[0], "left": records[keys[key]]["id"], "right": record["id"]})
            else:
                keys[key] = i
        tokens = shingles(record)
        candidates = set()
        for token in sorted(tokens, key=lambda x: (len(index[x]), x)):
            # Bound work for common boilerplate as well as comparison count.
            candidates.update(index[token][:candidate_limit])
            if len(candidates) > candidate_limit:
                truncated += 1
                break
        for j in sorted(candidates)[:candidate_limit]:
            other = sets[j]
            if tokens and other and min(len(tokens), len(other)) / max(len(tokens), len(other)) >= threshold:
                similarity = len(tokens & other) / len(tokens | other)
                if similarity >= threshold:
                    union(i, j)
                    risks.append({"kind": "near_question", "left": records[j]["id"],
                                  "right": record["id"], "similarity": similarity})
        for token in tokens:
            if len(index[token]) < candidate_limit + 1:
                index[token].append(i)
            else:
                truncated += 1
        sets.append(tokens)
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[find(i)].append(i)
    return list(groups.values()), {"relations": risks, "candidate_truncations": truncated,
                                  "short_questions": "Fewer than 8 tokens: exact checks only"}
