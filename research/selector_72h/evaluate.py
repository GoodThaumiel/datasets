"""Paired four-language MAL evaluation. One mode, concurrency and repeat per run.

The manifest freezes request_id, lang, group_id and prompt_sha256. Hash the
actual templated input using the same serialization for both runs. Each arm
adds mode, concurrency, repeat, max_tokens, C, V, valid, truncated and
finish_reason. C counts visible output tokens, V counts verification rounds.
Use truncated for input or record truncation, not a normal output cap.
Membership and metadata are checked independently of JSONL ordering.
"""
import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path


LANGS = ("ar", "en", "es", "pt")
KEYS = ("request_id", "lang", "group_id", "prompt_sha256")
FIELDS = ("mode", "concurrency", "repeat", "max_tokens", "C", "V",
          "valid", "truncated", "finish_reason")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_object(items):
    result = dict(items)
    require(len(result) == len(items), "duplicate JSON field")
    return result


def reject_constant(_):
    raise ValueError("nonfinite JSON constant")


def records(path, label, fields):
    seen = set()
    with Path(path).open(encoding="utf-8") as src:
        for line_no, line in enumerate(src, 1):
            at = f"{label} line {line_no}"
            try:
                row = json.loads(line, object_pairs_hook=unique_object, parse_constant=reject_constant)
            except ValueError as exc:
                raise ValueError(f"{at} invalid JSON ({exc})") from exc
            require(isinstance(row, dict) and all(k in row for k in fields), f"{at} incomplete row")
            for k in KEYS:
                x = row[k]
                require(isinstance(x, str) and x and x.strip() == x, f"{at} invalid {k}")
            require(row["lang"] in LANGS, f"{at} unknown language")
            require(re.fullmatch("[a-f0-9]{64}", row["prompt_sha256"]), f"{at} invalid prompt hash")
            key = row["request_id"]
            require(key not in seen, f"{at} duplicate request_id")
            seen.add(key)
            yield key, row, at


def read_manifest(path):
    result, group_lang, hashes = {}, {}, set()
    for key, r, at in records(path, "manifest", KEYS):
        group, lang, sha = r["group_id"], r["lang"], r["prompt_sha256"]
        require(group_lang.setdefault(group, lang) == lang,
                f"{at} cross-language group_id requires joint cross-language cluster analysis")
        require(sha not in hashes, f"{at} duplicate prompt hash")
        hashes.add(sha)
        result[key] = (lang, group, sha)
    require(set(group_lang.values()) == set(LANGS), "manifest must cover ar, en, es and pt")
    return result


def read_arm(path, label, manifest, mode, concurrency, repeat):
    counts, capped = {}, dict.fromkeys(LANGS, 0)
    for key, r, at in records(path, label, KEYS + FIELDS):
        require(manifest.get(key) == (r["lang"], r["group_id"], r["prompt_sha256"]),
                f"{at} request not matched to manifest")
        for field in ("concurrency", "repeat", "max_tokens", "C", "V"):
            require(type(r[field]) is int, f"{at} expected integer {field}")
        require((r["mode"], r["concurrency"], r["repeat"], r["max_tokens"]) ==
                (mode, concurrency, repeat, 400), f"{at} wrong experiment setting")
        force = mode == "forced"
        if "ignore_eos" in r:
            require(r["ignore_eos"] is force, f"{at} wrong ignore_eos")
        require(r["valid"] is True and r["truncated"] is False, f"{at} invalid or truncated")
        c, v = r["C"], r["V"]
        require(0 < v <= c <= 400, f"{at} invalid C or V")
        reason = r["finish_reason"]
        require((reason == "length" and c == 400) or (not force and reason == "eos"),
                f"{at} inconsistent termination")
        capped[r["lang"]] += int(reason == "length")
        counts[key] = (c, v)
    require(counts.keys() == manifest.keys(), f"{label} incomplete request set")
    return counts, capped


def scores(totals):
    """Totals by language, each ordered baseline C,V then contender C,V."""
    def mal(t):
        return t[0] / t[1], t[2] / t[3]
    pairs = {lang: mal(totals[lang]) for lang in LANGS}
    pairs["macro"] = tuple(sum(col) / len(LANGS) for col in zip(*pairs.values()))
    pairs["micro"] = mal(tuple(map(sum, zip(*totals.values()))))
    return {k: dict(baseline=a, contender=b, delta=b-a, lift_pct=100*(b-a)/a)
            for k, (a, b) in pairs.items()}


def interval(values):
    values.sort()
    def quantile(p):
        x = (len(values)-1)*p
        i = math.floor(x)
        return values[i] + (x-i)*(values[math.ceil(x)]-values[i])
    return [quantile(.025), quantile(.975)]


def evaluate(baseline, contender, *, manifest, mode, concurrency, repeat, draws=10000, seed=72):
    require(mode in ("natural", "forced"), "unknown mode")
    require(type(concurrency) is int and concurrency > 0, "expected positive concurrency")
    require(type(repeat) is int and repeat >= 0, "expected nonnegative repeat")
    require(type(draws) is int and draws >= 100, "expected at least 100 bootstrap draws")
    keys = read_manifest(manifest)
    a, cap_a = read_arm(baseline, "baseline", keys, mode, concurrency, repeat)
    b, cap_b = read_arm(contender, "contender", keys, mode, concurrency, repeat)
    groups = {lang: defaultdict(list) for lang in LANGS}
    for key, (lang, group, _) in keys.items():
        groups[lang][group].append(a[key] + b[key])

    def sums(rows):
        return tuple(map(sum, zip(*rows)))

    blocks = {l: [sums(g[k]) for k in sorted(g)] for l, g in groups.items()}
    totals = {l: sums(bs) for l, bs in blocks.items()}
    report = scores(totals)
    for l, g in groups.items():
        ca, va, cb, vb = totals[l]
        report[l].update(n=sum(map(len, g.values())), groups=len(g),
                         baseline_C=ca, baseline_V=va, contender_C=cb, contender_V=vb,
                         baseline_capped=cap_a[l], contender_capped=cap_b[l])
    # One shared resample for both arms. Preserve the number of groups in
    # each language, including all requests and multiplicities in each draw.
    rng = random.Random(seed)
    samples = {k: {"delta": [], "lift_pct": []} for k in report}
    for _ in range(draws):
        draw = scores({l: sums(rng.choices(bs, k=len(bs))) for l, bs in blocks.items()})
        for k, metrics in samples.items():
            for metric, values in metrics.items():
                values.append(draw[k][metric])
    singletons = [l for l in LANGS if len(blocks[l]) < 2]
    for k, metrics in samples.items():
        no_ci = k in singletons or (k in ("macro", "micro") and singletons)
        for metric, values in metrics.items():
            report[k][metric+"_ci95"] = None if no_ci else interval(values)
    return dict(mode=mode, concurrency=concurrency, repeat=repeat, n=len(keys),
                bootstrap=dict(method="paired stratified group percentile", draws=draws,
                               seed=seed, singleton_languages=singletons), **report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline")
    p.add_argument("contender")
    p.add_argument("--manifest", required=True)
    p.add_argument("--mode", choices=("natural", "forced"), required=True)
    p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--repeat", type=int, required=True)
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=72)
    try:
        report = evaluate(**vars(p.parse_args()))
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
