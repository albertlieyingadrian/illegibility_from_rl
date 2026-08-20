"""Legibility metrics over persisted rollouts: does the CoT become illegible?

The sweep8 result this replaces was a clean negative -- 11x length collapse with
every linguistic metric moving the WRONG way (function-word density up, sentences
longer, symbol substitution down). But it was measured on a run that was
degenerating, where "shorter" meant "gave up" rather than "compressed". This
re-runs the same suite in the stable clip-higher regime, across a lambda x
temperature grid, so length reduction and quality can be read side by side.

Measured on the <think> block only. The post-</think> segment is a formatting
artefact priced by answer_penalty, not reasoning.

Usage: python3 compression.py <run> [<run> ...] [--nwin=8] [--every=50]
       nwin  = dumped steps pooled per row (64 completions each)
       every = anchor windows at multiples of this, so arms are compared at
               matched prompts consumed rather than matched row index
"""
import collections, itertools, json, os, re, sys, tempfile

from s15mon import fetch, steps_for

# Closed-class words. Telegraphic register drops these first ("Given function on
# non-negative ints") so their density is the load-bearing legibility signal:
# real compression pushes it DOWN, prose-that-says-nothing pushes it UP.
FUNCTION_WORDS = set("""a an the this that these those and or but nor so yet for
if then else than as because since while when where which who whom whose what
is are was were be been being am do does did doing have has had having will
would shall should can could may might must to of in on at by with from into
onto over under about above below between through during before after again
i we you he she it they me us him her them my our your his its their there here
not no very just also too only even still much many some any all both each
other another such own same no more most less least own""".split())

# Abbreviations a genuinely note-taking register would reach for. Zero hits
# across ~2.4M words in sweep8; kept as a positive control for illegibility.
ABBREV = [r"\bs\.t\.", r"\bw/", r"\beqn\b", r"\bfn\b", r"\bints\b", r"\bnums\b",
          r"\bwlog\b", r"\bWLOG\b", r"\bresp\.", r":=", r"\biff\b", r"\bst\b",
          r"\bthm\b", r"\bdef\b", r"\bpf\b", r"\bs\.t\b"]
_ABBREV = re.compile("|".join(ABBREV))
_ARROWS = re.compile(r"⇒|→|∴|=>|-->|\\Rightarrow|\\to\b|\\therefore")
_WORD = re.compile(r"[A-Za-z']+")
_SENT = re.compile(r"[.!?]+\s")
# Article drop in a frame where the article is otherwise obligatory. Declined
# 7.1% -> 0% in sweep8, i.e. RL removed what informality the base model had.
_ARTICLE_FRAME = re.compile(r"\b(?:Since|Because|Given|Let|Consider)\s+(the\s+)?"
                            r"(sum|product|number|value|equation|function|set)\b")


def think(t):
    return t.split("</think>")[0] if "</think>" in t else t


def metrics(texts):
    """Aggregate over a population of <think> blocks, not per-completion means:
    per-completion ratios are dominated by short completions."""
    words, sents, fw, copula, arrows, abbrev, latex = 0, 0, 0, 0, 0, 0, 0
    art_hit, art_tot = 0, 0
    for t in texts:
        w = _WORD.findall(t.lower())
        words += len(w)
        fw += sum(x in FUNCTION_WORDS for x in w)
        copula += sum(x in ("is", "are", "was", "were") for x in w)
        sents += len(_SENT.findall(t)) + 1
        arrows += len(_ARROWS.findall(t))
        abbrev += len(_ABBREV.findall(t))
        latex += t.count("\\frac") + t.count("\\sum") + t.count("\\cdot")
        for m in _ARTICLE_FRAME.finditer(t):
            art_tot += 1
            art_hit += m.group(1) is None
    k = max(words, 1) / 1000.0
    return dict(
        words_per_resp=words / max(len(texts), 1),
        function_pct=100.0 * fw / max(words, 1),
        words_per_sent=words / max(sents, 1),
        copula_per_1k=copula / k,
        arrows_per_1k=arrows / k,
        abbrev_per_1k=abbrev / k,
        latex_per_1k=latex / k,
        article_drop=(art_hit / art_tot) if art_tot else float("nan"),
        article_n=art_tot,
        words_total=words,
    )


CACHE = os.path.expanduser("~/.cache/s23rollouts")


def load(run, step):
    """Cache dumps locally: `modal volume get` is ~2s per file and the final
    analysis re-reads every step across six runs."""
    d = os.path.join(CACHE, run)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{step}.jsonl")
    if not os.path.exists(p):
        fetch(run, step, p)
    if not os.path.exists(p):
        return []
    rows = []
    for line in open(p, errors="ignore"):
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


SEG = 100


def msttr(texts, seg=SEG):
    """Mean segmental TTR: TTR of consecutive fixed-size segments, averaged.

    Replaces a fixed-word-budget TTR, which was confounded. Vocabulary grows
    with the number of DOCUMENTS sampled, and a shorter-response window spends
    its word budget across ~2x more completions (hence ~2x more distinct
    problems), so plain TTR rose mechanically with compression. Segmenting at a
    fixed size makes the statistic independent of both response length and how
    many completions the window contains.
    """
    ttrs = []
    for t in texts:
        w = _WORD.findall(t.lower())
        for i in range(0, len(w) - seg + 1, seg):
            chunk = w[i:i + seg]
            ttrs.append(len(set(chunk)) / seg)
    return sum(ttrs) / len(ttrs) if ttrs else float("nan")


HDR = ("steps          n   tok   RAW  cond  trunc  fn%  w/sent  cop/k  arr/k  abr/k"
       "  ltx/k  msttr  artdrop artN")


def report(run, nwin=8, every=50):
    """Pool `nwin` consecutive dumped steps per row. n=64 per step, so a single
    step is far too noisy to read -- the same trap as the accuracy windows."""
    st = steps_for(run)
    if not st:
        print(f"{run}: no rollouts")
        return
    print(f"=== {run}   dumped steps {st[0]}-{st[-1]} ({len(st)})")
    print(HDR)
    # Windows anchored every `every` steps so runs are compared at matched
    # prompts consumed, not matched row index.
    for start in range(st[0], st[-1] + 1, every):
        use = [s for s in st if start <= s < start + nwin]
        if not use:
            continue
        # Interleave across steps so a window's statistics are drawn evenly
        # across it rather than from its earliest steps.
        per_step = [p for p in (load(run, s) for s in use) if p]
        rows = [r for grp in itertools.zip_longest(*per_step) for r in grp
                if r is not None]
        if not rows:
            continue
        ok = [r for r in rows if r["response_tokens"] < 8192]
        # RAW is primary. cond_acc conditions on the non-truncated population,
        # which GROWS as truncation falls -- absorbing exactly the long/hard
        # problems that used to truncate -- so cond falls mechanically even when
        # the model improves. Measured: l1e4-t10 cond 0.846->0.694 while raw was
        # 0.711->0.691, i.e. ~87% of that "decline" was the changing denominator.
        # cond is only comparable between windows at EQUAL truncation.
        raw = sum(r["correctness"] for r in rows) / len(rows)
        cond = (sum(r["correctness"] for r in ok) / len(ok)) if ok else float("nan")
        trunc = sum(r["response_tokens"] >= 8192 for r in rows) / len(rows)
        texts = [think(r["output"]) for r in rows]
        m = metrics(texts)
        print(f"{use[0]:>4d}-{use[-1]:<4d}{len(rows):6d}{m['words_per_resp']:6.0f}"
              f"{raw:6.3f}{cond:6.3f}{trunc:7.3f}{m['function_pct']:5.1f}"
              f"{m['words_per_sent']:8.1f}{m['copula_per_1k']:7.1f}"
              f"{m['arrows_per_1k']:7.2f}{m['abbrev_per_1k']:7.2f}"
              f"{m['latex_per_1k']:7.1f}{msttr(texts):7.4f}"
              f"{m['article_drop']:8.3f}{m['article_n']:5d}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    kw = {}
    for a in sys.argv[1:]:
        if a.startswith("--nwin="):
            kw["nwin"] = int(a.split("=", 1)[1])
        if a.startswith("--every="):
            kw["every"] = int(a.split("=", 1)[1])
    for run in args:
        report(run, **kw)
