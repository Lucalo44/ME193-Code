"""Tool skills: the model picks the option and copies the inputs; code produces the
answer, so facts and arithmetic are never hallucinated.

    lookup(what, about)       time / date / weather / forecast / apps / app_info
    compute(op, text, of)     math / count / length / spell / reverse
    memory(op, key, value)    save / recall / forget
"""
import config
from compute import OPS_LIST as COMPUTE_OPS
from compute import ComputeError, compute as do_compute
from lookup import WHAT as LOOKUP_WHAT
from memory_store import OPS_LIST as MEMORY_OPS
from skills.context import SkillError
from skills.registry import Enum, Str, skill


def _reply(ctx, text):
    topic = ctx.reply_to or config.TOPIC_REPLY
    ctx.publish(topic, text)
    ctx.published.append(topic)
    ctx.answers.append(text)
    if len(text) <= 24:
        ctx.matrix.text(text)


@skill("lookup", "real facts: time, date, the weather outside now, forecast (later or tomorrow), your apps or what one of them does",
       args={"what": Enum(LOOKUP_WHAT), "about": Str(40)}, timeout_s=20)
def lookup(ctx, what, about):
    if ctx.lookup is None:
        raise SkillError("lookup isn't available")
    facts = ctx.lookup.answer(what, about)
    text = None
    if what not in ("time", "date") and ctx.compose is not None and ctx.question:
        text = ctx.compose(ctx.question, facts)         # direct answer to the exact question
    text = text or facts
    _reply(ctx, text)
    return {"what": what, "text": text}


@skill("compute", "exact math; count = how many times a letter is in a word; length = how many letters",
       args={"op": Enum(COMPUTE_OPS), "text": Str(80), "of": Str(20)})
def compute(ctx, op, text, of):
    try:
        out = do_compute(op, text, of)
    except ComputeError as e:
        out = f"Sorry, {e}."
    _reply(ctx, out)
    return {"op": op, "text": out}


@skill("memory", "remember, recall or forget what the user tells you about themselves (my name, my favorite ...)",
       args={"op": Enum(MEMORY_OPS), "key": Str(30), "value": Str(120)})
def memory(ctx, op, key, value):
    if ctx.memory is None:
        raise SkillError("memory isn't available")
    out = ctx.memory.do(op, key, value)
    _reply(ctx, out)
    return {"op": op, "text": out}


@skill("wikipedia", "look up facts on Wikipedia: people, places, history, science, products, anything you're unsure of",
       args={"query": Str(60)}, timeout_s=60)
def wikipedia(ctx, query):
    """Wikipedia first. When it has no article, or none of its sentences match the question,
    a web search fills in (python/websearch.py). Either way the board's model writes the answer."""
    if ctx.wiki is None and ctx.web is None:
        raise SkillError("no fact source is available")
    from wiki import best_relevance, select_facts
    question = ctx.question or query
    res, err = None, None
    if ctx.wiki is not None:
        try:
            res = ctx.wiki.lookup(query)
        except Exception as e:  # noqa: BLE001  no network shouldn't kill the job
            err = e
    # The top few articles, not just one: the best match isn't always ranked first
    # ("capital of Peru" ranks "Capital punishment in Peru" above "Peru").
    results = (res.get("results") or [res]) if res else []
    source, facts = "Wikipedia", ""
    if results and best_relevance(question, results) >= WEAK_MATCH:
        facts = select_facts(question, results)
    else:
        web = _web(ctx, query)
        if web:
            source, results = web["provider"], web["results"]
            facts = select_facts(question, results, source=source)
        elif results:
            facts = select_facts(question, results)             # weak, but better than nothing
    if not facts:
        text = (f"I couldn't reach Wikipedia or the web ({err})." if err
                else f"I couldn't find anything about {query}.")
        _reply(ctx, text)
        return {"query": query, "text": text}
    text = ctx.compose(ctx.question, facts) if ctx.compose is not None and ctx.question else None
    text = text or results[0]["extract"].split(". ")[0].rstrip(".") + "."
    if source.lower() not in text.lower():
        text += f" (source: {source})"
    _reply(ctx, text)
    return {"query": query, "source": source, "articles": [r["title"] for r in results],
            "urls": [r["url"] for r in results], "text": text}


WEAK_MATCH = 2          # best sentence matches fewer than 2 question words: try the web


def _web(ctx, query):
    if ctx.web is None:
        return None
    try:
        return ctx.web.search(query)
    except Exception as e:  # noqa: BLE001
        print(f"[web] {e!r}", flush=True)
        return None


@skill("web_search", "search the web for facts Wikipedia doesn't have", args={"query": Str(60)}, timeout_s=60)
def web_search(ctx, query):
    """Explicit web search. Hidden from the planner until a fine-tune is trained on it (v3);
    until then it is reached through wikipedia()'s fallback."""
    from wiki import select_facts
    web = _web(ctx, query)
    if not web:
        text = f"I couldn't find anything on the web about {query}."
        _reply(ctx, text)
        return {"query": query, "text": text}
    facts = select_facts(ctx.question or query, web["results"], source=web["provider"])
    text = (ctx.compose(ctx.question, facts) if ctx.compose is not None and ctx.question else None) \
        or web["results"][0]["extract"].split(". ")[0].rstrip(".") + "."
    if web["provider"].lower() not in text.lower():
        text += f" (source: {web['provider']})"
    _reply(ctx, text)
    return {"query": query, "source": web["provider"], "urls": [r["url"] for r in web["results"]], "text": text}


from skills.registry import REGISTRY  # noqa: E402
REGISTRY["web_search"].enabled = False      # not in the planner's catalog until v3 is trained on it
