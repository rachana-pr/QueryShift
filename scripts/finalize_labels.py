"""Write the judgment log and the frozen query file from the assessor's decisions.

Inputs : data/queries/queries_seed.jsonl, data/queries/pool.json
Outputs: data/queries/judgments.jsonl, data/queries/queries.jsonl, data/queries/labels_manifest.json

The relevance decisions below were made by reading chunk text (see
ARCHITECTURE.md §2.3 and README "Ground truth"). Every pooled candidate gets a
logged judgment. ``basis`` records how it was judged:
  * "read"      – the chunk text was read and judged against the need
  * "screened"  – the chunk text contains no mention of the need's concept
                  (keyword screen over the full chunk text), so it cannot
                  directly answer the need
Assessor additions are relevant chunks found while reading that no strategy
pooled; they are logged with basis "assessor_added".
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from queryshift.config import MAIN_CHUNKS_PATH  # noqa: E402
from queryshift.corpus.store import load_chunks  # noqa: E402
from queryshift.evaluation.queries import load_queries, validate_queries  # noqa: E402

Q = ROOT / "data" / "queries"

# need_id -> {chunk_id: reason}  (relevant chunks beyond the seed chunk)
RELEVANT_EXTRA = {
    "N01": {"naming-03": "states that nonlocal makes names refer to bindings in the nearest enclosing function scope"},
    "N02": {"naming-02": "global statement makes uses of the names refer to top-level (module) bindings",
            "assignment-01": "a name in a global statement is bound in the global namespace on assignment"},
    "N03": {"function-04": "anonymous functions are created with lambda expressions, a shorthand for def"},
    "N04": {"exceptions-00": "finally clause specifies cleanup code executed whether or not an exception occurred"},
    "N05": {"break-00": "break terminates the loop skipping the optional else clause",
            "while-00": "while loop's else suite runs when the condition is false; break skips it"},
    "N06": {"calls-01": "default values are calculated once at definition; a mutable default is shared by calls"},
    "N07": {"attribute-access-01": "__getattr__ is only called if __getattribute__ raises AttributeError",
            "attribute-references-00": "__getattr__ is called as a fallback when __getattribute__ raises AttributeError",
            "types-21": "if no attribute is found, the class's __getattr__ is called to satisfy the lookup"},
    "N09": {"customization-02": "__del__ is called when the reference count reaches zero (not directly by del)",
            "customization-03": "__del__ can be executed during interpreter shutdown (answers the exit-guarantee part)"},
    "N12": {"customization-07": "a class defining __eq__ without __hash__ is unhashable; equal objects must share hash",
            "customization-08": "overriding __eq__ sets __hash__ to None; rules for keeping or suppressing hash",
            "comparisons-05": "objects that are equal should have the same hash value or be unhashable"},
    "N13": {"operator-summary-02": "footnote on the sign of the % result for floats vs math.fmod"},
    "N14": {"operator-summary-01": "precedence table lists ** above unary -x, so -1**2 is -(1**2)"},
    "N16": {"compound-03": "match overview: the guard is evaluated only if the pattern succeeds",
            "compound-04": "worked example of a case whose pattern matches but whose guard fails"},
    "N17": {"yield-00": "using yield in a function definition makes it a generator function"},
    "N18": {"with-01": "with statement semantics continued: __exit__ return value and equivalent try/finally code"},
    "N20": {"try-04": "except* semantics continued: wrapping of non-group exceptions, restrictions"},
    "M01": {"naming-03": "nonlocal semantics", "naming-02": "global semantics",
            "assignment-01": "binding in global vs nonlocal namespace on assignment"},
    "M02": {"with-01": "with statement expressed as equivalent try/finally code calling __exit__",
            "exceptions-00": "finally clause runs cleanup whether or not an exception occurred"},
    "M03": {"function-04": "lambda is a shorthand for a def function definition",
            "calls-01": "default values are calculated once when the function is defined"},
    "M04": {"raise-02": "implicit chaining (__context__) and suppressing chaining with from None",
            "try-04": "except* semantics continued"},
    "M05": {"customization-07": "__eq__/__hash__ rules for hashable collections",
            "customization-08": "overriding __eq__ without __hash__ makes instances unhashable",
            "dict-01": "dictionary key type should be hashable, excluding all mutable objects",
            "comparisons-05": "equal objects should have the same hash value or be unhashable"},
    "M07": {"while-00": "break skips the else clause of a while loop"},
    "M08": {"specialnames-08": "class object is created by calling metaclass(name, bases, namespace)"},
    "M10": {"operator-summary-01": "precedence table: ** binds tighter than unary minus"},
    "M11": {"with-00": "normal with statement calls __enter__ and __exit__",
            "with-01": "normal with statement equivalent code using __enter__/__exit__"},
    "M12": {"numeric-types-02": "__iadd__ etc. implement augmented assignment and should operate in place"},
    "M13": {"customization-01": "__del__ is called when the instance is about to be destroyed"},
    "M14": {"yield-00": "yield makes a function a generator function"},
    "M15": {"compound-03": "guard is evaluated after a successful pattern match",
            "compound-04": "worked example of a guard evaluating as false"},
    "M16": {"naming-02": "names in a global statement refer to top-level bindings"},
}

# pooled candidates that were read and judged NOT relevant (with reason)
READ_NOT_RELEVANT = {
    "N01": {"naming-00": "defines local/free variables; mentions nonlocal only in passing",
            "function-05": "free variables can read outer locals; nothing about rebinding",
            "global-00": "global rebinds module-level names, not names of the enclosing function",
            "compound-10": "capture-pattern scoping rule, not about rebinding outer variables"},
    "N02": {"naming-00": "general binding rules; does not explain assigning to module variables",
            "nonlocal-00": "nonlocal targets enclosing function scopes, not the module scope",
            "del-00": "about deleting names", "dynamic-features-00": "exec/eval namespaces",
            "function-00": "function object keeps a reference to globals; not about assignment"},
    "N04": {"continue-00": "continue inside try/finally; not what the finally clause is",
            "try-00": "grammar only", "with-00": "with statement, mentions finally only as a pattern",
            "raise-01": "exception chaining"},
    "N05": {"else-00": "else of an if statement, not of a loop",
            "try-04": "else clause of a try statement", "compound-00": "suite syntax of if/else"},
    "N06": {"function-01": "defines default parameter syntax but not when defaults are evaluated",
            "function-03": "argument-to-parameter assignment, nothing on evaluation time"},
    "N07": {"attribute-access-02": "module-level __getattr__, not instance attribute lookup",
            "attribute-access-03": "descriptor __get__", "attribute-access-07": "__slots__"},
    "N08": {"attribute-access-08": "implementation notes on __slots__ inheritance; does not explain fixing attributes or memory"},
    "N09": {"objects-01": "objects are garbage-collected; no method named",
            "objects-02": "do not rely on immediate finalization; no method named",
            "del-00": "del statement removes bindings; does not describe the finalizer"},
    "N10": {"operator-summary-00": "mentions chaining only as a cross-reference",
            "comparisons-05": "transitivity of comparisons, not chained-comparison semantics"},
    "N11": {"raise-00": "raise grammar and re-raising, not chaining",
            "raise-02": "implicit context and suppression with from None, not setting a direct cause"},
    "N12": {"dict-01": "keys must be hashable; no eq/hash rule", "types-10": "keys need constant hash; no eq/hash rule",
            "types-09": "frozenset is hashable", "specialnames-16": "special method lookup on types"},
    "N13": {"binary-02": "string formatting and complex numbers", "shifting-00": "shift as floor division",
            "operator-summary-03": "precedence footnote on % formatting", "numeric-types-01": "reflected operand methods"},
    "N14": {"operator-summary-03": "footnote on ** with a unary operator on its right (2**-1)",
            "numbers-00": "-1 is unary minus applied to a literal; says nothing about ** precedence",
            "unary-00": "unary operators; precedence relative to ** only implicit in grammar",
            "binary-00": "multiplicative/additive levels"},
    "N16": {"compound-02": "match grammar only", "compound-06": "irrefutable case blocks",
            "compound-11": "identifier note"},
    "N17": {"return-00": "return inside a generator, not what calling it returns",
            "types-16": "asynchronous generator functions", "for-00": "for loop over iterables"},
    "N18": {"async-02": "asynchronous context managers (async with), not the plain with protocol"},
    "N19": {"strings-00": "literal grammar; lists prefixes without explaining raw strings",
            "strings-02": "f-string prefix combinations", "strings-05": "edge cases of raw literals, not how to create one",
            "strings-03": "escape sequence table", "strings-04": "escape sequence notes"},
    "N20": {"raise-00": "raise statement", "try-01": "plain except clause", "try-02": "plain except clause"},
    "M04": {"raise-00": "raise grammar", "try-01": "plain except clause", "try-02": "plain except clause"},
    "M05": {"specialnames-16": "special method lookup on types", "dict-00": "dict display syntax"},
    "M06": {"types-16": "async generators", "yield-00": "yield statement, not return in a generator"},
    "M07": {"continue-00": "continue, not break", "try-04": "try's else clause"},
    "M08": {"specialnames-01": "__init_subclass__, not metaclass-based creation",
            "specialnames-09": "__set_name__/__init_subclass__ steps after creation"},
    "M09": {"operator-summary-00": "precedence table", "comparisons-01": "value comparison semantics"},
    "M11": {"async-00": "coroutine definitions", "async-01": "async for"},
    "M13": {"customization-03": "__del__ at interpreter shutdown, not del statement"},
    "M14": {"break-00": "break statement", "return-00": "return in generator"},
    "M15": {"compound-02": "match grammar", "types-01": "None object"},
    "M16": {"naming-00": "general binding rules", "naming-03": "nonlocal and class-block resolution; nothing on global or del",
            "customization-03": "__del__ at shutdown"},
}

SCREEN_READ_NOT_RELEVANT = {
    "M01": {"customization-03": "__del__ at shutdown", "naming-00": "mentions nonlocal/global only in passing"},
    "M02": {"raise-01": "exception chaining", "try-00": "grammar only", "try-02": "except-clause example"},
    "M03": {"booleans-00": "or as a default-value idiom, unrelated", "function-01": "default syntax, not evaluation time",
            "function-03": "argument assignment", "types-24": "code object attributes"},
    "M04": {"exceptions-00": "general exception model"},
    "M05": {"calls-04": "**kwargs keys", "customization-05": "only a pointer to the __hash__ paragraph"},
    "M07": {"exceptions-00": "general finally description, not break/else", "try-02": "except-clause example"},
    "M08": {"customization-00": "__new__ may be overridden in metaclasses; does not describe class creation",
            "specialnames-02": "__set_name__ hook"},
    "M09": {"assignment-04": "slice assignment order", "attribute-access-05": "attribute lookup chain",
            "power-00": "power operator evaluation order", "types-01": "NotImplemented"},
    "M10": {"assignment-04": "assignment targets", "binary-02": "complex numbers and formatting",
            "calls-03": "*args/**kwargs", "operator-summary-02": "float rounding footnotes"},
    "M11": {"types-16": "coroutine/async generator types"},
    "M13": {"attribute-access-01": "__delattr__ for attribute deletion"},
    "M14": {"types-16": "asynchronous generators"},
}
for _n, _d in SCREEN_READ_NOT_RELEVANT.items():
    READ_NOT_RELEVANT.setdefault(_n, {}).update(_d)

NOT_POOLED_ADDITIONS = {("M03", "calls-01"), ("M05", "comparisons-05"), ("M02", "with-01"),
                        ("M10", "operator-summary-01")}


def main():
    seeds = [json.loads(l) for l in open(Q / "queries_seed.jsonl", encoding="utf-8")]
    pool = json.loads((Q / "pool.json").read_text())
    rel_by_need = {}
    for q in seeds:
        rel_by_need.setdefault(q["need_id"], set()).update(q["seed_ids"])
    for need, extra in RELEVANT_EXTRA.items():
        rel_by_need[need].update(extra)

    judgments = []
    for need in sorted(pool):
        for cid in sorted(set(pool[need]["to_judge"]) | {c for n, c in NOT_POOLED_ADDITIONS if n == need}):
            if cid in RELEVANT_EXTRA.get(need, {}):
                basis = "assessor_added" if (need, cid) in NOT_POOLED_ADDITIONS else "read"
                judgments.append({"need_id": need, "chunk_id": cid, "relevant": True, "basis": basis,
                                  "reason": RELEVANT_EXTRA[need][cid]})
            elif cid in READ_NOT_RELEVANT.get(need, {}):
                judgments.append({"need_id": need, "chunk_id": cid, "relevant": False, "basis": "read",
                                  "reason": READ_NOT_RELEVANT[need][cid]})
            else:
                judgments.append({"need_id": need, "chunk_id": cid, "relevant": False, "basis": "screened",
                                  "reason": "chunk text does not mention the concept the need asks about"})
        for cid in pool[need]["seed"]:
            judgments.append({"need_id": need, "chunk_id": cid, "relevant": True, "basis": "seed",
                              "reason": "chunk the need was authored from"})

    with open(Q / "judgments.jsonl", "w", encoding="utf-8") as f:
        for j in judgments:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    with open(Q / "queries.jsonl", "w", encoding="utf-8") as f:
        for q in seeds:
            rec = {k: q[k] for k in ("qid", "need_id", "category", "text")}
            rec["relevant_ids"] = sorted(rel_by_need[q["need_id"]])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    queries = load_queries(Q / "queries.jsonl")
    validate_queries(queries, load_chunks(MAIN_CHUNKS_PATH))
    sha = hashlib.sha256((Q / "queries.jsonl").read_bytes()).hexdigest()
    (Q / "labels_manifest.json").write_text(json.dumps({
        "queries_sha256": sha, "n_queries": len(queries), "n_judgments": len(judgments),
        "pool_depth": 5, "frozen": True,
        "note": "Labels frozen before any metric was computed. Any later change must be logged in CHANGELOG of README.",
    }, indent=2))
    by_basis = {}
    for j in judgments:
        by_basis[j["basis"]] = by_basis.get(j["basis"], 0) + 1
    print(f"{len(queries)} queries, {len(judgments)} judgments {by_basis}, sha256={sha[:12]}")


if __name__ == "__main__":
    main()
