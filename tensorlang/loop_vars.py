"""Loop-variable placeholders in `load()` paths (v0.5.11): a loop that sees a different batch at every step.

    for step in range(100) {
        let x: Tensor[f32, (32, 8)] = load("data/rank{rank}/batch_{step}.npy")
        ...
    }

`{step}` is the loop variable's own name, replaced by its current value (0, 1, 2, ...) each time the `load` runs.
`{rank}` and `{world_size}` are different: they are filled in once, when the program is parsed (tensorlang/dist.py), and
always mean the process, so a loop variable of that name cannot be used as a placeholder.

This module holds the rules and nothing else (no CUDA, no compiler state), so the type checker, the executor and the
tests share one definition:

  * `annotate(ast)` runs once over the whole program. It finds the `load` nodes whose path names a loop variable that
    is in scope and records the names on the node as `expr["loop_vars"]`; it returns an error message for a
    placeholder that names a loop variable out of its scope.
  * `expand(path, bindings)` replaces the placeholders with values. The type checker uses iteration 0 to infer a shape;
    the executor uses the current iteration.

A `{name}` that is not the name of any loop variable in the program stays in the path as it is, so a file name that
contains braces keeps working.
"""
import re

PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def names_in(path):
    """The placeholder names in a path, in order of first appearance."""
    seen = []
    for name in PLACEHOLDER.findall(path):
        if name not in seen:
            seen.append(name)
    return seen


def expand(path, bindings):
    """Replace {name} by bindings[name] for every name in bindings; other braces are left alone."""
    if "{" not in path or not bindings:
        return path
    return PLACEHOLDER.sub(lambda m: str(bindings[m.group(1)]) if m.group(1) in bindings else m.group(0), path)


def _all_loop_vars(nodes):
    found = set()
    for node in nodes:
        kind = node.get("type")
        if kind == "for":
            if node.get("loop_var"):
                found.add(node["loop_var"])
            found |= _all_loop_vars(node.get("body", []))
        elif kind == "if":
            found |= _all_loop_vars(node.get("then", []))
            for branch in node.get("elifs", []):
                found |= _all_loop_vars(branch.get("body", []))
            if node.get("else") is not None:
                found |= _all_loop_vars(node["else"])
    return found


def annotate(ast):
    """Record on every `load` node which loop variables its path uses; return a list of error messages (empty if fine).

    Idempotent: a second run gives the same annotations. A name is a placeholder if some `for` in the program declares
    it as its loop variable. In scope it is recorded in expr["loop_vars"]; out of scope it is an error, because the
    path would otherwise be taken literally and fail with a file-not-found far from the cause."""
    known = _all_loop_vars(ast)
    errors = []

    def walk(nodes, scope):
        for node in nodes:
            kind = node.get("type")
            if kind == "for":
                inner = scope + ((node["loop_var"],) if node.get("loop_var") else ())
                walk(node.get("body", []), inner)
            elif kind == "if":
                walk(node.get("then", []), scope)
                for branch in node.get("elifs", []):
                    walk(branch.get("body", []), scope)
                if node.get("else") is not None:
                    walk(node["else"], scope)
            elif kind == "let" and isinstance(node.get("expr"), dict) and node["expr"].get("type") == "load":
                expr = node["expr"]
                names = names_in(expr.get("file_path", ""))
                used = [n for n in names if n in scope]
                for n in names:
                    if n not in scope and n in known:
                        errors.append(
                            f"`let {node['name']} = load(\"{expr['file_path']}\")` uses {{{n}}}, but '{n}' is the "
                            f"variable of a `for` loop and is only available inside that loop's body")
                if used:
                    expr["loop_vars"] = used
                else:
                    expr.pop("loop_vars", None)

    walk(ast, ())
    return errors
