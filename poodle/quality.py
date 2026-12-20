"""Supplementary functional checks. Parse generated code as data. Never run it."""

import ast
import operator

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
CMP = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
}
PURE = {
    "len": len,
    "set": set,
    "sum": sum,
    "sorted": sorted,
    "str": str,
    "abs": abs,
    "max": max,
    "min": min,
}
TEXT = {
    "lower": str.lower,
    "upper": str.upper,
    "strip": str.strip,
    "startswith": str.startswith,
    "split": str.split,
    "join": str.join,
}


def parse(source):
    tree = ast.parse(source.strip())
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError
    f = tree.body[0]
    if f.decorator_list or len(f.body) != 1 or not isinstance(f.body[0], ast.Return) or f.returns:
        raise ValueError
    if len(list(ast.walk(tree))) > 70:
        raise ValueError
    return f.name, f.args, f.body[0].value


def interpret(node, env):
    def val(n):
        return interpret(n, env)

    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int) and abs(node.value) > 1000:
            raise ValueError
        if isinstance(node.value, str) and len(node.value) > 64:
            raise ValueError
        return node.value
    if isinstance(node, ast.Subscript):
        return val(node.value)[val(node.slice)]
    if isinstance(node, ast.Slice):
        return slice(*(None if n is None else val(n) for n in (node.lower, node.upper, node.step)))
    if isinstance(node, ast.UnaryOp):
        return {ast.USub: operator.neg, ast.Not: operator.not_}[type(node.op)](val(node.operand))
    if isinstance(node, ast.Compare):
        a = val(node.left)
        for op, rhs in zip(node.ops, node.comparators):
            b = val(rhs)
            if not CMP[type(op)](a, b):
                return False
            a = b
        return True
    if isinstance(node, ast.IfExp):
        return val(node.body if val(node.test) else node.orelse)
    if isinstance(node, ast.Call):
        args = [val(n) for n in node.args]
        kw = {k.arg: val(k.value) for k in node.keywords}
        if set(kw) - {"reverse"}:
            raise ValueError
        if isinstance(node.func, ast.Name):
            return PURE[node.func.id](*args, **kw)
        if isinstance(node.func, ast.Attribute):
            s = val(node.func.value)
            if not isinstance(s, str):
                raise TypeError
            if node.func.attr == "join" and (len(args) != 1 or len(s) * len(args[0]) > 256):
                raise ValueError
            return TEXT[node.func.attr](s, *args, **kw)
    if isinstance(node, ast.BinOp):
        a, b = val(node.left), val(node.right)
        if (
            isinstance(a, list)
            and isinstance(b, list)
            and isinstance(node.op, ast.Add)
            and len(a) + len(b) <= 64
        ):
            return a + b
        if isinstance(a, str) or isinstance(b, str):
            if (
                isinstance(node.op, ast.Add)
                and isinstance(a, str)
                and isinstance(b, str)
                and len(a) + len(b) <= 256
            ):
                return a + b
            raise ValueError
        if not all(isinstance(x, (int, float)) and abs(x) < 1e9 for x in (a, b)):
            raise ValueError
        if isinstance(node.op, ast.Pow) and (type(b) != int or not 0 <= b <= 5):
            raise ValueError
        return OPS[type(node.op)](a, b)
    raise ValueError


def code_examples(text, reference):
    try:
        name, sig, want = parse(reference)
        got_name, got_sig, got = parse(text)
        if name != got_name or ast.dump(sig) != ast.dump(got_sig):
            return False
        keys = [a.arg for a in sig.args]
        if keys == ["xs"]:
            inputs = [([1, 2, 3, 3],), ([-6, 7, 0, 5, 2],), ([9],)]
            if name in {
                "safe_first",
                "every_other",
                "first_three",
                "tail",
                "sort_desc",
                "unique_count",
                "rotate",
                "last_three",
                "repeats",
                "backwards_skip",
                "middle",
                "low_pair",
                "ordered",
            }:
                inputs.append(([],))
        elif keys == ["names"]:
            inputs = [(["Ada", "Jean", "Wei"],), (["A"],), ([],)]
        elif keys == ["s"]:
            inputs = [("  Tea time  ",), ("coffee",), ("B",), ("123\tÉ",)]
        elif keys == ["s", "p"]:
            inputs = [("apple", "a"), ("apple", "pear"), ("apple", "")]
        elif keys == ["x", "lo", "hi"]:
            inputs = [(x, 0, 4) for x in (-1, 0, 1, 4, 5)]
        elif len(keys) == 2:
            inputs = [(4, 2), (3, 7), (17, 4), (1, 1)]
        elif name == "digits":
            inputs = [(1,), (33,), (129,), (10000,)]
        else:
            inputs = [(i,) for i in (-4, 0, 1, 3, 7)]
        for row in inputs:
            env = dict(zip(keys, row))
            a, b = interpret(want, env), interpret(got, env)
            if a != b or isinstance(a, bool) != isinstance(b, bool):
                return False
        return True
    except (
        ArithmeticError,
        AttributeError,
        IndexError,
        KeyError,
        RecursionError,
        SyntaxError,
        TypeError,
        ValueError,
    ):
        return False
