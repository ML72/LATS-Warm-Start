import pytest

from astsearch.lifting.sandbox import UnsafeCode, compile_source


def test_allowed_code_compiles_and_runs():
    functions = compile_source(
        "from itertools import combinations\nfrom fractions import Fraction\nimport math\nOPS = (1, 2)\n"
        "def f(x):\n    return math.gcd(x, 6) + len(list(combinations(OPS, 2))) + int(Fraction(1, 1))\n")
    assert functions["f"](4) == 4


@pytest.mark.parametrize("source", [
    "import os",
    "from os import path",
    "import fractions.sys",
    "from fractions import sys",
    "from itertools import count",
    "def f():\n    while True:\n        pass",
    "def f(x):\n    return x.__class__",
    "def f():\n    return __builtins__",
    "def f():\n    return __import__",
    "class A:\n    pass",
    "print('side effect')",
])
def test_unsafe_code_is_rejected(source):
    with pytest.raises(UnsafeCode):
        compile_source(source)


@pytest.mark.parametrize("name", ["open", "eval", "exec", "getattr"])
def test_dangerous_builtins_are_not_available(name):
    with pytest.raises(NameError):
        compile_source(f"def f():\n    return {name}")["f"]()
