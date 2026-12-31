"""Layer 1 - static pipeline graph analysis.

Three input forms, all lowered to one networkx DiGraph and checked by the same rules:
  * Python source (AST data-flow DAG, gives line numbers)   -> analyze_source / analyze_file
  * explicit step list [(name, callable, op_type), ...]      -> analyze_steps
  * an sklearn Pipeline / ColumnTransformer                  -> analyze_pipeline

Graph: node attr `kind` in {var, split, cv_split, cv_eval, fit, fit_transform, fit_resample, stat, transform};
an edge A -> B means B depends on A.

KNOWN LIMITATIONS (a clean result is not proof of a clean pipeline):
  * Code is treated as straight-line: branches are visited in lexical order, not modelled.
  * Top-level functions and methods of top-level classes are analysed only where they are CALLED
    (arguments bound to parameters, up to MAX_INLINE_DEPTH). Unreferenced code is invisible.
  * Only class names listed in categories.py are tracked. Hand-rolled statistics are caught only by the
    .mean()/.std()/... heuristic, and only when the value flows into a split.
  * A Pipeline object has no split node; analyze_pipeline ASSUMES pipeline.fit() receives training data only.
"""

from __future__ import annotations

import ast
import copy
from functools import partial
from pathlib import Path

import networkx as nx

from .categories import CV_FUNCS, CV_SPLITTERS, LTYPE, SEARCH_CV, SEVERITY, category_of
from .schema import Finding, LayerResult

LAYER = 1
MAX_INLINE_DEPTH = 8
FIT_KINDS = {"fit", "fit_transform", "fit_resample"}
FIT_OR_STAT = FIT_KINDS | {"stat"}
CAT_FIT = ("preproc", "selection", "target_encoding", "oversample")
STAT_FUNCS = {"mean", "std", "median", "var", "min", "max", "quantile", "corr", "corrwith"}
ESTIMATOR_METHODS = {"fit", "fit_transform", "transform", "score", "predict", "predict_proba"}
REPEATING_CALLS = {"map", "optimize", "minimize", "fmin"}  # call the function they are given over and over
EVAL_METHODS = {"score", "predict", "predict_proba", "decision_function"}
EVAL_SUFFIXES = ("_score", "_error", "_loss")  # sklearn.metrics naming
# sklearn.preprocessing functions that learn statistics from the whole array they are given
SCALE_FUNCS = {"scale", "minmax_scale", "maxabs_scale", "robust_scale", "quantile_transform", "power_transform"}
AGG_METHODS = {"transform", "agg", "aggregate"}  # groupby(...).transform("mean") and friends
_UNKNOWN_FIT = {
    "fit_transform": ("preproc", "<unknown transformer>"),
    "fit_resample": ("oversample", "<unknown sampler>"),
}


def _fit_category(method, cls):
    """(category, class label) of a fit-like call; unknown classes are classified by method name."""
    cat = category_of(cls)
    if cat or method not in _UNKNOWN_FIT:
        return cat, cls
    return _UNKNOWN_FIT[method][0], cls or _UNKNOWN_FIT[method][1]


def _slice_piece(node):
    """`x[a:b]`, `x.iloc[b:]`, `x[i[:b]]` -> (base, (lower, upper)); None if there is no usable slice."""
    tree = copy.deepcopy(node)
    for part in ast.walk(tree):
        if isinstance(part, ast.Slice) and part.step is None:
            zero = isinstance(part.lower, ast.Constant) and part.lower.value == 0
            lower = None if zero or part.lower is None else ast.dump(part.lower)
            upper = None if part.upper is None else ast.dump(part.upper)
            if lower or upper:
                part.lower = part.upper = None
                return ("slice", ast.dump(tree)), (lower, upper)
    return None


def _mask_piece(node):
    """`x[m]`, `x[~m]`, `x[col >= v]` -> (base and condition, is_negated); None otherwise."""
    if not isinstance(node, ast.Subscript):
        return None
    index, negated = copy.deepcopy(node.slice), False
    if isinstance(index, ast.UnaryOp) and isinstance(index.op, ast.Invert):
        index, negated = index.operand, True
    elif isinstance(index, ast.Compare) and len(index.ops) == 1:
        opposite = {ast.GtE: ast.Lt, ast.LtE: ast.Gt, ast.NotEq: ast.Eq}.get(type(index.ops[0]))
        if opposite:
            index.ops, negated = [opposite()], True
    elif not isinstance(index, ast.Name):
        return None
    return ("mask", ast.dump(node.value), ast.dump(index)), negated


def _held_out_name(name):
    return name.lower().startswith(("te", "val", "x_te", "x_val")) or "test" in name.lower() or "hold" in name.lower()


def _query_piece(node):
    """`x.query("col < v")` -> the same key / polarity as the mask `x[col < v]`."""
    f = node.func if isinstance(node, ast.Call) else None
    if not (isinstance(f, ast.Attribute) and f.attr == "query" and node.args):
        return None
    text = getattr(node.args[0], "value", None)
    try:
        condition = ast.parse(text, mode="eval").body if isinstance(text, str) else None
    except SyntaxError:  # pandas query syntax that is not Python (backticks, @variables)
        return None
    return _mask_piece(ast.Subscript(value=f.value, slice=condition)) if condition else None


def _piece(node):
    """(key, data) if `node` selects a part of an array that could be one side of a hand-written split."""
    return _slice_piece(node) or _mask_piece(node) or _query_piece(node)


# --------------------------------------------------------------------------- graph building
class _Builder(ast.NodeVisitor):
    def __init__(self, tree):
        self.g = nx.DiGraph()
        self.cur, self.gcur = {}, None  # current scope; enclosing scope while a function is inlined
        self.objcls = {}  # variable -> class name of the object last assigned to it
        defs = (ast.FunctionDef, ast.AsyncFunctionDef)
        self.funcs = {n.name: n for n in tree.body if isinstance(n, defs)}
        self.scale_names, self.prep_modules = {}, set()  # local alias -> function; aliases of sklearn.preprocessing
        self.numpy_names = set()  # min / max imported from numpy; the builtins are not data statistics
        self.parts = None  # per-element sources when the last inlined function returned a tuple
        self.pieces = {}  # base array -> parts of it assigned to names so far (hand-written splits)
        self.numpy_modules = set()
        self.sequences = {}  # name bound to a list / tuple literal -> [(sources, element)]
        self.samples = {}  # name -> (base name, sources) for `name = base.sample(...)`
        self.subsets = {}  # name -> base name for rows selected out of another frame
        self.loops = []  # one record per enclosing non-CV loop: did it fit, and did it score held-out data
        self._scan_imports(tree)
        self.methods = {
            (c.name, m.name): m for c in tree.body if isinstance(c, ast.ClassDef) for m in c.body if isinstance(m, defs)
        }
        self.ret_stack = []  # one set of returned sources per active inline; its length is the inline depth
        self.loop_depth = 0  # >0 while inside a CV loop body
        self.n = 0

    def _scan_imports(self, tree):
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                self.numpy_modules |= {a.asname or a.name for a in n.names if a.name == "numpy"}
            if not isinstance(n, ast.ImportFrom):
                continue
            for a in n.names:
                if n.module == "sklearn.preprocessing" and a.name in SCALE_FUNCS:
                    self.scale_names[a.asname or a.name] = a.name
                elif n.module == "numpy":
                    self.numpy_names.add(a.asname or a.name)
                elif n.module == "sklearn" and a.name == "preprocessing":
                    self.prep_modules.add(a.asname or a.name)

    def _new(self, **attrs):
        nid = f"n{self.n}"
        self.n += 1
        self.g.add_node(nid, **attrs)
        return nid

    def _node(self, kind, srcs, lineno, **attrs):
        """Add an operation node fed by `srcs`; returns {node} so callers can chain it as a source."""
        nid = self._new(kind=kind, lineno=lineno, **attrs)
        self.g.add_edges_from((s, nid) for s in srcs)
        return {nid}

    def _read(self, name):
        if name in self.cur:
            return self.cur[name]
        if self.gcur is not None and name in self.gcur:
            return self.gcur[name]
        self.cur[name] = self._new(kind="var", name=name, lineno=0)
        return self.cur[name]

    def _assign(self, name, srcs, lineno):
        (nid,) = self._node("var", srcs, lineno, name=name)
        self.cur[name] = nid
        return nid

    @staticmethod
    def _fname(f):
        return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None

    def _recv_class(self, recv):
        if isinstance(recv, ast.Name):
            return self.objcls.get(recv.id)
        if isinstance(recv, ast.Call):
            name = self._fname(recv.func)
            return "Pipeline" if name == "make_pipeline" else name
        return None

    # ---- expressions: return the graph nodes the expression's value depends on
    def _expr(self, node):
        if isinstance(node, ast.Name):
            return {self._read(node.id)} if isinstance(node.ctx, ast.Load) else set()
        if isinstance(node, ast.Call):
            return self._call(node)
        if isinstance(node, ast.NamedExpr):  # (z := scaler.fit_transform(x))
            srcs = self._expr(node.value)
            self.objcls[node.target.id] = self._recv_class(node.value) if isinstance(node.value, ast.Call) else None
            self._assign(node.target.id, srcs, node.lineno)
            return srcs
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            return self._comprehension(node)
        return set().union(*(self._expr(ch) for ch in ast.iter_child_nodes(node)))

    def _comprehension(self, node):
        """A comprehension is a loop: fitting and scoring the test set inside one is the same reuse."""
        srcs, is_cv = set(), False
        for gen in node.generators:
            source = self._expr(gen.iter)
            srcs |= source
            is_cv |= any(self.g.nodes[s]["kind"] == "cv_split" for s in source)
            for name in self._targets(gen.target):
                self._assign(name, source, node.lineno)
        self._open_loop(is_cv)
        conditions = [c for gen in node.generators for c in gen.ifs]
        elements = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        for expr in (*conditions, *elements):
            srcs |= self._expr(expr)
        self._close_loop(is_cv)
        return srcs

    def _call(self, node):
        fname, ln = self._fname(node.func), node.lineno
        arg_list = self._arguments(node, fname)
        kw_map = {k.arg: self._expr(k.value) for k in node.keywords}
        args = set().union(*arg_list, *kw_map.values())
        if isinstance(node.func, ast.Name) and fname in self.funcs:
            return self._inline(self.funcs[fname], arg_list, kw_map, ln)
        recv = node.func.value if isinstance(node.func, ast.Attribute) else None
        recv_srcs = self._expr(recv) if recv is not None else set()
        cls = self._recv_class(recv) if recv is not None else None
        if (cls, fname) in self.methods:
            return self._inline(self.methods[cls, fname], arg_list, kw_map, ln, bound=recv_srcs, cls=cls)
        if self.loops:
            self._watch_loop(fname, recv, args, ln)
        out = self._sklearn_node(node, fname, cls, recv, args)
        if fname == "fit" and recv is not None and (out is None or cls in SEARCH_CV):
            self._node("model_fit", args, ln, name=f"{cls or 'model'}.fit", cls=cls or "model")
        return out or self._data_node(node, fname, recv, args, recv_srcs)

    def _data_node(self, node, fname, recv, args, recv_srcs):
        """Node for a call that is not an estimator (concat, scaling function, statistic); else its inputs."""
        out = self._concat_node(node, fname, args) or self._scale_node(node, args)
        return out or self._stat_node(node, fname, recv, args | recv_srcs) or args | recv_srcs

    def _arguments(self, node, fname):
        """Sources of the positional arguments. A function handed to `map` / `optimize` runs repeatedly: a loop."""
        repeats = fname in REPEATING_CALLS
        if repeats:
            self._open_loop(False)
        sources = [self._argument(node.func, a) for a in node.args]
        if repeats:
            for a in node.args:
                if isinstance(a, ast.Name) and a.id in self.funcs:
                    self._inline(self.funcs[a.id], [], {}, node.lineno)
            self._close_loop(False)
        return sources

    def _argument(self, func, arg):
        """Sources of one call argument. `model.score(x[800:], ...)` gets a node of its own, so that pairing it with
        the other half later makes it part of a split."""
        srcs = self._expr(arg)
        if not (isinstance(func, ast.Attribute) and func.attr in ESTIMATOR_METHODS and _piece(arg)):
            return srcs
        name = f"<{ast.dump(arg)}>"
        self._assign(name, srcs, arg.lineno)
        self._note_piece(name, arg, srcs, arg.lineno)
        return {self.cur[name]}

    def _watch_loop(self, fname, recv, args, lineno):
        if fname == "fit" and recv is not None:
            for loop in self.loops:
                loop["fit"] = True
        if fname not in EVAL_METHODS and not str(fname).endswith(EVAL_SUFFIXES):
            return
        splits = {
            self.g.nodes[a]["holdout"]
            for s in args
            for a in nx.ancestors(self.g, s) | {s}
            if "holdout" in self.g.nodes[a]
        }
        for loop in self.loops:
            # a split made inside the loop gives every iteration its own test set: that is repeated evaluation
            if any(int(split[1:]) < loop["start"] for split in splits):
                loop["eval"] = lineno

    def _open_loop(self, is_cv):
        if not is_cv:
            self.loops.append({"start": self.n, "fit": False, "eval": None})
        self.loop_depth += is_cv

    def _close_loop(self, is_cv):
        self.loop_depth -= is_cv
        if not is_cv:
            loop = self.loops.pop()
            if loop["fit"] and loop["eval"]:
                self._node("test_reuse", set(), loop["eval"], name="loop")

    def _loop_body(self, node, is_cv):
        self._open_loop(is_cv)
        for st in node.body:
            self.visit(st)
        self._close_loop(is_cv)
        for st in node.orelse:
            self.visit(st)

    def _sklearn_node(self, node, fname, cls, recv, args):
        """Node for a split, cross-validation or estimator fit call, else None."""
        ln = node.lineno
        if fname == "train_test_split":
            return self._node("split", args, ln, name=fname)
        if fname in CV_FUNCS:
            return self._node("cv_eval", args, ln, name=fname)
        if recv is None:
            return None
        if fname == "split" and cls in CV_SPLITTERS:
            return self._node("cv_split", args, ln, name=f"{cls}.split")
        if fname == "fit" and cls in SEARCH_CV:
            return self._node("cv_eval", args, ln, name=f"{cls}.fit")
        return self._fit_call(node, fname, cls, recv, args) if fname in FIT_KINDS else None

    def _concat_node(self, node, fname, args):
        """pd.concat([df, rare, rare]): the same rows appear twice, so a later split puts copies on both sides."""
        if fname != "concat" or not node.args or any(k.arg == "axis" for k in node.keywords):
            return None
        names = self._listed_names(node.args[0])
        repeated = len(names) != len(set(names)) or any(self.subsets.get(n) in names for n in names)
        if not repeated:
            return None
        attrs = {"cls": "concat", "category": "oversample", "flow_only": True, "supervised": False}
        return self._node("fit_transform", args, node.lineno, name="concat of repeated rows", **attrs)

    def _listed_names(self, node):
        """Names in `[a, b]`, `[a] + [b] * 3` and the like, repeated as often as they appear."""
        if isinstance(node, ast.Name):
            return [node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [name for e in node.elts for name in self._listed_names(e)]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self._listed_names(node.left) + self._listed_names(node.right)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return self._listed_names(node.left) * 2
        return []

    def _scale_node(self, node, args):
        func = self._scale_func(node.func)
        if not func or self._row_wise(node):
            return None
        name = f"sklearn.preprocessing.{func}"
        attrs = {"cls": func, "category": "preproc", "in_cv_loop": self.loop_depth > 0, "supervised": False}
        return self._node("fit_transform", args, node.lineno, name=name, **attrs)

    def _stat_node(self, node, fname, recv, srcs):
        """Node for a pandas / numpy statistic over rows, else None."""
        stat = fname
        if fname in AGG_METHODS and recv is not None and node.args and isinstance(node.args[0], ast.Constant):
            stat = node.args[0].value
        builtin = recv is None and stat in ("min", "max") and stat not in self.numpy_names
        if stat not in STAT_FUNCS or builtin or self._row_wise(node):
            return None
        attrs = {"name": f"pandas/numpy .{stat}()", "cls": f".{stat}()", "category": "preproc", "flow_only": True}
        return self._node("stat", srcs, node.lineno, **attrs)

    def _scale_func(self, f):
        if isinstance(f, ast.Name):
            return self.scale_names.get(f.id)
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in self.prep_modules:
            return f.attr if f.attr in SCALE_FUNCS else None
        return None

    @staticmethod
    def _row_wise(node):
        """axis=1 computes each row from itself, so it cannot carry information between rows."""
        return any(
            k.arg == "axis" and isinstance(k.value, ast.Constant) and k.value.value in (1, "columns")
            for k in node.keywords
        )

    def _fit_call(self, node, fname, cls, recv, args):
        """Node for a fit/fit_transform/fit_resample call on a recognised estimator, else None."""
        cat, cls = _fit_category(fname, cls)
        if not cat:
            return None
        supervised = len(node.args) >= 2 or any(k.arg == "y" for k in node.keywords)
        out = self._node(
            fname,
            args,
            node.lineno,
            name=f"{cls}.{fname}",
            cls=cls,
            category=cat,
            in_cv_loop=self.loop_depth > 0,
            supervised=supervised,
        )
        if isinstance(recv, ast.Name):  # the object's state now depends on this fit
            self._assign(recv.id, out, node.lineno)
        return out

    def _inline(self, fdef, arg_list, kw_map, ln, bound=None, cls=None):
        """Analyse a local function/method body at its call site, binding parameters to the arguments."""
        if len(self.ret_stack) >= MAX_INLINE_DEPTH:
            return set().union(*arg_list, *kw_map.values(), bound or set())
        positional = ([bound] if bound is not None else []) + arg_list
        saved, saved_g, saved_self = self.cur, self.gcur, self.objcls.get("self")
        self.objcls["self"] = cls  # lets self.other_method() be followed
        self.gcur = saved if saved_g is None else {**saved_g, **saved}
        self.cur = {}
        for i, param in enumerate(a.arg for a in fdef.args.args):
            self._assign(param, positional[i] if i < len(positional) else kw_map.get(param, set()), ln)
        self.ret_stack.append((set(), None))
        for st in fdef.body:
            self.visit(st)
        self.cur, self.gcur, self.objcls["self"] = saved, saved_g, saved_self
        out, self.parts = self.ret_stack.pop()
        return out

    # ---- statements
    def _targets(self, t):
        if isinstance(t, ast.Name):
            return [t.id]
        if isinstance(t, (ast.Tuple, ast.List)):
            return [n for e in t.elts for n in self._targets(e)]
        if isinstance(t, (ast.Subscript, ast.Attribute)):
            while isinstance(t, (ast.Subscript, ast.Attribute)):
                t = t.value
            return [t.id] if isinstance(t, ast.Name) else []
        return []

    def visit_Assign(self, node):
        self.parts = None
        srcs = self._expr(node.value)
        call = node.value if isinstance(node.value, ast.Call) else None
        parts = self.parts if call else None  # set if the value is a local helper that returned a tuple
        if isinstance(node.value, ast.Name):
            parts = self.sequences.get(node.value.id)
        cls = self._recv_class(call) if call else None
        for t in node.targets:
            if isinstance(t, ast.Name):
                self.objcls[t.id] = cls  # also clears a stale class when the name is rebound
            if self._unpack(t, call, srcs, parts, node.lineno) or self._pairwise(t, node.value):
                continue
            self._bind(t, srcs, node.lineno)
            if isinstance(t, ast.Name):
                self._note_rows(t.id, node.value, srcs, node.lineno)

    def _note_rows(self, name, value, srcs, lineno):
        """Remember how `name` was carved out of other data: it matters for hand-written splits and concat."""
        self._note_piece(name, value, srcs, lineno)
        self.sequences.pop(name, None)
        if isinstance(value, (ast.List, ast.Tuple)):
            self.sequences[name] = [(self._expr(e), e) for e in value.elts]
        self._note_sample(name, value, srcs, lineno)
        base = self._row_subset_of(value)
        if base and base != name:
            self.subsets[name] = base

    def _note_sample(self, name, value, srcs, lineno):
        """`tr = x.sample(frac=.8)` followed by `te = x.drop(tr.index)` (or `~x.index.isin(tr.index)`)."""
        f = value.func if isinstance(value, ast.Call) else None
        if isinstance(f, ast.Attribute) and f.attr == "sample" and isinstance(f.value, ast.Name):
            self.samples[name] = (f.value.id, srcs)
            return
        dump = ast.dump(value)
        for sampled, (base, sampled_srcs) in list(self.samples.items()):
            rest = f"id='{sampled}'" in dump and "attr='index'" in dump and f"id='{base}'" in dump
            if rest and sampled in self.cur and name != sampled:
                train = {"var": self.cur[sampled], "srcs": sampled_srcs, "split": None}
                self._join(train, {"var": self.cur[name], "srcs": srcs, "split": None}, True, lineno)
                del self.samples[sampled]

    def _row_subset_of(self, value):
        """Base name if `value` picks rows out of one frame: `x[mask]`, `x.loc[..]`, `x.sample()`, `x.query()`."""
        if isinstance(value, ast.Call):
            f = value.func
            return self._root_name(f.value) if isinstance(f, ast.Attribute) and f.attr in ("sample", "query") else None
        if isinstance(value, ast.Subscript) and isinstance(value.slice, (ast.Compare, ast.BinOp, ast.UnaryOp)):
            return self._root_name(value.value)
        return None

    @staticmethod
    def _root_name(node):
        while isinstance(node, ast.Attribute):
            node = node.value
        return node.id if isinstance(node, ast.Name) else None

    def _pairwise(self, t, value):
        """`tr, te = x[:k], x[k:]`: bind element by element. False if the shapes do not line up."""
        sequences = (ast.Tuple, ast.List)
        if not (isinstance(t, sequences) and isinstance(value, sequences) and len(t.elts) == len(value.elts)):
            return False
        for target, element in zip(t.elts, value.elts, strict=True):
            srcs = self._expr(element)
            self._bind(target, srcs, value.lineno)
            if isinstance(target, ast.Name):
                self._note_rows(target.id, element, srcs, value.lineno)
        return True

    def _note_piece(self, name, value, srcs, lineno):
        """Names holding complementary parts of one array (adjacent slices, opposite masks) are a split."""
        found = _piece(value)
        if not found:
            return
        key, data = found
        new = {"var": self.cur[name], "srcs": srcs, "data": data, "name": name, "split": None}
        others = self.pieces.setdefault(key, [])
        for old in others:
            pair = self._slice_pair(old, new) if key[0] == "slice" else self._mask_pair(old, new)
            if pair:
                self._join(*pair, lineno)
                break
        others.append(new)

    @staticmethod
    def _slice_pair(a, b):
        """(train, test, test_is_final) for adjacent slices, else None. A middle slice is validation, not test."""
        for first, second in ((a, b), (b, a)):
            boundary = first["data"][1]
            if boundary is not None and boundary == second["data"][0]:
                return first, second, second["data"][1] is None
        return None

    @staticmethod
    def _mask_pair(a, b):
        """Which side is the test set cannot be known from a mask: go by the variable names, else the negated one."""
        if a["data"] == b["data"]:
            return None
        named = [p for p in (a, b) if _held_out_name(p["name"])]
        test = named[0] if len(named) == 1 else (a if a["data"] else b)
        return (b if test is a else a), test, True

    def _join(self, train, test, final, lineno):
        split = train["split"] or test["split"]
        sources = train["srcs"] | test["srcs"]
        if split is None:
            (split,) = self._node("split", sources, lineno, name="manual split")
        for piece, part in ((train, "train"), (test, "test")):
            if piece["split"] is None:  # a middle slice keeps the role it got first
                piece["split"] = split
                self.g.add_edge(split, piece["var"])
                self._mark(piece["var"], part, split, final)

    def _mark(self, var, part, split, final=True):
        """Record which side of which split a variable is. Only an outermost split's test side is held out."""
        self.g.nodes[var]["split_part"] = part
        if (
            part == "test"
            and final
            and not any(self.g.nodes[a]["kind"] == "split" for a in nx.ancestors(self.g, split))
        ):
            self.g.nodes[var]["holdout"] = split

    def _unpack(self, t, call, srcs, parts, lineno):
        """Element-wise assignment for `a, b = <split>`, `a, b = helper()` or `a, b = parts`."""
        if not isinstance(t, (ast.Tuple, ast.List)) or not (call or parts):
            return False
        if call and self._is_split(call, srcs):
            self._unpack_split(t, srcs, lineno, alternating=True)
        elif call and self._is_numpy_split(call):
            split = self._node("split", srcs, lineno, name="np.split")
            self._unpack_split(t, split, lineno, alternating=False)
        elif parts and len(parts) == len(t.elts):
            for e, (found, expr) in zip(t.elts, parts, strict=True):
                if isinstance(e, ast.Name):
                    self._assign(e.id, found, lineno)
                    self._note_piece(e.id, expr, found, lineno)
        else:
            return False
        return True

    def _is_split(self, call, srcs):
        """train_test_split called here, or handed straight through by a helper."""
        if self._fname(call.func) == "train_test_split":
            return True
        return bool(srcs) and all(self.g.nodes[s]["kind"] == "split" for s in srcs)

    def _is_numpy_split(self, call):
        """np.split(x, [i, j]) over rows."""
        f = call.func
        return (
            isinstance(f, ast.Attribute)
            and f.attr in ("split", "array_split")
            and isinstance(f.value, ast.Name)
            and f.value.id in self.numpy_modules
            and len(call.args) == 2
            and isinstance(call.args[1], (ast.List, ast.Tuple))
            and not any(k.arg == "axis" and getattr(k.value, "value", None) != 0 for k in call.keywords)
        )

    def _unpack_split(self, t, srcs, lineno, alternating):
        """train_test_split outputs alternate train/test; np.split gives train, [validation...], test."""
        (split,) = srcs
        for idx, e in enumerate(t.elts):
            if not isinstance(e, ast.Name):
                continue
            var = self._assign(e.id, srcs, lineno)
            test = idx % 2 == 1 if alternating else idx > 0
            self._mark(var, "test" if test else "train", split, alternating or idx == len(t.elts) - 1)

    def _bind(self, t, srcs, lineno):
        # X[col] = ... / X.attr = ... mutates the existing variable
        is_item = isinstance(t, (ast.Subscript, ast.Attribute))
        for name in self._targets(t):
            prior = {self.cur[name]} if is_item and name in self.cur else set()
            self._assign(name, srcs | prior, lineno)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.visit_Assign(ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node))

    def visit_Call(self, node):
        """Calls reached by generic traversal (if/while tests, with items) must be analysed too."""
        self._expr(node)

    def visit_NamedExpr(self, node):
        self._expr(node)

    def visit_AugAssign(self, node):
        for name in self._targets(node.target):
            self._assign(name, self._expr(node.value) | {self._read(name)}, node.lineno)

    def visit_Expr(self, node):
        self._expr(node.value)

    def visit_Return(self, node):
        parts = None
        if isinstance(node.value, ast.Tuple):  # keep positions, so `train, test = helper()` stays distinct
            parts = [(self._expr(e), e) for e in node.value.elts]
            srcs = set().union(*(found for found, _ in parts))
        else:
            srcs = self._expr(node.value) if node.value else set()
        if self.ret_stack:
            self.ret_stack[-1] = (self.ret_stack[-1][0] | srcs, parts)

    def visit_FunctionDef(self, node):
        """Bodies are analysed only when called (see _inline)."""

    visit_AsyncFunctionDef = visit_ClassDef = visit_FunctionDef

    def visit_For(self, node):
        srcs = self._expr(node.iter)
        for name in self._targets(node.target):
            self._assign(name, srcs, node.lineno)
        self._loop_body(node, any(self.g.nodes[s]["kind"] == "cv_split" for s in srcs))

    def visit_While(self, node):
        self._expr(node.test)
        self._loop_body(node, False)


# --------------------------------------------------------------------------- rules
def _nodes(g, *kinds):
    return [n for n, d in g.nodes(data=True) if d["kind"] in kinds]


def _fits(g, cats, kinds=FIT_KINDS):
    return [n for n, d in g.nodes(data=True) if d["kind"] in kinds and d.get("category") in cats]


def _var_inputs(g, n):
    return {p for p in g.predecessors(n) if g.nodes[p]["kind"] == "var"}


def _step_label(d):
    return f"{d['cls']}@L{d['lineno']}" if d["lineno"] else d["cls"]


def _at(d):
    return f"line {d['lineno']}" if d["lineno"] else "this step"


def _before_split_message(d, where):
    if d["kind"] == "stat":
        return 3, (
            f"{d['name']} at {_at(d)} computes a full-data statistic that flows into data split later "
            f"({where}); held-out rows influence the transformed values. (Heuristic: detected from the "
            f"data flow, not from a fitted estimator object.)"
        )
    cat = d["category"]
    msg = (
        f"{d['name']}() at {_at(d)} is fit on data that is split later ({where}); "
        f"its learned statistics include held-out rows."
    )
    if d.get("supervised"):
        msg += " It is supervised (receives y), so target information is baked into the transform."
    elif cat == "preproc":
        msg += (
            " (For plain scalers/imputers the practical inflation is usually small, "
            "but the evaluation is still invalid.)"
        )
    return SEVERITY[cat] + (d.get("supervised") and cat == "preproc"), msg


def _rule_before_split(g, cats, kinds=FIT_KINDS):
    """Flag fits whose data is split afterwards (the fit does not descend from a split)."""
    split_ancestors = {S: nx.ancestors(g, S) for S in _nodes(g, "split")}
    out = []
    for F in _fits(g, cats, kinds):
        d = g.nodes[F]
        if any(g.nodes[a]["kind"] in ("split", "cv_split") for a in nx.ancestors(g, F)):
            continue  # fit happens on already-split data
        inputs = _var_inputs(g, F)
        # statistic nodes must flow into the split; fitted estimators also count when they share its input data
        shares_input = not d.get("flow_only")
        hit = next((S for S, anc in split_ancestors.items() if F in anc or (shares_input and inputs & anc)), None)
        if hit is None:
            continue
        s = g.nodes[hit]
        where = _at(s) if s["lineno"] else f"step '{s['name']}'"
        sev, msg = _before_split_message(d, where)
        out.append(
            Finding(
                LAYER,
                _step_label(d),
                LTYPE[d["category"]],
                sev,
                msg,
                "Split first, fit on the training part only, then transform validation/test "
                "(or put the step inside an sklearn Pipeline and fit the Pipeline on train).",
            )
        )
    return out


def rule_fit_on_test(g):
    """A learning step whose input descends from the TEST output of train_test_split."""
    return [
        Finding(
            LAYER,
            _step_label(d),
            "fit-on-test-data",
            4,
            f"{d['name']}() at line {d['lineno']} is fit on data derived from the test partition of "
            f"train_test_split; the model/preprocessor learns from held-out rows.",
            "Fit only on the training partition; use .transform() on the test partition.",
        )
        for F in _fits(g, CAT_FIT)
        for d in [g.nodes[F]]
        if any(g.nodes[a].get("split_part") == "test" for v in _var_inputs(g, F) for a in nx.ancestors(g, v) | {v})
    ]


def rule_model_fit_on_test(g):
    """Fitting a model or a search object (preprocessing steps have their own rule) on the held-out partition."""
    return [
        Finding(
            LAYER,
            _step_label(d),
            "fit-on-test-data",
            4,
            f"{d['name']}() at line {d['lineno']} is fit on data from the held-out test partition.",
            "Fit and tune on training data only; use the test set once, for scoring.",
        )
        for F in _nodes(g, "model_fit")
        for d in [g.nodes[F]]
        if any("holdout" in g.nodes[a] for a in nx.ancestors(g, F))
    ]


def rule_cv_leakage(g):
    fits = _fits(g, CAT_FIT)
    out = []
    for C in _nodes(g, "cv_split", "cv_eval"):
        c, anc = g.nodes[C], nx.ancestors(g, C)
        out += [
            Finding(
                LAYER,
                _step_label(d),
                "cv-preprocessing-leakage",
                SEVERITY[d["category"]],
                f"{d['name']}() at line {d['lineno']} is fit once on data that feeds the cross-validation "
                f"at line {c['lineno']} ({c['name']}); every validation fold influenced the fitted state.",
                "Fit the transform inside each fold: wrap it in a Pipeline and pass that to the CV call.",
            )
            for F in fits
            if F in anc
            for d in [g.nodes[F]]
        ]
    # a fit inside a CV loop must descend from the loop's cv_split node (i.e. use the fold's indices)
    fold_data = set().union(*(nx.descendants(g, c) for c in _nodes(g, "cv_split")))
    out += [
        Finding(
            LAYER,
            _step_label(d),
            "cv-loop-leakage",
            SEVERITY[d["category"]],
            f"{d['name']}() at line {d['lineno']} runs inside a CV loop but its input does not depend on "
            f"the fold's train indices, so it is fit on the full data each iteration.",
            "Index the data with the fold's train indices before fitting.",
        )
        for F in fits
        for d in [g.nodes[F]]
        if d.get("in_cv_loop") and not _var_inputs(g, F) & fold_data
    ]
    return out


def rule_test_reuse(g):
    lines = sorted({g.nodes[n]["lineno"] for n in _nodes(g, "test_reuse")})
    return [
        Finding(
            LAYER,
            f"loop@L{line}",
            "test-set-reuse",
            3,
            f"Line {line} scores the held-out partition inside a loop that also fits models. If any choice is made "
            f"from those scores, the reported test performance is optimistic.",
            "Choose with a validation split or cross-validation; score the test set once.",
        )
        for line in lines
    ]


RULES = [
    partial(_rule_before_split, cats=("preproc",), kinds=FIT_OR_STAT),
    rule_fit_on_test,
    *(partial(_rule_before_split, cats=(cat,)) for cat in ("selection", "target_encoding", "oversample")),
    rule_cv_leakage,
    rule_test_reuse,
    rule_model_fit_on_test,
]


def run_rules(g):
    return [f for rule in RULES for f in rule(g)]


# --------------------------------------------------------------------------- entry points
def build_graph_from_source(source: str):
    tree = ast.parse(source)
    builder = _Builder(tree)
    builder.visit(tree)
    return builder.g


def analyze_source(source: str, filename: str = "<source>") -> LayerResult:
    try:
        g = build_graph_from_source(source)
    except SyntaxError as e:
        return LayerResult.skipped(LAYER, f"{filename}: cannot parse ({e})")
    if not _nodes(g, "split", "cv_split", "cv_eval"):
        return LayerResult.skipped(
            LAYER,
            f"{filename}: no train_test_split / cross-validation call reached from "
            f"top-level code; nothing to order fits against.",
        )
    notes = [
        "Source analysis is straight-line: branches are not modelled and functions/methods are analysed only "
        "where called; pandas-level statistics are caught only by the .mean()/.std() flow heuristic."
    ]
    return LayerResult(LAYER, "ok", findings=run_rules(g), notes=notes)


def analyze_file(path: str) -> LayerResult:
    return analyze_source(Path(path).read_text(), path)


_STEP_KIND = {"select": "fit_transform", "target_encode": "fit_transform", "oversample": "fit_resample"}
_STEP_CAT = {
    "fit": "preproc",
    "fit_transform": "preproc",
    "select": "selection",
    "target_encode": "target_encoding",
    "oversample": "oversample",
}
_STEP_OPS = {"split", "transform"} | set(_STEP_CAT)
_OP_FOR_CAT = {"selection": "select", "target_encoding": "target_encode", "oversample": "oversample"}


def analyze_steps(steps) -> LayerResult:
    """steps: [(name, callable, op_type)] with op_type in split|fit|fit_transform|transform|select|target_encode|
    oversample. Steps form a chain; a fit step with no preceding split step is flagged."""
    g = nx.DiGraph()
    for i, (name, _fn, op) in enumerate(steps):
        if op not in _STEP_OPS:
            raise ValueError(f"unknown op_type {op!r} for step {name!r}")
        attrs = {"kind": _STEP_KIND.get(op, op), "name": name, "cls": name, "lineno": 0}
        if op in _STEP_CAT:
            attrs.update(category=_STEP_CAT[op], supervised=op in ("select", "target_encode"))
        g.add_node(i, **attrs)
        if i:
            g.add_edge(i - 1, i)
    if not _nodes(g, "split"):
        return LayerResult.skipped(LAYER, "no 'split' step declared; cannot order fits against a split.")
    return LayerResult(LAYER, "ok", findings=run_rules(g))


def analyze_pipeline(pipeline) -> LayerResult:
    """Lower an sklearn Pipeline/ColumnTransformer to steps behind a prepended split step. A Pipeline object has no
    split of its own, so this ASSUMES pipeline.fit() is given training data only."""
    from sklearn.compose import ColumnTransformer  # lazy: source analysis needs no sklearn
    from sklearn.pipeline import Pipeline

    steps = [("train_test_split", None, "split")]

    def walk(obj):
        if isinstance(obj, Pipeline):
            for _name, step in obj.steps:
                walk(step)
        elif isinstance(obj, ColumnTransformer):
            for _name, step, _cols in obj.transformers:
                if not isinstance(step, str):  # "drop" / "passthrough"
                    walk(step)
        else:
            cls = type(obj).__name__
            steps.append((cls, obj, _OP_FOR_CAT.get(category_of(cls), "fit_transform")))

    walk(pipeline)
    res = analyze_steps(steps)
    res.notes.append("Assumed pipeline.fit() receives training data only; a Pipeline object cannot prove it.")
    return res
