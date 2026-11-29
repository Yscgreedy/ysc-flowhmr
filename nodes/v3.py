"""The V1 -> V3 bridge the not-yet-migrated nodes go through.

ComfyUI's loader takes NODE_CLASS_MAPPINGS or comfy_entrypoint, never both
(nodes.py), so the registry can only hand out io.ComfyNode subclasses.
as_comfy_node() adapts one V1 class - INPUT_TYPES / RETURN_TYPES / CATEGORY /
FUNCTION - to that shape, and legacy_view() reads a V3 schema back in the V1
form tests/schema_golden.json was recorded in.  The parity test compares the two
for every node, which is what makes "the migration lost nothing" checkable
instead of a claim.

A field the bridge cannot express raises: a tooltip or a combo that quietly
disappears still runs, and nobody notices until a user asks where it went.
"""

from __future__ import annotations

import functools
import inspect

from comfy_api.latest import io

# The legacy option names each input kind may carry.  Anything outside the set
# has no V3 home, so the schema fails to build rather than dropping it.
_OPTIONS = {
    "BOOLEAN": ("default", "tooltip", "label_on", "label_off"),
    "INT": ("default", "min", "max", "step", "tooltip"),
    "FLOAT": ("default", "min", "max", "step", "tooltip"),
    "STRING": ("default", "tooltip", "multiline", "placeholder"),
    "COMBO": ("default", "tooltip"),
}
_SOCKET_OPTIONS = ("tooltip",)

# Types V3 ships a body for.  Every other name becomes io.Custom(name), which
# keeps the io_type string that links are validated on.
_BODIES = {
    "BOOLEAN": io.Boolean,
    "INT": io.Int,
    "FLOAT": io.Float,
    "STRING": io.String,
    "*": io.AnyType,
    "IMAGE": io.Image,
    "MASK": io.Mask,
    "LATENT": io.Latent,
}

# Hidden entries finalize() adds to every output node; they are not part of the
# legacy INPUT_TYPES contract and the golden file does not record them.
_IMPLICIT_HIDDEN = {io.Hidden.prompt, io.Hidden.extra_pnginfo}


@functools.cache
def _body(io_type: str) -> type:
    return _BODIES.get(io_type) or io.Custom(io_type)


def _widget_input(node_id, name, kind, options, optional):
    unknown = sorted(set(options) - set(_OPTIONS[kind]))
    if unknown:
        raise ValueError(f"{node_id}.{name}: {kind} has no option(s) {unknown}")
    values = dict(options)
    if kind == "STRING":
        values["multiline"] = bool(values.get("multiline", False))
    return _body(kind).Input(name, optional=optional, **values)


def _option_input(node_id, name, choices, options, optional):
    unknown = sorted(set(options) - set(_OPTIONS["COMBO"]))
    if unknown:
        raise ValueError(f"{node_id}.{name}: a combo has no option(s) {unknown}")
    return io.Combo.Input(name, options=list(choices), optional=optional, **options)


def _input(node_id, name, entry, optional):
    """One legacy INPUT_TYPES entry as the V3 input it describes."""
    if not isinstance(entry, (list, tuple)) or not entry:
        raise ValueError(f"{node_id}.{name}: {entry!r} is not a (type, options) pair")
    kind, rest = entry[0], tuple(entry[1:])
    if len(rest) > 1:
        raise ValueError(f"{node_id}.{name}: a pair takes two items, got {len(rest) + 1}")
    if rest and not isinstance(rest[0], dict):
        raise ValueError(f"{node_id}.{name}: options {rest[0]!r} is not a dict")
    options = dict(rest[0]) if rest else {}
    if isinstance(kind, (list, tuple)):
        return _option_input(node_id, name, kind, options, optional)
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"{node_id}.{name}: type {kind!r} is neither a name nor a list of choices")
    if kind in _OPTIONS:
        return _widget_input(node_id, name, kind, options, optional)
    unknown = sorted(set(options) - set(_SOCKET_OPTIONS))
    if unknown:
        raise ValueError(f"{node_id}.{name}: {kind} is a socket and has no option(s) {unknown}")
    return _body(kind).Input(name, optional=optional, **options)


def _hidden(node_id, raw):
    """The declared hidden inputs as (legacy kwarg name, Hidden member) pairs."""
    declared = []
    for name, entry in (raw or {}).items():
        kind = entry[0] if isinstance(entry, (list, tuple)) and entry else entry
        try:
            declared.append((name, io.Hidden(kind)))
        except ValueError:
            raise ValueError(
                f"{node_id}: hidden input {name!r} asks for {kind!r}, which V3 has no Hidden member for"
            ) from None
    return declared


def _outputs(node_id, v1_cls):
    types = tuple(getattr(v1_cls, "RETURN_TYPES", ()) or ())
    names = tuple(getattr(v1_cls, "RETURN_NAMES", ()) or ())
    if names and len(names) != len(types):
        raise ValueError(f"{node_id}: RETURN_NAMES has {len(names)} name(s) for {len(types)} RETURN_TYPES")
    flags = tuple(getattr(v1_cls, "OUTPUT_IS_LIST", ()) or ())
    if flags and len(flags) != len(types):
        raise ValueError(f"{node_id}: OUTPUT_IS_LIST has {len(flags)} flag(s) for {len(types)} RETURN_TYPES")
    flags = flags or (False,) * len(types)
    return [_body(kind).Output(name, is_output_list=bool(flag))
            for kind, name, flag in zip(types, names or types, flags)]


def _build_schema(v1_cls, node_id, display_name):
    raw = v1_cls.INPUT_TYPES()
    if not isinstance(raw, dict):
        raise TypeError(f"{node_id}: INPUT_TYPES returned {type(raw).__name__}, not a dict")
    unknown = sorted(set(raw) - {"required", "optional", "hidden"})
    if unknown:
        raise ValueError(f"{node_id}: INPUT_TYPES has section(s) {unknown}; V3 has required, optional, hidden")
    inputs = [_input(node_id, name, entry, section == "optional")
              for section in ("required", "optional")
              for name, entry in raw.get(section, {}).items()]
    hidden = _hidden(node_id, raw.get("hidden"))
    category = getattr(v1_cls, "CATEGORY", None)
    if not category:
        raise ValueError(f"{node_id}: no CATEGORY to put the node under")
    return io.Schema(
        node_id=node_id,
        display_name=display_name,
        category=category,
        description=getattr(v1_cls, "DESCRIPTION", "") or "",
        inputs=inputs,
        outputs=_outputs(node_id, v1_cls),
        hidden=[member for _, member in hidden],
        is_output_node=bool(getattr(v1_cls, "OUTPUT_NODE", False)),
        is_input_list=bool(getattr(v1_cls, "INPUT_IS_LIST", False)),
    )


def _node_output(node_id, result):
    """What a V1 FUNCTION returned, as a NodeOutput."""
    if result is None:
        return io.NodeOutput()
    if isinstance(result, io.NodeOutput):
        return result
    if isinstance(result, (tuple, list)):
        return io.NodeOutput(*result)
    if isinstance(result, dict):
        extra = dict(result)
        inner = extra.pop("result", ())
        if extra.keys() - {"ui"}:
            raise ValueError(f"{node_id}: a return dict has {sorted(extra)}; only ui and result map to V3")
        return io.NodeOutput(*inner, ui=extra.get("ui"))
    raise TypeError(f"{node_id}: {type(result).__name__} is not something a node returns")


def _call_v1(v1_cls, name, kwargs):
    """Call a legacy hook, giving it only the inputs its signature names."""
    method = getattr(v1_cls, name)
    parameters = inspect.signature(method).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return method(**kwargs)
    return method(**{key: value for key, value in kwargs.items() if key in parameters})


def as_comfy_node(v1_cls, display_name=None):
    """One V1 node class as an io.ComfyNode subclass, schema built on demand."""
    node_id = v1_cls.__name__
    if not callable(getattr(v1_cls, "INPUT_TYPES", None)):
        raise TypeError(f"{node_id}: a V1 node needs INPUT_TYPES")
    function = getattr(v1_cls, "FUNCTION", None)
    if not function or not callable(getattr(v1_cls, function, None)):
        raise TypeError(f"{node_id}: FUNCTION {function!r} is not a method of the class")

    def define_schema(cls) -> io.Schema:
        return _build_schema(v1_cls, node_id, display_name)

    def execute(cls, **kwargs) -> io.NodeOutput:
        declared = cls.V1_HIDDEN
        if declared is None:
            declared = cls.V1_HIDDEN = tuple(_hidden(node_id, v1_cls.INPUT_TYPES().get("hidden")))
        holder = cls.hidden
        for name, member in declared:
            kwargs[name] = getattr(holder, member.name) if holder is not None else None
        return _node_output(node_id, getattr(v1_cls(), function)(**kwargs))

    def hook(name):
        def call(cls, **kwargs):
            return _call_v1(v1_cls, name, kwargs)
        return classmethod(call)

    namespace = {
        "V1_CLASS": v1_cls,
        "V1_FUNCTION": function,
        "V1_HIDDEN": None,
        "define_schema": classmethod(define_schema),
        "execute": classmethod(execute),
    }
    for name, v3_name in (("VALIDATE_INPUTS", "validate_inputs"), ("IS_CHANGED", "fingerprint_inputs")):
        if hasattr(v1_cls, name):
            namespace[v3_name] = hook(name)
    return type(node_id, (io.ComfyNode,), namespace)


def legacy_view(node_cls) -> dict:
    """A V3 node class read back into the V1 shape the golden file records."""
    schema = node_cls.GET_SCHEMA()
    required, optional, inputs = [], [], {}
    for entry in schema.inputs:
        name = entry.id
        spec = entry.as_dict()
        choices = spec.pop("options", None)
        spec.pop("multiselect", None)
        kind = list(choices) if choices is not None else entry.get_io_type()
        if spec.get("multiline") is False:
            del spec["multiline"]
        if spec.pop("optional", False):
            optional.append(name)
        else:
            required.append(name)
        inputs[name] = [kind, spec] if spec else [kind]
    return {
        "display": schema.display_name,
        "category": schema.category,
        "output_node": schema.is_output_node,
        "return_types": [output.io_type for output in schema.outputs],
        "return_names": [output.display_name for output in schema.outputs],
        "input_order": [required, optional],
        "inputs": inputs,
        "hidden": [member.value for member in schema.hidden
                   if not (schema.is_output_node and member in _IMPLICIT_HIDDEN)],
    }
