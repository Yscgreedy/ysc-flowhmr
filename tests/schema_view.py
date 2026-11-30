"""A V3 node schema read back in the shape the old INPUT_TYPES snapshot recorded.

tests/schema_golden.json and the pinned I/O tables in test_motion_contract were
taken before the nodes moved to define_schema.  The migration is finished, so
the translator lives here, in the tests: a node class carries nothing of the old
shape, but comparing it with the recording still needs both sides written the
same way.  Fields read: display name, category, output flag, output types and
names, input order, every input's type and spec, and the declared hidden inputs.
"""

from comfy_api.latest import io

# finalize() adds these to every output node; the old INPUT_TYPES dicts never
# declared them, so the recording does not hold them.
_IMPLICIT_HIDDEN = {io.Hidden.prompt, io.Hidden.extra_pnginfo}


def v1_form(node_cls) -> dict:
    """The node's schema as the V1 dict it would have declared."""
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
