"""Version 1: timestamped scene snapshots and changes, one JSON record per line."""

import argparse
import json
import math
import sys


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _validate_node(node, nodes):
    if not isinstance(node, dict) or not _text(node.get("source")):
        raise ValueError("every node needs a source")
    box = node.get("bounds")
    if not (isinstance(box, list) and len(box) == 4 and all(map(_number, box))
            and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError("bounds must be normalized [left, top, right, bottom]")
    space = node.get("space")
    if space not in ("physical", "ui", "depicted"):
        raise ValueError("unrecognized space")
    if "parent" in node:
        parent = node["parent"]
        if not _text(parent) or parent not in nodes:
            raise ValueError("missing parent")
        container = nodes[parent]
        if not isinstance(container, dict) or (space == "physical" and container.get("space") != "physical"):
            raise ValueError("physical observations cannot be inside screen content")
    if space == "depicted":
        anchor = nodes.get(node.get("parent"))
        if not isinstance(anchor, dict) or anchor.get("space") != "ui":
            raise ValueError("depicted content needs a UI container")
    if space != "physical":
        if "depth" in node:
            raise ValueError("screen content cannot carry camera depth")
        return
    depth = node.get("depth")
    if not isinstance(depth, dict):
        raise ValueError("physical observations require explicit depth or unknown")
    kind = depth.get("kind")
    if kind == "unknown":
        if "value" in depth:
            raise ValueError("unknown depth must not retain a value")
    elif kind in ("measured_z_mm", "reference_z_mm", "estimated_z_mm", "relative_near"):
        value = depth.get("value")
        if not _number(value) or (kind != "relative_near" and value <= 0):
            raise ValueError("invalid depth value")
    else:
        raise ValueError("unsupported depth kind")


def validate(frame):
    if not isinstance(frame, dict) or set(frame) != {"stream", "seq", "t_ms", "nodes"}:
        raise ValueError("expected stream, seq, t_ms and nodes")
    if not _text(frame["stream"]) or any(
        type(frame[k]) is not int or frame[k] < 0 for k in ("seq", "t_ms")
    ):
        raise ValueError("invalid stream, sequence or timestamp")
    nodes = frame["nodes"]
    if not isinstance(nodes, dict) or not all(map(_text, nodes)):
        raise ValueError("nodes must be keyed by nonempty IDs")
    for node in nodes.values():
        _validate_node(node, nodes)
    for key in nodes:
        seen = set()
        while key is not None:
            if key in seen:
                raise ValueError("cyclic scene hierarchy")
            seen.add(key)
            key = nodes[key].get("parent")


def _check_order(frame, previous):
    if frame["stream"] != previous["stream"]:
        raise ValueError("use a separate codec for each stream")
    if frame["seq"] <= previous["seq"] or frame["t_ms"] < previous["t_ms"]:
        raise ValueError("stale frame")


def _changed(old, node):
    # JSON booleans and numbers are distinct even though Python equates True and 1.
    return old != node or json.dumps(old, sort_keys=True) != json.dumps(node, sort_keys=True)


def encode(frame, previous=None, *, keyframe=False):
    """Return one packet. Previous, when supplied, is a validated full frame."""
    validate(frame)
    if previous is not None:
        _check_order(frame, previous)
    if previous is None or keyframe:
        return {"v": 1, **frame}
    old, new = previous["nodes"], frame["nodes"]
    return {
        "v": 1, "stream": frame["stream"], "seq": frame["seq"], "t_ms": frame["t_ms"],
        "base": previous["seq"],
        "put": {key: node for key, node in new.items() if _changed(old.get(key), node)},
        "remove": sorted(old.keys() - new.keys()),
    }


def decode(packet, previous=None):
    """Reject a broken chain rather than applying changes to the wrong scene."""
    if not isinstance(packet, dict) or type(packet.get("v")) is not int or packet["v"] != 1:
        raise ValueError("unsupported packet version")
    frame = packet.copy()
    del frame["v"]
    if "base" in frame:
        base = frame.pop("base")
        if previous is None or type(base) is not int or base != previous["seq"]:
            raise ValueError("missing delta base; wait for a keyframe")
        put, remove = frame.pop("put", None), frame.pop("remove", None)
        nodes = previous["nodes"].copy()
        if not isinstance(put, dict) or not isinstance(remove, list) or "nodes" in frame:
            raise ValueError("invalid node changes")
        if not all(map(_text, remove)) or len(set(remove)) != len(remove):
            raise ValueError("invalid removal list")
        if not set(remove) <= nodes.keys() or set(remove) & put.keys():
            raise ValueError("removed IDs must exist and cannot also be updated")
        for key in remove:
            del nodes[key]
        nodes.update(put)
        frame["nodes"] = nodes
    validate(frame)
    if previous is not None:
        _check_order(frame, previous)
    return frame


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("encode", "decode"))
    args = parser.parse_args()
    previous = None
    for i, line in enumerate(sys.stdin):
        try:
            record = json.loads(line, object_pairs_hook=_unique_keys)
            if args.mode == "encode":
                result = encode(record, previous, keyframe=i % 30 == 0)
                previous = record
            else:
                previous = result = decode(record, previous)
            print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)
        except ValueError as exc:
            parser.exit(1, f"line {i + 1}: {exc}\n")


if __name__ == "__main__":
    main()
