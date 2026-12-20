"""An offline control: identical pixels, different accessibility state."""

import argparse
import json
import sys

from playwright.sync_api import sync_playwright

from depthcodec import decode, encode


WIDTH, HEIGHT = 640, 480
PAGE = """
<style>button { width:130px; height:54px }</style>
<button aria-pressed="false">Mute</button><button disabled>Send</button>
<dialog aria-label="Review"><button autofocus>Cancel</button><button>Send</button></dialog>
"""


def snapshot(cdp, seq, time_ms):
    tree = cdp.send("Accessibility.getFullAXTree")["nodes"]
    selected = [n for n in tree if not n["ignored"] and n["role"]["value"] in ("button", "dialog")]
    ids = {n["nodeId"]: str(n["backendDOMNodeId"]) for n in selected}
    parents = {n["nodeId"]: n.get("parentId") for n in tree}
    nodes = {}
    for n in selected:
        quad = cdp.send("DOM.getBoxModel", {"backendNodeId": n["backendDOMNodeId"]})["model"]["border"]
        xs, ys = quad[::2], quad[1::2]
        states = {}
        for prop in n["properties"]:
            key, value = prop["name"], prop["value"].get("value")
            if key in ("focused", "disabled", "modal", "pressed"):
                states[key] = {"true": True, "false": False}.get(value, value)
        node = {
            "space": "ui", "source": "Chromium-AX", "role": n["role"]["value"],
            "label": n["name"]["value"], "states": states,
            "bounds": [min(xs) / WIDTH, min(ys) / HEIGHT, max(xs) / WIDTH, max(ys) / HEIGHT],
        }
        parent = n.get("parentId")
        while parent is not None and parent not in ids:
            parent = parents.get(parent)
        if parent is not None:
            node["parent"] = ids[parent]
        nodes[ids[n["nodeId"]]] = node
    return {"stream": "offline-ui", "seq": seq, "t_ms": time_ms, "nodes": nodes}


def capture():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page(offline=True, viewport={"width": WIDTH, "height": HEIGHT})
            page.set_content(PAGE)
            cdp = page.context.new_cdp_session(page)
            cdp.send("Accessibility.enable")
            first = page.screenshot()
            before = snapshot(cdp, 0, 0)
            page.get_by_role("button", name="Mute").evaluate("el => el.setAttribute('aria-pressed','true')")
            same_pixels = page.screenshot() == first
            after = snapshot(cdp, 1, 1)
            page.locator("dialog").evaluate("el => el.showModal()")
            modal = snapshot(cdp, 2, 2)
            return [before, after, modal], same_pixels, browser.version
        finally:
            browser.close()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="write JSONL packets to stdout")
    args = parser.parse_args()
    frames, identical, version = capture()
    previous = None
    packets = []
    for frame in frames:
        packet = encode(frame, previous)
        previous = decode(json.loads(json.dumps(packet)), previous)
        if previous != frame:
            raise RuntimeError("screen state was lost in transmission")
        packets.append(packet)
    before, after, modal = [f["nodes"] for f in frames]
    mute, = [key for key, n in before.items() if n["label"] == "Mute"]
    review, = [key for key, n in modal.items() if n["role"] == "dialog"]
    checks = {
        "identical_png": identical,
        "only_mute_changed": set(packets[1]["put"]) == {mute} and not packets[1]["remove"],
        "pressed_changed": before[mute]["states"]["pressed"] is False and after[mute]["states"]["pressed"] is True,
        "disabled_send": any(n["label"] == "Send" and n["states"].get("disabled") for n in before.values()),
        "background_removed": before.keys().isdisjoint(modal),
        "review_modal": modal[review]["label"] == "Review" and modal[review]["states"].get("modal"),
        "dialog_buttons": sorted(n["label"] for n in modal.values() if n.get("parent") == review) == ["Cancel", "Send"],
        "cancel_focused": any(n["label"] == "Cancel" and n["states"].get("focused") for n in modal.values()),
    }
    if not all(checks.values()):
        sys.exit(f"screen check failed: {checks}")
    if args.emit:
        for packet in packets:
            print(json.dumps(packet))
    else:
        print(json.dumps({"chromium": version, "checks": checks}, indent=2))


if __name__ == "__main__":
    run()
