"""Coarse device label from the User-Agent. No IP address, and the raw string is
not kept, so this is a broad model name (e.g. "Pixel 7", "iPhone"), not an identifier."""
import re

_ANDROID = re.compile(r"Android [\d.]+; ?([^;)]+?)(?: Build/[^;)]*)?\)")
_PLACEHOLDER = {"", "K", "wv", "U"}          # frozen/stripped Android UAs carry no model


def parse_device(user_agent):
    ua = user_agent or ""
    model, kind = "Other", "other"
    m = _ANDROID.search(ua)
    if "iPhone" in ua:
        model, kind = "iPhone", "phone"
    elif "iPad" in ua:
        model, kind = "iPad", "tablet"
    elif m and m.group(1).strip() not in _PLACEHOLDER:
        model = m.group(1).strip()
        kind = "phone" if "Mobile" in ua else "tablet"
    elif "Android" in ua:
        model, kind = "Android device", "phone" if "Mobile" in ua else "tablet"
    elif "Windows NT" in ua:
        model, kind = "Windows PC", "desktop"
    elif "Macintosh" in ua:
        model, kind = "Mac", "desktop"
    elif "Linux" in ua or "X11" in ua:
        model, kind = "Linux PC", "desktop"
    return {"model": model[:60], "type": kind}


def device_counts(users):
    """For the researcher board: how many participants used each phone model and type."""
    models, types, n = {}, {}, 0
    for u in users:
        d = u.get("device")
        if not d:
            continue
        n += 1
        models[d["model"]] = models.get(d["model"], 0) + 1
        types[d["type"]] = types.get(d["type"], 0) + 1
    return {"n": n, "models": sorted(models.items(), key=lambda kv: (-kv[1], kv[0])),
            "types": sorted(types.items(), key=lambda kv: (-kv[1], kv[0]))}
