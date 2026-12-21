"""Core references are independent, write-once snapshots. Drafts stay in place."""

import json
import re
import shutil
import time

from fastapi import HTTPException


class Library:
    def __init__(self, root):
        self.root = root
        self.cores = root / "cores"
        self.preference = root / "preload.json"

    def entries(self):
        items = []
        for root, core in [(self.cores, True), (self.root, False)]:
            for p in sorted(root.glob("*.npz"), reverse=True):
                if not re.fullmatch("[A-Za-z0-9_-]+", p.stem):
                    continue
                try:
                    info = json.loads(p.with_suffix(".json").read_text())
                    o = info["options"]
                    s = info["status"]
                    name = (
                        info.get("title")
                        or f"{o['session'][:15]} · {o['near']:g}–{o['far']:g} m · {s['keyframes']} frames · {s['loops']} loops"
                    )
                    if p.stem.startswith("preview"):
                        name = "Preview · " + name
                    items.append(
                        dict(
                            id=p.stem,
                            title=name,
                            core=core,
                            parent=o.get("atlas"),
                            session=o["session"],
                            near=o["near"],
                            far=o["far"],
                            keyframes=s["keyframes"],
                            loops=s["loops"],
                            source=info.get("source"),
                        )
                    )
                except (KeyError, ValueError, OSError, TypeError):
                    continue
        return items

    def path(self, name):
        for entry in self.entries():
            if entry["id"] == name:
                return (self.cores if entry["core"] else self.root) / (name + ".npz")
        raise HTTPException(404, "Unknown map")

    def promote(self, source, title):
        title = title.strip()
        if not title:
            raise HTTPException(422, "Give the core a name")
        if any(e["core"] and e["title"].casefold() == title.casefold() for e in self.entries()):
            raise HTTPException(409, "Choose a unique core name")
        src = self.path(source)
        if src.parent == self.cores:
            raise HTTPException(409, "Already a core")
        self.cores.mkdir(parents=True, exist_ok=True)
        name = f"core-{time.time_ns()}"
        dest = self.cores / (name + ".npz")
        info = json.loads(src.with_suffix(".json").read_text())
        info.update(title=title, source=source)
        with dest.open("xb") as f, src.open("rb") as read:
            shutil.copyfileobj(read, f)
        dest.chmod(0o444)
        side = dest.with_suffix(".json")
        with side.open("x") as f:
            json.dump(info, f)
        side.chmod(0o444)
        return name

    def default(self):
        if self.preference.exists():
            return json.loads(self.preference.read_text())["core"]

    def preload(self, name):
        if name and self.path(name).parent != self.cores:
            raise HTTPException(422, "Choose a core")
        self.root.mkdir(parents=True, exist_ok=True)
        temp = self.preference.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(core=name)))
        temp.replace(self.preference)
