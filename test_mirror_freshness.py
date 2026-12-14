"""test_mirror_freshness.py: a backend mirror never answers from another index build.

Run: python test_mirror_freshness.py
No models, no network, no engines: a fake engine records what it is asked to hold.

The bug (#1): `index` without `--backend` rewrites the numpy index and leaves the
mirror alone, so `Index.search` mapped the mirror's ids into the new chunk list.
These checks pin the sidecar that records which build a mirror came from, and the
refill that runs when the sidecar does not match the index just loaded.
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vault_recall as vr  # noqa: E402

FAILS = []


def chk(label, cond):
    print(("  ok   " if cond else "  FAIL ") + label)
    if not cond:
        FAILS.append(label)


class FakeEngine:
    """Stands in for a backend: remembers the meta it was handed."""

    name = "fake"

    def __init__(self):
        self.held = None
        self.refills = 0

    def replace_all(self, meta, vecs):
        self.held = list(meta)
        self.refills += 1


def load(dir_, meta, indexed_at, backend="fake", build_id=None):
    """An Index with a hand-built meta, the way _maybe_reload would leave one."""
    idx = vr.Index(dir_)
    idx.backend_name = backend
    idx.meta = meta
    idx.vecs = None
    idx.indexed_at = indexed_at
    idx.build_id = build_id
    return idx


def main():
    print("mirror freshness (#1)")
    with tempfile.TemporaryDirectory() as tmp:
        meta = [{"path": "a/one.md", "text": "one"}]
        idx = load(tmp, meta, "2026-12-14T00:00:00")
        engine = FakeEngine()

        chk("a mirror with no sidecar is refilled", idx._ensure_mirror_fresh(engine) is True and engine.refills == 1)
        chk("the refill hands over the loaded meta", engine.held == meta)
        chk("the sidecar records the build it came from",
            json.loads(vr.mirror_stamp_path(idx.dir, "fake").read_text())["indexed_at"] == "2026-12-14T00:00:00")
        chk("a fresh sidecar counts as fresh", vr.mirror_is_fresh(idx.dir, "fake", "2026-12-14T00:00:00") is True)
        chk("another build's sidecar is not fresh", vr.mirror_is_fresh(idx.dir, "fake", "2026-12-14T01:00:00") is False)

        chk("a second call does not refill again",
            idx._ensure_mirror_fresh(engine) is True and engine.refills == 1)

        # The bug: index runs again without --backend, so the chunk list changes but
        # the mirror still holds the old ids.
        next_meta = [{"path": "a/aaa.md", "text": "aaa"}, {"path": "a/one.md", "text": "one"}]
        idx2 = load(tmp, next_meta, "2026-12-14T01:00:00")
        engine2 = FakeEngine()
        idx2._ensure_mirror_fresh(engine2)
        chk("a stale mirror is refilled from the new index", engine2.refills == 1 and engine2.held == next_meta)
        chk("the sidecar follows the new build",
            json.loads(vr.mirror_stamp_path(idx.dir, "fake").read_text())["chunks"] == 2)

        chk("a broken sidecar counts as stale", (vr.mirror_stamp_path(idx.dir, "fake").write_text("{not json"),
                                                  vr.mirror_is_fresh(idx.dir, "fake", "2026-12-14T01:00:00"))[1] is False)

        # Backends keep their own sidecar name, so one engine's refill does not
        # excuse another's stale mirror.
        other = idx2.backend_name
        idx2.backend_name = "sqlite-vec"
        engine3 = FakeEngine()
        idx2._ensure_mirror_fresh(engine3)
        chk("each backend has its own stamp", engine3.refills == 1 and other == "fake")

    # A rebuild inside the same second is still a different build: the display timestamp
    # cannot tell the two apart, so the sidecar records the build id as well.
    print("same-second rebuild")
    with tempfile.TemporaryDirectory() as tmp2:
        same = "2026-12-14T02:00:00"
        first = load(tmp2, [{"path": "a/one.md", "text": "one"}], same, build_id="build-a")
        first._ensure_mirror_fresh(FakeEngine())
        second = load(tmp2, [{"path": "a/aaa.md", "text": "aaa"}, {"path": "a/one.md", "text": "one"}],
                      same, build_id="build-b")
        engine = FakeEngine()
        second._ensure_mirror_fresh(engine)
        chk("a rebuild in the same second refills the mirror",
            engine.refills == 1 and engine.held == second.meta)
        chk("the sidecar names the build it holds",
            json.loads(vr.mirror_stamp_path(second.dir, "fake").read_text()).get("build_id") == "build-b")

    # A cached handle holds the previous build's ids, so a reload must drop it.
    print("cached handle")
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp3:
        import numpy as np
        d = Path(tmp3)

        def write_index(chunks, tag):
            sub = d / ".vault-recall"          # Index(vault) keeps the index beside the vault
            sub.mkdir(parents=True, exist_ok=True)
            (sub / "meta.json").write_text(json.dumps(
                {"version": vr.__version__, "model": vr.EMBED_MODEL, "indexed_at": tag,
                 "build_id": tag, "chunks": chunks}), encoding="utf-8")
            np.save(sub / "vectors.npy", np.zeros((len(chunks), 4), "float32"))

        write_index([{"path": "a/one.md", "text": "one"}], "build-1")
        live = vr.Index(d)
        live.backend_name = "fake"
        live._maybe_reload()
        live._backend = FakeEngine()
        write_index([{"path": "a/aaa.md", "text": "aaa"}, {"path": "a/one.md", "text": "one"}], "build-2")
        live._maybe_reload()
        chk("a reload drops the cached handle", live._backend is None and live.build_id == "build-2")

    # A refill that fails leaves no handle for the next call to trust.
    print("failed refill")
    with tempfile.TemporaryDirectory() as tmp4:
        import vault_recall_backends as vrb

        class Exploding(FakeEngine):
            def replace_all(self, meta, vecs):
                raise RuntimeError("partial refill")

        broken = load(tmp4, [{"path": "a/one.md", "text": "one"}], "build-x", build_id="build-x")
        original = vrb.open_backend
        vrb.open_backend = lambda name, dir_, dim: Exploding()
        try:
            raised = False
            try:
                broken._engine()
            except RuntimeError:
                raised = True
            chk("a failed refill does not cache a handle", raised and broken._backend is None)
        finally:
            vrb.open_backend = original

    # A reader that loaded an older build must not publish its mirror over a newer one.
    print("stale reader")
    with tempfile.TemporaryDirectory() as tmp5:
        import numpy as np
        d5 = Path(tmp5)
        sub5 = d5 / ".vault-recall"
        sub5.mkdir(parents=True, exist_ok=True)
        newer = [{"path": "a/aaa.md", "text": "aaa"}, {"path": "a/one.md", "text": "one"}]

        def write_build(chunks, tag):
            (sub5 / "meta.json").write_text(json.dumps(
                {"version": vr.__version__, "model": vr.EMBED_MODEL, "indexed_at": tag,
                 "build_id": tag, "chunks": chunks}), encoding="utf-8")
            np.save(sub5 / "vectors.npy", np.zeros((len(chunks), 4), "float32"))

        write_build(newer, "build-new")
        vr.write_mirror_stamp(sub5, "fake", "build-new", 2, "build-new")
        stale = load(d5, [{"path": "a/one.md", "text": "one"}], "build-old", build_id="build-old")
        stale_engine = FakeEngine()
        published = stale._ensure_mirror_fresh(stale_engine)
        chk("an older reader refuses to publish its mirror", published is False and stale_engine.refills == 0)
        chk("the newer mirror stamp survives the older reader",
            json.loads(vr.mirror_stamp_path(sub5, "fake").read_text()).get("build_id") == "build-new")

        # _engine retries on the build that is on disk, instead of trusting the old handle.
        import vault_recall_backends as vrb
        write_build([{"path": "a/one.md", "text": "one"}], "build-old")
        vr.write_mirror_stamp(sub5, "fake", "build-old", 1, "build-old")
        live5 = vr.Index(d5)
        live5.backend_name = "fake"
        live5._maybe_reload()                          # this reader loaded build-old
        write_build(newer, "build-new")                # another process indexes meanwhile
        vr.write_mirror_stamp(sub5, "fake", "build-new", 2, "build-new")
        original_open = vrb.open_backend
        fresh_engine = FakeEngine()
        vrb.open_backend = lambda name, dir_, dim: fresh_engine
        try:
            got = live5._engine()
            chk("a reader that fell behind reopens on the disk build",
                got is fresh_engine and live5.build_id == "build-new" and live5._backend is fresh_engine)
        finally:
            vrb.open_backend = original_open

    # A rebuild during embed must not leave the ids of one build mapped into the meta of another.
    print("rebuild during embed")
    with tempfile.TemporaryDirectory() as tmp6:
        import numpy as np
        import vault_recall_backends as vrb
        d6 = Path(tmp6)
        sub6 = d6 / ".vault-recall"
        sub6.mkdir(parents=True, exist_ok=True)
        one = [{"path": "a/one.md", "title": "one", "type": "a", "date": "", "hash": "h", "text": "one"}]
        two = [{"path": "a/aaa.md", "title": "aaa", "type": "a", "date": "", "hash": "h", "text": "aaa"},
               dict(one[0])]

        def write_build6(chunks, tag):
            (sub6 / "meta.json").write_text(json.dumps(
                {"version": vr.__version__, "model": vr.EMBED_MODEL, "indexed_at": tag,
                 "build_id": tag, "chunks": chunks}), encoding="utf-8")
            np.save(sub6 / "vectors.npy", np.zeros((len(chunks), 4), "float32"))

        class IdEngine(FakeEngine):
            def search(self, q, k, scope=None):
                return [(0, 0.9)]

        write_build6(one, "build-1")
        vr.write_mirror_stamp(sub6, "fake", "build-1", 1, "build-1")
        live6 = vr.Index(d6)
        live6.backend_name = "fake"
        live6._maybe_reload()
        engine6 = IdEngine()
        engine6.held = list(live6.meta)
        original_open, original_embed = vrb.open_backend, vr.embed

        def open_note(name, dir_, dim):
            engine6.held = list(live6.meta)
            return engine6

        def embed_then_rebuild(texts, kind):
            if kind == "query":
                write_build6(two, "build-2")             # another request, or `index`, lands
                vr.write_mirror_stamp(sub6, "fake", "build-2", 2, "build-2")
                live6._maybe_reload()
            return np.zeros(4, "float32")

        vrb.open_backend, vr.embed = open_note, embed_then_rebuild
        try:
            hits = live6.search("anything", n=1, rerank=False)
        finally:
            vrb.open_backend, vr.embed = original_open, original_embed
        chk("a rebuild during embed answers from the new build",
            len(hits) == 1 and hits[0]["path"] == "a/aaa.md")

    print(f"\nmirror freshness: {len(FAILS)} failed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
