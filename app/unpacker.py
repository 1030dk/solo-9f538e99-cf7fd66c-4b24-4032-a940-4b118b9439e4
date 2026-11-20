"""Reconstruct an OCI image rootfs from a single-manifest OCI Image Layout tar.

Guarantees provided by this module:

* every blob referenced by index.json / the manifest is checked for
  presence, exact size and SHA-256;
* every layer's ``diff_id`` from the image config is verified against the
  (decompressed) layer tar bytes;
* layers are applied in manifest order, restoring regular files,
  directories, symlinks, hardlinks and permission bits;
* the output tar carries each path's stacked mode, numeric UID/GID and
  mtime from the layers, even when the service itself runs unprivileged
  (the scratch rootfs is kept owner-writable and readable and is never
  chowned, so ``000``/``0555`` modes cannot break the request or cleanup);
* whiteouts (``.wh.<name>``) and opaque markers (``.wh..wh..opq``) only
  remove *lower*-layer content.  A marker never deletes content that is
  added by the same layer, no matter where the marker sits inside the
  layer tar (deletions are computed for the whole layer first, then
  applied to the lower filesystem state, then new entries are written);
* overwriting one end of a hardlink pair never changes the other end,
  because files are replaced by rename, never truncated in place;
* no entry path, symlink target or hardlink target can cause a write
  outside the per-request rootfs directory;
* any missing blob, corruption or illegal path raises :class:`UnpackError`
  and the whole request fails -- no partial filesystem is produced.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import stat
import tarfile
import tempfile

CHUNK = 1024 * 1024
MAX_SYMLINK_DEPTH = 255

TAR_MEDIA_TYPES = {
    "application/vnd.oci.image.layer.v1.tar",
    "application/vnd.docker.image.rootfs.diff.tar",
}
GZIP_MEDIA_TYPES = {
    "application/vnd.oci.image.layer.v1.tar+gzip",
    "application/vnd.docker.image.rootfs.diff.tar.gzip",
}

WHITEOUT_PREFIX = ".wh."
OPAQUE_MARKER = ".wh..wh..opq"

# Directories that a layer creates only implicitly (because it contains an
# entry below them) get these neutral metadata, mirroring how OCI runtimes
# materialise missing parents.
IMPLICIT_DIR_MODE = 0o755
IMPLICIT_DIR_UID = 0
IMPLICIT_DIR_GID = 0

# The scratch rootfs is kept owner-accessible no matter what modes the image
# declares; final modes are recorded separately and only written to the
# output tar.  That way ``000``/``0555`` entries cannot make an unprivileged
# service fail to read its own output or fail to clean up.
SANDBOX_DIR_MODE = 0o700
SANDBOX_FILE_MODE = 0o600


class UnpackError(Exception):
    """Any invalid, missing or corrupt input. Aborts the whole request."""


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------


def _parse_digest(value, _what=""):
    if not isinstance(value, str) or not value.startswith("sha256:"):
        raise UnpackError(f"unsupported or missing digest: {value!r}")
    hexd = value[len("sha256:"):]
    if len(hexd) != 64 or any(c not in "0123456789abcdef" for c in hexd):
        raise UnpackError(f"malformed sha256 digest: {value!r}")
    return hexd


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(CHUNK), b""):
            h.update(blk)
    return h.hexdigest()


def _read_json(path, what):
    try:
        with open(path, "rb") as f:
            return json.loads(f.read().decode("utf-8"))
    except FileNotFoundError:
        raise UnpackError(f"missing {what}")
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise UnpackError(f"invalid {what}: {e}")


# ---------------------------------------------------------------------------
# outer tar (the uploaded OCI Image Layout archive)
# ---------------------------------------------------------------------------


def _normalize_archive_name(name, what):
    """Validate and lexically normalize a path; reject anything unsafe."""
    if not isinstance(name, str) or "\x00" in name:
        raise UnpackError(f"{what}: invalid name {name!r}")
    if name.startswith("/"):
        raise UnpackError(f"{what}: absolute path not allowed: {name!r}")
    parts = []
    for p in name.split("/"):
        if p in ("", "."):
            continue
        if p == "..":
            raise UnpackError(f"{what}: '..' not allowed: {name!r}")
        parts.append(p)
    return parts


def extract_layout(upload_path, dest):
    """Extract the uploaded layout tar into *dest* (regular files/dirs only)."""
    try:
        tf = tarfile.open(upload_path, "r:*")
    except (tarfile.TarError, OSError) as e:
        raise UnpackError(f"cannot read uploaded tar: {e}")
    with tf:
        for member in tf:
            parts = _normalize_archive_name(member.name, "image layout tar")
            if not parts:
                continue
            target = os.path.join(dest, *parts)
            if member.isdir():
                os.makedirs(target, exist_ok=True)
            elif member.isreg():
                os.makedirs(os.path.dirname(target), exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    raise UnpackError(f"cannot read {member.name!r} from upload")
                with open(target, "wb") as out:
                    shutil.copyfileobj(src, out, CHUNK)
            else:
                raise UnpackError(
                    f"image layout tar: unsupported entry type for {member.name!r}"
                )


# ---------------------------------------------------------------------------
# descriptor / blob / diff_id verification
# ---------------------------------------------------------------------------


def _verify_blob(path, descriptor, what):
    """Check presence, size and sha256 of one blob. Returns its hex digest."""
    if not isinstance(descriptor, dict):
        raise UnpackError(f"{what}: invalid descriptor")
    expected = _parse_digest(descriptor.get("digest"), what)
    if not os.path.isfile(path):
        raise UnpackError(f"{what}: missing blob sha256:{expected}")
    size = descriptor.get("size")
    if not isinstance(size, int) or isinstance(size, bool):
        raise UnpackError(f"{what}: descriptor missing size")
    actual_size = os.path.getsize(path)
    if actual_size != size:
        raise UnpackError(
            f"{what}: size mismatch for sha256:{expected} "
            f"(expected {size}, got {actual_size})"
        )
    actual = _sha256_file(path)
    if actual != expected:
        raise UnpackError(f"{what}: sha256 mismatch for blob sha256:{expected}")
    return actual


def _prepare_layer(blob_path, media_type, expected_diff_id, workdir, index):
    """Verify one layer blob, decompress if needed, verify its diff_id.

    Returns the path of the plain (uncompressed) layer tar.
    """
    if media_type in TAR_MEDIA_TYPES:
        digest = _sha256_file(blob_path)
        tar_path = blob_path
    elif media_type in GZIP_MEDIA_TYPES:
        tar_path = os.path.join(workdir, f"layer-{index}.tar")
        h = hashlib.sha256()
        try:
            with gzip.open(blob_path, "rb") as src, open(tar_path, "wb") as dst:
                for blk in iter(lambda: src.read(CHUNK), b""):
                    h.update(blk)
                    dst.write(blk)
        except (OSError, EOFError) as e:
            raise UnpackError(f"layer {index}: gzip decompression failed: {e}")
        digest = h.hexdigest()
    else:
        raise UnpackError(f"layer {index}: unsupported mediaType {media_type!r}")
    if digest != expected_diff_id:
        raise UnpackError(
            f"layer {index}: diff_id mismatch "
            f"(config says sha256:{expected_diff_id}, got sha256:{digest})"
        )
    return tar_path


def load_and_verify(layout_dir, workdir):
    """Verify the whole layout; return ordered list of plain layer tar paths."""
    _read_json(os.path.join(layout_dir, "oci-layout"), "oci-layout")
    index = _read_json(os.path.join(layout_dir, "index.json"), "index.json")
    manifests = index.get("manifests") if isinstance(index, dict) else None
    if not isinstance(manifests, list) or not manifests:
        raise UnpackError("index.json: no manifests")
    if len(manifests) != 1:
        raise UnpackError(
            f"only single-manifest layouts are supported (got {len(manifests)})"
        )

    mdesc = manifests[0]
    mhex = _parse_digest(mdesc.get("digest") if isinstance(mdesc, dict) else None)
    mpath = os.path.join(layout_dir, "blobs", "sha256", mhex)
    _verify_blob(mpath, mdesc, "manifest")
    manifest = _read_json(mpath, "manifest")
    if not isinstance(manifest, dict):
        raise UnpackError("manifest is not a JSON object")

    cdesc = manifest.get("config")
    chex = _parse_digest(cdesc.get("digest") if isinstance(cdesc, dict) else None)
    cpath = os.path.join(layout_dir, "blobs", "sha256", chex)
    _verify_blob(cpath, cdesc, "config")
    config = _read_json(cpath, "config")

    rootfs_cfg = config.get("rootfs") if isinstance(config, dict) else None
    diff_ids = rootfs_cfg.get("diff_ids") if isinstance(rootfs_cfg, dict) else None
    if not isinstance(diff_ids, list):
        raise UnpackError("config: missing rootfs.diff_ids")
    diff_ids = [_parse_digest(d) for d in diff_ids]

    layers = manifest.get("layers")
    if not isinstance(layers, list):
        raise UnpackError("manifest: missing layers")
    if len(layers) != len(diff_ids):
        raise UnpackError(
            f"manifest has {len(layers)} layers but config has "
            f"{len(diff_ids)} diff_ids"
        )

    tar_paths = []
    for i, ldesc in enumerate(layers):
        if not isinstance(ldesc, dict):
            raise UnpackError(f"layer {i}: invalid descriptor")
        lhex = _parse_digest(ldesc.get("digest"))
        lpath = os.path.join(layout_dir, "blobs", "sha256", lhex)
        _verify_blob(lpath, ldesc, f"layer {i}")
        tar_paths.append(
            _prepare_layer(lpath, ldesc.get("mediaType"), diff_ids[i], workdir, i)
        )
    return tar_paths


# ---------------------------------------------------------------------------
# path safety
# ---------------------------------------------------------------------------


def _resolve_within(root, relpath):
    """Resolve *relpath* against *root*, following existing symlinks.

    The returned absolute path is guaranteed to live inside *root*.
    The final component is never dereferenced (writes operate on it, not
    through it).  Raises UnpackError if the path would escape.
    """
    parts = []  # resolved components so far, relative to root
    todo = [p for p in relpath.split("/") if p not in ("", ".")]
    depth = 0
    while todo:
        comp = todo.pop(0)
        if comp == "..":
            if not parts:
                raise UnpackError(f"path escapes rootfs: {relpath!r}")
            parts.pop()
            continue
        candidate = os.path.join(root, *parts, comp)
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            parts.append(comp)
            continue
        except OSError as e:
            raise UnpackError(f"cannot inspect {relpath!r}: {e}")
        if stat.S_ISLNK(st.st_mode) and todo:
            depth += 1
            if depth > MAX_SYMLINK_DEPTH:
                raise UnpackError(f"too many symlinks resolving {relpath!r}")
            target = os.readlink(candidate)
            tparts = [p for p in target.split("/") if p not in ("", ".")]
            if target.startswith("/"):
                parts = []  # absolute symlink: relative to rootfs root
            todo = tparts + todo
        else:
            parts.append(comp)
    return os.path.join(root, *parts)


def _check_link_target(root, dest_dir_abs, linkname):
    """A symlink created in *dest_dir_abs* with target *linkname* must stay
    inside *root* (absolute targets are rootfs-relative, as in containers)."""
    if not isinstance(linkname, str) or not linkname or "\x00" in linkname:
        raise UnpackError(f"invalid symlink target: {linkname!r}")
    if linkname.startswith("/"):
        parts = []
    else:
        rel = os.path.relpath(dest_dir_abs, root)
        parts = [] if rel == "." else rel.split(os.sep)
    for p in linkname.split("/"):
        if p in ("", "."):
            continue
        if p == "..":
            if not parts:
                raise UnpackError(f"symlink target escapes rootfs: {linkname!r}")
            parts.pop()
        else:
            parts.append(p)


# ---------------------------------------------------------------------------
# filesystem mutation helpers
# ---------------------------------------------------------------------------


def rmtree(path):
    """Best-effort recursive delete that also works for non-root users.

    The sandbox never carries restrictive image modes, but cleanup must not
    be defeated by unreadable leftovers either (for example a directory
    written by an older version of the service).  Directories are made
    owner-accessible before descending into them.
    """
    try:
        st = os.lstat(path)
    except OSError:
        return
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        try:
            os.unlink(path)
        except OSError:
            pass
        return

    # Iterative post-order walk: (path, visited_children) frames.
    stack = [(path, False)]
    while stack:
        current, visited = stack.pop()
        if visited:
            try:
                os.rmdir(current)
            except OSError:
                pass
            continue
        try:
            os.chmod(current, SANDBOX_DIR_MODE)
        except OSError:
            pass
        try:
            names = os.listdir(current)
        except OSError:
            names = []
        stack.append((current, True))
        for name in names:
            child = os.path.join(current, name)
            try:
                cst = os.lstat(child)
            except OSError:
                continue
            if stat.S_ISDIR(cst.st_mode) and not stat.S_ISLNK(cst.st_mode):
                stack.append((child, False))
            else:
                try:
                    os.unlink(child)
                except OSError:
                    try:
                        os.chmod(current, SANDBOX_DIR_MODE)
                        os.unlink(child)
                    except OSError:
                        pass


def _remove_existing(path):
    """Delete *path* (file/symlink/dir tree) if it exists."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
        rmtree(path)
    else:
        os.unlink(path)


def _rel(root, path):
    rel = os.path.relpath(path, root)
    return "" if rel == "." else rel.replace(os.sep, "/")


def _record_meta(meta, rel, mode, mtime, uid, gid):
    meta[rel] = (mode & 0o7777, int(mtime), int(uid), int(gid))


def _record_member(meta, rel, member):
    _record_meta(meta, rel, member.mode, member.mtime, member.uid, member.gid)


def _drop_meta(meta, rel):
    """Forget *rel* and everything below it."""
    prefix = rel + "/"
    for key in [k for k in meta if k == rel or k.startswith(prefix)]:
        meta.pop(key, None)


def _ensure_dirs(rootfs, path, meta, mtime):
    """Create *path* and any missing parents inside the sandbox.

    Existing directories keep their recorded metadata.  Missing parents (a
    path a layer implies but never declares) are given neutral mode and
    ownership, as OCI runtimes do.  A lower-layer non-directory in the way
    is replaced: the upper layer's directory shadows it in the merged view.
    """
    chain = []
    cur = path
    while cur and cur != rootfs:
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            chain.append(cur)
            cur = os.path.dirname(cur)
            continue
        if stat.S_ISDIR(st.st_mode):
            break
        chain.append(cur)
        cur = os.path.dirname(cur)
    for d in reversed(chain):
        if os.path.lexists(d) and not os.path.isdir(d):
            _remove_existing(d)
            _drop_meta(meta, _rel(rootfs, d))
        os.makedirs(d, exist_ok=True, mode=SANDBOX_DIR_MODE)
        rel = _rel(rootfs, d)
        if rel:
            meta.setdefault(
                rel,
                (IMPLICIT_DIR_MODE, int(mtime), IMPLICIT_DIR_UID, IMPLICIT_DIR_GID),
            )


def _apply_entry(tf, member, rel, rootfs, meta):
    dest = _resolve_within(rootfs, rel)
    drel = _rel(rootfs, dest)
    parent = os.path.dirname(dest)

    if member.isdir():
        if os.path.islink(dest) or (os.path.lexists(dest) and not os.path.isdir(dest)):
            _remove_existing(dest)
            _drop_meta(meta, drel)
        _ensure_dirs(rootfs, dest, meta, member.mtime)
        _record_member(meta, drel, member)
        return

    _ensure_dirs(rootfs, parent, meta, member.mtime)

    if member.isreg():
        src = tf.extractfile(member)
        if src is None:
            raise UnpackError(f"cannot read file entry {rel!r}")
        if os.path.isdir(dest) and not os.path.islink(dest):
            _remove_existing(dest)
            _drop_meta(meta, drel)
        # Write to a temp file and rename: replacing one end of a hardlink
        # pair must leave the other end's bytes untouched.
        fd, tmp = tempfile.mkstemp(dir=parent, prefix=".unpack-")
        try:
            with os.fdopen(fd, "wb") as out:
                shutil.copyfileobj(src, out, CHUNK)
            os.replace(tmp, dest)
        finally:
            if os.path.lexists(tmp):
                os.unlink(tmp)
        os.chmod(dest, SANDBOX_FILE_MODE)
        _record_member(meta, drel, member)
    elif member.issym():
        _check_link_target(rootfs, parent, member.linkname)
        _remove_existing(dest)
        os.symlink(member.linkname, dest)
        _record_member(meta, drel, member)
    elif member.islnk():
        tparts = _normalize_archive_name(member.linkname, f"hardlink target of {rel!r}")
        if not tparts:
            raise UnpackError(f"hardlink {rel!r}: empty target")
        src = _resolve_within(rootfs, "/".join(tparts))
        if not os.path.lexists(src):
            raise UnpackError(
                f"hardlink {rel!r}: target {member.linkname!r} not found in rootfs"
            )
        _remove_existing(dest)
        try:
            os.link(src, dest, follow_symlinks=False)
        except OSError as e:
            raise UnpackError(f"hardlink {rel!r}: {e}")
        # Both names denote one inode, and the OCI spec says a hardlink entry
        # takes the target's metadata.  Record the target's stacked values for
        # this path too, so if a later layer replaces one end the other keeps
        # its old metadata.
        target_meta = meta.get(_rel(rootfs, src))
        if target_meta is None:
            _record_member(meta, drel, member)
        else:
            _record_meta(meta, drel, *target_meta)
    elif member.isfifo():
        _remove_existing(dest)
        os.mkfifo(dest, SANDBOX_FILE_MODE)
        _record_member(meta, drel, member)
    elif member.ischr() or member.isblk():
        _remove_existing(dest)
        mode = (stat.S_IFCHR if member.ischr() else stat.S_IFBLK) | SANDBOX_FILE_MODE
        try:
            os.mknod(dest, mode, os.makedev(member.devmajor, member.devminor))
        except PermissionError:
            return  # device nodes need privileges; skip when unprivileged
        _record_member(meta, drel, member)
    else:
        raise UnpackError(f"unsupported entry type {member.type!r} for {rel!r}")


# ---------------------------------------------------------------------------
# layer application (whiteout / opaque handling)
# ---------------------------------------------------------------------------


def apply_layer(tar_path, rootfs, meta):
    try:
        tf = tarfile.open(tar_path, "r:")
    except (tarfile.TarError, OSError) as e:
        raise UnpackError(f"corrupt layer tar: {e}")
    with tf:
        try:
            members = tf.getmembers()
        except tarfile.TarError as e:
            raise UnpackError(f"corrupt layer tar: {e}")

        entries = []
        deletions = []
        opaque_dirs = []
        for m in members:
            parts = _normalize_archive_name(m.name, "layer entry")
            if not parts:
                continue
            base = parts[-1]
            if base == OPAQUE_MARKER:
                opaque_dirs.append(parts[:-1])
            elif base.startswith(WHITEOUT_PREFIX):
                target_name = base[len(WHITEOUT_PREFIX):]
                if not target_name:
                    raise UnpackError(f"invalid whiteout entry: {m.name!r}")
                deletions.append(parts[:-1] + [target_name])
            else:
                entries.append((m, parts))

        # Phase 1: deletions apply to the *lower* filesystem state only.
        # They are all executed before anything from this layer is written,
        # so a marker can never delete same-layer content regardless of its
        # position inside the layer tar.
        for target in deletions:
            p = _resolve_within(rootfs, "/".join(target))
            _remove_existing(p)
            _drop_meta(meta, _rel(rootfs, p))
        for d in opaque_dirs:
            p = _resolve_within(rootfs, "/".join(d)) if d else rootfs
            if os.path.isdir(p):
                for child in os.listdir(p):
                    _remove_existing(os.path.join(p, child))
            prefix = _rel(rootfs, p)
            if not prefix:
                meta.clear()
            else:
                for key in [k for k in meta if k.startswith(prefix + "/")]:
                    meta.pop(key, None)

        # Phase 2: write this layer's new content in tar order.
        for m, parts in entries:
            try:
                _apply_entry(tf, m, "/".join(parts), rootfs, meta)
            except UnpackError:
                raise
            except (OSError, ValueError, tarfile.TarError) as e:
                raise UnpackError(f"failed to apply entry {m.name!r}: {e}")


# ---------------------------------------------------------------------------
# rootfs.tar output
# ---------------------------------------------------------------------------


def _tar_add(tf, rootfs, rel, meta, inode_map):
    full = os.path.join(rootfs, *rel.split("/"))
    st = os.lstat(full)
    ti = tarfile.TarInfo(rel)
    # The sandbox only carries placeholder modes/owners.  The archive must
    # describe the image: use the metadata stacked from the layers, and fall
    # back to what the filesystem says for anything implicit.
    mode, mtime, uid, gid = meta.get(
        rel, (stat.S_IMODE(st.st_mode), int(st.st_mtime), st.st_uid, st.st_gid)
    )
    ti.mode = mode
    ti.mtime = mtime
    ti.uid = uid
    ti.gid = gid
    if stat.S_ISDIR(st.st_mode):
        ti.type = tarfile.DIRTYPE
        tf.addfile(ti)
        for child in sorted(os.listdir(full)):
            _tar_add(tf, rootfs, rel + "/" + child, meta, inode_map)
    elif stat.S_ISLNK(st.st_mode):
        ti.type = tarfile.SYMTYPE
        ti.linkname = os.readlink(full)
        tf.addfile(ti)
    elif stat.S_ISREG(st.st_mode):
        key = (st.st_dev, st.st_ino)
        if st.st_nlink > 1 and key in inode_map:
            # Another name for the same inode: emit a hardlink entry with
            # this path's own stacked metadata (the two ends may differ).
            ti.type = tarfile.LNKTYPE
            ti.linkname = inode_map[key]
            tf.addfile(ti)
        else:
            if st.st_nlink > 1:
                inode_map[key] = rel
            ti.type = tarfile.REGTYPE
            ti.size = st.st_size
            with open(full, "rb") as f:
                tf.addfile(ti, f)
    elif stat.S_ISFIFO(st.st_mode):
        ti.type = tarfile.FIFOTYPE
        tf.addfile(ti)
    elif stat.S_ISCHR(st.st_mode):
        ti.type = tarfile.CHRTYPE
        ti.devmajor = os.major(st.st_rdev)
        ti.devminor = os.minor(st.st_rdev)
        tf.addfile(ti)
    elif stat.S_ISBLK(st.st_mode):
        ti.type = tarfile.BLKTYPE
        ti.devmajor = os.major(st.st_rdev)
        ti.devminor = os.minor(st.st_rdev)
        tf.addfile(ti)
    else:
        raise UnpackError(f"unsupported file type in rootfs: {rel}")


def build_rootfs_tar(rootfs, out_path, meta):
    tmp = out_path + ".tmp"
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tf:
        for child in sorted(os.listdir(rootfs)):
            _tar_add(tf, rootfs, child, meta, {})
    os.replace(tmp, out_path)


# ---------------------------------------------------------------------------
# top level
# ---------------------------------------------------------------------------


def unpack_image(upload_path, workdir):
    """Unpack the uploaded layout tar; return the path of the rootfs.tar.

    Raises UnpackError on any problem; nothing is returned in that case.
    """
    layout_dir = os.path.join(workdir, "layout")
    os.makedirs(layout_dir)
    extract_layout(upload_path, layout_dir)
    layer_tars = load_and_verify(layout_dir, workdir)

    rootfs = os.path.join(workdir, "rootfs")
    os.makedirs(rootfs)
    os.chmod(rootfs, SANDBOX_DIR_MODE)
    # rel path -> (mode, mtime, uid, gid), stacked across layers.  Kept in
    # memory so the sandbox itself never has to carry image ownership or
    # restrictive modes.
    meta = {}
    for tar_path in layer_tars:
        apply_layer(tar_path, rootfs, meta)

    out_path = os.path.join(workdir, "rootfs.tar")
    build_rootfs_tar(rootfs, out_path, meta)
    return out_path
