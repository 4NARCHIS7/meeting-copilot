"""Walking a connected folder without leaving it.

The walk goes from directory descriptor to directory descriptor (``openat`` with
O_NOFOLLOW), never by joining path strings: a symbolic link is never followed, and a
directory replaced by a link to /etc between two steps of the walk fails to open instead
of being read. Files are opened the same way later (``open_beneath``), and their identity
(device, inode, size) must match what the walk saw.

Left out: hidden entries (dot names, and on macOS what the Finder hides), Office lock
files ("~$report.docx"), dependency and cache trees, application and library bundles,
other file systems mounted inside the folder, and kinds we do not read.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from meeting_copilot.extract import kind_of

SKIP_DIRS = frozenset(
    {
        "node_modules",
        "__pycache__",
        "site-packages",
        "venv",
        "$RECYCLE.BIN",
        "System Volume Information",
    }
)
# macOS packages look like one file in the Finder: their insides are not documents.
SKIP_DIR_SUFFIXES = (
    ".app",
    ".bundle",
    ".framework",
    ".photoslibrary",
    ".musiclibrary",
    ".tvlibrary",
    ".xcodeproj",
    ".xcworkspace",
    ".pkg",
    ".plugin",
    ".kext",
)
MAX_DEPTH = 32
UF_HIDDEN = getattr(stat, "UF_HIDDEN", 0x8000)

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)


@dataclass(frozen=True)
class Seen:
    rel_path: str  # '/'-separated
    kind: str
    size: int
    mtime_ns: int
    dev: int
    ino: int


@dataclass
class Scan:
    files: dict[str, Seen] = field(default_factory=dict)
    links: list[str] = field(default_factory=list)  # links to documents (not followed)
    unreadable: list[str] = field(default_factory=list)  # directories that could not be listed
    ignored: int = 0  # files of kinds we do not read
    complete: bool = True  # False: the file limit was reached, the rest was not seen

    def under_unreadable(self, rel_path: str) -> bool:
        """Is this path inside a directory the walk could not list? Its files were not
        seen, but they are not gone: they must not be removed from the index."""
        return any(rel_path == d or rel_path.startswith(d + "/") for d in self.unreadable)


def hidden(name: str, st: os.stat_result) -> bool:
    return name.startswith(".") or bool(getattr(st, "st_flags", 0) & UF_HIDDEN)


def skip_dir(name: str) -> bool:
    return name in SKIP_DIRS or name.lower().endswith(SKIP_DIR_SUFFIXES)


def open_root(path: str) -> int:
    """Descriptor of a connected folder (stored resolved: the last component must not be
    a link either). OSError when it is gone, unmounted or not a directory."""
    return os.open(path, _DIR_FLAGS)


def scan_folder(root_fd: int, *, max_files: int, exclude: frozenset[str] = frozenset()) -> Scan:
    """Supported files under a folder. ``exclude``: relative directories not to enter
    (Meeting Copilot's own data folder, when it lies inside a connected folder)."""
    scan = Scan()
    root_dev = os.fstat(root_fd).st_dev
    stack: list[tuple[int, str, int]] = [(os.dup(root_fd), "", 0)]  # (fd, rel dir, depth)
    try:
        while stack:
            dir_fd, rel_dir, depth = stack.pop()
            try:
                _scan_dir(dir_fd, rel_dir, depth, root_dev, scan, stack, max_files, exclude)
            finally:
                os.close(dir_fd)
            if not scan.complete:
                break
    finally:
        for dir_fd, _, _ in stack:
            os.close(dir_fd)
    return scan


def _scan_dir(dir_fd, rel_dir, depth, root_dev, scan: Scan, stack, max_files, exclude) -> None:
    try:
        entries = list(os.scandir(dir_fd))
    except OSError:
        scan.unreadable.append(rel_dir)
        return
    for entry in sorted(entries, key=lambda e: e.name):
        rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
        try:
            st = entry.stat(follow_symlinks=False)
        except OSError:
            continue  # gone since the listing
        if hidden(entry.name, st):
            continue
        if stat.S_ISLNK(st.st_mode):
            if kind_of(entry.name) is not None:  # shown as skipped, so nobody wonders
                scan.links.append(rel)
            continue
        if stat.S_ISDIR(st.st_mode):
            if (
                skip_dir(entry.name)
                or rel in exclude
                or depth + 1 > MAX_DEPTH
                or st.st_dev != root_dev  # another file system mounted inside
            ):
                continue
            try:
                child = os.open(entry.name, _DIR_FLAGS, dir_fd=dir_fd)
            except OSError:  # replaced by a link since the listing, or no permission
                scan.unreadable.append(rel)
                continue
            stack.append((child, rel, depth + 1))
            continue
        if not stat.S_ISREG(st.st_mode):
            continue  # sockets, pipes, devices
        if entry.name.startswith("~$"):
            continue  # Office lock file next to an open document
        kind = kind_of(entry.name)
        if kind is None:
            scan.ignored += 1
            continue
        if len(scan.files) >= max_files:
            scan.complete = False
            return
        scan.files[rel] = Seen(rel, kind, st.st_size, st.st_mtime_ns, st.st_dev, st.st_ino)


@contextmanager
def open_beneath(root_fd: int, seen: Seen) -> Iterator[int]:
    """Open a file the walk saw, component by component without following links, and
    check it is still that file (same device and inode, regular). OSError otherwise."""
    *dirs, name = seen.rel_path.split("/")
    fds: list[int] = []
    try:
        current = root_fd
        for part in dirs:
            current = os.open(part, _DIR_FLAGS, dir_fd=current)
            fds.append(current)
        fd = os.open(name, _FILE_FLAGS, dir_fd=current)
        fds.append(fd)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (seen.dev, seen.ino):
            raise FileNotFoundError(seen.rel_path)  # replaced since the walk
        yield fd
    finally:
        for fd in reversed(fds):
            os.close(fd)
