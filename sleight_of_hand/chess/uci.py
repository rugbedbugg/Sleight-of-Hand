"""Persistent UCI engine bridge with MultiPV parsing and crash recovery."""

from __future__ import annotations

import os
import select
import shutil
import subprocess
import time
from dataclasses import dataclass

MATE_SCORE_CP = 30000


@dataclass(frozen=True)
class MultiPVLine:
    """One ranked candidate line from a UCI MultiPV search."""

    move: str
    score_cp: int
    mate: int | None
    depth: int
    pv: tuple[str, ...]
    multipv: int = 1

    @property
    def effective_cp(self) -> int:
        if self.mate is None:
            return self.score_cp
        if self.mate > 0:
            return MATE_SCORE_CP - self.mate * 10
        return -MATE_SCORE_CP - self.mate * 10


def resolve_engine_path(explicit: str | None = None) -> str:
    """Locate a UCI binary from explicit path, env var or standard install locations."""
    candidates = [
        explicit,
        os.environ.get("CHIPZEN_UCI_ENGINE"),
        "/bot/engine/engine",
        "/usr/games/stockfish",
        "/usr/bin/stockfish",
        shutil.which("stockfish"),
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        "No executable UCI engine found. Set CHIPZEN_UCI_ENGINE or install stockfish."
    )


def parse_info_line(line: str) -> MultiPVLine | None:
    """Parse one UCI info line into a MultiPVLine, returning None if incomplete."""
    if not line.startswith("info ") or " pv " not in line or " score " not in line:
        return None
    tokens = line.split()
    depth = 0
    multipv = 1
    score_cp = 0
    mate: int | None = None
    pv: tuple[str, ...] = ()

    i = 1
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "depth" and i + 1 < n:
            try:
                depth = int(tokens[i + 1])
            except ValueError:
                return None
            i += 2
        elif tok == "multipv" and i + 1 < n:
            try:
                multipv = int(tokens[i + 1])
            except ValueError:
                return None
            i += 2
        elif tok == "score" and i + 2 < n:
            kind = tokens[i + 1]
            try:
                val = int(tokens[i + 2])
            except ValueError:
                return None
            if kind == "cp":
                score_cp = val
                mate = None
            elif kind == "mate":
                mate = val
                score_cp = MATE_SCORE_CP if val > 0 else -MATE_SCORE_CP
            else:
                return None
            i += 3
            if i < n and tokens[i] in ("lowerbound", "upperbound"):
                return None
        elif tok == "pv":
            pv = tuple(tokens[i + 1 :])
            break
        else:
            i += 1

    if not pv:
        return None
    return MultiPVLine(
        move=pv[0],
        score_cp=score_cp,
        mate=mate,
        depth=depth,
        pv=pv,
        multipv=multipv,
    )


class UciEngine:
    """Manage a single long-lived UCI subprocess for low-latency MultiPV analysis."""

    def __init__(
        self,
        engine_path: str | None = None,
        *,
        threads: int = 1,
        hash_mb: int = 128,
        options: dict[str, str | int] | None = None,
    ) -> None:
        self._explicit_path = engine_path
        self.threads = max(1, int(threads))
        self.hash_mb = max(16, int(hash_mb))
        self.extra_options = dict(options or {})
        self._proc: subprocess.Popen[bytes] | None = None
        self._buf = bytearray()
        self._current_multipv: int | None = None

    def start(self) -> None:
        """Launch the UCI binary and finish handshake before the first move arrives."""
        if self._proc is not None and self._proc.poll() is None:
            return
        path = resolve_engine_path(self._explicit_path)
        self._buf.clear()
        self._proc = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self._send("uci")
        self._wait_for("uciok", timeout_s=5.0)
        self._send(f"setoption name Threads value {self.threads}")
        self._send(f"setoption name Hash value {self.hash_mb}")
        for name, value in self.extra_options.items():
            self._send(f"setoption name {name} value {value}")
        self._current_multipv = None
        self._send("isready")
        self._wait_for("readyok", timeout_s=5.0)

    def new_game(self) -> None:
        """Reset engine hash tables for a fresh game."""
        self.start()
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok", timeout_s=3.0)

    def close(self) -> None:
        """Terminate the engine subprocess cleanly."""
        proc = self._proc
        self._proc = None
        self._buf.clear()
        self._current_multipv = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(b"quit\n")
                proc.stdin.flush()
                proc.wait(timeout=1.0)
        except Exception:  # noqa: BLE001
            proc.kill()

    def _send(self, cmd: str) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("UCI engine is not running")
        self._proc.stdin.write((cmd + "\n").encode("utf-8"))
        self._proc.stdin.flush()

    def _readline(self, deadline: float) -> str | None:
        if self._proc is None or self._proc.stdout is None:
            return None
        fd = self._proc.stdout.fileno()
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                raw = bytes(self._buf[:nl])
                del self._buf[: nl + 1]
                return raw.decode("utf-8", errors="replace").strip()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                return None
            chunk = os.read(fd, 4096)
            if not chunk:
                if self._buf:
                    raw = bytes(self._buf)
                    self._buf.clear()
                    return raw.decode("utf-8", errors="replace").strip()
                return None
            self._buf.extend(chunk)

    def _wait_for(self, token: str, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            line = self._readline(deadline)
            if line is None:
                break
            if line == token:
                return
        raise TimeoutError(f"UCI engine did not answer {token} within {timeout_s:.1f}s")

    def analyze(
        self,
        start_fen: str,
        moves: list[str],
        movetime_ms: int,
        *,
        multipv: int = 4,
    ) -> list[MultiPVLine]:
        """Run a timed MultiPV search and return the deepest lines sorted best-first."""
        self.start()
        movetime_ms = max(25, int(movetime_ms))
        multipv = max(1, int(multipv))
        if self._current_multipv != multipv:
            self._send(f"setoption name MultiPV value {multipv}")
            self._current_multipv = multipv
            self._send("isready")
            self._wait_for("readyok", timeout_s=2.0)

        if moves:
            self._send(f"position fen {start_fen} moves {' '.join(moves)}")
        else:
            self._send(f"position fen {start_fen}")
        self._send(f"go movetime {movetime_ms}")

        # Allow modest grace beyond movetime for the engine to emit bestmove.
        deadline = time.monotonic() + (movetime_ms + 350) / 1000.0
        by_slot: dict[int, MultiPVLine] = {}
        bestmove: str | None = None
        while time.monotonic() < deadline:
            line = self._readline(deadline)
            if line is None:
                break
            if line.startswith("info "):
                parsed = parse_info_line(line)
                if parsed is not None:
                    prev = by_slot.get(parsed.multipv)
                    if prev is None or parsed.depth >= prev.depth:
                        by_slot[parsed.multipv] = parsed
            elif line.startswith("bestmove "):
                parts = line.split()
                if len(parts) >= 2 and parts[1] != "(none)":
                    bestmove = parts[1]
                break

        if bestmove is None:
            try:
                self._send("stop")
                stop_deadline = time.monotonic() + 0.25
                while time.monotonic() < stop_deadline:
                    line = self._readline(stop_deadline)
                    if line and line.startswith("bestmove "):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1] != "(none)":
                            bestmove = parts[1]
                        break
            except Exception:  # noqa: BLE001
                self.close()

        lines = sorted(by_slot.values(), key=lambda x: (-x.effective_cp, x.multipv))
        if bestmove and not any(item.move == bestmove for item in lines):
            lines.insert(
                0,
                MultiPVLine(
                    move=bestmove,
                    score_cp=lines[0].score_cp if lines else 0,
                    mate=lines[0].mate if lines else None,
                    depth=lines[0].depth if lines else 1,
                    pv=(bestmove,),
                    multipv=0,
                ),
            )
        return lines
