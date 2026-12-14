"""Tiny TCP proxy from a Docker network to the local OpenCode HTTP server.

The OpenCode desktop service listens on 127.0.0.1 only. A container cannot
reach the host loopback, so this proxy runs with ``network_mode: host`` and
listens on 0.0.0.0:49375, forwarding to 127.0.0.1:49374.
"""

from __future__ import annotations

import argparse
import select
import socket
import socketserver


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        upstream_address = (
            self.server.target_host,  # type: ignore[attr-defined]
            self.server.target_port,  # type: ignore[attr-defined]
        )
        try:
            upstream = socket.create_connection(upstream_address, timeout=60.0)
        except OSError:
            return
        with upstream:
            sockets = [self.request, upstream]
            while True:
                try:
                    readable, _, _ = select.select(sockets, [], [], 60.0)
                except OSError:
                    return
                if not readable:
                    return
                for sock in readable:
                    try:
                        data = sock.recv(65536)
                    except OSError:
                        return
                    if not data:
                        return
                    other = upstream if sock is self.request else self.request
                    try:
                        other.sendall(data)
                    except OSError:
                        return


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        target_host: str,
        target_port: int,
    ) -> None:
        self.target_host = target_host
        self.target_port = target_port
        super().__init__(address, _Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=49375)
    parser.add_argument("--target-host", default="127.0.0.1")
    parser.add_argument("--target-port", type=int, default=49374)
    args = parser.parse_args()

    with _Server(
        (args.listen_host, args.listen_port),
        args.target_host,
        args.target_port,
    ) as server:
        print(
            f"opencode proxy {args.listen_host}:{args.listen_port} -> "
            f"{args.target_host}:{args.target_port}",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
