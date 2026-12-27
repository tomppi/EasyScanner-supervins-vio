#!/usr/bin/env python3
"""
Tiny HTTP Wake-on-LAN relay for the Raspberry Pi (192.168.3.214:8786) to wake TOMPPIX
across the bridged eth0 segment (10.42.0.83/24 -> broadcast 10.42.0.255:9, MAC b4:2e:99:f2:6a:35).

Matches gpu-box-power/SKILL.md: self-heals the Pi's eth0 IP if link dropped during hibernate,
then sends a standard Wake-on-LAN magic packet.

Usage on Raspberry Pi:
  python3 pi_wol_relay.py --port 8786 --mac b4:2e:99:f2:6a:35 --broadcast 10.42.0.255 --iface eth0 --iface-cidr 10.42.0.83/24
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer


def send_wol(mac: str, broadcast: str, port: int = 9):
    mac_bytes = bytes.fromhex(mac.replace(":", "").replace("-", ""))
    if len(mac_bytes) != 6:
        raise ValueError(f"Invalid MAC address: {mac}")
    pkt = b"\xff" * 6 + mac_bytes * 16
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        s.sendto(pkt, (broadcast, port))


def ensure_iface_ip(iface: str, cidr: str):
    if not iface or not cidr:
        return
    res = subprocess.run(["ip", "-4", "addr", "show", iface], capture_output=True, text=True)
    if cidr.split("/")[0] not in res.stdout:
        subprocess.run(["sudo", "-n", "ip", "addr", "add", cidr, "dev", iface], check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8786)
    ap.add_argument("--mac", default="b4:2e:99:f2:6a:35")
    ap.add_argument("--broadcast", default="10.42.0.255")
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--iface-cidr", default="10.42.0.83/24")
    args = ap.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                self._json(HTTPStatus.OK, {"ok": True, "mac": args.mac, "broadcast": args.broadcast})
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "Use POST /wake or GET /health"})

        def do_POST(self):
            if self.path.rstrip("/") == "/wake":
                try:
                    ensure_iface_ip(args.iface, args.iface_cidr)
                    send_wol(args.mac, args.broadcast)
                    self._json(HTTPStatus.OK, {"ok": True, "sent_to": args.mac, "broadcast": args.broadcast})
                except Exception as e:
                    self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(e)})
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "Use POST /wake"})

    print(f"[wol-relay] Listening on http://{args.host}:{args.port} -> {args.mac} ({args.broadcast})", flush=True)
    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
