#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""scapy_receiver.py

Sniff UDP traffic inside a Mininet host namespace using Scapy. The script can
optionally limit on packet count, apply a BPF filter, and append captured
payloads to a log file.
"""

import argparse
import signal
import sys
from datetime import datetime

from scapy.all import conf, sniff
from scapy.layers.inet import IP, UDP
from scapy.packet import Raw

running = True


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def handle_signal(signum, frame):
    del signum, frame
    global running
    running = False
    exit(0)


def format_packet(pkt, index: int) -> str:
    src = pkt[IP].src if pkt.haslayer(IP) else "unknown"
    sport = pkt[UDP].sport if pkt.haslayer(UDP) else "?"
    dst = pkt[IP].dst if pkt.haslayer(IP) else "unknown"
    dport = pkt[UDP].dport if pkt.haslayer(UDP) else "?"
    payload = b""
    if pkt.haslayer(Raw):
        payload += pkt[Raw].load
    if pkt.haslayer('Padding'):
        try:
            payload += pkt['Padding'].load
        except Exception:
            pass

    # 判断 payload 类型：优先检查前缀标识
    ptype = "unknown"
    if len(payload) >= 2:
        if payload.startswith(b"T|"):
            ptype = "trusted"
        elif payload.startswith(b"N|"):
            ptype = "normal"
        elif payload.startswith(b"M"):
            ptype = "malicious"
    # 启发式判断（当没有前缀时）
    if ptype == "unknown":
        if len(payload) <= 4:
            ptype = "malicious"
        elif 5 <= len(payload) <= 40:
            ptype = "trusted"
        else:
            ptype = "normal"

    pkt_len = len(bytes(pkt))
    first_byte = payload[0] if len(payload) > 0 else None
    last_byte = payload[-1] if len(payload) > 0 else None
    try:
        payload_str = payload.decode(errors="ignore")
    except Exception:
        payload_str = "<decode error>"
    payload_repr = repr(payload)
    return f"[scapy_receiver] {index}: {src}:{sport} -> {dst}:{dport} payload='{payload_str}' raw={payload_repr}"

def main(argv) -> int:
    parser = argparse.ArgumentParser(description="Scapy UDP receiver")
    parser.add_argument("--iface", default=None, help="Interface to sniff on (default: host default)")
    parser.add_argument("--filter", default="udp", help="BPF filter expression (default: udp)")
    parser.add_argument("--count", type=int, default=0, help="Stop after N packets (0 = infinite)")
    parser.add_argument("--log", default="scapy_receiver.log", help="File to append decoded payloads")
    args = parser.parse_args(argv[1:])


    
    iface = args.iface if args.iface else "lo"
    log_file = open(args.log, "a")

    def log_line(message: str) -> None:
        log_file.write(f"[{_ts()}] {message}\n")
        log_file.flush()

    log_line(f"[scapy_receiver] start iface={iface} filter='{args.filter}'")


    received = 0

    def _prn(pkt):
        nonlocal received
        received += 1
        line = format_packet(pkt, received)
        log_line(line)

    def _stop(pkt):
        del pkt
        if not running:
            return True
        if args.count and received >= args.count:
            return True
        return False

    try:
        sniff(iface=iface, filter=args.filter, store=False, prn=_prn, stop_filter=_stop)
    finally:
        log_line("[scapy_receiver] stopped")
        log_file.close()

    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))
