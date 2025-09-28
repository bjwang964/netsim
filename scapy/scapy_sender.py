#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""scapy_sender.py

Send UDP packets using Scapy. Designed to run inside a Mininet host namespace.
"""

import argparse
import signal
import sys
import time
from datetime import datetime

from scapy.arch import get_if_hwaddr
from scapy.config import conf
from scapy.layers.inet import IP, UDP
from scapy.layers.l2 import Ether
from scapy.packet import Raw
from scapy.sendrecv import sendp

running = True


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def handle_signal(signum, frame):
    del signum, frame
    global running
    running = False
    exit(0)

def main(argv) -> int:
    parser = argparse.ArgumentParser(description="Scapy UDP sender")
    parser.add_argument("--dest", required=False, help="Destination IP address (optional). If omitted, chosen from ptype pool")
    parser.add_argument("--dport", type=int, default=None, help="Destination UDP port (optional). If omitted, chosen from ptype pool")
    parser.add_argument("--sport", type=int, default=None, help="Source UDP port (optional). If omitted, chosen from ptype pool")
    parser.add_argument("--payload", default="scapy", help="Payload string")
    parser.add_argument("--count", type=int, default=1, help="Packets to send (0 = infinite)")
    parser.add_argument("--interval", type=float, default=1, help="Seconds between packets")
    parser.add_argument("--iface", default=None, help="Interface to transmit on")
    parser.add_argument("--dst-mac", required=True, help="Destination MAC address")
    parser.add_argument("--src-mac", default=None, help="Source MAC address (default: interface MAC)")
    parser.add_argument("--log", default="scapy_sender.log", help="Log file path")
    args = parser.parse_args(argv[1:])

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    log_file = open(args.log, "a")

    def log_line(message: str) -> None:
        log_file.write(f"[{_ts()}] {message}\n")
        log_file.flush()

    iface = args.iface or conf.iface


    src_mac = args.src_mac or get_if_hwaddr(iface)
    ether = Ether(src=src_mac, dst=args.dst_mac)
    # Define non-overlapping IP and port pools per ptype
    pools = {
        'malicious': {
            'ips': ('10.10.0.1', '10.10.0.3'),
            'ports': (20000, 20002),
        },
        'normal': {
            'ips': ('10.20.0.1', '10.20.0.3'),
            'ports': (21000, 21002),
        },
        'trusted': {
            'ips': ('10.30.0.1', '10.30.0.3'),
            'ports': (22000, 22002),
        }
    }
    from ipaddress import IPv4Address
    # payload constructors
    from hashlib import sha256
    from random import randint, choices

    def make_trusted_payload(base: str, seq: int) -> bytes:
        # 较长且稳定的伪“加密”内容，便于从中间提取有意义字节
        # 在前缀中加入类型标识 'T|' 作为最小可识别标签
        data = f"{base}|seq={seq}|ts={_ts()}".encode()
        # 使用 sha256 生成伪“加密”内容，再通过重复/截取形成更长的 payload
        digest = sha256(data).digest()
        # 重复若干次并截取为较长的字节串（48~96 bytes）
        repeat = randint(2, 4)
        long_blob = (digest * repeat)[: randint(48, 96) ]
        return b"T|" + long_blob

    def make_normal_payload(base: str, seq: int) -> bytes:
        # 更长且有可变模式的普通流量 payload
        # 包含 base/seq/时间戳，并在后部加入可变随机填充以增加长度和熵
        header = f"{base}|seq={seq}|ts={_ts()}|"
        reps = randint(2, 8)
        body = (header * reps).encode()
        # 随机尾部填充，长度可达 0..64 字节
        pad_len = randint(0, 64)
        padding = bytes([randint(0, 255) for _ in range(pad_len)])
        return b"N|" + body + padding

    def make_malicious_payload(base: str, seq: int) -> bytes:
        # 极小包，全部 0 或 1
        bit = choices([b"\x00", b"\xff"], k=1)[0]
        # 极小长度 1~4
        length = randint(1, 4)
        # 为保持极小，同时插入最小类型标识 'M'，使用单字节 'M' + payload
        return b"M|" + (bit * length)

    def _rand_ip_in_range(start: str, end: str) -> str:
        s = int(IPv4Address(start))
        e = int(IPv4Address(end))
        return str(IPv4Address(randint(s, e)))

    def _rand_port_in_range(rng):
        return randint(rng[0], rng[1])

    def make_pkt(seq: int, ptype: str) -> Ether:
        # choose payload
        if ptype == "trusted":
            payload_bytes = make_trusted_payload(ptype, seq)
        elif ptype == "malicious":
            payload_bytes = make_malicious_payload(ptype, seq)
        else:
            payload_bytes = make_normal_payload(ptype, seq)

        # choose src/dst IP and ports from ptype-specific pools (non-overlapping)
        pool = pools.get(ptype, pools['normal'])
        src_ip = _rand_ip_in_range(pool['ips'][0], pool['ips'][1])
        # do not use args for IP/port selection — always select from pool
        dst_ip = _rand_ip_in_range(pool['ips'][0], pool['ips'][1])
        sport = _rand_port_in_range(pool['ports'])
        dport = _rand_port_in_range(pool['ports'])

        return ether / IP(src=src_ip, dst=dst_ip) / UDP(sport=sport, dport=dport) / Raw(load=payload_bytes)

    sent = 0
    log_line(
        "[scapy_sender] start iface={} {} -> {} dst_ip={} dport={} payload='{}' count={}".format(
            iface,
            src_mac,
            args.dst_mac,
            args.dest,
            args.dport,
            args.payload,
            args.count or "inf",
        )
    )

    try:
        # weights: malicious:normal:trusted = 6:3:1
        from random import choices
        ptypes = ["malicious", "normal", "trusted"]
        weights = [6, 3, 1]
        while running:
            ptype = choices(ptypes, weights=weights, k=1)[0]
            pkt = make_pkt(sent + 1, ptype)
            log_line(f"[scapy_sender] sending packet iface = {iface} seq={sent + 1} ptype={ptype}")
            sendp(pkt, iface=iface, verbose=False)
            sent += 1
            if args.count == -1:
                continue
            elif args.count and sent >= args.count:
                break
            time.sleep(max(args.interval, 0.0))
    finally:
        log_line("[scapy_sender] stopped")
        log_file.close()

    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))
