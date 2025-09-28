#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""host_switch.py

Scapy-based MAC-learning bridge intended to run inside a Mininet host.
The script listens on the provided interfaces, learns source MAC locations,
and forwards frames accordingly without spawning extra threads.
"""

import sys
import time
import subprocess
from typing import Dict, List, Optional, Tuple
from scapy.packet import Raw

from scapy.layers.inet import UDP
from scapy.layers.inet6 import IPv6
from scapy.layers.l2 import Ether
from scapy.sendrecv import sendp, sniff
from scapy.all import get_if_hwaddr
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
TAURUS_ML_DIR = ROOT_DIR / "taurus" / "taurus_ML"
RTL_DIR = TAURUS_ML_DIR / "rtl"
RUNTIME_DIR = TAURUS_ML_DIR / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
RUNTIME_INPUT_PREFIX = "rtl_input_"
RUNTIME_OUTPUT_PREFIX = "rtl_output_"
RUNTIME_BINARY = RUNTIME_DIR / "mapreduce_runtime.out"
RUNTIME_TB = RTL_DIR / "runtime_tb_mapreduce_classifier.v"

if str(TAURUS_ML_DIR) not in sys.path:
    sys.path.append(str(TAURUS_ML_DIR))

try:
    from features import extract_features  # type: ignore
except Exception:  # pragma: no cover - fallback when module missing
    extract_features = None  # type: ignore


LABEL_INDEX_TO_CLASS = {0: "M", 1: "N", 2: "T"}
FORWARD_LABELS = {"N", "T"}
RTL_TIMEOUT = 5  # seconds


def _runtime_binary_stale() -> bool:
    if not RUNTIME_BINARY.exists():
        return True
    try:
        binary_mtime = RUNTIME_BINARY.stat().st_mtime
        for src in (RTL_DIR / "mapreduce_classifier.v", RUNTIME_TB):
            if not src.exists() or src.stat().st_mtime > binary_mtime:
                return True
    except OSError:
        return True
    return False


def _compile_rtl_classifier() -> None:
    if RUNTIME_TB.exists() is False:
        raise FileNotFoundError(f"Runtime testbench missing: {RUNTIME_TB}")
    cmd = [
        "iverilog",
        "-g2012",
        "-I",
        str(RTL_DIR),
        "-o",
        str(RUNTIME_BINARY),
        str(RUNTIME_TB),
        str(RTL_DIR / "mapreduce_classifier.v"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"iverilog failed ({proc.returncode}): {proc.stderr or proc.stdout}"
        )


def _ensure_rtl_ready() -> None:
    if _runtime_binary_stale():
        _compile_rtl_classifier()


def _packet_payload_bytes(packet) -> bytes:
    payload = b""
    if packet.haslayer(Raw):
        payload += bytes(packet[Raw].load)
    if packet.haslayer("Padding"):
        try:
            payload += bytes(packet["Padding"].load)
        except Exception:
            pass
    return payload


def _detect_payload_ptype(payload: bytes) -> Optional[str]:
    markers = {b"T|": "T", b"N|": "N", b"M": "M"}
    found = []
    for key, label in markers.items():
        idx = payload.find(key)
        if idx != -1:
            found.append((idx, label))
    if found:
        found.sort()
        return found[0][1]
    length = len(payload)
    if length == 0:
        return None
    if length <= 4:
        return "M"
    if 5 <= length <= 40:
        return "T"
    return "N"


def _packet_to_feature_vector(packet, stats) -> Optional[List[int]]:
    if extract_features is None:
        return None
    if not packet.haslayer(UDP) or not packet.haslayer("IP"):
        return None

    if stats:
        key, _, avg_len, _ = stats
        sip, sport, dip, dport, _ = key
    else:
        sip = packet["IP"].src
        dip = packet["IP"].dst
        sport = packet["UDP"].sport
        dport = packet["UDP"].dport
        avg_len = len(bytes(packet))

    payload = _packet_payload_bytes(packet)
    if payload:
        mid = payload[len(payload) // 2]
    else:
        mid = 128

    record = {
        "sip": sip,
        "dip": dip,
        "sport": int(sport),
        "dport": int(dport),
        "avg_len": int(round(float(avg_len))),
        "pkt_len": len(bytes(packet)),
        "mid": int(mid),
    }
    try:
        return extract_features(record)  # type: ignore[arg-type]
    except Exception:
        return None


def _invoke_rtl_classifier(features: List[int]) -> Optional[str]:
    try:
        _ensure_rtl_ready()
    except Exception as exc:
        _write_log_lines([f"RTL compile failed: {exc}"])
        return None

    timestamp = time.time_ns()
    input_path = RUNTIME_DIR / f"{RUNTIME_INPUT_PREFIX}{timestamp}.txt"
    output_path = RUNTIME_DIR / f"{RUNTIME_OUTPUT_PREFIX}{timestamp}.txt"

    try:
        with input_path.open("w", encoding="utf-8") as fh:
            fh.write(" ".join(str(v) for v in features) + "\n")

        cmd = [
            "vvp",
            str(RUNTIME_BINARY),
            f"+INPUT_FILE={input_path}",
            f"+OUTPUT_FILE={output_path}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=RTL_TIMEOUT)
        if proc.returncode != 0:
            message = proc.stderr.strip() or proc.stdout.strip() or "unknown error"
            _write_log_lines([f"vvp execution failed: {message}"])
            return None

        if not output_path.exists():
            _write_log_lines([f"RTL output missing: {output_path}"])
            return None
        with output_path.open("r", encoding="utf-8") as fh:
            line = fh.readline().strip()
        if not line:
            return None
        try:
            idx = int(line)
        except ValueError:
            _write_log_lines([f"Invalid RTL result: '{line}'"])
            return None
        return LABEL_INDEX_TO_CLASS.get(idx)
    except subprocess.TimeoutExpired:
        _write_log_lines(["RTL classifier timed out"])
        return None
    except Exception as exc:
        _write_log_lines([f"RTL classifier error: {exc}"])
        return None
    finally:
        for path in (input_path, output_path):
            try:
                if path.exists():
                    path.unlink()
            except Exception:
                pass


def classify_packet_with_rtl(packet, stats) -> Optional[str]:
    features = _packet_to_feature_vector(packet, stats)
    if features is None:
        return None
    return _invoke_rtl_classifier(features)


running = True
# mac_table: Dict[str, str] = {}
mac_table: Dict[str, List[str]] = {}  # 支持一个SRC对应多个in_iface
interfaces: List[str] = []
host_name: str = ""
local_macs = set()
recent_forwarded: Dict[Tuple[str, str, str], float] = {}
FORWARD_CACHE_TTL = 0.5
# per-flow stats: key = (src_ip, src_port, dst_ip, dst_port, proto)
flow_stats = {}
# structure: flow_stats[key] = {"count": int, "bytes": int, "first_ts": float, "last_ts": float}

def record_flow_stats(packet):
    """Update and return flow statistics for UDP/IPv4 packets.

    Returns (key, count, avg_len, pps) or None if packet is not UDP/IPv4.
    """
    try:
        # 只统计 UDP 包（支持 IPv4 和 IPv6）
        if not packet.haslayer(UDP):
            return None
        if packet.haslayer('IP'):
            sip = packet['IP'].src
            dip = packet['IP'].dst
            ipver = 'IP'
        elif packet.haslayer(IPv6):
            sip = packet[IPv6].src
            dip = packet[IPv6].dst
            ipver = 'IPv6'
        else:
            return None
        sport = packet['UDP'].sport
        dport = packet['UDP'].dport
        key = (sip, sport, dip, dport, 'UDP')
        pkt_len = len(bytes(packet))
        now = time.time()
        st = flow_stats.get(key)
        if st is None:
            flow_stats[key] = {"count": 1, "bytes": pkt_len, "first_ts": now, "last_ts": now}
            count = 1
            avg_len = pkt_len
            pps = 0.0
        else:
            st['count'] += 1
            st['bytes'] += pkt_len
            st['last_ts'] = now
            count = st['count']
            avg_len = st['bytes'] / count
            duration = st['last_ts'] - st['first_ts']
            pps = count / duration if duration > 0 else float('inf')
        return key, count, avg_len, pps
    except Exception:
        return None


def _log_packet_vector(res, packet):
    """Log a JSON vector describing the packet and flow stats to log/packet_vector.log.

    Vector fields: ts, ptype (N/T/M), sip, sport, dip, dport, proto, count, avg_len, pps, pkt_len, first, last
    """
    import json
    try:
        payload = b""
        if packet.haslayer(Raw):
            payload += bytes(packet[Raw].load)
        # detect ptype marker within payload
        ptype = None
        markers = {b"T|": "T", b"N|": "N", b"M": "M"}
        found = []
        for k, v in markers.items():
            i = payload.find(k)
            if i != -1:
                found.append((i, v))
        if found:
            found.sort()
            ptype = found[0][1]
        else:
            # heuristic
            if len(payload) <= 4:
                ptype = "M"
            elif 5 <= len(payload) <= 40:
                ptype = "T"
            else:
                ptype = "N"

        pkt_len = len(bytes(packet))
        # extract a single middle byte from payload (or None)
        mid = None
        if len(payload) > 0:
            mid_index = len(payload) // 2
            mid = payload[mid_index]

        if res:
            key, count, avg_len, pps = res
            sip, sport, dip, dport, proto = key
        else:
            # best-effort extraction
            if packet.haslayer('IP'):
                sip = packet['IP'].src
                dip = packet['IP'].dst
            elif packet.haslayer(IPv6):
                sip = packet[IPv6].src
                dip = packet[IPv6].dst
            else:
                sip = dip = None
            sport = packet['UDP'].sport if packet.haslayer('UDP') else None
            dport = packet['UDP'].dport if packet.haslayer('UDP') else None
            proto = 'UDP'
            count = 0
            avg_len = 0.0
            pps = 0.0

            # If we couldn't reliably extract a full five-tuple, skip logging.
            if sip is None or sport is None or dip is None or dport is None:
                return 

        vec = {
            #'ts': time.time(),
            'ptype': ptype,
            'sip': sip,
            'sport': sport,
            'dip': dip,
            'dport': dport,
            'proto': proto,
            'avg_len': float(avg_len),
            'pps': float(pps),
            'pkt_len': pkt_len,
            'mid': mid,
        }
        Path('log').mkdir(exist_ok=True)
        with open('log/packet_vector.log', 'a') as fh:
            fh.write(json.dumps(vec) + "\n")
    except Exception:
        return vec


def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def _write_log_lines(lines, mode="a") -> None:
    filename = "log/host_switch" + host_name + ".log"
    with open(filename, mode) as fh:
        for line in lines:
            fh.write(f"[{_ts()}] {line}\n")


def _log_unicast(in_iface: str, out_iface: str, packet) -> None:
    payload = ""
    # 只打印单播包payload，组播和广播不打印
    dst_mac = packet[Ether].dst
    # 判断是否为单播MAC
    if packet.haslayer(UDP) and not (dst_mac.startswith("ff:") or dst_mac.startswith("33:""")):
        payload = bytes(packet[UDP].payload).decode(errors="ignore")
    messages = [
        f"单播 sent packet from {in_iface} to {out_iface}",
        f"detail: dst={packet[Ether].dst} src={packet[Ether].src}"
    ]
    if payload:
        messages.append(f"payload='{payload}'")
    _write_log_lines(messages)

def _log_mac_table(table, mode="w") -> None:
    filename = "log/mac_table" + host_name + ".log"
    with open(filename, mode) as fh:
        for src, ifaces in table.items():
            for iface in ifaces:
                fh.write(f"[{_ts()}] {src} -> {iface}\n")

def _log_flood(in_iface: str, out_iface: str, packet) -> None:
    payload = ""
    # 只打印单播包payload，组播和广播不打印
    dst_mac = packet[Ether].dst
    messages = []
    # 判断是否为单播MAC
    if packet.haslayer(UDP) and not (dst_mac.startswith("ff:") or dst_mac.startswith("33:")):
        payload = bytes(packet[UDP].payload).decode(errors="ignore")
        if payload:
            messages = [
            f"广播 sent packet from {in_iface} to {out_iface}",
            f"detail: dst={packet[Ether].dst} src={packet[Ether].src}"
            ]
            messages.append(f"payload='{payload}'")
    _write_log_lines(messages)




def update_mac_table(packet):
        # 只在UDP包时更新mac表
        if not packet.haslayer(UDP):
            return
        src = packet[Ether].src
        in_iface = packet.sniffed_on
        if src:
            if src not in mac_table:
                mac_table[src] = [in_iface]
                _log_mac_table(mac_table)
                _write_log_lines([f"Learned {src} on {in_iface}"])
                _write_log_lines([packet.show(dump=True)])
            elif in_iface not in mac_table[src]:
                mac_table[src].append(in_iface)
                _log_mac_table(mac_table)
                _write_log_lines([f"Learned {src} on {in_iface}"])
                _write_log_lines([packet.show(dump=True)])



def is_internal_tag(packet, switch_id):
    # 判断 Raw 或 Padding 层是否带有本 switch 的 tag
    tag = f"[SW:{switch_id}]|".encode()
    if packet.haslayer(Raw):
        payload = bytes(packet[Raw].load)
        if payload.startswith(tag):
            return True
    if packet.haslayer('Padding'):
        pad = bytes(packet['Padding'].load)
        if pad.startswith(tag):
            return True
    return False

def need_forward(packet):
    src = packet[Ether].src
    in_iface = packet.sniffed_on
    switch_id = host_name
    # 如果包是本 switch 标记的，则不再转发
    if is_internal_tag(packet, switch_id):
        return False
    return True


def add_switch_tag(packet, switch_id):
    # 在任意包末尾加Padding层插入tag
    from scapy.packet import Padding
    tag = f"[SW:{switch_id}]|".encode()
    packet = packet.copy()
    packet.add_payload(Padding(tag))
    return packet

def forward_packet(packet):
    
    dst = packet[Ether].dst
    src = packet[Ether].src
    in_iface = packet.sniffed_on

    switch_id = host_name
    tagged_pkt = add_switch_tag(packet.copy(), switch_id)
    # 单播转发
    if dst in mac_table:
        # 只选该MAC的第一个接口发包
        out_iface = mac_table[dst][0]
        # 记录并计算 flow 统计（若为 UDP/IP 包）
        res = record_flow_stats(packet)
        if out_iface != in_iface:
            payload_type = _detect_payload_ptype(_packet_payload_bytes(packet))
            classification = classify_packet_with_rtl(packet, res)
            if classification == "M":
                _write_log_lines([
                    "Packet blocked by RTL classifier",
                    f"ptype={payload_type} prediction={classification} src={src} dst={dst}",
                ])
                return
            if classification is not None:
                _write_log_lines([
                    f"RTL classification -> forwarding",
                    f"ptype={payload_type} prediction={classification} src={src} dst={dst}",
                ])
            sendp(tagged_pkt, iface=out_iface, verbose=False)
            _log_unicast(in_iface, out_iface, tagged_pkt)
        return
    # 泛洪
    for iface in interfaces:
        if iface == in_iface:
            continue
        sendp(tagged_pkt, iface=iface, verbose=False)
        _log_flood(in_iface, iface, tagged_pkt)
        

def process_packet(packet):
    if need_forward(packet):
        #update_mac_table(packet)
        forward_packet(packet)


def main(argv):
    import json
    global interfaces
    global host_name
    global mac_table
    if len(argv) < 4:
        print("Usage: host_switch.py <host_name> <iface1> <iface2> [...] <mac_table_json>")
        return 1

    host_name = argv[1]
    interfaces = argv[2:-1]
    mac_table_path = argv[-1]
    local_macs = {get_if_hwaddr(iface) for iface in interfaces}
    _write_log_lines([f"Host name: {host_name}"], mode="w")
    _write_log_lines([f"Logging started for interfaces: {interfaces}"])
    _write_log_lines([f"Local MACs: {local_macs}"])
    
    with open(mac_table_path, "r") as f:
        _write_log_lines([f"Initial MAC table file: {mac_table_path}"])
        mac_table = json.load(f)
        _log_mac_table(mac_table)
        _write_log_lines([f"Initial MAC table file: {mac_table_path}"])
    

    sniff(
        iface=interfaces,
        prn=process_packet,
        store=0,
        #bufsize=64*1024*1024,
        stop_filter=lambda _: not running,
    )
    return 0


if __name__ == "__main__":
    _write_log_lines(["Host switch stopped"])
    sys.exit(main(sys.argv))
    
