from __future__ import annotations

import json
from typing import Any, Dict, List

# All features are integers to simplify downstream hardware implementation.
FEATURE_NAMES: List[str] = [
    "sip_octet_3",
    "sip_octet_4",
    "dip_octet_3",
    "dip_octet_4",
    "sport_delta",
    "dport_delta",
    "avg_len_delta",
    "pkt_len_delta",
    "mid_delta",
]


SPORT_BASE = 21_000
DPORT_BASE = 21_000
AVG_LEN_BASE = 150
PKT_LEN_BASE = 150
MID_BASE = 128


def _extract_ip_octets(ip: str) -> List[int]:
    octets = ip.split(".")
    if len(octets) != 4:
        raise ValueError(f"Unexpected IP format: {ip}")
    return [int(part) for part in octets]


def extract_features(record: Dict[str, Any]) -> List[int]:
    """Convert a packet record into a fixed-length integer feature vector."""
    sip = _extract_ip_octets(str(record["sip"]))
    dip = _extract_ip_octets(str(record["dip"]))

    sport = int(record["sport"]) - SPORT_BASE
    dport = int(record["dport"]) - DPORT_BASE
    avg_len = int(round(float(record["avg_len"]))) - AVG_LEN_BASE
    pkt_len = int(record["pkt_len"]) - PKT_LEN_BASE
    mid = int(record["mid"]) - MID_BASE

    features = [
        sip[2],
        sip[3],
        dip[2],
        dip[3],
        sport,
        dport,
        avg_len,
        pkt_len,
        mid,
    ]
    return features


def parse_packet_line(line: str) -> Dict[str, object]:
    return json.loads(line)
