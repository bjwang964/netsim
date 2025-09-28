
import os
import signal
from pathlib import Path
from mininet.log import  info



SCRIPT_DIR = Path(__file__).resolve().parent / "scapy"
SWITCH_SCRIPT = SCRIPT_DIR / "host_switch.py"
SCAPY_SENDER_SCRIPT = SCRIPT_DIR / "scapy_sender.py"
SCAPY_RECEIVER_SCRIPT = SCRIPT_DIR / "scapy_receiver.py"

LOG_DIR = Path(__file__).resolve().parent  / "log"
LOG_DIR.mkdir(exist_ok=True)
SCAPY_SENDER_LOG = LOG_DIR / "auto_scapy_sender.log"
SCAPY_RECEIVER_LOG = LOG_DIR / "auto_scapy_receiver.log"




def start_receive_host(host, intf, core_id=0):
    recv_cmd = [
    "taskset", "-c", str(core_id),
    "python3",
    str(SCAPY_RECEIVER_SCRIPT),
    "--iface", intf.name,
    "--filter","udp",
    "--log", str(SCAPY_RECEIVER_LOG),
    ]
    with open(SCAPY_RECEIVER_LOG, "w") as f:
        f.write(f"recv_cmd: {' '.join(recv_cmd)}\n")
    proc = host.popen(recv_cmd)  # type: ignore[attr-defined]
    return proc

def start_send_host(host, src_intf, dst_intf, core_id=0):
    send_cmd = [
    "taskset", "-c", str(core_id),
    "python3",
    str(SCAPY_SENDER_SCRIPT),
    "--dest", "10.0.0.2",
    "--dport", "5000",
    "--count","-1",
    "--interval","0",
    "--payload", f"auto-from-{host.name}",
    "--iface", src_intf.name,
    "--dst-mac", dst_intf.MAC(),
    "--src-mac",src_intf.MAC(),
    "--log", str(SCAPY_SENDER_LOG),
    ]
    with open(SCAPY_SENDER_LOG, "w") as f:
        f.write(f"send_cmd: {' '.join(send_cmd)}\n")
    host.cmd(f"ifconfig {src_intf.name} txqueuelen 20000")
    proc = host.popen(send_cmd)  # type: ignore[attr-defined]
    return proc

def start_host_switch(host, mac_table, core_id):
    interfaces = [intf.name for intf in host.intfList() if intf.name != "lo"]
    for iface in interfaces:
        host.cmd(f"ip link set {iface} promisc on")
        host.cmd(f"ifconfig {iface} txqueuelen 20000")
    info(f"Starting host-switch on interfaces: {interfaces} on core {core_id}\n")

    import json, os
    mac_table_path = f"/tmp/{host.name}_mac_table.json"
    with open(mac_table_path, "w") as f:
        json.dump(mac_table, f)
    # 启动host_switch时传文件路径
    info(f"mac_table_path: {mac_table_path}\n")
    return host.popen(["python3", str(SWITCH_SCRIPT), host.name, *interfaces, mac_table_path])


def stop_process(proc):
    if proc is None:
        return
    try:
        os.kill(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    proc.wait()

def check_script_exists():
    scripts = [SWITCH_SCRIPT, SCAPY_SENDER_SCRIPT, SCAPY_RECEIVER_SCRIPT]
    info(scripts)
    for script_path in scripts:
        if not script_path.exists():
            raise FileNotFoundError(f"Missing helper script: {script_path}")
