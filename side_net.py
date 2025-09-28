#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""scapy_switch_topo.py

Mininet topology that uses a host-based Scapy bridge. Provides helpers to start
Scapy-based senders/receivers and automatically launches a Scapy packet sender
when the network boots.
"""

import os
import signal
from pathlib import Path
import time

from mininet.cli import CLI
from mininet.log import setLogLevel, info
from mininet.net import Mininet
from mininet.topo import Topo
from host_op import *

def build_graph(net, topo):
    with open('ft.dot', 'w') as f:
        f.write('graph G {\n')
        # 节点只显示主机名
        for host in net.hosts:
            f.write('    "%s" [label="%s"] ;\n' % (host.name, host.name))
        # 每条边显示两端端口名和MAC
        for l in topo.links():
            node1, node2 = l[0], l[1]
            # 获取两端主机对象
            h1 = net.get(node1)
            h2 = net.get(node2)
            # 获取连接的端口（接口）
            # Mininet的link接口顺序与intfList顺序一致，通常第一个未分配的接口就是新建的link
            # 这里用intfList()遍历，找到对端是node2的接口
            intf1 = next((i for i in h1.intfList() if i.link and (i.link.intf1.node.name == node2 or i.link.intf2.node.name == node2)), None)
            intf2 = next((i for i in h2.intfList() if i.link and (i.link.intf1.node.name == node1 or i.link.intf2.node.name == node1)), None)
            # 构造label
            label1 = intf1.name + ': ' + intf1.MAC() if intf1 else ''
            label2 = intf2.name + ': ' + intf2.MAC() if intf2 else ''
            label = '%s\n<->\n%s' % (label1, label2)
            f.write('    "%s" -- "%s" [label="%s"] ;\n' % (node1, node2, label))
        f.write('}\n')
    os.system('dot -Tpng ft.dot -o ft.png')




class HostSwitchTopo(Topo):
    def build(self, **_opts):
        h0 = self.addHost("h0")
        h1 = self.addHost("h1")
        h2 = self.addHost("h2")
        h3 = self.addHost("h3")
        s0 = self.addHost("s0")


        self.addLink(h0, s0)
        self.addLink(h1, s0)
        self.addLink(h2, s0)
        self.addLink(h3, s0)


def build_mac_table(net, host_list):
    spine = net.get("s0")
    mac_table = {}
    spine_intfs = spine.intfList()
    mac_table[host_list[0].MAC()] = [spine_intfs[0].name]
    mac_table[host_list[1].MAC()] = [spine_intfs[1].name]
    mac_table[host_list[2].MAC()] = [spine_intfs[2].name]
    mac_table[host_list[3].MAC()] = [spine_intfs[3].name]
    return mac_table



def run():
    check_script_exists()
    topo = HostSwitchTopo()
    net = Mininet(topo=topo, controller=None)

    info("Starting network...\n")
    net.start()

    host_list = [net.get(f"h{i}") for i in range(4)]
    mac_table = build_mac_table(net, host_list)




    s0_proc = start_host_switch(net.get("s0"), mac_table, 0)

    h0_proc = start_receive_host(host_list[0], host_list[0].defaultIntf(), 13)
    time.sleep(1)  
    h1_proc = start_send_host(host_list[2], host_list[2].defaultIntf(), host_list[0].defaultIntf(), 6)
    h2_proc = start_send_host(host_list[2], host_list[2].defaultIntf(), host_list[0].defaultIntf(), 7)
    h3_proc = start_send_host(host_list[3], host_list[3].defaultIntf(), host_list[0].defaultIntf(), 8)
    


    build_graph(net, topo)

    CLI(net)
    info("Stopping host...\n")
    stop_process(s0_proc)
    stop_process(h0_proc)
    stop_process(h1_proc)
    stop_process(h2_proc)
    stop_process(h3_proc)
    info("Stopping network...\n")
    net.stop()



if __name__ == "__main__":
    setLogLevel("info")
    run()

