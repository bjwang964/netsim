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



def build_spine_mac_table(net, host_list, spine_index=0):
    spine = net.get("spine"+str(spine_index))
    mac_table = {}
    spine_intfs = spine.intfList()
    mac_table[host_list[0].MAC()] = [spine_intfs[0].name]
    mac_table[host_list[1].MAC()] = [spine_intfs[1].name]
    mac_table[host_list[2].MAC()] = [spine_intfs[2].name]
    mac_table[host_list[3].MAC()] = [spine_intfs[3].name]
    mac_table[host_list[4].MAC()] = [spine_intfs[0].name]
    mac_table[host_list[5].MAC()] = [spine_intfs[1].name]
    mac_table[host_list[6].MAC()] = [spine_intfs[2].name]
    mac_table[host_list[7].MAC()] = [spine_intfs[3].name]
    return mac_table

def build_leaf_mac_table(net, host_list, leaf_index=0, hi=0, hj=1):
    leaf = net.get("leaf"+str(leaf_index))
    mac_table = {}
    leaf_intfs = leaf.intfList()
    hi = leaf_index
    hj = leaf_index + 4
    for i in range(8):
        if i == hi:
            mac_table[host_list[i].MAC()] = [leaf_intfs[2].name]
        elif i == hj:
            mac_table[host_list[i].MAC()] = [leaf_intfs[3].name]
        else:
            mac_table[host_list[i].MAC()] = [leaf_intfs[leaf_index%2].name, leaf_intfs[(leaf_index+1)%2].name]
    return mac_table


class HostSwitchTopo(Topo):
    def build(self, **_opts):
        h0 = self.addHost("h0")
        h1 = self.addHost("h1")
        h2 = self.addHost("h2")
        h3 = self.addHost("h3")
        h4 = self.addHost("h4")
        h5 = self.addHost("h5")
        h6 = self.addHost("h6")
        h7 = self.addHost("h7")


        leaf0 = self.addHost("leaf0", cpu=2)
        leaf1 = self.addHost("leaf1", cpu=2)
        leaf2 = self.addHost("leaf2", cpu=2)
        leaf3 = self.addHost("leaf3", cpu=2)


        spine0 = self.addHost("spine0", cpu=2)
        spine1 = self.addHost("spine1", cpu=2)


        self.addLink(spine0, leaf0)
        self.addLink(spine0, leaf1)
        self.addLink(spine0, leaf2)
        self.addLink(spine0, leaf3)

        self.addLink(spine1, leaf0)
        self.addLink(spine1, leaf1)
        self.addLink(spine1, leaf2)
        self.addLink(spine1, leaf3)

        self.addLink(leaf0, h0)
        self.addLink(leaf1, h1)
        self.addLink(leaf2, h2)
        self.addLink(leaf3, h3)
        self.addLink(leaf0, h4)
        self.addLink(leaf1, h5)
        self.addLink(leaf2, h6)
        self.addLink(leaf3, h7)

def run():
    check_script_exists()
    topo = HostSwitchTopo()
    net = Mininet(topo=topo, controller=None)

    info("Starting network...\n")
    net.start()

    host_list = [net.get(f"h{i}") for i in range(8)]
    spine0_mac_table = build_spine_mac_table(net, host_list, spine_index=0)
    spine1_mac_table = build_spine_mac_table(net, host_list, spine_index=1)
    leaf0_mac_table = build_leaf_mac_table(net, host_list, leaf_index=0)
    leaf1_mac_table = build_leaf_mac_table(net, host_list, leaf_index=1)
    leaf2_mac_table = build_leaf_mac_table(net, host_list, leaf_index=2)
    leaf3_mac_table = build_leaf_mac_table(net, host_list, leaf_index=3)




    spine0_proc = start_host_switch(net.get("spine0"), spine0_mac_table, 0)
    spine1_proc = start_host_switch(net.get("spine1"), spine1_mac_table, 1)
    leaf0_proc = start_host_switch(net.get("leaf0"), leaf0_mac_table, 2)
    leaf1_proc = start_host_switch(net.get("leaf1"), leaf1_mac_table, 3)
    leaf2_proc = start_host_switch(net.get("leaf2"), leaf2_mac_table, 4)
    leaf3_proc = start_host_switch(net.get("leaf3"), leaf3_mac_table, 5)

    h0_proc = start_receive_host(host_list[0], host_list[0].defaultIntf(), 13)
    time.sleep(1)  # Ensure receiver is ready before sender starts
    #h4_proc = start_send_host(host_list[4], host_list[4].defaultIntf(), host_list[0].defaultIntf())
    h1_proc = start_send_host(host_list[1], host_list[1].defaultIntf(), host_list[0].defaultIntf(), 6)
    h2_proc = start_send_host(host_list[2], host_list[2].defaultIntf(), host_list[0].defaultIntf(), 7)
    h3_proc = start_send_host(host_list[3], host_list[3].defaultIntf(), host_list[0].defaultIntf(), 8)
    h4_proc = start_send_host(host_list[4], host_list[4].defaultIntf(), host_list[0].defaultIntf(), 9)
    h5_proc = start_send_host(host_list[5], host_list[5].defaultIntf(), host_list[0].defaultIntf(), 10)
    h6_proc = start_send_host(host_list[6], host_list[6].defaultIntf(), host_list[0].defaultIntf(), 11)
    h7_proc = start_send_host(host_list[7], host_list[7].defaultIntf(), host_list[0].defaultIntf(), 12)
    # h2_proc = start_send_host(host_list[2], host_list[2].defaultIntf(), host_list[0].defaultIntf())
    #h0_proc = start_send_host(h0, h0_intf, h2_intf)


    build_graph(net, topo)

    CLI(net)
    info("Stopping host...\n")
    stop_process(spine0_proc)
    stop_process(spine1_proc)
    stop_process(leaf0_proc)
    stop_process(leaf1_proc)
    stop_process(leaf2_proc)
    stop_process(leaf3_proc)
    stop_process(h0_proc)
    stop_process(h1_proc)
    stop_process(h2_proc)
    stop_process(h3_proc)
    stop_process(h4_proc)
    stop_process(h5_proc)
    stop_process(h6_proc)
    stop_process(h7_proc)
    info("Stopping network...\n")
    net.stop()



if __name__ == "__main__":
    setLogLevel("info")
    run()

