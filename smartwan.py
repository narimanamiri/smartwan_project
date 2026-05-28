#!/usr/bin/env python3
"""
smartwan.py

A Linux/OpenWrt-friendly smart routing controller that:
- probes WAN paths
- watches live flows
- classifies flows by behavior
- scores paths with a learning loop
- writes nftables/ip rules so new destinations are routed dynamically

Design goals:
- no hardcoded game/server lists
- no fixed application database
- only learns from live traffic behavior and path quality
- safe dry-run mode by default; use --apply to make changes

Notes:
- Intended for router-class Linux systems.
- IPv4 is fully supported; IPv6 is intentionally left out in this prototype.
- conntrack is preferred for flow snapshots; ss fallback is used when conntrack is unavailable.
- nftables and policy routing are applied per destination IP with dynamic timeouts.
- Existing flows are pinned by learned destination IP rules; new flows can move as conditions change.

Example:
  sudo python3 smartwan.py --config config.example.json --apply

"""

from __future__ import annotations

import argparse
import dataclasses
import ipaddress
import json
import logging
import math
import os
import queue
import random
import re
import shlex
import signal
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Tuple


# ---------------------------
# Logging
# ---------------------------

LOG = logging.getLogger("smartwan")


# ---------------------------
# Data models
# ---------------------------

@dataclass
class WANConfig:
    name: str
    interface: str
    gateway: str
    table: int
    mark: int
    weight: float = 1.0
    probe_targets: List[str] = field(default_factory=lambda: ["1.1.1.1"])
    probe_interval_sec: float = 2.5
    route_metric: int = 100


@dataclass
class Config:
    wan_paths: List[WANConfig]
    probe_timeout_sec: float = 1.2
    flow_poll_interval_sec: float = 1.0
    assign_interval_sec: float = 1.0
    reward_interval_sec: float = 5.0
    hold_seconds_interactive: int = 30
    hold_seconds_realtime: int = 60
    hold_seconds_streaming: int = 180
    hold_seconds_bulk: int = 300
    default_timeout_seconds: int = 90
    sticky_min_seconds: int = 20
    health_weight: float = 0.7
    learned_weight: float = 0.3
    jitter_penalty: float = 0.8
    loss_penalty: float = 12.0
    retrans_penalty: float = 4.0
    rate_penalty: float = 0.02
    dry_run: bool = True
    manage_routing_tables: bool = True
    manage_nft: bool = True
    learning_decay: float = 0.92
    reward_smoothing: float = 0.3
    max_destinations_per_path: int = 20000
    conntrack_command: str = "conntrack"
    ping_command: str = "ping"
    nft_command: str = "nft"
    ip_command: str = "ip"
    ss_command: str = "ss"


@dataclass(frozen=True)
class FlowKey:
    proto: str
    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int


@dataclass
class FlowObservation:
    key: FlowKey
    packets: int = 0
    bytes: int = 0
    state: str = ""
    last_seen: float = 0.0
    first_seen: float = 0.0

    def average_packet_size(self) -> float:
        if self.packets <= 0:
            return 0.0
        return self.bytes / self.packets

    def duration(self, now: float) -> float:
        if self.first_seen <= 0:
            return 0.0
        return max(0.0, now - self.first_seen)


@dataclass
class PathSample:
    ts: float
    latency_ms: Optional[float]
    loss_pct: Optional[float]
    jitter_ms: Optional[float]


@dataclass
class PathHealth:
    latency_ms: float = 999.0
    jitter_ms: float = 999.0
    loss_pct: float = 100.0
    up: bool = False
    last_probe_ts: float = 0.0
    samples: Deque[PathSample] = field(default_factory=lambda: deque(maxlen=50))

    def update(self, sample: PathSample) -> None:
        self.samples.append(sample)
        self.last_probe_ts = sample.ts
        if sample.latency_ms is not None:
            self.latency_ms = ewma(self.latency_ms, sample.latency_ms, 0.35)
        if sample.jitter_ms is not None:
            self.jitter_ms = ewma(self.jitter_ms, sample.jitter_ms, 0.35)
        if sample.loss_pct is not None:
            self.loss_pct = ewma(self.loss_pct, sample.loss_pct, 0.35)
        self.up = sample.latency_ms is not None and sample.loss_pct is not None and sample.loss_pct < 100.0

    def score(self) -> float:
        # Lower is better. Normalize roughly to milliseconds-like units.
        if not self.up:
            return 1e9
        return (
            self.latency_ms
            + self.jitter_ms * 0.9
            + self.loss_pct * 12.0
        )


@dataclass
class PathState:
    config: WANConfig
    health: PathHealth = field(default_factory=PathHealth)
    learned: Dict[str, float] = field(default_factory=lambda: defaultdict(lambda: 0.0))
    active_destinations: Dict[str, float] = field(default_factory=dict)  # dst_ip -> expiry_ts
    last_selected_for_class: Dict[str, Tuple[str, float]] = field(default_factory=dict)
    failures: int = 0


# ---------------------------
# Utilities
# ---------------------------

def ewma(old: float, new: float, alpha: float) -> float:
    if old is None:
        return new
    return (1.0 - alpha) * old + alpha * new


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def now() -> float:
    return time.time()


def run_cmd(cmd: List[str], check: bool = False, timeout: Optional[float] = 10.0, dry_run: bool = False) -> subprocess.CompletedProcess:
    cmd_str = " ".join(shlex.quote(c) for c in cmd)
    if dry_run:
        LOG.info("[dry-run] %s", cmd_str)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    LOG.debug("exec: %s", cmd_str)
    return subprocess.run(cmd, check=check, timeout=timeout, text=True, capture_output=True)


def which_exists(binary: str) -> bool:
    from shutil import which
    return which(binary) is not None


def ensure_root_warning() -> None:
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        LOG.warning("Not running as root. Enforcement commands will likely fail.")


# ---------------------------
# Config loading
# ---------------------------

def load_config(path: Path) -> Config:
    data = json.loads(path.read_text(encoding="utf-8"))

    wan_paths = []
    for item in data.get("wan_paths", []):
        wan_paths.append(
            WANConfig(
                name=item["name"],
                interface=item["interface"],
                gateway=item["gateway"],
                table=int(item["table"]),
                mark=int(item["mark"]),
                weight=float(item.get("weight", 1.0)),
                probe_targets=list(item.get("probe_targets", ["1.1.1.1"])),
                probe_interval_sec=float(item.get("probe_interval_sec", 2.5)),
                route_metric=int(item.get("route_metric", 100)),
            )
        )
    if not wan_paths:
        raise ValueError("config must define at least one wan_paths entry")

    cfg = Config(
        wan_paths=wan_paths,
        probe_timeout_sec=float(data.get("probe_timeout_sec", 1.2)),
        flow_poll_interval_sec=float(data.get("flow_poll_interval_sec", 1.0)),
        assign_interval_sec=float(data.get("assign_interval_sec", 1.0)),
        reward_interval_sec=float(data.get("reward_interval_sec", 5.0)),
        hold_seconds_interactive=int(data.get("hold_seconds_interactive", 30)),
        hold_seconds_realtime=int(data.get("hold_seconds_realtime", 60)),
        hold_seconds_streaming=int(data.get("hold_seconds_streaming", 180)),
        hold_seconds_bulk=int(data.get("hold_seconds_bulk", 300)),
        default_timeout_seconds=int(data.get("default_timeout_seconds", 90)),
        sticky_min_seconds=int(data.get("sticky_min_seconds", 20)),
        health_weight=float(data.get("health_weight", 0.7)),
        learned_weight=float(data.get("learned_weight", 0.3)),
        jitter_penalty=float(data.get("jitter_penalty", 0.8)),
        loss_penalty=float(data.get("loss_penalty", 12.0)),
        retrans_penalty=float(data.get("retrans_penalty", 4.0)),
        rate_penalty=float(data.get("rate_penalty", 0.02)),
        dry_run=bool(data.get("dry_run", True)),
        manage_routing_tables=bool(data.get("manage_routing_tables", True)),
        manage_nft=bool(data.get("manage_nft", True)),
        learning_decay=float(data.get("learning_decay", 0.92)),
        reward_smoothing=float(data.get("reward_smoothing", 0.3)),
        max_destinations_per_path=int(data.get("max_destinations_per_path", 20000)),
        conntrack_command=str(data.get("conntrack_command", "conntrack")),
        ping_command=str(data.get("ping_command", "ping")),
        nft_command=str(data.get("nft_command", "nft")),
        ip_command=str(data.get("ip_command", "ip")),
        ss_command=str(data.get("ss_command", "ss")),
    )
    return cfg


# ---------------------------
# Flow parsing
# ---------------------------

CONNTRACK_RE = re.compile(
    r"^(?P<proto>tcp|udp)\s+"
    r".*?"
    r"(?:src=(?P<src_ip>\S+)\s+sport=(?P<src_port>\d+)\s+dst=(?P<dst_ip>\S+)\s+dport=(?P<dst_port>\d+)|"
    r"dst=(?P<dst_ip2>\S+)\s+sport=(?P<src_port2>\d+)\s+src=(?P<src_ip2>\S+)\s+dport=(?P<dst_port2>\d+))"
    r".*?"
    r"(?:packets=(?P<packets>\d+)\s+bytes=(?P<bytes>\d+)|bytes=(?P<bytes2>\d+)\s+packets=(?P<packets2>\d+))?"
    r".*$"
)

SS_RE = re.compile(
    r"^(?P<proto>tcp|udp)\s+"
    r"(?P<state>\S+)\s+"
    r"\d+\s+\d+\s+"
    r"(?P<local>[^ ]+)\s+"
    r"(?P<peer>[^ ]+)"
)

def parse_host_port(field: str) -> Tuple[str, int]:
    # Handles "1.2.3.4:1234" and "[2001:db8::1]:1234" if needed.
    if field.startswith("["):
        m = re.match(r"^\[(?P<ip>.+)\]:(?P<port>\d+)$", field)
        if not m:
            raise ValueError(field)
        return m.group("ip"), int(m.group("port"))
    ip_part, port_part = field.rsplit(":", 1)
    return ip_part, int(port_part)


def parse_conntrack_snapshot(text: str) -> Dict[FlowKey, FlowObservation]:
    flows: Dict[FlowKey, FlowObservation] = {}
    ts = now()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = CONNTRACK_RE.search(line)
        if not m:
            continue
        gd = m.groupdict()
        proto = gd["proto"]
        src_ip = gd.get("src_ip") or gd.get("src_ip2")
        dst_ip = gd.get("dst_ip") or gd.get("dst_ip2")
        src_port = int(gd.get("src_port") or gd.get("src_port2") or 0)
        dst_port = int(gd.get("dst_port") or gd.get("dst_port2") or 0)
        packets = int(gd.get("packets") or gd.get("packets2") or 0)
        bytes_ = int(gd.get("bytes") or gd.get("bytes2") or 0)
        if not (src_ip and dst_ip and src_port and dst_port):
            continue
        key = FlowKey(proto=proto, src_ip=src_ip, src_port=src_port, dst_ip=dst_ip, dst_port=dst_port)
        obs = FlowObservation(key=key, packets=packets, bytes=bytes_, last_seen=ts)
        obs.first_seen = ts
        flows[key] = obs
    return flows


def parse_ss_snapshot(text: str) -> Dict[FlowKey, FlowObservation]:
    flows: Dict[FlowKey, FlowObservation] = {}
    ts = now()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = SS_RE.search(line)
        if not m:
            continue
        gd = m.groupdict()
        proto = gd["proto"]
        state = gd["state"]
        try:
            src_ip, src_port = parse_host_port(gd["local"])
            dst_ip, dst_port = parse_host_port(gd["peer"])
        except Exception:
            continue
        # filter out listens / unroutable peers
        if dst_ip in ("0.0.0.0", "*") or dst_port == 0:
            continue
        key = FlowKey(proto=proto, src_ip=src_ip, src_port=src_port, dst_ip=dst_ip, dst_port=dst_port)
        obs = FlowObservation(key=key, packets=0, bytes=0, state=state, last_seen=ts, first_seen=ts)
        flows[key] = obs
    return flows


# ---------------------------
# Classifier
# ---------------------------

FLOW_CLASSES = ("interactive", "realtime", "streaming", "bulk", "general")

def classify_flow(obs: FlowObservation, delta_bytes_per_sec: float, retrans_hint: float = 0.0) -> str:
    proto = obs.key.proto.lower()
    avg_pkt = obs.average_packet_size()
    duration = obs.duration(now())
    rate = max(0.0, delta_bytes_per_sec)

    # Heuristic intent detector:
    # - interactive: small packets, short bursts, moderate rate
    # - realtime: UDP and small/medium packets
    # - streaming: long-lived, stable medium/high rate
    # - bulk: very high rate or large packet sizes
    # - general: everything else
    if rate > 2_000_000 or avg_pkt > 1200 or (duration > 20 and rate > 500_000):
        return "bulk"
    if proto == "udp" and avg_pkt > 0 and avg_pkt <= 600:
        return "realtime"
    if proto == "udp" and avg_pkt > 0 and avg_pkt <= 900 and duration < 300:
        return "interactive"
    if proto == "tcp" and duration > 30 and rate > 100_000:
        return "streaming"
    if duration < 120 and rate < 250_000 and avg_pkt <= 700:
        return "interactive"
    if retrans_hint > 5:
        return "interactive"
    return "general"


def recommended_hold_seconds(flow_class: str, cfg: Config) -> int:
    return {
        "interactive": cfg.hold_seconds_interactive,
        "realtime": cfg.hold_seconds_realtime,
        "streaming": cfg.hold_seconds_streaming,
        "bulk": cfg.hold_seconds_bulk,
        "general": cfg.default_timeout_seconds,
    }.get(flow_class, cfg.default_timeout_seconds)


# ---------------------------
# Telemetry and learning
# ---------------------------

class PathScorer:
    def __init__(self, cfg: Config, paths: Dict[str, PathState]):
        self.cfg = cfg
        self.paths = paths
        self.class_path_reward: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.class_path_count: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.lock = threading.Lock()

    def score_path(self, class_name: str, path: PathState) -> float:
        health_score = path.health.score()
        learned = self.class_path_reward[class_name][path.config.name]
        # Learned reward is positive for good paths; convert to a penalty-like negative score.
        learned_penalty = -learned
        # Weight by current path health + learned preference.
        return (
            self.cfg.health_weight * health_score
            + self.cfg.learned_weight * learned_penalty
            - path.config.weight * 1.5
        )

    def choose_path(self, class_name: str, exclude: Optional[str] = None) -> Optional[PathState]:
        with self.lock:
            candidates = []
            for p in self.paths.values():
                if not p.health.up:
                    continue
                if exclude and p.config.name == exclude:
                    continue
                candidates.append((self.score_path(class_name, p), p))
            if not candidates:
                # fallback to any configured path
                for p in self.paths.values():
                    if exclude and p.config.name == exclude:
                        continue
                    candidates.append((self.score_path(class_name, p), p))
            if not candidates:
                return None
            candidates.sort(key=lambda x: x[0])
            # light exploration
            if len(candidates) > 1 and random.random() < 0.08:
                return random.choice(candidates[: min(3, len(candidates))])[1]
            return candidates[0][1]

    def update_reward(self, class_name: str, path_name: str, reward: float) -> None:
        with self.lock:
            prev = self.class_path_reward[class_name][path_name]
            self.class_path_reward[class_name][path_name] = ewma(prev, reward, self.cfg.reward_smoothing)
            self.class_path_count[class_name][path_name] += 1

    def dump_summary(self) -> Dict[str, Dict[str, float]]:
        with self.lock:
            return {
                cls: dict(paths)
                for cls, paths in self.class_path_reward.items()
            }


# ---------------------------
# NFTable and routing enforcement
# ---------------------------

class RouterEnforcer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.table_name = "smartwan"
        self.path_set_names: Dict[str, str] = {}
        for p in cfg.wan_paths:
            self.path_set_names[p.name] = f"dst_{sanitize_name(p.name)}"

    def setup(self) -> None:
        if not self.cfg.manage_routing_tables and not self.cfg.manage_nft:
            return
        self._ensure_ip_rules_and_routes()
        self._ensure_nft_rules()

    def _ensure_ip_rules_and_routes(self) -> None:
        if not self.cfg.manage_routing_tables:
            return
        # Create default routes per table.
        for wan in self.cfg.wan_paths:
            # Add default route in each table.
            run_cmd(
                [self.cfg.ip_command, "route", "replace", "default", "via", wan.gateway, "dev", wan.interface, "table", str(wan.table)],
                dry_run=self.cfg.dry_run,
            )
            # Add a source-independent rule for fwmark -> table.
            run_cmd(
                [self.cfg.ip_command, "rule", "replace", "fwmark", str(wan.mark), "lookup", str(wan.table)],
                dry_run=self.cfg.dry_run,
            )
        # For main fallback, keep existing rules untouched.

    def _ensure_nft_rules(self) -> None:
        if not self.cfg.manage_nft:
            return
        # Create table and chains.
        commands = [
            [self.cfg.nft_command, "add", "table", "inet", self.table_name],
            [self.cfg.nft_command, "add", "chain", "inet", self.table_name, "prerouting", "{", "type", "filter", "hook", "prerouting", "priority", "mangle", ";", "}"],
            [self.cfg.nft_command, "add", "chain", "inet", self.table_name, "output", "{", "type", "route", "hook", "output", "priority", "mangle", ";", "}"],
        ]
        for cmd in commands:
            run_cmd(cmd, dry_run=self.cfg.dry_run)

        # Create per-path sets and rules.
        for wan in self.cfg.wan_paths:
            set_name = self.path_set_names[wan.name]
            run_cmd(
                [self.cfg.nft_command, "add", "set", "inet", self.table_name, set_name, "{", "type", "ipv4_addr", ";", "flags", "timeout", ";", "}"],
                dry_run=self.cfg.dry_run,
            )
            # prerouting mark
            run_cmd(
                [
                    self.cfg.nft_command, "add", "rule", "inet", self.table_name, "prerouting",
                    "ip", "daddr", f"@{set_name}",
                    "meta", "mark", "set", str(wan.mark),
                ],
                dry_run=self.cfg.dry_run,
            )
            # output mark for router-originated flows
            run_cmd(
                [
                    self.cfg.nft_command, "add", "rule", "inet", self.table_name, "output",
                    "ip", "daddr", f"@{set_name}",
                    "meta", "mark", "set", str(wan.mark),
                ],
                dry_run=self.cfg.dry_run,
            )

    def add_destination(self, wan_name: str, dst_ip: str, timeout_seconds: int) -> None:
        if not self.cfg.manage_nft:
            return
        with self.lock:
            set_name = self.path_set_names[wan_name]
            # nft uses timeout format with s suffix.
            cmd = [
                self.cfg.nft_command, "add", "element", "inet", self.table_name, set_name,
                "{", dst_ip, "timeout", f"{int(timeout_seconds)}s", "}",
            ]
            run_cmd(cmd, dry_run=self.cfg.dry_run)

    def set_flow_route(self, wan_name: str, dst_ip: str, timeout_seconds: int) -> None:
        self.add_destination(wan_name, dst_ip, timeout_seconds)

    def cleanup(self) -> None:
        # Optional cleanup could be added here; default is no destructive deletion.
        pass


# ---------------------------
# Flow tracker
# ---------------------------

class FlowTracker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.prev: Dict[FlowKey, FlowObservation] = {}
        self.current: Dict[FlowKey, FlowObservation] = {}
        self.lock = threading.Lock()

    def snapshot(self) -> Dict[FlowKey, FlowObservation]:
        text = ""
        if which_exists(self.cfg.conntrack_command):
            try:
                proc = run_cmd([self.cfg.conntrack_command, "-L", "-o", "extended"], check=False, timeout=8.0, dry_run=False)
                if proc.returncode == 0 and proc.stdout:
                    text = proc.stdout
                    flows = parse_conntrack_snapshot(text)
                else:
                    flows = self._fallback_ss()
            except Exception as e:
                LOG.debug("conntrack snapshot failed: %s", e)
                flows = self._fallback_ss()
        else:
            flows = self._fallback_ss()

        with self.lock:
            self.prev = self.current
            self.current = flows
        return flows

    def _fallback_ss(self) -> Dict[FlowKey, FlowObservation]:
        if not which_exists(self.cfg.ss_command):
            return {}
        try:
            proc = run_cmd([self.cfg.ss_command, "-Htanup"], check=False, timeout=8.0, dry_run=False)
            if proc.returncode == 0 and proc.stdout:
                return parse_ss_snapshot(proc.stdout)
        except Exception as e:
            LOG.debug("ss fallback failed: %s", e)
        return {}

    def deltas(self) -> Dict[FlowKey, Tuple[Optional[int], Optional[int]]]:
        """Return per-flow (bytes_delta, packets_delta) between last two snapshots."""
        with self.lock:
            result: Dict[FlowKey, Tuple[Optional[int], Optional[int]]] = {}
            for key, cur in self.current.items():
                prev = self.prev.get(key)
                if not prev:
                    result[key] = (None, None)
                    continue
                result[key] = (max(0, cur.bytes - prev.bytes), max(0, cur.packets - prev.packets))
            return result


# ---------------------------
# Probing
# ---------------------------

class ProbeWorker(threading.Thread):
    def __init__(self, cfg: Config, path: PathState):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.path = path
        self.stop_event = threading.Event()

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        target_cycle = deque(self.path.config.probe_targets)
        if not target_cycle:
            target_cycle.append("1.1.1.1")
        while not self.stop_event.is_set():
            target = target_cycle[0]
            target_cycle.rotate(-1)
            sample = self._probe_once(target)
            self.path.health.update(sample)
            time.sleep(self.path.config.probe_interval_sec)

    def _probe_once(self, target: str) -> PathSample:
        t0 = now()
        cmd = [
            self.cfg.ping_command,
            "-n",
            "-c",
            "1",
            "-W",
            str(max(1, int(round(self.cfg.probe_timeout_sec)))),
            target,
        ]
        try:
            proc = run_cmd(cmd, check=False, timeout=self.cfg.probe_timeout_sec + 2.0, dry_run=False)
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            latency = None
            m = re.search(r"time[=<](?P<lat>[\d\.]+)\s*ms", out)
            if m:
                latency = float(m.group("lat"))

            loss = 100.0 if proc.returncode != 0 else 0.0
            if "100% packet loss" in out or "1 packets transmitted, 0 received" in out:
                loss = 100.0

            jitter = None
            if latency is not None:
                # single-sample jitter is not measurable; approximate with recent spread.
                recent = [s.latency_ms for s in self.path.health.samples if s.latency_ms is not None][-5:]
                if len(recent) >= 2:
                    jitter = statistics.pstdev(recent)
                else:
                    jitter = 0.0
            return PathSample(ts=t0, latency_ms=latency, loss_pct=loss, jitter_ms=jitter)
        except Exception as e:
            LOG.debug("probe failure for %s on %s: %s", target, self.path.config.name, e)
            return PathSample(ts=t0, latency_ms=None, loss_pct=100.0, jitter_ms=None)


# ---------------------------
# Smart routing controller
# ---------------------------

@dataclass
class ManagedFlow:
    key: FlowKey
    flow_class: str
    path_name: str
    first_seen: float
    last_seen: float
    expires_at: float
    observed_bytes: int = 0
    observed_packets: int = 0
    last_reward_ts: float = 0.0
    reward_baseline_bytes: int = 0
    reward_baseline_ts: float = 0.0


class SmartWANController:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.paths: Dict[str, PathState] = {w.name: PathState(config=w) for w in cfg.wan_paths}
        self.scorer = PathScorer(cfg, self.paths)
        self.enforcer = RouterEnforcer(cfg)
        self.tracker = FlowTracker(cfg)
        self.flow_map: Dict[FlowKey, ManagedFlow] = {}
        self.stop_event = threading.Event()
        self.workers: List[threading.Thread] = []
        self.lock = threading.Lock()
        self.last_reward_run = 0.0

    def start(self) -> None:
        self.enforcer.setup()
        for p in self.paths.values():
            worker = ProbeWorker(self.cfg, p)
            worker.start()
            self.workers.append(worker)

        self._run_loop()

    def stop(self) -> None:
        self.stop_event.set()
        for w in self.workers:
            if isinstance(w, ProbeWorker):
                w.stop()

    def _run_loop(self) -> None:
        LOG.info("smartwan controller started")
        last_flow_poll = 0.0
        last_assign = 0.0
        last_reward = 0.0

        while not self.stop_event.is_set():
            t = now()
            if t - last_flow_poll >= self.cfg.flow_poll_interval_sec:
                self.tracker.snapshot()
                self._update_flow_observations()
                last_flow_poll = t

            if t - last_assign >= self.cfg.assign_interval_sec:
                self._assign_new_flows()
                last_assign = t

            if t - last_reward >= self.cfg.reward_interval_sec:
                self._update_learning_rewards()
                self._expire_stale_mappings()
                last_reward = t

            time.sleep(0.2)

    def _update_flow_observations(self) -> None:
        cur = self.tracker.current
        prev = self.tracker.prev
        t = now()
        for key, obs in cur.items():
            prev_obs = prev.get(key)
            if prev_obs:
                obs.first_seen = prev_obs.first_seen or prev_obs.last_seen or t
            else:
                obs.first_seen = obs.first_seen or t

    def _flow_rate(self, key: FlowKey) -> float:
        cur = self.tracker.current.get(key)
        prev = self.tracker.prev.get(key)
        if not cur or not prev:
            return 0.0
        dt = max(0.001, cur.last_seen - prev.last_seen)
        db = max(0, cur.bytes - prev.bytes)
        return db / dt

    def _assign_new_flows(self) -> None:
        flows = self.tracker.current
        deltas = self.tracker.deltas()
        t = now()
        for key, obs in flows.items():
            if ipaddress.ip_address(key.dst_ip).is_loopback:
                continue
            if self._is_private_destination(key.dst_ip):
                # avoid routing private LAN destinations
                continue

            if key in self.flow_map:
                mf = self.flow_map[key]
                mf.last_seen = t
                continue

            delta_bytes, delta_pkts = deltas.get(key, (None, None))
            rate = 0.0
            if delta_bytes is not None:
                dt = max(0.001, self.cfg.flow_poll_interval_sec)
                rate = float(delta_bytes) / dt
            retrans_hint = self._retrans_hint_for_flow(key)
            flow_class = classify_flow(obs, rate, retrans_hint)
            path = self.scorer.choose_path(flow_class)
            if path is None:
                continue

            hold = recommended_hold_seconds(flow_class, self.cfg)
            mf = ManagedFlow(
                key=key,
                flow_class=flow_class,
                path_name=path.config.name,
                first_seen=t,
                last_seen=t,
                expires_at=t + hold,
                observed_bytes=obs.bytes,
                observed_packets=obs.packets,
                reward_baseline_bytes=obs.bytes,
                reward_baseline_ts=t,
            )
            self.flow_map[key] = mf

            LOG.info(
                "assign flow %-10s %s:%d -> %s:%d  class=%s  path=%s  rate=%.1f B/s avg_pkt=%.1f",
                key.proto,
                key.src_ip,
                key.src_port,
                key.dst_ip,
                key.dst_port,
                flow_class,
                path.config.name,
                rate,
                obs.average_packet_size(),
            )

            # Make new destination sticky on the chosen path.
            self.enforcer.set_flow_route(path.config.name, key.dst_ip, hold)

    def _update_learning_rewards(self) -> None:
        t = now()
        for key, mf in list(self.flow_map.items()):
            obs = self.tracker.current.get(key)
            if not obs:
                continue

            path = self.paths.get(mf.path_name)
            if not path:
                continue

            # Reward formulation:
            # - better latency/loss/jitter on the selected path is rewarded
            # - high retrans/very high rate with unstable health is penalized
            h = path.health
            quality = 100.0 - clamp(h.loss_pct, 0.0, 100.0)
            latency_bonus = max(0.0, 250.0 - h.latency_ms) / 2.5
            jitter_bonus = max(0.0, 100.0 - h.jitter_ms) / 2.0
            rate = self._flow_rate(key)
            bulk_penalty = max(0.0, rate - 750_000) / 250_000.0
            reward = quality * 0.5 + latency_bonus * 0.25 + jitter_bonus * 0.25 - bulk_penalty

            # Update learning. Stronger update when flow has survived long enough.
            age = max(0.0, t - mf.first_seen)
            if age > 5:
                self.scorer.update_reward(mf.flow_class, mf.path_name, reward)

            # Keep the mapping fresh if the destination is still active.
            if t < mf.expires_at:
                self.enforcer.set_flow_route(mf.path_name, key.dst_ip, int(mf.expires_at - t) + 5)

        self._rebalance_existing_assignments()

    def _rebalance_existing_assignments(self) -> None:
        """For future new flows, gently bias learned scores by path class without flapping active mappings."""
        # This prototype intentionally avoids moving active flows aggressively.
        # New flows will adapt immediately using current health + learned reward.
        pass

    def _expire_stale_mappings(self) -> None:
        t = now()
        for key, mf in list(self.flow_map.items()):
            cur = self.tracker.current.get(key)
            if cur is None:
                # flow vanished
                del self.flow_map[key]
                continue
            if t > mf.expires_at:
                del self.flow_map[key]
                continue
            # refresh "last seen"
            mf.last_seen = t

        # cleanup stale path destination tracking
        for path in self.paths.values():
            expired = [dst for dst, expiry in path.active_destinations.items() if expiry <= t]
            for dst in expired:
                path.active_destinations.pop(dst, None)

    def _retrans_hint_for_flow(self, key: FlowKey) -> float:
        # Best-effort hint from ss output: count "retrans" if available.
        # In this prototype we do not keep a full tcp_info parser.
        return 0.0

    @staticmethod
    def _is_private_destination(ip: str) -> bool:
        try:
            addr = ipaddress.ip_address(ip)
            return addr.is_private or addr.is_link_local or addr.is_multicast or addr.is_reserved
        except Exception:
            return True

    def export_state(self) -> Dict[str, object]:
        return {
            "paths": {
                name: {
                    "latency_ms": state.health.latency_ms,
                    "jitter_ms": state.health.jitter_ms,
                    "loss_pct": state.health.loss_pct,
                    "up": state.health.up,
                    "learned": dict(state.learned),
                }
                for name, state in self.paths.items()
            },
            "learning": self.scorer.dump_summary(),
            "flows": [
                {
                    "key": dataclasses.asdict(mf.key),
                    "flow_class": mf.flow_class,
                    "path_name": mf.path_name,
                    "expires_at": mf.expires_at,
                    "first_seen": mf.first_seen,
                }
                for mf in self.flow_map.values()
            ],
        }


def sanitize_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip().lower())[:32] or "wan"


# ---------------------------
# CLI / main
# ---------------------------

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Smart WAN / SD-WAN-like dynamic route controller")
    p.add_argument("--config", required=True, type=Path, help="Path to config JSON")
    p.add_argument("--apply", action="store_true", help="Apply nft/ip rules instead of dry-run")
    p.add_argument("--once", action="store_true", help="Run one snapshot/assignment cycle and exit")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--export-state", type=Path, help="Write current state JSON to a file on exit")
    return p


def main() -> int:
    args = build_argparser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    ensure_root_warning()

    cfg = load_config(args.config)
    if args.apply:
        cfg.dry_run = False

    LOG.info("loaded %d WAN paths", len(cfg.wan_paths))
    LOG.info("mode: %s", "APPLY" if not cfg.dry_run else "DRY-RUN")

    controller = SmartWANController(cfg)

    def handle_signal(sig, frame):
        LOG.warning("received signal %s, stopping", sig)
        controller.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    if args.once:
        controller.enforcer.setup()
        controller.tracker.snapshot()
        controller._update_flow_observations()
        controller._assign_new_flows()
        controller._update_learning_rewards()
        controller._expire_stale_mappings()
        if args.export_state:
            args.export_state.write_text(json.dumps(controller.export_state(), indent=2), encoding="utf-8")
        return 0

    try:
        controller.start()
    finally:
        if args.export_state:
            args.export_state.write_text(json.dumps(controller.export_state(), indent=2), encoding="utf-8")
        controller.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
