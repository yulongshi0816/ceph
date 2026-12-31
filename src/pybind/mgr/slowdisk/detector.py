"""Pure-Python detection engine and state machine for slowdisk mgr module.

A disk is slow when it is clearly slower than comparable disks at the same
moment, for most of the recent windows:

  - Peers are disks of the same model and the same use (BlueStore roles) that
    carry at least half of this disk's load, so a busy disk is never compared
    with idle ones, and a cluster-wide workload change moves the reference too.
  - Where there are not enough such peers, the latency history of the cohort at
    the same load is used, once it covers a full day.
  - A share of IOs >= 500ms far above the peers finds intermittent slowness.
  - An IO stuck in flight is reported even if nothing completes.
  - IO errors returned by the kernel classify the disk as BAD_DISK.
"""

from dataclasses import dataclass, field
import math
import statistics
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from zlib import crc32

BUCKET_SUFFIXES: Tuple[str, ...] = (
    'lt_1ms',
    'lt_2ms',
    'lt_5ms',
    'lt_10ms',
    'lt_20ms',
    'lt_50ms',
    'lt_100ms',
    'lt_200ms',
    'lt_500ms',
    'ge_500ms',
)

# Lower and upper bounds (ms) for each of the 10 histogram buckets.
BUCKET_BOUNDS_MS: Tuple[Tuple[float, float], ...] = (
    (0.0, 1.0),
    (1.0, 2.0),
    (2.0, 5.0),
    (5.0, 10.0),
    (10.0, 20.0),
    (20.0, 50.0),
    (50.0, 100.0),
    (100.0, 200.0),
    (200.0, 500.0),
    (500.0, 1000.0),
)

OP_TYPES: Tuple[str, ...] = ('read', 'write', 'flush')

# What is judged. A commit is a write plus its share of the flushes: with the
# volatile write cache on, a disk acks writes at once and pays in the flush, with
# the cache off it is the other way round. Only the sum can be compared.
JUDGED_OPS: Tuple[str, ...] = ('read', 'commit')

STATE_HEALTHY = 'HEALTHY'
STATE_SUSPECT = 'SUSPECT'
STATE_CONFIRMED = 'CONFIRMED_SLOW'
STATE_MITIGATED = 'MITIGATED'
STATE_BAD_DISK = 'BAD_DISK'
STATE_EVICTED = 'EVICTED'

RECOVERY_STEPS: Tuple[float, ...] = (0.25, 0.5, 1.0)

# States of a PG that has all its copies and serves IO.
HEALTHY_PG_STATES = frozenset((
    'active', 'clean', 'scrubbing', 'deep', 'snaptrim', 'snaptrim_wait'))


@dataclass
class DetectorConfig:
    poll_interval: int = 60
    min_samples: int = 30
    min_slow_ios: int = 5
    # Peer comparison
    min_cohort_size: int = 4  # peers needed, the disk itself not counted
    latency_ratio: float = 3.0
    mad_multiplier: float = 5.0
    peer_load_ratio: float = 0.5
    io_size_ratio_limit: float = 4.0
    # Up to this load (see disk_load) IOs hardly queue in any healthy disk, so
    # that less loaded peers can be used as well
    light_load: Dict[str, float] = field(default_factory=lambda: {
        'nvme': 5000.0, 'ssd': 1000.0, 'bcache': 50.0, 'hdd': 50.0,
    })
    light_load_max_io: int = 1048576  # larger IOs are slower because of their size
    bg_relax_factor: float = 2.0
    # Latency history, only used where peers are missing
    history_min_hours: float = 24.0
    history_ratio: float = 1.5
    # Confirmation and recovery
    confirm_hits: int = 5
    confirm_window: int = 8
    stall_confirm_windows: int = 2
    recover_windows: int = 15
    evict_after_windows: int = 30
    # Share of the window with an IO stuck in flight
    stall_ratio: float = 0.1
    floor_ms: Dict[str, float] = field(default_factory=lambda: {
        'nvme': 2.0, 'ssd': 5.0, 'bcache': 15.0, 'hdd': 30.0,
    })
    # Without peers and history: average latency no disk of this type should have
    abs_fallback_ms: Dict[str, float] = field(default_factory=lambda: {
        'nvme': 30.0, 'ssd': 80.0, 'bcache': 500.0, 'hdd': 500.0,
    })
    stall_ms: Dict[str, float] = field(default_factory=lambda: {
        'nvme': 500.0, 'ssd': 1000.0, 'bcache': 2000.0, 'hdd': 3000.0,
    })
    tail_500ms_floor: Dict[str, float] = field(default_factory=lambda: {
        'nvme': 0.01, 'ssd': 0.01, 'bcache': 0.02, 'hdd': 0.02,
    })
    bad_disk_io_error_threshold: int = 3
    bad_disk_clear_hours: float = 24.0
    bad_disk_auto_evict: bool = False
    mode: str = 'warn'  # warn | deprioritize | evict
    max_mitigated_ratio: float = 0.05
    max_evict_osds: int = 1
    max_used_ratio_after_evict: float = 0.75


@dataclass
class InstanceSample:
    """Raw cumulative perf counter snapshot for one KernelDevice instance."""
    osd_id: int
    role: str  # bluestore | db | wal | slow
    hostname: str
    physical_dev: str
    media_type: str  # nvme | ssd | bcache | hdd
    model: str
    read_buckets: Tuple[int, ...]
    write_buckets: Tuple[int, ...]
    flush_buckets: Tuple[int, ...]
    read_bytes: int
    write_bytes: int
    buffered_read_ops: int
    buffered_read_ge_500ms: int
    inflight: int
    oldest_inflight_ms: int
    stall_ms_total: int
    io_errors: int
    device_id: str = ''
    read_lat_sum_us: int = 0
    write_lat_sum_us: int = 0
    flush_lat_sum_us: int = 0
    up_from: int = 0  # changes when the OSD restarts and its counters restart at 0

    @property
    def disk_key(self) -> str:
        return make_disk_key(self.hostname, self.physical_dev, self.device_id)


@dataclass
class DiskWindowMetrics:
    """Aggregated delta metrics for one physical disk in a single poll window."""
    disk_key: str  # "<hostname>:<device_id or physical_dev>"
    hostname: str
    physical_dev: str
    media_type: str
    model: str
    osd_ids: List[int]
    roles: Tuple[str, ...]
    interval_s: float
    op_counts: Dict[str, int]  # by JUDGED_OPS and OP_TYPES
    op_avg_ms: Dict[str, Optional[float]]
    op_p95_ms: Dict[str, Optional[float]]
    op_tail_count: Dict[str, int]
    op_avg_bytes: Dict[str, float]
    load: float
    buffered_read_ge_500ms_delta: int
    inflight: int
    oldest_inflight_ms: int
    stall_delta_ms: int
    io_errors_delta: int
    bg_busy: bool = False

    def cohort(self, by_model: bool) -> str:
        kind = f'model:{self.model}' if by_model else f'media:{self.media_type}'
        return f'{kind}/{"+".join(self.roles)}'

    def tail_ratio(self, op: str) -> float:
        return self.op_tail_count[op] / float(max(self.op_counts[op], 1))


@dataclass
class DiskEvalResult:
    disk_key: str
    hostname: str
    physical_dev: str
    media_type: str
    model: str
    osd_ids: List[int]
    is_shared_disk: bool
    anomaly: bool = False
    stall_anomaly: bool = False
    host_correlated: bool = False
    # Nothing could be judged: too few IOs, or no comparable peers and no history
    insufficient_samples: bool = True
    slowdown: float = 0.0
    io_errors_delta: int = 0
    reasons: List[str] = field(default_factory=list)
    metrics_summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DiskStateRecord:
    disk_key: str
    hostname: str
    physical_dev: str
    media_type: str
    model: str
    osd_ids: List[int]
    state: str = STATE_HEALTHY
    recent_hits: List[int] = field(default_factory=list)
    stall_streak: int = 0
    io_error_total: int = 0
    io_error_crashes: int = 0  # OSD crashes because of an IO error
    last_io_error: float = 0.0
    clean_streak: int = 0
    mitigated_windows: int = 0
    recovery_step_idx: int = -1
    relapse_count: int = 0
    # primary-affinity before slowdisk changed it, and the value it set
    orig_affinities: Dict[str, float] = field(default_factory=dict)
    set_affinities: Dict[str, float] = field(default_factory=dict)
    last_reasons: List[str] = field(default_factory=list)
    last_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.to_store(), last_summary=dict(self.last_summary))

    def to_store(self) -> Dict[str, Any]:
        """What has to survive a mgr failover."""
        return {
            'disk_key': self.disk_key,
            'hostname': self.hostname,
            'physical_dev': self.physical_dev,
            'media_type': self.media_type,
            'model': self.model,
            'osd_ids': list(self.osd_ids),
            'state': self.state,
            'recent_hits': list(self.recent_hits),
            'stall_streak': self.stall_streak,
            'io_error_total': self.io_error_total,
            'io_error_crashes': self.io_error_crashes,
            'last_io_error': round(self.last_io_error),
            'clean_streak': self.clean_streak,
            'mitigated_windows': self.mitigated_windows,
            'recovery_step_idx': self.recovery_step_idx,
            'relapse_count': self.relapse_count,
            'orig_affinities': dict(self.orig_affinities),
            'set_affinities': dict(self.set_affinities),
            'last_reasons': list(self.last_reasons),
        }

    def worth_storing(self) -> bool:
        return bool(self.state != STATE_HEALTHY or self.orig_affinities
                    or self.io_error_total or self.io_error_crashes
                    or self.relapse_count)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'DiskStateRecord':
        return cls(
            disk_key=d['disk_key'],
            hostname=d['hostname'],
            physical_dev=d['physical_dev'],
            media_type=d['media_type'],
            model=d.get('model', ''),
            osd_ids=list(d.get('osd_ids', [])),
            state=d.get('state', STATE_HEALTHY),
            recent_hits=list(d.get('recent_hits', [])),
            stall_streak=int(d.get('stall_streak', 0)),
            io_error_total=int(d.get('io_error_total', 0)),
            io_error_crashes=int(d.get('io_error_crashes', 0)),
            last_io_error=float(d.get('last_io_error', 0.0)),
            clean_streak=int(d.get('clean_streak', 0)),
            mitigated_windows=int(d.get('mitigated_windows', 0)),
            recovery_step_idx=int(d.get('recovery_step_idx', -1)),
            relapse_count=int(d.get('relapse_count', 0)),
            orig_affinities=dict(d.get('orig_affinities', {})),
            set_affinities=dict(d.get('set_affinities', {})),
            last_reasons=list(d.get('last_reasons', [])),
        )

    def reset(self) -> None:
        """Back to HEALTHY; what is needed to restore primary-affinity stays."""
        self.state = STATE_HEALTHY
        self.recent_hits = []
        self.stall_streak = 0
        self.io_error_total = 0
        self.io_error_crashes = 0
        self.last_io_error = 0.0
        self.clean_streak = 0
        self.mitigated_windows = 0
        self.recovery_step_idx = -1
        self.relapse_count = 0
        self.last_reasons = []


@dataclass
class ClusterGuardContext:
    total_osds: int
    noout: bool
    noout_osds: Set[int]
    has_unhealthy_pgs: bool
    osd_primary_affinities: Dict[int, float]
    projected_used_ratio_without_osd: Dict[int, float]
    in_osds: Set[int]


@dataclass
class RemediationAction:
    action: str  # set_affinity | mark_out
    osd_id: int
    disk_key: str
    value: Optional[float] = None
    reason: str = ''


def make_disk_key(hostname: str, physical_dev: str, device_id: str) -> str:
    return f'{hostname}:{device_id or physical_dev}'


def parse_device_id_and_model(device_ids: str, devname: str) -> Tuple[str, str]:
    """Extract (full_device_id, model) from OSD metadata 'device_ids' string."""
    if not device_ids or not devname:
        return '', ''
    for entry in device_ids.split(','):
        entry = entry.strip()
        if '=' not in entry:
            continue
        dev, ident = entry.split('=', 1)
        if dev.strip() == devname:
            ident = ident.strip()
            parts = ident.rsplit('_', 1)
            model = parts[0] if len(parts) > 1 else ident
            return ident, model
    return '', ''


def parse_device_model(device_ids: str, devname: str) -> str:
    _, model = parse_device_id_and_model(device_ids, devname)
    return model


def resolve_device_mapping(
    role: str,
    metadata: Dict[str, str],
) -> Tuple[str, str, str, str]:
    """Map a KernelDevice role (bluestore/db/wal/slow) to (physical_dev, media_type, model, device_id)."""
    main_devs = metadata.get('bluestore_bdev_devices', '').split(',')[0].strip()
    main_type = metadata.get('bluestore_bdev_type', 'hdd').strip().lower()

    if role in ('bluestore', 'slow'):
        dev = main_devs
        raw_type = main_type
    elif role == 'db':
        db_dev = metadata.get('bluefs_db_devices', '').split(',')[0].strip()
        if db_dev:
            dev = db_dev
            raw_type = metadata.get('bluefs_db_type', main_type).strip().lower()
        else:
            dev = main_devs
            raw_type = main_type
    elif role == 'wal':
        wal_dev = metadata.get('bluefs_wal_devices', '').split(',')[0].strip()
        if wal_dev:
            dev = wal_dev
            raw_type = metadata.get('bluefs_wal_type', main_type).strip().lower()
        else:
            dev = main_devs
            raw_type = main_type
    else:
        dev = main_devs
        raw_type = main_type

    if not dev:
        dev = f'unknown-{role}'

    all_dev_list = [d.strip() for d in metadata.get('bluestore_bdev_devices', '').split(',') if d.strip()]
    is_bcache = dev.startswith('bcache') or (
        role in ('bluestore', 'slow')
        and any(d.startswith('bcache') for d in all_dev_list)
    )

    if is_bcache:
        media_type = 'bcache'
    elif dev.startswith('nvme'):
        media_type = 'nvme'
    elif raw_type == 'ssd':
        media_type = 'ssd'
    else:
        media_type = 'hdd'

    device_id, model = parse_device_id_and_model(metadata.get('device_ids', ''), dev)
    return dev, media_type, model, device_id


def estimate_percentile_ms(buckets: Sequence[int], pct: float = 0.95) -> Optional[float]:
    total = sum(buckets)
    if total <= 0:
        return None
    target = math.ceil(total * pct)
    cum = 0
    for idx, cnt in enumerate(buckets):
        if cnt <= 0:
            continue
        prev = cum
        cum += cnt
        if cum >= target:
            lo, hi = BUCKET_BOUNDS_MS[idx]
            frac = (target - prev) / float(cnt)
            return lo + frac * (hi - lo)
    return BUCKET_BOUNDS_MS[-1][1]


def _delta_buckets(cur: Sequence[int], prev: Sequence[int]) -> Optional[List[int]]:
    if len(cur) != len(prev):
        return None
    out: List[int] = []
    for c, p in zip(cur, prev):
        if c < p:
            return None
        out.append(c - p)
    return out


def compute_mad(values: Sequence[float], med: float) -> float:
    return statistics.median([abs(v - med) for v in values])


def disk_load(media_type: str, ops: int, total_bytes: int, interval_s: float) -> float:
    """Load of all IO types together, in small IOs per second.

    A large IO keeps the disk busy as long as several small ones: about one
    more per 1 MiB on spinning disks and per 16 KiB on flash.
    """
    unit = 1048576.0 if media_type in ('hdd', 'bcache') else 16384.0
    return (ops + total_bytes / unit) / max(interval_s, 1.0)


class LatencyHistory:
    """Latency distribution of a cohort per op, load and IO size.

    Each distribution is a histogram with 20% wide buckets whose weight halves
    every HALF_LIFE_H hours, so its size does not depend on the number of disks
    or on the poll interval.

    A disk that was slow before it could be judged is in there as well.  So a
    latency only counts as normal if MIN_DISKS disks were that slow or slower.
    """

    BASE = math.log(1.2)
    HALF_LIFE_H = 72.0
    MIN_WEIGHT = 200.0
    MIN_DISKS = 3

    def __init__(self) -> None:
        # cohort -> "op|load bin|size bin" -> {first, last, h: {bucket: weight},
        #                               d: {bucket: up to MIN_DISKS disks seen there}}
        self.cohorts: Dict[str, Dict[str, Dict[str, Any]]] = {}

    @staticmethod
    def _bins(op: str, load: float, avg_bytes: float) -> Tuple[int, int]:
        size = int(math.log2(max(avg_bytes, 4096.0) / 4096.0) // 2)
        return int(math.log2(max(load, 1.0))), size

    def record(self, cohort: str, op: str, load: float, avg_bytes: float,
               avg_ms: float, now: float, disk: str) -> None:
        lb, sb = self._bins(op, load, avg_bytes)
        b = self.cohorts.setdefault(cohort, {}).setdefault(
            f'{op}|{lb}|{sb}', {'first': now, 'last': now, 'h': {}, 'd': {}})
        hours = (now - b['last']) / 3600.0
        if hours >= 1.0:
            f = 0.5 ** (hours / self.HALF_LIFE_H)
            b['h'] = {k: round(v * f, 2) for k, v in b['h'].items() if v * f >= 0.01}
            b['d'] = {k: v for k, v in b['d'].items() if k in b['h']}
            b['last'] = now
        idx = str(int(math.log(max(avg_ms, 0.001) * 1000.0) / self.BASE))
        b['h'][idx] = round(b['h'].get(idx, 0.0) + 1.0, 2)
        seen = b['d'].setdefault(idx, [])
        tag = crc32(disk.encode())
        if len(seen) < self.MIN_DISKS and tag not in seen:
            seen.append(tag)

    def upper_bound(self, cohort: str, op: str, load: float, avg_bytes: float,
                    now: float, min_hours: float, more_loads: int = 0) -> Optional[float]:
        """99% of the normal latencies are below this, None if not known yet.

        In general another load bin says nothing: the disks with the highest load
        are often the fastest, as they do cached or sequential IO.  Where that is
        not so, more_loads is the number of higher load bins to use as well.
        """
        lb, sb = self._bins(op, load, avg_bytes)
        known = self.cohorts.get(cohort, {})
        bins = [known[k] for k in (f'{op}|{i}|{sb}' for i in range(lb, lb + more_loads + 1))
                if k in known]
        if not bins or now - min(b['first'] for b in bins) < min_hours * 3600.0:
            return None
        weight: Dict[int, float] = {}
        disks: Dict[int, Set[int]] = {}
        for b in bins:
            for k, w in b['h'].items():
                weight[int(k)] = weight.get(int(k), 0.0) + w
                disks.setdefault(int(k), set()).update(b['d'][k])
        # With fewer disks than that in total, they can only be compared with their own past
        need = self.MIN_DISKS if len(set().union(*disks.values())) >= self.MIN_DISKS else 1
        seen: Set[int] = set()
        for idx in sorted(weight, reverse=True):
            seen |= disks[idx]
            if len(seen) >= need:
                break
            del weight[idx]
        total = sum(weight.values())
        if total < self.MIN_WEIGHT:
            return None
        cum = 0.0
        top = 0
        for idx in sorted(weight):
            top = idx
            cum += weight[idx]
            if cum >= 0.99 * total:
                break
        return math.exp((top + 1) * self.BASE) / 1000.0

    def summary(self, now: float, min_hours: float) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for cohort, bins in sorted(self.cohorts.items()):
            hours = max((now - b['first']) / 3600.0 for b in bins.values()) if bins else 0.0
            out[cohort] = {
                'bins': len(bins),
                'hours': round(hours, 1),
                'usable': hours >= min_hours,
            }
        return out


class SlowDiskDetector:
    """Stateful slow-disk & bad-disk detection and guarded remediation engine."""

    def __init__(self, cfg: Optional[DetectorConfig] = None) -> None:
        self.cfg = cfg or DetectorConfig()
        self._prev_samples: Dict[Tuple[int, str], InstanceSample] = {}
        self._prev_time: Optional[float] = None
        self.states: Dict[str, DiskStateRecord] = {}
        self.history = LatencyHistory()
        self.last_cohorts: Dict[str, Dict[str, Any]] = {}
        self.host_hits: Dict[str, List[int]] = {}
        # "<host> <media type>" -> disks, once confirmed over several windows
        self.slow_hosts: Dict[str, List[str]] = {}

    def forget_samples(self) -> None:
        """The next sample only starts a new window."""
        self._prev_samples = {}
        self._prev_time = None

    # -- one window: counters -> per-disk metrics ---------------------------

    def aggregate_window(
        self,
        samples: Sequence[InstanceSample],
        bg_busy_osds: Set[int],
        now: float,
        disk_osds: Optional[Dict[str, Set[int]]] = None,
    ) -> List[DiskWindowMetrics]:
        """Per-physical-disk deltas since the previous call.

        disk_osds lists every OSD that uses a disk, also the ones that are down
        and so have no sample.
        """
        prev_samples = self._prev_samples
        prev_time = self._prev_time
        self._prev_samples = {(s.osd_id, s.role): s for s in samples}
        self._prev_time = now
        if prev_time is None:
            return []
        interval_s = now - prev_time
        if interval_s <= 0 or interval_s > 3 * self.cfg.poll_interval:
            # after a pause the averages would cover hours
            return []

        n = len(BUCKET_SUFFIXES)
        per_disk: Dict[str, Dict[str, Any]] = {}
        for s in samples:
            prev = prev_samples.get((s.osd_id, s.role))
            if prev is None or prev.up_from != s.up_from or prev.disk_key != s.disk_key:
                continue
            deltas = {
                'read': _delta_buckets(s.read_buckets, prev.read_buckets),
                'write': _delta_buckets(s.write_buckets, prev.write_buckets),
                'flush': _delta_buckets(s.flush_buckets, prev.flush_buckets),
            }
            if any(d is None for d in deltas.values()):
                continue
            agg = per_disk.setdefault(s.disk_key, {
                'sample': s,
                'osd_ids': set((disk_osds or {}).get(s.disk_key, ())),
                'roles': set(),
                'b': {op: [0] * n for op in OP_TYPES},
                'sum_us': dict.fromkeys(OP_TYPES, 0),
                'bytes': dict.fromkeys(OP_TYPES, 0),
                'buf_slow': 0, 'inflight': 0, 'oldest': 0, 'stall': 0, 'err': 0,
                'bg_busy': False,
            })
            agg['osd_ids'].add(s.osd_id)
            agg['roles'].add(s.role)
            for op, d in deltas.items():
                for i, v in enumerate(d or ()):
                    agg['b'][op][i] += v
            agg['sum_us']['read'] += max(0, s.read_lat_sum_us - prev.read_lat_sum_us)
            agg['sum_us']['write'] += max(0, s.write_lat_sum_us - prev.write_lat_sum_us)
            agg['sum_us']['flush'] += max(0, s.flush_lat_sum_us - prev.flush_lat_sum_us)
            agg['bytes']['read'] += max(0, s.read_bytes - prev.read_bytes)
            agg['bytes']['write'] += max(0, s.write_bytes - prev.write_bytes)
            agg['buf_slow'] += max(0, s.buffered_read_ge_500ms - prev.buffered_read_ge_500ms)
            agg['inflight'] += s.inflight
            agg['oldest'] = max(agg['oldest'], s.oldest_inflight_ms if s.inflight > 0 else 0)
            agg['stall'] = max(agg['stall'], max(0, s.stall_ms_total - prev.stall_ms_total))
            agg['err'] += max(0, s.io_errors - prev.io_errors)
            agg['bg_busy'] = agg['bg_busy'] or s.osd_id in bg_busy_osds

        results: List[DiskWindowMetrics] = []
        for disk_key, agg in per_disk.items():
            s = agg['sample']
            hist = dict(agg['b'], commit=[w + f for w, f in zip(agg['b']['write'], agg['b']['flush'])])
            sum_us = dict(agg['sum_us'], commit=agg['sum_us']['write'] + agg['sum_us']['flush'])
            nbytes = dict(agg['bytes'], commit=agg['bytes']['write'])
            counts = {op: sum(agg['b'][op]) for op in OP_TYPES}
            ops = sum(counts.values())
            counts['commit'] = counts['write']
            enough = {op: n >= self.cfg.min_samples for op, n in counts.items()}
            results.append(DiskWindowMetrics(
                disk_key=disk_key,
                hostname=s.hostname,
                physical_dev=s.physical_dev,
                media_type=s.media_type,
                model=s.model,
                osd_ids=sorted(agg['osd_ids']),
                roles=tuple(sorted(agg['roles'])),
                interval_s=interval_s,
                op_counts=counts,
                op_avg_ms={op: sum_us[op] / n / 1000.0 if enough[op] else None
                           for op, n in counts.items()},
                op_p95_ms={op: estimate_percentile_ms(hist[op]) if enough[op] else None
                           for op in OP_TYPES},
                op_tail_count={op: hist[op][-1] for op in counts},
                op_avg_bytes={op: nbytes[op] / max(n, 1) for op, n in counts.items()},
                load=disk_load(s.media_type, ops,
                               agg['bytes']['read'] + agg['bytes']['write'], interval_s),
                buffered_read_ge_500ms_delta=agg['buf_slow'],
                inflight=agg['inflight'],
                oldest_inflight_ms=agg['oldest'],
                stall_delta_ms=agg['stall'],
                io_errors_delta=agg['err'],
                bg_busy=agg['bg_busy'],
            ))
        return results

    # -- one window: is a disk slow right now -------------------------------

    def _cohort_of(
        self, d: DiskWindowMetrics, disks: Sequence[DiskWindowMetrics],
    ) -> Tuple[str, List[DiskWindowMetrics]]:
        """Disks of the same model and use, or of the same media type if those are few."""
        if d.model:
            name = d.cohort(True)
            same = [p for p in disks if p is not d and p.model and p.cohort(True) == name]
            if len(same) >= self.cfg.min_cohort_size:
                return name, same
        name = d.cohort(False)
        return name, [p for p in disks if p is not d and p.cohort(False) == name]

    def _comparable(
        self, d: DiskWindowMetrics, cohort: Sequence[DiskWindowMetrics], op: str,
    ) -> Tuple[List[DiskWindowMetrics], bool]:
        """Peers that do IOs of a similar size and are not much less loaded.

        If those are too few and the load is light anyway, all peers that do
        this kind of IO; then the second value is True.  Neither queueing nor
        the size of the IOs explains a high latency then.
        """
        size = max(d.op_avg_bytes[op], 4096.0)
        limit = self.cfg.io_size_ratio_limit
        active = [p for p in cohort if p.op_avg_ms[op] is not None]
        out = [p for p in active if p.load >= self.cfg.peer_load_ratio * d.load
               and 1.0 / limit <= max(p.op_avg_bytes[op], 4096.0) / size <= limit]
        if (len(out) < self.cfg.min_cohort_size <= len(active)
                and d.load <= self.cfg.light_load.get(d.media_type, 0.0)
                and size <= self.cfg.light_load_max_io):
            return active, True
        return out, False

    def _is_stalled(self, d: DiskWindowMetrics) -> bool:
        thr = self.cfg.stall_ms.get(d.media_type, 1000.0)
        if d.oldest_inflight_ms >= thr:
            return True
        # The OSD takes bcache for flash and counts from 500ms on: not usable here.
        return (d.media_type != 'bcache'
                and d.stall_delta_ms >= self.cfg.stall_ratio * d.interval_s * 1000.0)

    def evaluate_window(
        self, disks: Sequence[DiskWindowMetrics], now: float,
    ) -> Tuple[List[DiskEvalResult], Dict[str, List[str]]]:
        """Judge every disk; returns the results and the hosts slow in this window."""
        self.last_cohorts = {}
        evals: Dict[str, DiskEvalResult] = {}
        stalled = {d.disk_key for d in disks if self._is_stalled(d)}
        # cohort -> [disks judged by history, reasons by disk]
        by_history: Dict[str, List[str]] = {}
        history_slow: Dict[str, Dict[str, List[Tuple[float, str]]]] = {}

        for d in disks:
            res = DiskEvalResult(
                disk_key=d.disk_key,
                hostname=d.hostname,
                physical_dev=d.physical_dev,
                media_type=d.media_type,
                model=d.model,
                osd_ids=list(d.osd_ids),
                is_shared_disk=len(d.osd_ids) > 1,
                io_errors_delta=d.io_errors_delta,
                metrics_summary={
                    'avg_ms': {op: round(v, 2) if v is not None else None for op, v in d.op_avg_ms.items()},
                    'p95_ms': {op: round(v, 2) if v is not None else None for op, v in d.op_p95_ms.items()},
                    'counts': dict(d.op_counts),
                    'avg_kb': {op: round(v / 1024.0, 1) for op, v in d.op_avg_bytes.items()},
                    'judged_by': {},
                    'load': round(d.load, 1),
                    'oldest_inflight_ms': d.oldest_inflight_ms,
                    'stall_delta_ms': d.stall_delta_ms,
                    'buffered_read_ge_500ms_delta': d.buffered_read_ge_500ms_delta,
                    'io_errors_delta': d.io_errors_delta,
                    'bg_busy': d.bg_busy,
                },
            )
            evals[d.disk_key] = res
            cohort_name, cohort = self._cohort_of(d, disks)
            relax = self.cfg.bg_relax_factor if d.bg_busy else 1.0

            if d.disk_key in stalled:
                others = sum(1 for p in cohort if p.disk_key in stalled)
                # when many peers stall as well it is the load, not this disk
                if len(cohort) < self.cfg.min_cohort_size or others <= len(cohort) / 4.0:
                    res.stall_anomaly = True
                    self._flag(res, f'stall(oldest={d.oldest_inflight_ms}ms,'
                                    f'stalled={d.stall_delta_ms}ms/{d.interval_s:.0f}s)')

            if d.buffered_read_ge_500ms_delta >= self.cfg.min_slow_ios:
                # as for the averages, idle peers say nothing about a busy disk
                busy = [p for p in cohort if p.load >= self.cfg.peer_load_ratio * d.load]
                slow_peers = sum(1 for p in busy
                                 if p.buffered_read_ge_500ms_delta >= self.cfg.min_slow_ios)
                if len(cohort) < self.cfg.min_cohort_size or (
                        len(busy) >= self.cfg.min_cohort_size and slow_peers <= len(busy) / 4.0):
                    self._flag(res, f'buffered_read_ge500ms={d.buffered_read_ge_500ms_delta}ops')

            judged_by = res.metrics_summary['judged_by']
            for op in JUDGED_OPS:
                avg = d.op_avg_ms[op]
                if avg is None:
                    judged_by[op] = 'nothing: too few IOs'
                    continue
                floor = self.cfg.floor_ms.get(d.media_type, 5.0)
                if op == 'commit':
                    floor *= 2  # two IOs
                peers, less_loaded = self._comparable(d, cohort, op)
                if len(peers) >= self.cfg.min_cohort_size:
                    res.insufficient_samples = False
                    peer_relax = max(relax, self.cfg.bg_relax_factor) if less_loaded else relax
                    floor *= peer_relax
                    if op == 'read' and d.bg_busy and not less_loaded:
                        # peers that scrub as well need no allowance for the scrub
                        busy_peers = [p for p in peers if p.bg_busy]
                        if len(busy_peers) >= self.cfg.min_cohort_size:
                            peers = busy_peers
                            peer_relax = 1.0
                    vals = [p.op_avg_ms[op] or 0.0 for p in peers]
                    med = statistics.median(vals)
                    mad = compute_mad(vals, med)
                    thr = max(floor, peer_relax * max(
                        self.cfg.latency_ratio * med,
                        med + self.cfg.mad_multiplier * 1.4826 * mad))
                    self.last_cohorts[f'{cohort_name}:{op}'] = {
                        'peers': len(vals),
                        'median_ms': round(med, 2),
                        'mad_ms': round(mad, 2),
                        'threshold_ms': round(thr, 2),
                    }
                    judged_by[op] = f'{len(vals)} {"different " if less_loaded else ""}peers, limit {thr:.1f}ms'
                    res.slowdown = max(res.slowdown, avg / max(med, 0.001))
                    if avg > thr:
                        self._flag(res, f'{op}_avg={avg:.1f}ms>thr={thr:.1f}ms'
                                        f'(median={med:.1f}ms of {len(vals)} peers)')
                    tail = d.tail_ratio(op)
                    tail_thr = peer_relax * max(
                        self.cfg.tail_500ms_floor.get(d.media_type, 0.01),
                        4.0 * statistics.median([p.tail_ratio(op) for p in peers]))
                    if d.op_tail_count[op] >= self.cfg.min_slow_ios and tail > tail_thr:
                        self._flag(res, f'{op}_ge500ms={tail * 100:.1f}%({d.op_tail_count[op]}ops)'
                                        f'>thr={tail_thr * 100:.1f}%')
                    continue

                hist_name = self._history_name(cohort_name, d)
                # Scrub reads with a small fixed queue: their latency hardly depends on the
                # load, but a slow disk gets less done and leaves the load bin of the others.
                scrub_read = op == 'read' and d.bg_busy
                ub = self.history.upper_bound(hist_name, op, d.load, d.op_avg_bytes[op],
                                              now, self.cfg.history_min_hours,
                                              more_loads=2 if scrub_read else 0)
                if ub is not None:
                    res.insufficient_samples = False
                    names = by_history.setdefault(hist_name, [])
                    if d.disk_key not in names:
                        names.append(d.disk_key)
                    thr = max(relax * floor,
                              (1.0 if scrub_read else relax) * self.cfg.history_ratio * ub)
                    judged_by[op] = f'history, limit {thr:.1f}ms'
                    if avg > thr:
                        history_slow.setdefault(hist_name, {}).setdefault(d.disk_key, []).append(
                            (avg / max(ub, 0.001),
                             f'{op}_avg={avg:.1f}ms>thr={thr:.1f}ms(history of {hist_name})'))
                elif len(cohort) < self.cfg.min_cohort_size:
                    # a busier disk than all its peers is not judged at all
                    thr = relax * self.cfg.abs_fallback_ms.get(d.media_type, 80.0)
                    judged_by[op] = f'no peers, limit {thr:.1f}ms'
                    res.insufficient_samples = False
                    if avg > thr:
                        self._flag(res, f'{op}_avg={avg:.1f}ms>thr={thr:.1f}ms(no peers)')
                else:
                    judged_by[op] = 'nothing: too few peers with such a load and IO size, no history yet'

        # Half of a cohort above its history at once is a new workload: learn it.
        for name, slow in history_slow.items():
            if len(slow) >= 2 and len(slow) * 2 >= len(by_history[name]):
                continue
            for key, hits in slow.items():
                for ratio, reason in hits:
                    evals[key].slowdown = max(evals[key].slowdown, ratio)
                    self._flag(evals[key], reason)

        self._learn(disks, evals, now)
        return list(evals.values()), self._correlate_hosts(evals)

    @staticmethod
    def _flag(res: DiskEvalResult, reason: str) -> None:
        res.anomaly = True
        res.insufficient_samples = False
        res.reasons.append(reason)

    @staticmethod
    def _history_name(cohort: str, d: DiskWindowMetrics) -> str:
        """Scrub and backfill queue many IOs at once: they have a history of their own."""
        return f'{cohort}+background' if d.bg_busy else cohort

    def _learn(self, disks: Sequence[DiskWindowMetrics],
               evals: Dict[str, DiskEvalResult], now: float) -> None:
        for d in disks:
            st = self.states.get(d.disk_key)
            if evals[d.disk_key].anomaly or (
                    st is not None and st.state != STATE_HEALTHY):
                continue
            for op in JUDGED_OPS:
                avg = d.op_avg_ms[op]
                if avg is None:
                    continue
                for by_model in ((True, False) if d.model else (False,)):
                    self.history.record(self._history_name(d.cohort(by_model), d), op, d.load,
                                        d.op_avg_bytes[op], avg, now, d.disk_key)

    def _correlate_hosts(self, evals: Dict[str, DiskEvalResult]) -> Dict[str, List[str]]:
        """Many slow disks of one type in one host: controller, cabling, power."""
        groups: Dict[str, List[DiskEvalResult]] = {}
        for res in evals.values():
            if not res.insufficient_samples:
                groups.setdefault(f'{res.hostname} {res.media_type}', []).append(res)
        now_slow: Dict[str, List[str]] = {}
        for name, group in groups.items():
            bad = [r for r in group if r.anomaly]
            if len(bad) >= 2 and len(bad) * 2 >= len(group):
                now_slow[name] = sorted(r.disk_key for r in bad)
                for r in bad:
                    r.host_correlated = True
            hits = self.host_hits.get(name, []) + [1 if name in now_slow else 0]
            self.host_hits[name] = hits[-self.cfg.confirm_window:]
        for name in list(self.host_hits):
            total = sum(self.host_hits[name])
            if total == 0 or name not in groups:
                del self.host_hits[name]
                self.slow_hosts.pop(name, None)
            elif total >= self.cfg.confirm_hits and name in now_slow:
                self.slow_hosts[name] = now_slow[name]
        return now_slow

    # -- states and actions -------------------------------------------------

    def reconcile(self, guard: ClusterGuardContext,
                  disk_osds: Dict[str, Set[int]],
                  unknown_osds: Set[int]) -> List[RemediationAction]:
        """Bring the records in line with the cluster before using them.

        unknown_osds are OSDs without metadata.  They stay on the disk they were
        last seen on: it neither was removed nor is it less shared.
        """
        for key, st in self.states.items():
            known = unknown_osds & set(st.osd_ids)
            if known:
                disk_osds.setdefault(key, set()).update(known)

        actions: List[RemediationAction] = []
        for key, st in list(self.states.items()):
            if key not in disk_osds:
                actions += self._restore(st, guard, 'slowdisk: disk replaced')
                del self.states[key]
                continue
            st.osd_ids = sorted(disk_osds[key])
            if st.state == STATE_EVICTED and guard.in_osds & set(st.osd_ids):
                # an admin took it back in: watch it from the start
                st.reset()
                actions += self._restore(st, guard, 'slowdisk: OSD is in again')
            elif self.cfg.mode == 'warn' and st.state != STATE_EVICTED:
                actions += self.release(st, guard, 'slowdisk: mode is warn')
            elif st.state not in (STATE_MITIGATED, STATE_BAD_DISK, STATE_EVICTED):
                # an earlier restore failed
                actions += self._restore(st, guard, 'slowdisk recovered')
        return actions

    def release(self, st: DiskStateRecord, guard: ClusterGuardContext,
                reason: str) -> List[RemediationAction]:
        """Undo the primary-affinity change and keep only the alert."""
        actions = self._restore(st, guard, reason)
        if st.state == STATE_MITIGATED:
            st.state = STATE_CONFIRMED
            st.mitigated_windows = 0
            st.recovery_step_idx = -1
        return actions

    def _restore(self, st: DiskStateRecord, guard: ClusterGuardContext,
                 reason: str) -> List[RemediationAction]:
        return self._scale_affinity(st, guard, 1.0, reason)

    def _scale_affinity(self, st: DiskStateRecord, guard: ClusterGuardContext,
                        frac: float, reason: str) -> List[RemediationAction]:
        """Set the affinity of the OSDs we lowered to a fraction of the original."""
        actions = []
        for key, orig in list(st.orig_affinities.items()):
            osd_id = int(key)
            cur = guard.osd_primary_affinities.get(osd_id)
            if cur is None or abs(cur - st.set_affinities.get(key, 0.0)) > 0.01:
                # removed, or an admin changed it since: not ours any more
                self._disown(st, osd_id)
                continue
            actions.append(RemediationAction(
                action='set_affinity', osd_id=osd_id, disk_key=st.disk_key,
                value=round(orig * frac, 3), reason=reason))
        return actions

    @staticmethod
    def _disown(st: DiskStateRecord, osd_id: int) -> None:
        st.orig_affinities.pop(str(osd_id), None)
        st.set_affinities.pop(str(osd_id), None)

    def action_done(self, act: RemediationAction, ok: bool) -> None:
        """Record the result of a command; a failed one is tried again later."""
        st = self.states.get(act.disk_key)
        if st is None:
            return
        if act.action == 'mark_out':
            if not ok and st.state == STATE_EVICTED:
                st.state = STATE_MITIGATED if st.orig_affinities else STATE_CONFIRMED
        elif ok and act.value is not None:
            key = str(act.osd_id)
            if key in st.orig_affinities:
                st.set_affinities[key] = act.value
                if act.value >= round(st.orig_affinities[key], 3):
                    self._disown(st, act.osd_id)
        elif st.state == STATE_MITIGATED and st.recovery_step_idx < 0:
            if str(act.osd_id) not in st.set_affinities:
                # it was never lowered
                self._disown(st, act.osd_id)
                st.state = STATE_CONFIRMED

    def _can_evict(self, st: DiskStateRecord, guard: ClusterGuardContext) -> bool:
        if len(st.osd_ids) != 1:
            return False
        osd_id = st.osd_ids[0]
        evicted = [o for o in self.states.values() if o.state == STATE_EVICTED]
        return (
            not guard.noout
            and osd_id not in guard.noout_osds
            and osd_id in guard.in_osds
            and not guard.has_unhealthy_pgs
            and sum(len(o.osd_ids) for o in evicted) < self.cfg.max_evict_osds
            and all(o.hostname != st.hostname for o in evicted)
            and guard.projected_used_ratio_without_osd.get(osd_id, 1.0)
            < self.cfg.max_used_ratio_after_evict
        )

    def _evict(self, st: DiskStateRecord, reason: str) -> List[RemediationAction]:
        st.state = STATE_EVICTED
        return [RemediationAction(action='mark_out', osd_id=st.osd_ids[0],
                                  disk_key=st.disk_key, reason=reason)]

    # -- IO errors ----------------------------------------------------------

    def has_bad_io(self, st: DiskStateRecord) -> bool:
        return (st.io_error_crashes > 0
                or st.io_error_total >= self.cfg.bad_disk_io_error_threshold)

    @staticmethod
    def _bad_reasons(st: DiskStateRecord) -> List[str]:
        reasons = []
        if st.io_error_crashes:
            reasons.append(f'osd_crashes_on_io_error={st.io_error_crashes}')
        if st.io_error_total:
            reasons.append(f'io_errors={st.io_error_total}')
        return reasons

    def io_error_crash(self, disk: DiskStateRecord, when: float) -> None:
        """An IO error of this disk crashed an OSD.

        Its error counter is lost with the process, and the OSD may never come
        up again to report anything.
        """
        st = self.states.setdefault(disk.disk_key, disk)
        st.osd_ids = list(disk.osd_ids)
        st.io_error_crashes += 1
        st.last_io_error = max(st.last_io_error, when)
        if st.state != STATE_EVICTED:
            st.state = STATE_BAD_DISK
        st.last_reasons = self._bad_reasons(st)

    def _expire_io_errors(self, now: float) -> None:
        for st in self.states.values():
            if (st.state == STATE_EVICTED or not (st.io_error_total or st.io_error_crashes)
                    or now - st.last_io_error < self.cfg.bad_disk_clear_hours * 3600.0):
                continue
            if st.state == STATE_BAD_DISK:
                st.reset()
            else:
                st.io_error_total = 0
                st.io_error_crashes = 0

    def step_state_machine(
        self,
        evals: Sequence[DiskEvalResult],
        guard: ClusterGuardContext,
        now: float,
    ) -> List[RemediationAction]:
        """Advance per-disk state machine (sliding window + guardrails)."""
        actions: List[RemediationAction] = []
        self._expire_io_errors(now)
        for ev in evals:
            st = self.states.get(ev.disk_key)
            if st is None:
                st = DiskStateRecord(
                    disk_key=ev.disk_key, hostname=ev.hostname, physical_dev=ev.physical_dev,
                    media_type=ev.media_type, model=ev.model, osd_ids=list(ev.osd_ids))
                self.states[ev.disk_key] = st
            st.physical_dev = ev.physical_dev
            st.media_type = ev.media_type
            st.model = ev.model
            st.osd_ids = list(ev.osd_ids)
            st.last_summary = dict(ev.metrics_summary, slowdown=round(ev.slowdown, 2))
            if st.state != STATE_EVICTED:
                actions += self._step(st, ev, guard, now)
        return actions

    def _step(self, st: DiskStateRecord, ev: DiskEvalResult,
              guard: ClusterGuardContext, now: float) -> List[RemediationAction]:
        cfg = self.cfg
        if ev.io_errors_delta > 0:
            st.io_error_total += ev.io_errors_delta
            st.last_io_error = now
        if self.has_bad_io(st):
            st.last_reasons = self._bad_reasons(st) + ev.reasons
            st.state = STATE_BAD_DISK
            if cfg.bad_disk_auto_evict and cfg.mode == 'evict' and self._can_evict(st, guard):
                return self._evict(st, f'bad disk ({", ".join(self._bad_reasons(st))})')
            return []

        if ev.host_correlated and not ev.stall_anomaly:
            # reported for the host instead
            return []
        st.stall_streak = st.stall_streak + 1 if ev.stall_anomaly else 0
        if ev.insufficient_samples:
            # no evidence for or against it
            return []

        st.recent_hits = (st.recent_hits + [1 if ev.anomaly else 0])[-cfg.confirm_window:]
        if ev.anomaly:
            st.clean_streak = 0
            st.last_reasons = list(ev.reasons)
        else:
            st.clean_streak += 1

        if st.state in (STATE_HEALTHY, STATE_SUSPECT):
            if (st.stall_streak >= cfg.stall_confirm_windows
                    or sum(st.recent_hits) >= cfg.confirm_hits):
                st.state = STATE_CONFIRMED
            elif sum(st.recent_hits) > 0:
                st.state = STATE_SUSPECT
            else:
                st.state = STATE_HEALTHY
                st.last_reasons = []

        if st.state == STATE_CONFIRMED:
            if st.clean_streak >= cfg.recover_windows:
                st.reset()
                return self._restore(st, guard, 'slowdisk recovered')
            if ev.anomaly and not ev.is_shared_disk and cfg.mode in ('deprioritize', 'evict'):
                return self._mitigate(st, guard)
            return []

        if st.state == STATE_MITIGATED:
            if ev.is_shared_disk:
                return self.release(st, guard, 'slowdisk: disk is shared')
            return self._step_mitigated(st, ev, guard)
        return []

    def _mitigate(self, st: DiskStateRecord,
                  guard: ClusterGuardContext) -> List[RemediationAction]:
        mitigated = sum(len(o.osd_ids) for o in self.states.values()
                        if o.state == STATE_MITIGATED)
        limit = max(1, int(guard.total_osds * self.cfg.max_mitigated_ratio))
        if mitigated + len(st.osd_ids) > limit:
            return []
        st.state = STATE_MITIGATED
        st.mitigated_windows = 0
        st.recovery_step_idx = -1
        actions = []
        for osd_id in st.osd_ids:
            cur = guard.osd_primary_affinities.get(osd_id, 1.0)
            if cur > 0.0 and str(osd_id) not in st.orig_affinities:
                st.orig_affinities[str(osd_id)] = cur
                actions.append(RemediationAction(
                    action='set_affinity', osd_id=osd_id, disk_key=st.disk_key, value=0.0,
                    reason='slowdisk deprioritize: ' + '; '.join(st.last_reasons)))
        return actions

    def _step_mitigated(self, st: DiskStateRecord, ev: DiskEvalResult,
                        guard: ClusterGuardContext) -> List[RemediationAction]:
        cfg = self.cfg
        if not ev.anomaly:
            st.mitigated_windows = max(0, st.mitigated_windows - 1)
            if st.clean_streak < cfg.recover_windows * (2 ** min(st.relapse_count, 3)):
                return []
            st.clean_streak = 0
            st.recovery_step_idx += 1
            if st.recovery_step_idx < len(RECOVERY_STEPS) - 1:
                frac = RECOVERY_STEPS[st.recovery_step_idx]
                return self._scale_affinity(st, guard, frac, f'slowdisk recovery step {frac}')
            relapses = st.relapse_count + 1
            st.reset()
            st.relapse_count = relapses  # wait longer if it gets slow again
            return self._restore(st, guard, 'slowdisk recovered')

        st.mitigated_windows += 1
        if (cfg.mode == 'evict' and st.mitigated_windows >= cfg.evict_after_windows
                and self._can_evict(st, guard)):
            return self._evict(st, 'slowdisk persistent degradation: ' + '; '.join(st.last_reasons))
        if st.recovery_step_idx >= 0 and sum(st.recent_hits) >= cfg.confirm_hits:
            st.relapse_count += 1
            st.recovery_step_idx = -1
            return self._scale_affinity(st, guard, 0.0, f'slowdisk relapse #{st.relapse_count}')
        return []
