"""Pure-Python detection engine and state machine for slowdisk mgr module.

Combines:
  - Load-binned historical upper-bound curves + slowdown ratio + cumulative risk
    score (CUSUM) for steady-state fail-slow detection.
  - Real-time cohort Median + MAD as a cold-start fallback before enough
    historical samples are collected for a load bin.
  - Tail >=500ms ratio (and buffered_read_ge_500ms) for intermittent slow IOs.
  - Fast-path stall detection (oldest_inflight_ms / stall_ms_total).
  - Immediate BAD_DISK classification & guarded eviction on kernel IO errors.
"""

from collections import deque
from dataclasses import dataclass, field
import math
import statistics
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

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

STATE_HEALTHY = 'HEALTHY'
STATE_SUSPECT = 'SUSPECT'
STATE_CONFIRMED = 'CONFIRMED_SLOW'
STATE_MITIGATED = 'MITIGATED'
STATE_BAD_DISK = 'BAD_DISK'
STATE_EVICTED = 'EVICTED'

RECOVERY_STEPS: Tuple[float, ...] = (0.25, 0.5, 1.0)


@dataclass
class DetectorConfig:
    poll_interval: int = 60
    min_samples: int = 30
    min_slow_ios: int = 5
    min_cohort_size: int = 4
    # Load-curve & cumulative risk score (Algo B)
    min_curve_samples: int = 30
    max_curve_samples: int = 2000
    risk_trigger_ratio: float = 1.5
    risk_threshold: float = 4.0
    risk_max_step: float = 3.0
    risk_decay: float = 1.0
    # Cold-start Median+MAD & stall settings
    confirm_hits: int = 5
    confirm_window: int = 8
    stall_confirm_windows: int = 2
    recover_windows: int = 15
    evict_after_windows: int = 30
    latency_ratio: float = 4.0
    mad_multiplier: float = 5.0
    hot_load_ratio: float = 1.8
    io_size_ratio_limit: float = 4.0
    bg_relax_factor: float = 2.0
    stall_delta_ms: float = 5000.0
    floor_ms: Dict[str, float] = field(default_factory=lambda: {
        'nvme': 5.0, 'ssd': 20.0, 'bcache': 50.0, 'hdd': 50.0,
    })
    floor_avg_ms: Dict[str, float] = field(default_factory=lambda: {
        'nvme': 2.0, 'ssd': 5.0, 'bcache': 15.0, 'hdd': 20.0,
    })
    abs_fallback_ms: Dict[str, float] = field(default_factory=lambda: {
        'nvme': 30.0, 'ssd': 80.0, 'bcache': 150.0, 'hdd': 250.0,
    })
    stall_ms: Dict[str, float] = field(default_factory=lambda: {
        'nvme': 500.0, 'ssd': 1000.0, 'bcache': 2000.0, 'hdd': 3000.0,
    })
    tail_500ms_floor: Dict[str, float] = field(default_factory=lambda: {
        'nvme': 0.01, 'ssd': 0.01, 'bcache': 0.02, 'hdd': 0.02,
    })
    min_hot_ops: Dict[str, int] = field(default_factory=lambda: {
        'nvme': 6000, 'ssd': 3000, 'bcache': 2000, 'hdd': 1200,
    })
    bad_disk_io_error_threshold: int = 3
    bad_disk_auto_evict: bool = True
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


@dataclass
class DiskWindowMetrics:
    """Aggregated delta metrics for one physical disk in a single poll window."""
    disk_key: str  # "<hostname>:<device_id or physical_dev>"
    hostname: str
    physical_dev: str
    media_type: str
    model: str
    osd_ids: List[int]
    roles: List[str]
    op_counts: Dict[str, int]
    op_p95_ms: Dict[str, Optional[float]]
    op_avg_lat_ms: Dict[str, Optional[float]]
    op_tail_500_count: Dict[str, int]
    op_tail_500_ratio: Dict[str, Optional[float]]
    op_avg_io_bytes: Dict[str, Optional[float]]
    op_bytes: Dict[str, int]
    op_load_bin: Dict[str, str]
    total_iops: int
    total_bytes: int
    buffered_read_ge_500ms_delta: int
    inflight: int
    oldest_inflight_ms: int
    stall_delta_ms: int
    io_errors_delta: int
    bg_busy: bool = False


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
    bad_disk_anomaly: bool = False
    hot_excluded: bool = False
    host_correlated: bool = False
    insufficient_samples: bool = False
    used_load_curve: bool = False
    max_slowdown: float = 0.0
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
    risk_score: float = 0.0
    recent_hits: List[int] = field(default_factory=list)
    stall_streak: int = 0
    io_error_total: int = 0
    clean_streak: int = 0
    mitigated_windows: int = 0
    recovery_step_idx: int = -1
    relapse_count: int = 0
    orig_affinities: Dict[str, float] = field(default_factory=dict)
    last_reasons: List[str] = field(default_factory=list)
    last_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'disk_key': self.disk_key,
            'hostname': self.hostname,
            'physical_dev': self.physical_dev,
            'media_type': self.media_type,
            'model': self.model,
            'osd_ids': list(self.osd_ids),
            'state': self.state,
            'risk_score': round(self.risk_score, 2),
            'recent_hits': list(self.recent_hits),
            'stall_streak': self.stall_streak,
            'io_error_total': self.io_error_total,
            'clean_streak': self.clean_streak,
            'mitigated_windows': self.mitigated_windows,
            'recovery_step_idx': self.recovery_step_idx,
            'relapse_count': self.relapse_count,
            'orig_affinities': dict(self.orig_affinities),
            'last_reasons': list(self.last_reasons),
            'last_summary': dict(self.last_summary),
        }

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
            risk_score=float(d.get('risk_score', 0.0)),
            recent_hits=list(d.get('recent_hits', [])),
            stall_streak=int(d.get('stall_streak', 0)),
            io_error_total=int(d.get('io_error_total', 0)),
            clean_streak=int(d.get('clean_streak', 0)),
            mitigated_windows=int(d.get('mitigated_windows', 0)),
            recovery_step_idx=int(d.get('recovery_step_idx', -1)),
            relapse_count=int(d.get('relapse_count', 0)),
            orig_affinities=dict(d.get('orig_affinities', {})),
            last_reasons=list(d.get('last_reasons', [])),
            last_summary=dict(d.get('last_summary', {})),
        )


@dataclass
class ClusterGuardContext:
    total_osds: int
    noout_global: bool
    noout_osds: Set[int]
    has_unhealthy_pgs: bool
    osd_primary_affinities: Dict[int, float]
    projected_used_ratio_without_osd: Dict[int, float]


@dataclass
class RemediationAction:
    action: str  # set_affinity | mark_out
    osd_id: int
    disk_key: str
    value: Optional[float] = None
    reason: str = ''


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


def classify_load_bin(op: str, count: int, total_bytes: int, interval_s: float) -> str:
    """Classify an operation window into a load bin (IOPS for small IO, MB/s for large IO)."""
    iops = count / max(interval_s, 1.0)
    if op == 'flush':
        if iops < 5.0:
            return 'flush_low'
        if iops < 30.0:
            return 'flush_med'
        return 'flush_high'
    avg_sz = (total_bytes / float(count)) if count > 0 else 4096.0
    if avg_sz <= 65536.0:
        if iops < 20.0:
            return 'small_low'
        if iops < 150.0:
            return 'small_med'
        return 'small_high'
    mbps = (total_bytes / max(interval_s, 1.0)) / (1024.0 * 1024.0)
    if mbps < 20.0:
        return 'large_low'
    if mbps < 100.0:
        return 'large_med'
    return 'large_high'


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


def quantile(values: Sequence[float], q: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


class LoadCurveModel:
    """Historical load-binned latency upper-bound model per (cohort, op, load_bin)."""

    def __init__(self, min_samples: int = 30, max_samples: int = 2000) -> None:
        self.min_samples = min_samples
        self.max_samples = max_samples
        self._bins: Dict[Tuple[str, str, str], Deque[float]] = {}

    def record(self, cohort: str, op: str, load_bin: str, avg_lat_ms: float) -> None:
        key = (cohort, op, load_bin)
        dq = self._bins.get(key)
        if dq is None:
            dq = deque(maxlen=self.max_samples)
            self._bins[key] = dq
        dq.append(avg_lat_ms)

    def upper_bound(self, cohort: str, op: str, load_bin: str, floor_ms: float) -> Optional[float]:
        dq = self._bins.get((cohort, op, load_bin))
        if dq is None or len(dq) < self.min_samples:
            return None
        vals = list(dq)
        # Trim extreme top outliers via MAD before computing upper bound so
        # rare glitches do not inflate the baseline.
        med = statistics.median(vals)
        mad = compute_mad(vals, med)
        if mad > 0:
            cap = med + 6.0 * 1.4826 * mad
            trimmed = [v for v in vals if v <= cap]
            if len(trimmed) >= self.min_samples:
                vals = trimmed
        q = 0.999 if len(vals) >= 500 else 0.99
        return max(floor_ms, quantile(vals, q))

    def summary(self, floor_by_media: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for (cohort, op, lb), dq in sorted(self._bins.items()):
            media = cohort.split(':', 1)[1] if cohort.startswith('media:') else 'hdd'
            floor = floor_by_media.get(media, 5.0)
            ub = self.upper_bound(cohort, op, lb, floor)
            out[f'{cohort}:{op}:{lb}'] = {
                'samples': len(dq),
                'upper_bound_ms': round(ub, 2) if ub is not None else None,
            }
        return out


class SlowDiskDetector:
    """Stateful slow-disk & bad-disk detection and guarded remediation engine."""

    def __init__(self, cfg: Optional[DetectorConfig] = None) -> None:
        self.cfg = cfg or DetectorConfig()
        self._prev_samples: Dict[Tuple[int, str], InstanceSample] = {}
        self.states: Dict[str, DiskStateRecord] = {}
        self.load_curves = LoadCurveModel(
            min_samples=self.cfg.min_curve_samples,
            max_samples=self.cfg.max_curve_samples,
        )
        self.last_cohorts: Dict[str, Dict[str, Any]] = {}
        self.last_slow_hosts: Dict[str, List[str]] = {}

    def sync_config(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.load_curves.min_samples = cfg.min_curve_samples
        self.load_curves.max_samples = cfg.max_curve_samples

    def load_states(self, raw: Dict[str, Any]) -> None:
        self.states = {
            k: DiskStateRecord.from_dict(v) for k, v in raw.items()
        }

    def dump_states(self) -> Dict[str, Any]:
        return {k: v.to_dict() for k, v in self.states.items()}

    def aggregate_window(
        self,
        samples: Sequence[InstanceSample],
        bg_busy_osds: Set[int],
    ) -> List[DiskWindowMetrics]:
        """Compute per-physical-disk window deltas from raw KernelDevice snapshots."""
        per_disk: Dict[str, Dict[str, Any]] = {}

        for s in samples:
            key = (s.osd_id, s.role)
            prev = self._prev_samples.get(key)
            self._prev_samples[key] = s
            if prev is None:
                continue

            dr = _delta_buckets(s.read_buckets, prev.read_buckets)
            dw = _delta_buckets(s.write_buckets, prev.write_buckets)
            df = _delta_buckets(s.flush_buckets, prev.flush_buckets)
            if dr is None or dw is None or df is None:
                continue

            d_rbytes = max(0, s.read_bytes - prev.read_bytes)
            d_wbytes = max(0, s.write_bytes - prev.write_bytes)
            d_rsum = max(0, s.read_lat_sum_us - prev.read_lat_sum_us)
            d_wsum = max(0, s.write_lat_sum_us - prev.write_lat_sum_us)
            d_fsum = max(0, s.flush_lat_sum_us - prev.flush_lat_sum_us)
            d_buf_slow = max(0, s.buffered_read_ge_500ms - prev.buffered_read_ge_500ms)
            d_stall = max(0, s.stall_ms_total - prev.stall_ms_total)
            d_err = max(0, s.io_errors - prev.io_errors)

            stable_id = s.device_id if s.device_id else s.physical_dev
            disk_key = f'{s.hostname}:{stable_id}'
            agg = per_disk.get(disk_key)
            if agg is None:
                agg = {
                    'hostname': s.hostname,
                    'physical_dev': s.physical_dev,
                    'media_type': s.media_type,
                    'model': s.model,
                    'osd_ids': set(),
                    'roles': set(),
                    'read_b': [0] * len(BUCKET_SUFFIXES),
                    'write_b': [0] * len(BUCKET_SUFFIXES),
                    'flush_b': [0] * len(BUCKET_SUFFIXES),
                    'read_sum_us': 0,
                    'write_sum_us': 0,
                    'flush_sum_us': 0,
                    'read_bytes': 0,
                    'write_bytes': 0,
                    'buffered_read_ge_500ms_delta': 0,
                    'inflight': 0,
                    'oldest_inflight_ms': 0,
                    'stall_delta_ms': 0,
                    'io_errors_delta': 0,
                    'bg_busy': False,
                }
                per_disk[disk_key] = agg

            agg['osd_ids'].add(s.osd_id)
            agg['roles'].add(s.role)
            for i in range(len(BUCKET_SUFFIXES)):
                agg['read_b'][i] += dr[i]
                agg['write_b'][i] += dw[i]
                agg['flush_b'][i] += df[i]
            agg['read_sum_us'] += d_rsum
            agg['write_sum_us'] += d_wsum
            agg['flush_sum_us'] += d_fsum
            agg['read_bytes'] += d_rbytes
            agg['write_bytes'] += d_wbytes
            agg['buffered_read_ge_500ms_delta'] += d_buf_slow
            agg['inflight'] += s.inflight
            agg['oldest_inflight_ms'] = max(agg['oldest_inflight_ms'], s.oldest_inflight_ms)
            agg['stall_delta_ms'] = max(agg['stall_delta_ms'], d_stall)
            agg['io_errors_delta'] += d_err
            if s.osd_id in bg_busy_osds:
                agg['bg_busy'] = True

        results: List[DiskWindowMetrics] = []
        interval_s = float(max(self.cfg.poll_interval, 1))
        for disk_key, agg in per_disk.items():
            op_buckets = {
                'read': agg['read_b'],
                'write': agg['write_b'],
                'flush': agg['flush_b'],
            }
            op_sums = {
                'read': agg['read_sum_us'],
                'write': agg['write_sum_us'],
                'flush': agg['flush_sum_us'],
            }
            op_bytes = {
                'read': agg['read_bytes'],
                'write': agg['write_bytes'],
                'flush': 0,
            }
            op_counts = {op: sum(b) for op, b in op_buckets.items()}
            op_p95 = {
                op: estimate_percentile_ms(b, 0.95) if op_counts[op] >= self.cfg.min_samples else None
                for op, b in op_buckets.items()
            }
            op_avg_lat: Dict[str, Optional[float]] = {}
            for op in OP_TYPES:
                if op_counts[op] >= self.cfg.min_samples and op_sums[op] > 0:
                    op_avg_lat[op] = (op_sums[op] / float(op_counts[op])) / 1000.0
                else:
                    op_avg_lat[op] = None
            op_tail_cnt = {op: b[-1] for op, b in op_buckets.items()}
            op_tail_ratio = {
                op: (b[-1] / float(op_counts[op])) if op_counts[op] >= self.cfg.min_samples else None
                for op, b in op_buckets.items()
            }
            op_avg_io: Dict[str, Optional[float]] = {
                'read': (agg['read_bytes'] / float(op_counts['read'])) if op_counts['read'] > 0 else None,
                'write': (agg['write_bytes'] / float(op_counts['write'])) if op_counts['write'] > 0 else None,
                'flush': None,
            }
            op_lb = {
                op: classify_load_bin(op, op_counts[op], op_bytes[op], interval_s)
                for op in OP_TYPES
            }
            results.append(DiskWindowMetrics(
                disk_key=disk_key,
                hostname=agg['hostname'],
                physical_dev=agg['physical_dev'],
                media_type=agg['media_type'],
                model=agg['model'],
                osd_ids=sorted(agg['osd_ids']),
                roles=sorted(agg['roles']),
                op_counts=op_counts,
                op_p95_ms=op_p95,
                op_avg_lat_ms=op_avg_lat,
                op_tail_500_count=op_tail_cnt,
                op_tail_500_ratio=op_tail_ratio,
                op_avg_io_bytes=op_avg_io,
                op_bytes=op_bytes,
                op_load_bin=op_lb,
                total_iops=op_counts['read'] + op_counts['write'] + op_counts['flush'],
                total_bytes=agg['read_bytes'] + agg['write_bytes'],
                buffered_read_ge_500ms_delta=agg['buffered_read_ge_500ms_delta'],
                inflight=agg['inflight'],
                oldest_inflight_ms=agg['oldest_inflight_ms'],
                stall_delta_ms=agg['stall_delta_ms'],
                io_errors_delta=agg['io_errors_delta'],
                bg_busy=agg['bg_busy'],
            ))
        return results

    def _select_cohort(
        self,
        disk: DiskWindowMetrics,
        all_disks: Sequence[DiskWindowMetrics],
        op: str,
    ) -> Tuple[List[DiskWindowMetrics], str]:
        if disk.model:
            same_model = [
                d for d in all_disks
                if d.model == disk.model and d.op_p95_ms[op] is not None
            ]
            if len(same_model) >= self.cfg.min_cohort_size:
                return same_model, f'model:{disk.model}'
        same_media = [
            d for d in all_disks
            if d.media_type == disk.media_type and d.op_p95_ms[op] is not None
        ]
        return same_media, f'media:{disk.media_type}'

    def _lookup_load_curve_ub(
        self,
        d: DiskWindowMetrics,
        op: str,
    ) -> Tuple[Optional[float], str]:
        floor = self.cfg.floor_avg_ms.get(d.media_type, 5.0)
        lb = d.op_load_bin[op]
        if d.model:
            cohort = f'model:{d.model}'
            ub = self.load_curves.upper_bound(cohort, op, lb, floor)
            if ub is not None:
                return ub, f'{cohort}:{lb}'
        cohort = f'media:{d.media_type}'
        ub = self.load_curves.upper_bound(cohort, op, lb, floor)
        if ub is not None:
            return ub, f'{cohort}:{lb}'
        return None, ''

    def evaluate_window(
        self,
        disks: Sequence[DiskWindowMetrics],
    ) -> Tuple[List[DiskEvalResult], Dict[str, List[str]]]:
        """Evaluate all physical disks using Load-Curve + Slowdown Ratio (with Median+MAD cold-start fallback)."""
        self.last_cohorts = {}
        evals: Dict[str, DiskEvalResult] = {}

        media_iops: Dict[str, List[int]] = {}
        media_bytes: Dict[str, List[int]] = {}
        for d in disks:
            if d.total_iops >= self.cfg.min_samples:
                media_iops.setdefault(d.media_type, []).append(d.total_iops)
                media_bytes.setdefault(d.media_type, []).append(d.total_bytes)

        for d in disks:
            res = DiskEvalResult(
                disk_key=d.disk_key,
                hostname=d.hostname,
                physical_dev=d.physical_dev,
                media_type=d.media_type,
                model=d.model,
                osd_ids=list(d.osd_ids),
                is_shared_disk=(len(d.osd_ids) > 1),
                metrics_summary={
                    'avg_ms': {op: round(v, 2) if v is not None else None for op, v in d.op_avg_lat_ms.items()},
                    'p95_ms': {op: round(v, 2) if v is not None else None for op, v in d.op_p95_ms.items()},
                    'counts': dict(d.op_counts),
                    'load_bins': dict(d.op_load_bin),
                    'oldest_inflight_ms': d.oldest_inflight_ms,
                    'stall_delta_ms': d.stall_delta_ms,
                    'buffered_read_ge_500ms_delta': d.buffered_read_ge_500ms_delta,
                    'io_errors_delta': d.io_errors_delta,
                    'bg_busy': d.bg_busy,
                },
            )

            # Signal D: Bad disk (real kernel/EIO hardware errors)
            if d.io_errors_delta > 0:
                res.bad_disk_anomaly = True
                res.anomaly = True
                res.reasons.append(f'io_errors_delta={d.io_errors_delta}')

            # Signal A: Stalled IO (bypasses min_samples and hot-load filter)
            stall_thr = self.cfg.stall_ms.get(d.media_type, 1000.0)
            if (d.inflight > 0 and d.oldest_inflight_ms >= stall_thr) or (
                d.stall_delta_ms >= self.cfg.stall_delta_ms
            ):
                res.stall_anomaly = True
                res.anomaly = True
                res.reasons.append(
                    f'stall(oldest={d.oldest_inflight_ms}ms,delta={d.stall_delta_ms}ms)'
                )

            # Buffered read slow-tail check
            if d.buffered_read_ge_500ms_delta >= self.cfg.min_slow_ios:
                res.anomaly = True
                res.max_slowdown = max(res.max_slowdown, 2.5)
                res.reasons.append(
                    f'buffered_read_ge500ms={d.buffered_read_ge_500ms_delta}ops'
                )

            has_any_samples = any(d.op_counts[op] >= self.cfg.min_samples for op in OP_TYPES)
            if not has_any_samples and not res.stall_anomaly and not res.bad_disk_anomaly and not res.anomaly:
                res.insufficient_samples = True
                evals[d.disk_key] = res
                continue

            # Hot-load check (only needed for cold-start Median+MAD fallback;
            # load-curve naturally handles high load via its own high-load bin!)
            mi = media_iops.get(d.media_type, [])
            mb = media_bytes.get(d.media_type, [])
            is_hot = False
            min_hot = self.cfg.min_hot_ops.get(d.media_type, 1200)
            if len(mi) >= self.cfg.min_cohort_size and d.total_iops >= min_hot:
                med_iops = statistics.median(mi)
                med_bw = statistics.median(mb) if mb else 0.0
                if (med_iops > 0 and d.total_iops > self.cfg.hot_load_ratio * med_iops) or (
                    med_bw > 0 and d.total_bytes > self.cfg.hot_load_ratio * med_bw
                ):
                    is_hot = True

            bg_mult = self.cfg.bg_relax_factor if d.bg_busy else 1.0

            for op in OP_TYPES:
                p95 = d.op_p95_ms[op]
                alat = d.op_avg_lat_ms[op]
                if p95 is None and alat is None:
                    continue

                # Preferred: Load-Binned Upper-Bound Curve (Algo B)
                ub, curve_tag = (None, '')
                if alat is not None:
                    ub, curve_tag = self._lookup_load_curve_ub(d, op)

                if ub is not None and alat is not None:
                    res.used_load_curve = True
                    eff_ub = ub * bg_mult
                    slowdown = alat / eff_ub
                    res.max_slowdown = max(res.max_slowdown, slowdown)
                    if slowdown > self.cfg.risk_trigger_ratio:
                        res.anomaly = True
                        res.reasons.append(
                            f'{op}_avg={alat:.1f}ms/ub={eff_ub:.1f}ms(slowdown={slowdown:.1f}x,{curve_tag})'
                        )
                elif p95 is not None:
                    # Cold-start fallback: real-time Cohort Median + MAD (Algo A)
                    if is_hot:
                        res.hot_excluded = True
                        continue
                    peers, cohort_name = self._select_cohort(d, disks, op)
                    size_mismatch = False
                    if op in ('read', 'write') and d.op_avg_io_bytes[op] is not None and len(peers) >= self.cfg.min_cohort_size:
                        peer_sizes = [p.op_avg_io_bytes[op] for p in peers if p.op_avg_io_bytes[op] is not None]
                        if peer_sizes:
                            med_sz = statistics.median(peer_sizes)
                            cur_sz = d.op_avg_io_bytes[op]
                            if med_sz > 0 and cur_sz is not None:
                                if max(cur_sz / med_sz, med_sz / cur_sz) > self.cfg.io_size_ratio_limit:
                                    size_mismatch = True

                    if len(peers) >= self.cfg.min_cohort_size and not size_mismatch:
                        vals = [p.op_p95_ms[op] for p in peers if p.op_p95_ms[op] is not None]
                        med = statistics.median(vals)
                        mad = compute_mad(vals, med)
                        floor = self.cfg.floor_ms.get(d.media_type, 20.0)
                        thr = max(
                            floor,
                            self.cfg.latency_ratio * med,
                            med + self.cfg.mad_multiplier * 1.4826 * mad,
                        ) * bg_mult
                        self.last_cohorts[f'{cohort_name}:{op}'] = {
                            'count': len(vals),
                            'median_ms': round(med, 2),
                            'mad_ms': round(mad, 2),
                            'threshold_ms': round(thr, 2),
                        }
                        if p95 > thr:
                            res.anomaly = True
                            ratio = (p95 / thr) * self.cfg.risk_trigger_ratio
                            res.max_slowdown = max(res.max_slowdown, ratio)
                            res.reasons.append(
                                f'{op}_p95={p95:.1f}ms>thr={thr:.1f}ms(med={med:.1f}ms,{cohort_name})'
                            )
                    else:
                        abs_thr = self.cfg.abs_fallback_ms.get(d.media_type, 80.0) * bg_mult
                        if p95 > abs_thr:
                            res.anomaly = True
                            ratio = (p95 / abs_thr) * self.cfg.risk_trigger_ratio
                            res.max_slowdown = max(res.max_slowdown, ratio)
                            mode_tag = 'size_mismatch_abs' if size_mismatch else 'small_cohort_abs'
                            res.reasons.append(
                                f'{op}_p95={p95:.1f}ms>abs_thr={abs_thr:.1f}ms({mode_tag})'
                            )

                # Signal C: >= 500ms tail ratio (requires >= min_slow_ios slow IOs)
                tail_cnt = d.op_tail_500_count[op]
                tail_ratio = d.op_tail_500_ratio[op]
                if tail_ratio is not None and tail_cnt >= self.cfg.min_slow_ios:
                    if not (is_hot and not res.used_load_curve):
                        peers, _ = self._select_cohort(d, disks, op)
                        tail_floor = self.cfg.tail_500ms_floor.get(d.media_type, 0.01)
                        peer_ratios = [
                            p.op_tail_500_ratio[op] for p in peers
                            if p.op_tail_500_ratio[op] is not None
                        ]
                        med_ratio = statistics.median(peer_ratios) if len(peer_ratios) >= self.cfg.min_cohort_size else 0.0
                        ratio_thr = max(tail_floor, 4.0 * med_ratio) * bg_mult
                        if tail_ratio > ratio_thr:
                            res.anomaly = True
                            res.max_slowdown = max(res.max_slowdown, 2.5)
                            res.reasons.append(
                                f'{op}_ge500ms={tail_ratio*100:.1f}%({tail_cnt}ops)>thr={ratio_thr*100:.1f}%'
                            )

            evals[d.disk_key] = res

        # Host-level correlation filter by DISTINCT physical disks
        host_disks: Dict[str, List[DiskEvalResult]] = {}
        for res in evals.values():
            host_disks.setdefault(res.hostname, []).append(res)

        slow_hosts: Dict[str, List[str]] = {}
        for host, h_disks in host_disks.items():
            bad = [r for r in h_disks if r.anomaly]
            if len(bad) >= 2 and (len(bad) / float(len(h_disks))) >= 0.5:
                slow_hosts[host] = [r.disk_key for r in bad]
                for r in bad:
                    r.host_correlated = True

        # Update historical load curves ONLY from clean, healthy, non-bg-busy disks
        # so confirmed/suspected slow disks never pollute the baseline.
        for d in disks:
            ev = evals[d.disk_key]
            st = self.states.get(d.disk_key)
            state_ok = (st is None or st.state == STATE_HEALTHY)
            if state_ok and not ev.anomaly and not ev.host_correlated and not d.bg_busy:
                for op in OP_TYPES:
                    alat = d.op_avg_lat_ms[op]
                    if alat is None:
                        continue
                    lb = d.op_load_bin[op]
                    if d.model:
                        self.load_curves.record(f'model:{d.model}', op, lb, alat)
                    self.load_curves.record(f'media:{d.media_type}', op, lb, alat)

        self.last_slow_hosts = slow_hosts
        return list(evals.values()), slow_hosts

    def step_state_machine(
        self,
        evals: Sequence[DiskEvalResult],
        guard: ClusterGuardContext,
    ) -> List[RemediationAction]:
        """Advance per-disk state machine (risk score + sliding window + guardrails)."""
        actions: List[RemediationAction] = []

        mitigated_osds: Set[int] = set()
        evicted_osds: Set[int] = set()
        evicted_hosts: Set[str] = set()
        for st in self.states.values():
            if st.state == STATE_MITIGATED:
                mitigated_osds.update(st.osd_ids)
            elif st.state == STATE_EVICTED:
                evicted_osds.update(st.osd_ids)
                evicted_hosts.add(st.hostname)

        max_mitigated_osds = max(1, int(guard.total_osds * self.cfg.max_mitigated_ratio))

        for ev in evals:
            st = self.states.get(ev.disk_key)
            if st is None:
                st = DiskStateRecord(
                    disk_key=ev.disk_key,
                    hostname=ev.hostname,
                    physical_dev=ev.physical_dev,
                    media_type=ev.media_type,
                    model=ev.model,
                    osd_ids=list(ev.osd_ids),
                )
                self.states[ev.disk_key] = st
            else:
                st.osd_ids = list(ev.osd_ids)
                st.media_type = ev.media_type
                st.model = ev.model

            st.last_summary = dict(ev.metrics_summary)
            st.last_summary['max_slowdown'] = round(ev.max_slowdown, 2)
            st.last_summary['used_load_curve'] = ev.used_load_curve

            if st.state == STATE_EVICTED:
                continue

            # Bad disk fast-path
            io_err_delta = int(ev.metrics_summary.get('io_errors_delta', 0))
            if io_err_delta > 0:
                st.io_error_total += io_err_delta
            if st.io_error_total >= self.cfg.bad_disk_io_error_threshold:
                st.state = STATE_BAD_DISK
                st.last_reasons = list(ev.reasons) or [f'io_errors_total={st.io_error_total}']
                if (
                    self.cfg.bad_disk_auto_evict
                    and self.cfg.mode in ('deprioritize', 'evict')
                    and not ev.is_shared_disk
                    and len(st.osd_ids) == 1
                ):
                    osd_id = st.osd_ids[0]
                    proj_used = guard.projected_used_ratio_without_osd.get(osd_id, 1.0)
                    can_evict = (
                        not guard.noout_global
                        and osd_id not in guard.noout_osds
                        and not guard.has_unhealthy_pgs
                        and len(evicted_osds) < self.cfg.max_evict_osds
                        and st.hostname not in evicted_hosts
                        and proj_used < self.cfg.max_used_ratio_after_evict
                    )
                    if can_evict:
                        st.state = STATE_EVICTED
                        evicted_osds.add(osd_id)
                        evicted_hosts.add(st.hostname)
                        actions.append(RemediationAction(
                            action='mark_out',
                            osd_id=osd_id,
                            disk_key=st.disk_key,
                            reason=f'bad disk immediate evict (io_errors={st.io_error_total})',
                        ))
                continue

            if ev.host_correlated:
                st.last_reasons = ['host_correlated'] + ev.reasons
                continue

            if ev.insufficient_samples and st.state == STATE_MITIGATED:
                continue

            if ev.stall_anomaly:
                st.stall_streak += 1
            else:
                st.stall_streak = 0

            # Update cumulative risk score & sliding window hits
            if not ev.insufficient_samples:
                st.recent_hits.append(1 if ev.anomaly else 0)
                if len(st.recent_hits) > self.cfg.confirm_window:
                    st.recent_hits = st.recent_hits[-self.cfg.confirm_window:]

                if ev.anomaly and ev.max_slowdown > self.cfg.risk_trigger_ratio:
                    step_inc = min(self.cfg.risk_max_step, max(0.5, ev.max_slowdown - 1.0))
                    st.risk_score = min(self.cfg.risk_threshold * 3.0, st.risk_score + step_inc)
                elif ev.anomaly:
                    st.risk_score = min(self.cfg.risk_threshold * 3.0, st.risk_score + 1.0)
                else:
                    st.risk_score = max(0.0, st.risk_score - self.cfg.risk_decay)

            if ev.anomaly:
                st.clean_streak = 0
                st.last_reasons = list(ev.reasons)
            elif not ev.insufficient_samples:
                st.clean_streak += 1

            confirmed_now = (
                st.stall_streak >= self.cfg.stall_confirm_windows
                or (ev.used_load_curve and st.risk_score >= self.cfg.risk_threshold)
                or (not ev.used_load_curve and sum(st.recent_hits) >= self.cfg.confirm_hits)
            )

            suspect_now = (
                ev.anomaly
                or (ev.used_load_curve and st.risk_score > 0.0)
                or (not ev.used_load_curve and sum(st.recent_hits) > 0)
            )

            if st.state in (STATE_HEALTHY, STATE_SUSPECT):
                if confirmed_now:
                    st.state = STATE_CONFIRMED
                elif suspect_now:
                    st.state = STATE_SUSPECT
                else:
                    st.state = STATE_HEALTHY
                    st.recent_hits.clear()
                    st.last_reasons = []

            if st.state == STATE_CONFIRMED:
                if not ev.anomaly and st.risk_score <= 0.0 and st.clean_streak >= self.cfg.recover_windows:
                    st.state = STATE_HEALTHY
                    st.recent_hits.clear()
                    st.last_reasons = []
                    continue

                if ev.is_shared_disk or self.cfg.mode == 'warn':
                    continue

                if self.cfg.mode in ('deprioritize', 'evict'):
                    if len(mitigated_osds) + len(st.osd_ids) <= max_mitigated_osds:
                        st.state = STATE_MITIGATED
                        st.mitigated_windows = 0
                        st.recovery_step_idx = -1
                        for osd_id in st.osd_ids:
                            orig = guard.osd_primary_affinities.get(osd_id, 1.0)
                            st.orig_affinities[str(osd_id)] = orig
                            if orig > 0.0:
                                actions.append(RemediationAction(
                                    action='set_affinity',
                                    osd_id=osd_id,
                                    disk_key=st.disk_key,
                                    value=0.0,
                                    reason='slowdisk deprioritize: ' + '; '.join(st.last_reasons),
                                ))
                            mitigated_osds.add(osd_id)
                continue

            if st.state == STATE_MITIGATED:
                if ev.anomaly and st.recovery_step_idx >= 0:
                    st.relapse_count += 1
                    st.recovery_step_idx = -1
                    st.clean_streak = 0
                    for osd_id in st.osd_ids:
                        actions.append(RemediationAction(
                            action='set_affinity',
                            osd_id=osd_id,
                            disk_key=st.disk_key,
                            value=0.0,
                            reason=f'slowdisk relapse #{st.relapse_count}',
                        ))
                    continue

                required_clean = self.cfg.recover_windows * (2 ** min(st.relapse_count, 3))
                if not ev.anomaly and st.clean_streak >= required_clean:
                    st.clean_streak = 0
                    st.recovery_step_idx += 1
                    if st.recovery_step_idx >= len(RECOVERY_STEPS) - 1:
                        for osd_id in st.osd_ids:
                            orig = st.orig_affinities.get(str(osd_id), 1.0)
                            actions.append(RemediationAction(
                                action='set_affinity',
                                osd_id=osd_id,
                                disk_key=st.disk_key,
                                value=orig,
                                reason='slowdisk recovered',
                            ))
                        st.state = STATE_HEALTHY
                        st.risk_score = 0.0
                        st.recent_hits.clear()
                        st.mitigated_windows = 0
                        st.recovery_step_idx = -1
                        st.orig_affinities.clear()
                        st.last_reasons = []
                    else:
                        step_frac = RECOVERY_STEPS[st.recovery_step_idx]
                        for osd_id in st.osd_ids:
                            orig = st.orig_affinities.get(str(osd_id), 1.0)
                            target = round(orig * step_frac, 3)
                            actions.append(RemediationAction(
                                action='set_affinity',
                                osd_id=osd_id,
                                disk_key=st.disk_key,
                                value=target,
                                reason=f'slowdisk gradual recovery step {step_frac}',
                            ))
                    continue

                if ev.anomaly:
                    st.mitigated_windows += 1

                if (
                    self.cfg.mode == 'evict'
                    and not ev.is_shared_disk
                    and len(st.osd_ids) == 1
                    and st.mitigated_windows >= self.cfg.evict_after_windows
                ):
                    osd_id = st.osd_ids[0]
                    proj_used = guard.projected_used_ratio_without_osd.get(osd_id, 1.0)
                    can_evict = (
                        not guard.noout_global
                        and osd_id not in guard.noout_osds
                        and not guard.has_unhealthy_pgs
                        and len(evicted_osds) < self.cfg.max_evict_osds
                        and st.hostname not in evicted_hosts
                        and proj_used < self.cfg.max_used_ratio_after_evict
                    )
                    if can_evict:
                        st.state = STATE_EVICTED
                        evicted_osds.add(osd_id)
                        evicted_hosts.add(st.hostname)
                        actions.append(RemediationAction(
                            action='mark_out',
                            osd_id=osd_id,
                            disk_key=st.disk_key,
                            reason='slowdisk persistent degradation: ' + '; '.join(st.last_reasons),
                        ))

        return actions
