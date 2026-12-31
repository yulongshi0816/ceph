"""Ceph Mgr module for fail-slow disk detection and guarded remediation."""

import errno
import json
import re
import time
from datetime import datetime, timezone
from threading import Event, Lock
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, TypeVar

from mgr_module import CLICommandBase, HandleCommandResult, MgrModule, Option

from .detector import (
    BUCKET_SUFFIXES,
    ClusterGuardContext,
    DetectorConfig,
    DiskStateRecord,
    HEALTHY_PG_STATES,
    InstanceSample,
    RemediationAction,
    STATE_BAD_DISK,
    STATE_CONFIRMED,
    STATE_EVICTED,
    STATE_HEALTHY,
    STATE_MITIGATED,
    SlowDiskDetector,
    make_disk_key,
    resolve_device_mapping,
)

T = TypeVar('T', int, float)

# One key per disk: a value over mon_config_key_max_entry_size is refused.
DISK_STORE_PREFIX = 'disk/'
HISTORY_STORE_PREFIX = 'history/'
HISTORY_SAVE_INTERVAL = 3600
MAX_STORE_VALUE = 60000
SEEN_CRASHES_KEY = 'seen_crashes'
MAX_SEEN_CRASHES = 500
ROLES = ('bluestore', 'db', 'wal', 'slow')
# last part of io_error_path in a crash report
CRASH_PATH_ROLES = {'block': 'bluestore', 'block.db': 'db', 'block.wal': 'wal'}
# errors in a crash report that say nothing about the disk
NOT_DISK_ERRORS = {-errno.EAGAIN, -errno.ENOMEM, -errno.ENOSPC, -errno.EOPNOTSUPP}

HEALTH_SLOW_DISK = 'OSD_SLOW_DISK'
HEALTH_BAD_DISK = 'OSD_BAD_DISK'
HEALTH_SLOW_HOST = 'OSD_SLOW_HOST'


def parse_crash_time(s: str) -> Optional[float]:
    try:
        t = datetime.strptime(s.rstrip('Z').replace(' ', 'T'), '%Y-%m-%dT%H:%M:%S.%f')
    except ValueError:
        return None
    return t.replace(tzinfo=timezone.utc).timestamp()


class SlowDiskCLICommand(CLICommandBase):
    COMMANDS: Dict[str, Any] = {}


class Module(MgrModule):
    CLICommand = SlowDiskCLICommand
    MODULE_OPTIONS = [
        Option(
            name='enabled',
            default=False,
            type='bool',
            desc='Enable periodic fail-slow disk detection',
            runtime=True,
        ),
        Option(
            name='mode',
            default='warn',
            type='str',
            enum_allowed=['warn', 'deprioritize', 'evict'],
            desc='Remediation mode: warn, deprioritize, or evict',
            runtime=True,
        ),
        Option(
            name='poll_interval',
            default=60,
            type='secs',
            min=10,
            desc='Sampling and evaluation interval in seconds',
            runtime=True,
        ),
        Option(
            name='min_samples',
            default=30,
            type='int',
            min=1,
            desc='Minimum completed IOs of a type in a window needed to judge its latency',
            runtime=True,
        ),
        Option(
            name='min_slow_ios',
            default=5,
            type='int',
            min=1,
            desc='Minimum >=500ms IOs in a window needed to call a disk intermittently slow',
            runtime=True,
        ),
        Option(
            name='history_min_hours',
            default=24.0,
            type='float',
            min=1.0,
            desc='Hours of latency history needed before it is used for disks without enough peers',
            runtime=True,
        ),
        Option(
            name='confirm_hits',
            default=5,
            type='int',
            min=1,
            desc='Number of anomalous windows within confirm_window to confirm slow disk',
            runtime=True,
        ),
        Option(
            name='confirm_window',
            default=8,
            type='int',
            min=1,
            desc='Sliding window length for slow-disk confirmation',
            runtime=True,
        ),
        Option(
            name='stall_confirm_windows',
            default=2,
            type='int',
            min=1,
            desc='Consecutive stalled windows before alerting',
            runtime=True,
        ),
        Option(
            name='recover_windows',
            default=15,
            type='int',
            min=1,
            desc='Consecutive clean windows needed to clear a slow disk or to step up recovery',
            runtime=True,
        ),
        Option(
            name='evict_after_windows',
            default=30,
            type='int',
            min=1,
            desc='Anomalous windows while deprioritized, less the clean ones, before marking the OSD out (mode evict)',
            runtime=True,
        ),
        Option(
            name='latency_ratio',
            default=3.0,
            type='float',
            min=1.5,
            desc='Average latency relative to the median of comparable disks that is anomalous',
            runtime=True,
        ),
        Option(
            name='mad_multiplier',
            default=5.0,
            type='float',
            min=1.0,
            desc='How many scaled MADs above the median of comparable disks is anomalous',
            runtime=True,
        ),
        Option(
            name='floor_ms_nvme',
            default=2.0,
            type='float',
            min=0.5,
            desc='Average latency (ms) that is never anomalous, twice that for write plus flush for NVMe devices',
            runtime=True,
        ),
        Option(
            name='floor_ms_ssd',
            default=5.0,
            type='float',
            min=1.0,
            desc='Average latency (ms) that is never anomalous, twice that for write plus flush for SATA/SAS SSD devices',
            runtime=True,
        ),
        Option(
            name='floor_ms_hdd',
            default=30.0,
            type='float',
            min=5.0,
            desc='Average latency (ms) that is never anomalous, twice that for write plus flush for HDD devices',
            runtime=True,
        ),
        Option(
            name='floor_ms_bcache',
            default=15.0,
            type='float',
            min=5.0,
            desc='Average latency (ms) that is never anomalous, twice that for write plus flush for bcache devices',
            runtime=True,
        ),
        Option(
            name='bad_disk_io_error_threshold',
            default=3,
            type='int',
            min=1,
            desc='Kernel IO errors that classify a disk as BAD_DISK',
            runtime=True,
        ),
        Option(
            name='bad_disk_clear_hours',
            default=24.0,
            type='float',
            min=1.0,
            desc='Hours without new IO errors after which a BAD_DISK is cleared',
            runtime=True,
        ),
        Option(
            name='bad_disk_auto_evict',
            default=False,
            type='bool',
            desc='Mark out the OSD of a BAD_DISK at once (subject to guardrails, mode evict only)',
            runtime=True,
        ),
        Option(
            name='max_mitigated_ratio',
            default=0.05,
            type='float',
            min=0.0,
            max=0.5,
            desc='Max fraction of OSDs simultaneously deprioritized',
            runtime=True,
        ),
        Option(
            name='max_evict_osds',
            default=1,
            type='int',
            min=0,
            desc='Max OSDs simultaneously auto-evicted by slowdisk',
            runtime=True,
        ),
        Option(
            name='max_used_ratio_after_evict',
            default=0.75,
            type='float',
            min=0.1,
            max=0.95,
            desc='Refuse auto-evict if the projected usage of the device class exceeds this ratio',
            runtime=True,
        ),
    ]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._event = Event()
        self._lock = Lock()
        self._running = True
        self._detector = SlowDiskDetector()
        self._last_run = 0.0
        self._last_result: Dict[str, Any] = {}
        self._last_history_save = time.time()
        self._stored: Dict[str, str] = {}
        self._seen_crashes: Set[str] = set()
        self._load_persisted_state()

    def _num_option(self, name: str, kind: Callable[[Any], T]) -> T:
        return kind(self.get_module_option(name))

    def _build_config(self) -> DetectorConfig:
        return DetectorConfig(
            poll_interval=self._num_option('poll_interval', int),
            min_samples=self._num_option('min_samples', int),
            min_slow_ios=self._num_option('min_slow_ios', int),
            history_min_hours=self._num_option('history_min_hours', float),
            confirm_hits=self._num_option('confirm_hits', int),
            confirm_window=self._num_option('confirm_window', int),
            stall_confirm_windows=self._num_option('stall_confirm_windows', int),
            recover_windows=self._num_option('recover_windows', int),
            evict_after_windows=self._num_option('evict_after_windows', int),
            latency_ratio=self._num_option('latency_ratio', float),
            mad_multiplier=self._num_option('mad_multiplier', float),
            floor_ms={
                'nvme': self._num_option('floor_ms_nvme', float),
                'ssd': self._num_option('floor_ms_ssd', float),
                'bcache': self._num_option('floor_ms_bcache', float),
                'hdd': self._num_option('floor_ms_hdd', float),
            },
            bad_disk_io_error_threshold=self._num_option('bad_disk_io_error_threshold', int),
            bad_disk_clear_hours=self._num_option('bad_disk_clear_hours', float),
            bad_disk_auto_evict=bool(self.get_module_option('bad_disk_auto_evict')),
            mode=str(self.get_module_option('mode')),
            max_mitigated_ratio=self._num_option('max_mitigated_ratio', float),
            max_evict_osds=self._num_option('max_evict_osds', int),
            max_used_ratio_after_evict=self._num_option('max_used_ratio_after_evict', float),
        )

    def _load_persisted_state(self) -> None:
        try:
            self._seen_crashes = set(json.loads(self.get_store(SEEN_CRASHES_KEY) or '[]'))
        except ValueError as e:
            self.log.warning(f'ignoring stored {SEEN_CRASHES_KEY}: {e!r}')
        for key, raw in self.get_store_prefix(DISK_STORE_PREFIX).items():
            try:
                st = DiskStateRecord.from_dict(json.loads(raw))
            except (ValueError, KeyError, TypeError) as e:
                self.log.warning(f'ignoring stored state {key}: {e!r}')
                continue
            self._detector.states[st.disk_key] = st
            self._stored[key] = raw
        for key, raw in self.get_store_prefix(HISTORY_STORE_PREFIX).items():
            try:
                self._detector.history.cohorts[key[len(HISTORY_STORE_PREFIX):]] = json.loads(raw)
            except ValueError as e:
                self.log.warning(f'ignoring stored history {key}: {e!r}')

    def _save_states(self) -> None:
        """Write the records that changed and drop those not needed any more."""
        want = {
            DISK_STORE_PREFIX + key: json.dumps(st.to_store())
            for key, st in self._detector.states.items() if st.worth_storing()
        }
        for key, val in want.items():
            if self._stored.get(key) != val:
                self.set_store(key, val)
        for key in set(self._stored) - set(want):
            self.set_store(key, None)
        self._stored = want

    def _save_history(self, now: float) -> None:
        if now - self._last_history_save < HISTORY_SAVE_INTERVAL:
            return
        self._last_history_save = now
        for cohort, bins in self._detector.history.cohorts.items():
            raw = json.dumps(bins)
            if len(raw) > MAX_STORE_VALUE:
                # keep the bins used most
                keep = sorted(bins, key=lambda b: -sum(bins[b]['h'].values()))
                keep = keep[:len(keep) * MAX_STORE_VALUE // len(raw) * 3 // 4]
                raw = json.dumps({b: bins[b] for b in keep})
            if len(raw) <= MAX_STORE_VALUE:
                self.set_store(HISTORY_STORE_PREFIX + cohort, raw)

    def _get_latest_u64(self, osd_name: str, path: str) -> Optional[int]:
        data = self.get_latest_unlabeled_counter('osd', osd_name, path)
        if not data:
            return None
        entry = data.get(path)
        if not entry or len(entry) < 2:
            return None
        return int(entry[1])

    def _map_disks(self, osd_map: Dict[str, Any]) -> Tuple[Dict[str, Set[int]], Set[int]]:
        """Which OSDs use each disk, up or not, and the OSDs without metadata."""
        disk_osds: Dict[str, Set[int]] = {}
        unknown: Set[int] = set()
        for osd in osd_map.get('osds', []):
            osd_id = int(osd['osd'])
            meta = self.get_metadata('osd', str(osd_id))
            if not meta or 'hostname' not in meta:
                unknown.add(osd_id)
                continue
            for role in ROLES:
                dev, _, _, device_id = resolve_device_mapping(role, meta)
                disk_osds.setdefault(
                    make_disk_key(meta['hostname'], dev, device_id), set()).add(osd_id)
        return disk_osds, unknown

    def _collect_samples(self, osd_map: Dict[str, Any]) -> List[InstanceSample]:
        samples: List[InstanceSample] = []
        for osd in osd_map.get('osds', []):
            # The last report of a down OSD still counts: a hung disk takes its
            # OSD down within seconds.
            if not osd.get('in'):
                continue
            osd_id = int(osd['osd'])
            osd_str = str(osd_id)
            meta = self.get_metadata('osd', osd_str)
            if not meta or 'hostname' not in meta:
                continue
            hostname = meta['hostname']

            for role in ROLES:
                prefix = f'blk-kernel-device-{role}'
                r_first = self._get_latest_u64(osd_str, f'{prefix}.read_lat_lt_1ms')
                if r_first is None:
                    continue
                r_b = tuple(
                    self._get_latest_u64(osd_str, f'{prefix}.read_lat_{s}') or 0
                    for s in BUCKET_SUFFIXES
                )
                w_b = tuple(
                    self._get_latest_u64(osd_str, f'{prefix}.write_lat_{s}') or 0
                    for s in BUCKET_SUFFIXES
                )
                f_b = tuple(
                    self._get_latest_u64(osd_str, f'{prefix}.flush_lat_{s}') or 0
                    for s in BUCKET_SUFFIXES
                )
                dev, media_type, model, device_id = resolve_device_mapping(role, meta)
                samples.append(InstanceSample(
                    osd_id=osd_id,
                    role=role,
                    hostname=hostname,
                    physical_dev=dev,
                    media_type=media_type,
                    model=model,
                    device_id=device_id,
                    read_buckets=r_b,
                    write_buckets=w_b,
                    flush_buckets=f_b,
                    read_bytes=self._get_latest_u64(osd_str, f'{prefix}.read_bytes') or 0,
                    write_bytes=self._get_latest_u64(osd_str, f'{prefix}.write_bytes') or 0,
                    read_lat_sum_us=self._get_latest_u64(osd_str, f'{prefix}.read_lat_sum_us') or 0,
                    write_lat_sum_us=self._get_latest_u64(osd_str, f'{prefix}.write_lat_sum_us') or 0,
                    flush_lat_sum_us=self._get_latest_u64(osd_str, f'{prefix}.flush_lat_sum_us') or 0,
                    buffered_read_ops=self._get_latest_u64(osd_str, f'{prefix}.buffered_read_ops') or 0,
                    buffered_read_ge_500ms=self._get_latest_u64(osd_str, f'{prefix}.buffered_read_ge_500ms') or 0,
                    inflight=self._get_latest_u64(osd_str, f'{prefix}.inflight') or 0,
                    oldest_inflight_ms=self._get_latest_u64(osd_str, f'{prefix}.oldest_inflight_ms') or 0,
                    stall_ms_total=self._get_latest_u64(osd_str, f'{prefix}.stall_ms_total') or 0,
                    io_errors=self._get_latest_u64(osd_str, f'{prefix}.io_errors') or 0,
                    up_from=int(osd.get('up_from', 0)),
                ))
        return samples

    def _collect_io_crashes(self, disk_osds: Dict[str, Set[int]], now: float) -> None:
        """Find OSDs that died of an IO error, which their counters cannot tell.

        Each report is used once, while the metadata of the OSD still names the
        disk that failed.
        """
        try:
            r, out, err = self.remote('crash', 'do_ls_all', 'json')
            crashes = json.loads(out) if r == 0 else []
        except Exception as e:
            self.log.warning(f'cannot read the crash reports: {e}')
            return
        oldest = now - self._detector.cfg.bad_disk_clear_hours * 3600.0
        seen: List[str] = []
        for crash in crashes:
            entity = str(crash.get('entity_name', ''))
            if not crash.get('io_error') or not re.fullmatch(r'osd\.\d+', entity):
                continue
            if crash.get('io_error_code') in NOT_DISK_ERRORS:
                continue
            when = parse_crash_time(str(crash.get('timestamp', '')))
            if when is None or when <= oldest:
                continue
            crash_id = str(crash.get('crash_id'))
            if crash_id not in self._seen_crashes:
                meta = self.get_metadata('osd', entity[4:])
                if not meta or 'hostname' not in meta:
                    continue
                role = CRASH_PATH_ROLES.get(
                    str(crash.get('io_error_path', '')).rsplit('/', 1)[-1], 'bluestore')
                dev, media_type, model, device_id = resolve_device_mapping(role, meta)
                key = make_disk_key(meta['hostname'], dev, device_id)
                self._detector.io_error_crash(DiskStateRecord(
                    disk_key=key, hostname=meta['hostname'], physical_dev=dev,
                    media_type=media_type, model=model,
                    osd_ids=sorted(disk_osds.get(key, {int(entity[4:])}))), when)
                self.log.warning(f'{entity} crashed on an IO error of {key}')
            seen.append(crash_id)
        # the IDs start with the time
        seen = sorted(seen)[-MAX_SEEN_CRASHES:]
        if set(seen) != self._seen_crashes:
            self._save_states()
            self.set_store(SEEN_CRASHES_KEY, json.dumps(seen))
            self._seen_crashes = set(seen)

    def _collect_bg_and_guard(self, osd_map: Dict[str, Any]) -> Tuple[Set[int], ClusterGuardContext]:
        bg_busy: Set[int] = set()
        pgs = (self.get('pg_stats') or {}).get('pg_stats', [])
        # without any PG stats nothing says the cluster is healthy
        has_unhealthy_pgs = not pgs
        for pg in pgs:
            states = set(pg.get('state', 'unknown').split('+'))
            if not {'active', 'clean'} <= states or not states <= HEALTHY_PG_STATES:
                has_unhealthy_pgs = True
            if states & {'deep', 'recovering', 'backfilling'}:
                # backfill targets are only in up
                bg_busy.update(int(o) for o in pg.get('acting', []) + pg.get('up', [])
                               if 0 <= o < 0x7fffffff)

        osds = osd_map.get('osds', [])
        # noout of a CRUSH node or device class counts for the whole cluster
        scoped = list((osd_map.get('crush_node_flags') or {}).values()) + list(
            (osd_map.get('device_class_flags') or {}).values())
        guard = ClusterGuardContext(
            total_osds=len(osds),
            noout='noout' in osd_map.get('flags_set', []) or any('noout' in f for f in scoped),
            noout_osds={int(o['osd']) for o in osds if 'noout' in o.get('state', [])},
            has_unhealthy_pgs=has_unhealthy_pgs,
            osd_primary_affinities={
                int(o['osd']): float(o.get('primary_affinity', 1.0)) for o in osds},
            projected_used_ratio_without_osd=self._projected_usage(),
            in_osds={int(o['osd']) for o in osds if o.get('in')},
        )
        return bg_busy, guard

    def _projected_usage(self) -> Dict[int, float]:
        """Used ratio of the device class of each OSD if that OSD were out."""
        classes = {int(d['id']): d.get('class', '')
                   for d in (self.get('osd_map_crush') or {}).get('devices', [])}
        usage: Dict[int, Tuple[float, float]] = {}
        total: Dict[str, List[float]] = {}
        for st in (self.get('osd_stats') or {}).get('osd_stats', []):
            osd_id = int(st.get('osd', -1))
            kb, used = float(st.get('kb', 0)), float(st.get('kb_used', 0))
            usage[osd_id] = (kb, used)
            t = total.setdefault(classes.get(osd_id, ''), [0.0, 0.0])
            t[0] += kb
            t[1] += used
        out: Dict[int, float] = {}
        for osd_id, (kb, _used) in usage.items():
            t = total[classes.get(osd_id, '')]
            out[osd_id] = t[1] / (t[0] - kb) if t[0] > kb else 1.0
        return out

    def _apply_actions(self, actions: List[RemediationAction]) -> None:
        if not actions:
            return
        # The original primary-affinity must survive a crash after the command.
        self._save_states()
        for act in actions:
            if act.action == 'set_affinity':
                assert act.value is not None
                cmd = {
                    'prefix': 'osd primary-affinity',
                    'id': act.osd_id,
                    'weight': float(act.value),
                }
                what = f'set primary-affinity of osd.{act.osd_id} to {act.value}'
            else:
                cmd = {'prefix': 'osd out', 'ids': [str(act.osd_id)]}
                what = f'mark out osd.{act.osd_id}'
            r, _out, err = self.mon_command(cmd)
            self._detector.action_done(act, r == 0)
            if r == 0:
                self.log.warning(f'{what} ({act.reason})')
            else:
                self.log.error(f'failed to {what} ({act.reason}): {r} {err}')

    def _update_health_checks(self) -> None:
        checks: Dict[str, Any] = {}
        slow_details: List[str] = []
        bad_details: List[str] = []
        for st in self._detector.states.values():
            if st.state == STATE_BAD_DISK or (
                st.state == STATE_EVICTED and self._detector.has_bad_io(st)
            ):
                osds_str = ','.join(f'osd.{i}' for i in st.osd_ids)
                reasons = '; '.join(st.last_reasons[:3])
                bad_details.append(
                    f'{st.disk_key} ({st.media_type}, {osds_str}) state={st.state}: {reasons}'
                )
            elif st.state in (STATE_CONFIRMED, STATE_MITIGATED, STATE_EVICTED):
                osds_str = ','.join(f'osd.{i}' for i in st.osd_ids)
                reasons = '; '.join(st.last_reasons[:3])
                slow_details.append(
                    f'{st.disk_key} ({st.media_type}, {osds_str}) state={st.state}: {reasons}'
                )
        if bad_details:
            checks[HEALTH_BAD_DISK] = {
                'severity': 'error',
                'summary': f'{len(bad_details)} failing/bad storage device(s) detected',
                'count': len(bad_details),
                'detail': bad_details,
            }
        if slow_details:
            checks[HEALTH_SLOW_DISK] = {
                'severity': 'warning',
                'summary': f'{len(slow_details)} slow storage device(s) detected',
                'count': len(slow_details),
                'detail': slow_details,
            }

        host_details: List[str] = []
        for name, disks in sorted(self._detector.slow_hosts.items()):
            host, media = name.rsplit(' ', 1)
            host_details.append(
                f'host {host}: {len(disks)} {media} disks slow simultaneously ({", ".join(disks)})'
            )
        if host_details:
            checks[HEALTH_SLOW_HOST] = {
                'severity': 'warning',
                'summary': f'{len(host_details)} host(s) experiencing correlated multi-disk slowness',
                'count': len(host_details),
                'detail': host_details,
            }

        self.set_health_checks(checks)

    def _run_once(self) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            self._last_run = now
            det = self._detector
            det.cfg = self._build_config()
            osd_map = self.get('osd_map') or {}
            disk_osds, unknown = self._map_disks(osd_map)
            bg_busy, guard = self._collect_bg_and_guard(osd_map)
            fixes = det.reconcile(guard, disk_osds, unknown)
            self._apply_actions(fixes)
            self._collect_io_crashes(disk_osds, now)
            samples = self._collect_samples(osd_map)
            disks = det.aggregate_window(samples, bg_busy, now, disk_osds)
            evals, slow_hosts = det.evaluate_window(disks, now)
            actions = det.step_state_machine(evals, guard, now)
            self._apply_actions(actions)
            self._save_states()
            self._save_history(now)
            self._update_health_checks()
            self._last_result = {
                'samples': len(samples),
                'physical_disks': len(disks),
                'judged': sum(1 for e in evals if not e.insufficient_samples),
                'anomalous': {e.disk_key: e.reasons for e in evals if e.anomaly},
                'slow_hosts': slow_hosts,
                'actions': [act.__dict__ for act in fixes + actions],
            }
            return self._last_result

    def _stand_down(self) -> None:
        """Disabled: no alerts, and nothing of what the module changed stays."""
        with self._lock:
            self.set_health_checks({})
            self._detector.forget_samples()
            if not any(st.orig_affinities for st in self._detector.states.values()):
                return
            _bg, guard = self._collect_bg_and_guard(self.get('osd_map') or {})
            actions: List[RemediationAction] = []
            for st in self._detector.states.values():
                actions += self._detector.release(st, guard, 'slowdisk: disabled')
            self._apply_actions(actions)
            self._save_states()

    def serve(self) -> None:
        while self._running:
            interval = self._num_option('poll_interval', int)
            wait = float(interval)
            try:
                if not self.get_module_option('enabled'):
                    self._stand_down()
                else:
                    # a config change wakes us up early, which must not cut a window short
                    due = self._last_run + interval - time.time()
                    if 0 < due <= interval:
                        wait = due
                    else:
                        self._run_once()
            except Exception as e:
                self.log.exception(f'slowdisk: poll failed: {e}')
            self._event.wait(wait)
            self._event.clear()

    def shutdown(self) -> None:
        self._running = False
        self._event.set()

    def config_notify(self) -> None:
        self._event.set()

    @SlowDiskCLICommand('slowdisk status', perm='r')
    def cmd_status(self) -> HandleCommandResult:
        """Show slowdisk module status and cohort baselines"""
        with self._lock:
            flagged = [
                st.to_dict() for st in self._detector.states.values()
                if st.state != STATE_HEALTHY
            ]
            out = {
                'enabled': bool(self.get_module_option('enabled')),
                'mode': str(self.get_module_option('mode')),
                'poll_interval': self._num_option('poll_interval', int),
                'cohorts': self._detector.last_cohorts,
                'history': self._detector.history.summary(
                    time.time(), self._detector.cfg.history_min_hours),
                'slow_hosts': self._detector.slow_hosts,
                'last_window': self._last_result,
                'flagged_disks': len(flagged),
            }
        return HandleCommandResult(0, json.dumps(out, indent=2), '')

    @SlowDiskCLICommand('slowdisk ls', perm='r')
    def cmd_ls(self, all_disks: bool = False) -> HandleCommandResult:
        """List tracked slow disks (or all physical disks with --all-disks)"""
        with self._lock:
            rows = [
                st.to_dict() for st in self._detector.states.values()
                if all_disks or st.state != STATE_HEALTHY
            ]
        return HandleCommandResult(0, json.dumps(rows, indent=2), '')

    @SlowDiskCLICommand('slowdisk check', perm='rw')
    def cmd_check(self) -> HandleCommandResult:
        """Evaluate now, or show the last result if the current window is too short"""
        if not self.get_module_option('enabled'):
            return HandleCommandResult(-errno.EINVAL, '', 'slowdisk is disabled')
        interval = self._num_option('poll_interval', int)
        if 0 <= time.time() - self._last_run < interval / 2.0:
            res = self._last_result
        else:
            res = self._run_once()
        return HandleCommandResult(0, json.dumps(res, indent=2), '')

    @SlowDiskCLICommand('slowdisk clear', perm='rw')
    def cmd_clear(self, osd_id: int) -> HandleCommandResult:
        """Clear slowdisk state for an OSD and restore its original primary-affinity"""
        cleared: List[str] = []
        with self._lock:
            _bg, guard = self._collect_bg_and_guard(self.get('osd_map') or {})
            actions: List[RemediationAction] = []
            for st in self._detector.states.values():
                if osd_id in st.osd_ids:
                    actions += self._detector.release(st, guard, 'slowdisk clear')
                    st.reset()
                    cleared.append(st.disk_key)
            self._apply_actions(actions)
            self._save_states()
            self._update_health_checks()
        if not cleared:
            return HandleCommandResult(-errno.ENOENT, '', f'osd.{osd_id} not found in slowdisk state')
        return HandleCommandResult(0, f'cleared osd.{osd_id}: {", ".join(cleared)}', '')
