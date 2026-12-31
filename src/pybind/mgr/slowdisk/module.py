"""Ceph Mgr module for fail-slow disk detection and guarded remediation."""

import errno
import json
from threading import Event, Lock
from typing import Any, Dict, List, Optional, Set, Tuple

from mgr_module import CLICommandBase, HandleCommandResult, MgrModule, Option

from .detector import (
    BUCKET_SUFFIXES,
    ClusterGuardContext,
    DetectorConfig,
    InstanceSample,
    RemediationAction,
    STATE_BAD_DISK,
    STATE_CONFIRMED,
    STATE_EVICTED,
    STATE_HEALTHY,
    STATE_MITIGATED,
    STATE_SUSPECT,
    SlowDiskDetector,
    resolve_device_mapping,
)

STATE_STORE_KEY = 'state_v1'
ROLES = ('bluestore', 'db', 'wal', 'slow')

HEALTH_SLOW_DISK = 'OSD_SLOW_DISK'
HEALTH_BAD_DISK = 'OSD_BAD_DISK'
HEALTH_SLOW_HOST = 'OSD_SLOW_HOST'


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
            min=5,
            desc='Sampling and evaluation interval in seconds',
            runtime=True,
        ),
        Option(
            name='min_samples',
            default=30,
            type='int',
            min=1,
            desc='Minimum completed IOs in a window required for p95/tail checks',
            runtime=True,
        ),
        Option(
            name='min_slow_ios',
            default=5,
            type='int',
            min=1,
            desc='Minimum >=500ms IOs in a window required for tail-ratio check',
            runtime=True,
        ),
        Option(
            name='min_curve_samples',
            default=30,
            type='int',
            min=5,
            desc='Minimum historical healthy samples per load bin before enabling load-curve scoring',
            runtime=True,
        ),
        Option(
            name='risk_trigger_ratio',
            default=1.5,
            type='float',
            min=1.1,
            desc='Slowdown ratio above load-curve upper bound that starts accumulating risk score',
            runtime=True,
        ),
        Option(
            name='risk_threshold',
            default=4.0,
            type='float',
            min=1.0,
            desc='Cumulative risk score threshold to confirm a slow disk',
            runtime=True,
        ),
        Option(
            name='risk_decay',
            default=1.0,
            type='float',
            min=0.1,
            desc='Risk score decay per clean window',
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
            desc='Consecutive clean windows required to step up recovery',
            runtime=True,
        ),
        Option(
            name='evict_after_windows',
            default=30,
            type='int',
            min=1,
            desc='Anomalous windows while mitigated before Level 3 mark-out',
            runtime=True,
        ),
        Option(
            name='latency_ratio',
            default=4.0,
            type='float',
            min=1.5,
            desc='Minimum multiple of cohort median p95 to flag slow disk',
            runtime=True,
        ),
        Option(
            name='mad_multiplier',
            default=5.0,
            type='float',
            min=1.0,
            desc='MAD multiplier for cohort outlier threshold',
            runtime=True,
        ),
        Option(
            name='floor_ms_nvme',
            default=5.0,
            type='float',
            min=0.5,
            desc='Absolute latency floor (ms) for NVMe devices',
            runtime=True,
        ),
        Option(
            name='floor_ms_ssd',
            default=20.0,
            type='float',
            min=1.0,
            desc='Absolute latency floor (ms) for SATA/SAS SSD devices',
            runtime=True,
        ),
        Option(
            name='floor_ms_hdd',
            default=50.0,
            type='float',
            min=5.0,
            desc='Absolute latency floor (ms) for HDD devices',
            runtime=True,
        ),
        Option(
            name='floor_ms_bcache',
            default=50.0,
            type='float',
            min=5.0,
            desc='Absolute latency floor (ms) for bcache devices',
            runtime=True,
        ),
        Option(
            name='bad_disk_io_error_threshold',
            default=3,
            type='int',
            min=1,
            desc='Cumulative kernel IO errors to classify a disk as BAD_DISK',
            runtime=True,
        ),
        Option(
            name='bad_disk_auto_evict',
            default=True,
            type='bool',
            desc='Immediately mark out single-OSD BAD_DISK (subject to guardrails) when mode != warn',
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
            desc='Refuse auto-evict if projected cluster usage exceeds this ratio',
            runtime=True,
        ),
    ]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._event = Event()
        self._lock = Lock()
        self._running = True
        self._detector = SlowDiskDetector()
        self._load_persisted_state()

    def _build_config(self) -> DetectorConfig:
        return DetectorConfig(
            poll_interval=int(self.get_module_option('poll_interval')),
            min_samples=int(self.get_module_option('min_samples')),
            min_slow_ios=int(self.get_module_option('min_slow_ios')),
            min_curve_samples=int(self.get_module_option('min_curve_samples')),
            risk_trigger_ratio=float(self.get_module_option('risk_trigger_ratio')),
            risk_threshold=float(self.get_module_option('risk_threshold')),
            risk_decay=float(self.get_module_option('risk_decay')),
            confirm_hits=int(self.get_module_option('confirm_hits')),
            confirm_window=int(self.get_module_option('confirm_window')),
            stall_confirm_windows=int(self.get_module_option('stall_confirm_windows')),
            recover_windows=int(self.get_module_option('recover_windows')),
            evict_after_windows=int(self.get_module_option('evict_after_windows')),
            latency_ratio=float(self.get_module_option('latency_ratio')),
            mad_multiplier=float(self.get_module_option('mad_multiplier')),
            floor_ms={
                'nvme': float(self.get_module_option('floor_ms_nvme')),
                'ssd': float(self.get_module_option('floor_ms_ssd')),
                'bcache': float(self.get_module_option('floor_ms_bcache')),
                'hdd': float(self.get_module_option('floor_ms_hdd')),
            },
            bad_disk_io_error_threshold=int(self.get_module_option('bad_disk_io_error_threshold')),
            bad_disk_auto_evict=bool(self.get_module_option('bad_disk_auto_evict')),
            mode=str(self.get_module_option('mode')),
            max_mitigated_ratio=float(self.get_module_option('max_mitigated_ratio')),
            max_evict_osds=int(self.get_module_option('max_evict_osds')),
            max_used_ratio_after_evict=float(self.get_module_option('max_used_ratio_after_evict')),
        )

    def _load_persisted_state(self) -> None:
        raw = self.get_store(STATE_STORE_KEY)
        if not raw:
            return
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                self._detector.load_states(data)
        except Exception as e:
            self.log.warning(f'slowdisk: failed to load persisted state: {e}')

    def _save_persisted_state(self) -> None:
        try:
            self.set_store(STATE_STORE_KEY, json.dumps(self._detector.dump_states()))
        except Exception as e:
            self.log.warning(f'slowdisk: failed to persist state: {e}')

    def _get_latest_u64(self, osd_name: str, path: str) -> Optional[int]:
        data = self.get_latest_unlabeled_counter('osd', osd_name, path)
        if not data:
            return None
        entry = data.get(path)
        if not entry or len(entry) < 2:
            return None
        return int(entry[1])

    def _collect_samples(self, osd_map: Dict[str, Any]) -> List[InstanceSample]:
        samples: List[InstanceSample] = []
        for osd in osd_map.get('osds', []):
            if not osd.get('up') or not osd.get('in'):
                continue
            osd_id = int(osd['osd'])
            osd_str = str(osd_id)
            meta = self.get_metadata('osd', osd_str) or {}
            hostname = meta.get('hostname', f'host-osd.{osd_id}')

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
                ))
        return samples

    def _collect_bg_and_guard(self, osd_map: Dict[str, Any]) -> Tuple[Set[int], ClusterGuardContext]:
        bg_busy: Set[int] = set()
        has_unhealthy_pgs = False
        pg_stats = self.get('pg_stats') or {}
        for pg in pg_stats.get('pg_stats', []):
            states = set(pg.get('state', '').split('+'))
            if states & {'degraded', 'undersized', 'inactive', 'stale', 'peering'}:
                has_unhealthy_pgs = True
            if states & {'deep', 'scrubbing', 'recovering', 'backfilling', 'backfill_wait', 'recovery_wait'}:
                for osd_id in pg.get('acting', []):
                    if osd_id >= 0:
                        bg_busy.add(int(osd_id))

        flags = set(osd_map.get('flags_set', []))
        noout_global = 'noout' in flags
        noout_osds: Set[int] = set()
        affinities: Dict[int, float] = {}
        osds = osd_map.get('osds', [])
        for osd in osds:
            oid = int(osd['osd'])
            affinities[oid] = float(osd.get('primary_affinity', 1.0))
            if 'noout' in osd.get('state', []):
                noout_osds.add(oid)

        # Estimate projected cluster used ratio if each OSD were evicted
        df = self.get('df') or {}
        stats = df.get('stats', {})
        total_bytes = float(stats.get('total_bytes', 0))
        used_bytes = float(stats.get('total_used_bytes', 0))
        osd_stats = (self.get('osd_stats') or {}).get('osd_stats', [])
        projected: Dict[int, float] = {}
        for st in osd_stats:
            oid = int(st.get('osd', -1))
            kb = float(st.get('kb', 0)) * 1024.0
            rem_total = total_bytes - kb
            if rem_total > 0:
                projected[oid] = used_bytes / rem_total
            else:
                projected[oid] = 1.0

        guard = ClusterGuardContext(
            total_osds=len(osds),
            noout_global=noout_global,
            noout_osds=noout_osds,
            has_unhealthy_pgs=has_unhealthy_pgs,
            osd_primary_affinities=affinities,
            projected_used_ratio_without_osd=projected,
        )
        return bg_busy, guard

    def _apply_actions(self, actions: List[RemediationAction]) -> None:
        for act in actions:
            if act.action == 'set_affinity' and act.value is not None:
                cmd = {
                    'prefix': 'osd primary-affinity',
                    'id': act.osd_id,
                    'weight': float(act.value),
                }
                r, _out, err = self.mon_command(cmd)
                self.log.info(
                    f'slowdisk: set primary-affinity osd.{act.osd_id}={act.value} '
                    f'({act.reason}) r={r} err={err}'
                )
            elif act.action == 'mark_out':
                cmd = {
                    'prefix': 'osd out',
                    'ids': [str(act.osd_id)],
                }
                r, _out, err = self.mon_command(cmd)
                self.log.warning(
                    f'slowdisk: marked out osd.{act.osd_id} ({act.reason}) r={r} err={err}'
                )

    def _update_health_checks(self) -> None:
        checks: Dict[str, Any] = {}
        slow_details: List[str] = []
        bad_details: List[str] = []
        for st in self._detector.states.values():
            if st.state == STATE_BAD_DISK or (
                st.state == STATE_EVICTED and st.io_error_total >= self._detector.cfg.bad_disk_io_error_threshold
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
        for host, disks in self._detector.last_slow_hosts.items():
            host_details.append(
                f'host {host}: {len(disks)} physical disks slow simultaneously ({", ".join(disks)})'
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
            self._detector.sync_config(self._build_config())
            osd_map = self.get('osd_map') or {}
            samples = self._collect_samples(osd_map)
            bg_busy, guard = self._collect_bg_and_guard(osd_map)
            disks = self._detector.aggregate_window(samples, bg_busy)
            evals, slow_hosts = self._detector.evaluate_window(disks)
            actions = self._detector.step_state_machine(evals, guard)
            self._apply_actions(actions)
            self._save_persisted_state()
            self._update_health_checks()
            return {
                'samples': len(samples),
                'physical_disks': len(disks),
                'slow_hosts': slow_hosts,
                'actions': [act.__dict__ for act in actions],
            }

    def serve(self) -> None:
        while self._running:
            enabled = bool(self.get_module_option('enabled'))
            interval = int(self.get_module_option('poll_interval'))
            if enabled:
                try:
                    self._run_once()
                except Exception as e:
                    self.log.exception(f'slowdisk: poll failed: {e}')
            else:
                self.set_health_checks({})
            self._event.wait(interval)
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
                'poll_interval': int(self.get_module_option('poll_interval')),
                'cohorts': self._detector.last_cohorts,
                'load_curves': self._detector.load_curves.summary(self._detector.cfg.floor_avg_ms),
                'slow_hosts': self._detector.last_slow_hosts,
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
        """Trigger one immediate slowdisk evaluation cycle"""
        res = self._run_once()
        return HandleCommandResult(0, json.dumps(res, indent=2), '')

    @SlowDiskCLICommand('slowdisk clear', perm='rw')
    def cmd_clear(self, osd_id: int) -> HandleCommandResult:
        """Clear slowdisk state for an OSD and restore its original primary-affinity"""
        restored: List[str] = []
        with self._lock:
            for st in self._detector.states.values():
                if osd_id in st.osd_ids:
                    orig = st.orig_affinities.pop(str(osd_id), None)
                    if orig is not None:
                        self.mon_command({
                            'prefix': 'osd primary-affinity',
                            'id': osd_id,
                            'weight': float(orig),
                        })
                        restored.append(f'{st.disk_key}(restored primary-affinity={orig})')
                    else:
                        restored.append(st.disk_key)
                    st.state = STATE_HEALTHY
                    st.risk_score = 0.0
                    st.recent_hits.clear()
                    st.stall_streak = 0
                    st.io_error_total = 0
                    st.clean_streak = 0
                    st.mitigated_windows = 0
                    st.recovery_step_idx = -1
                    st.relapse_count = 0
                    st.last_reasons = []
            self._save_persisted_state()
            self._update_health_checks()
        if not restored:
            return HandleCommandResult(-errno.ENOENT, '', f'osd.{osd_id} not found in slowdisk state')
        return HandleCommandResult(0, f'cleared osd.{osd_id}: {", ".join(restored)}', '')
