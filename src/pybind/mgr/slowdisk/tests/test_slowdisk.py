"""Unit tests for slowdisk detector engine and state machine."""

import pytest

from slowdisk.detector import (
    ClusterGuardContext,
    DetectorConfig,
    InstanceSample,
    STATE_BAD_DISK,
    STATE_CONFIRMED,
    STATE_EVICTED,
    STATE_HEALTHY,
    STATE_MITIGATED,
    STATE_SUSPECT,
    SlowDiskDetector,
    estimate_percentile_ms,
    parse_device_model,
    resolve_device_mapping,
)


def make_sample(
    osd_id: int,
    hostname: str = 'node1',
    physical_dev: str = '',
    role: str = 'bluestore',
    media_type: str = 'nvme',
    model: str = 'SAMSUNG_PM9A3',
    read_buckets=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    write_buckets=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    flush_buckets=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    read_bytes: int = 0,
    write_bytes: int = 0,
    buffered_read_ge_500ms: int = 0,
    inflight: int = 0,
    oldest_inflight_ms: int = 0,
    stall_ms_total: int = 0,
    io_errors: int = 0,
    device_id: str = '',
    read_lat_sum_us: int = 0,
    write_lat_sum_us: int = 0,
    flush_lat_sum_us: int = 0,
) -> InstanceSample:
    return InstanceSample(
        osd_id=osd_id,
        role=role,
        hostname=hostname,
        physical_dev=physical_dev or f'nvme{osd_id}n1',
        media_type=media_type,
        model=model,
        device_id=device_id,
        read_buckets=tuple(read_buckets),
        write_buckets=tuple(write_buckets),
        flush_buckets=tuple(flush_buckets),
        read_bytes=read_bytes,
        write_bytes=write_bytes,
        read_lat_sum_us=read_lat_sum_us,
        write_lat_sum_us=write_lat_sum_us,
        flush_lat_sum_us=flush_lat_sum_us,
        buffered_read_ops=0,
        buffered_read_ge_500ms=buffered_read_ge_500ms,
        inflight=inflight,
        oldest_inflight_ms=oldest_inflight_ms,
        stall_ms_total=stall_ms_total,
        io_errors=io_errors,
    )


def default_guard(n_osds: int = 20, **overrides) -> ClusterGuardContext:
    kwargs = dict(
        total_osds=n_osds,
        noout_global=False,
        noout_osds=set(),
        has_unhealthy_pgs=False,
        osd_primary_affinities={i: 1.0 for i in range(n_osds)},
        projected_used_ratio_without_osd={i: 0.4 for i in range(n_osds)},
    )
    kwargs.update(overrides)
    return ClusterGuardContext(**kwargs)


def test_resolve_device_mapping_rules():
    # No dedicated DB: db and slow both map to main block device
    meta_no_db = {
        'bluestore_bdev_devices': 'sda',
        'bluestore_bdev_type': 'hdd',
        'device_ids': 'sda=ST8000NM000A_WSD123',
    }
    assert resolve_device_mapping('bluestore', meta_no_db) == ('sda', 'hdd', 'ST8000NM000A', 'ST8000NM000A_WSD123')
    assert resolve_device_mapping('db', meta_no_db) == ('sda', 'hdd', 'ST8000NM000A', 'ST8000NM000A_WSD123')
    assert resolve_device_mapping('slow', meta_no_db) == ('sda', 'hdd', 'ST8000NM000A', 'ST8000NM000A_WSD123')

    # Dedicated NVMe DB on HDD OSD: DB gets nvme media_type, slow still maps to sda
    meta_hybrid = {
        'bluestore_bdev_devices': 'sda',
        'bluestore_bdev_type': 'hdd',
        'bluefs_db_devices': 'nvme0n1',
        'bluefs_db_type': 'ssd',
        'device_ids': 'sda=ST8000NM000A_WSD1,nvme0n1=SAMSUNG_PM9A3_S64H1',
    }
    assert resolve_device_mapping('db', meta_hybrid) == ('nvme0n1', 'nvme', 'SAMSUNG_PM9A3', 'SAMSUNG_PM9A3_S64H1')
    assert resolve_device_mapping('slow', meta_hybrid) == ('sda', 'hdd', 'ST8000NM000A', 'ST8000NM000A_WSD1')
    assert parse_device_model(meta_hybrid['device_ids'], 'nvme0n1') == 'SAMSUNG_PM9A3'


def test_stalled_disk_detected_with_zero_completed_ios():
    cfg = DetectorConfig(stall_confirm_windows=2, min_samples=30)
    det = SlowDiskDetector(cfg)
    guard = default_guard(6)

    # Baseline snapshot
    det.aggregate_window([make_sample(i, hostname=f'h{i}') for i in range(6)], set())

    # 2 windows where osd.0 completes 0 IOs but has 1 IO stuck for 2000ms
    for _ in range(2):
        samples = [
            make_sample(0, hostname='h0', inflight=1, oldest_inflight_ms=2000, stall_ms_total=6000)
        ] + [
            make_sample(i, hostname=f'h{i}', read_buckets=(100, 0, 0, 0, 0, 0, 0, 0, 0, 0), read_bytes=409600)
            for i in range(1, 6)
        ]
        disks = det.aggregate_window(samples, set())
        evals, _ = det.evaluate_window(disks)
        det.step_state_machine(evals, guard)

    assert det.states['h0:nvme0n1'].state == STATE_CONFIRMED


def test_tail_500ms_requires_min_slow_ios():
    cfg = DetectorConfig(min_samples=30, min_slow_ios=5)
    det = SlowDiskDetector(cfg)

    # Baseline
    det.aggregate_window([make_sample(i, hostname=f'h{i}') for i in range(5)], set())

    # osd.0 has 30 IOs with 1 IO >= 500ms (3.3% > 1% floor, but < 5 slow IOs -> must NOT flag)
    s1 = [
        make_sample(0, hostname='h0', read_buckets=(29, 0, 0, 0, 0, 0, 0, 0, 0, 1), read_bytes=30 * 4096)
    ] + [
        make_sample(i, hostname=f'h{i}', read_buckets=(100, 0, 0, 0, 0, 0, 0, 0, 0, 0), read_bytes=100 * 4096)
        for i in range(1, 5)
    ]
    disks = det.aggregate_window(s1, set())
    evals, _ = det.evaluate_window(disks)
    e0 = next(e for e in evals if e.disk_key == 'h0:nvme0n1')
    assert not e0.anomaly

    # Now 6 slow IOs out of 300 (2% > 1% floor and >= 5 slow IOs -> MUST flag even though p95 < 1ms!)
    s2 = [
        make_sample(0, hostname='h0', read_buckets=(323, 0, 0, 0, 0, 0, 0, 0, 0, 7), read_bytes=330 * 4096)
    ] + [
        make_sample(i, hostname=f'h{i}', read_buckets=(400, 0, 0, 0, 0, 0, 0, 0, 0, 0), read_bytes=400 * 4096)
        for i in range(1, 5)
    ]
    disks2 = det.aggregate_window(s2, set())
    evals2, _ = det.evaluate_window(disks2)
    e0_2 = next(e for e in evals2 if e.disk_key == 'h0:nvme0n1')
    assert e0_2.anomaly
    assert any('ge500ms' in r for r in e0_2.reasons)


def test_shared_db_disk_merged_and_warn_only():
    cfg = DetectorConfig(mode='deprioritize', confirm_hits=2, confirm_window=3)
    det = SlowDiskDetector(cfg)
    guard = default_guard(10)

    # 3 OSDs on node1 share the SAME physical DB disk nvme0n1; 4 other OSDs have healthy nvme DBs
    def build_samples(step: int):
        res = []
        for oid in (0, 1, 2):
            res.append(make_sample(
                oid, hostname='node1', physical_dev='nvme0n1', role='db',
                flush_buckets=(0, 0, 0, 0, 0, 0, 0, 100 * step, 0, 0),
            ))
        for oid in range(3, 8):
            res.append(make_sample(
                oid, hostname=f'node{oid}', physical_dev=f'nvme{oid}n1', role='db',
                flush_buckets=(100 * step, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            ))
        return res

    det.aggregate_window(build_samples(0), set())
    all_actions = []
    for step in (1, 2):
        disks = det.aggregate_window(build_samples(step), set())
        evals, slow_hosts = det.evaluate_window(disks)
        # Shared DB disk is only 1 physical disk on node1 -> must NOT be flagged as slow host
        assert 'node1' not in slow_hosts
        all_actions.extend(det.step_state_machine(evals, guard))

    st = det.states['node1:nvme0n1']
    assert st.state == STATE_CONFIRMED
    assert st.osd_ids == [0, 1, 2]
    # Shared DB disk must NEVER be deprioritized or evicted
    assert all_actions == []


def test_sliding_window_gradual_recovery_and_evict_guardrails():
    cfg = DetectorConfig(
        mode='evict',
        confirm_hits=5,
        confirm_window=8,
        recover_windows=2,
        evict_after_windows=2,
        max_evict_osds=1,
    )
    det = SlowDiskDetector(cfg)
    guard = default_guard(20)

    c_bad_slow = 0
    c_bad_fast = 0
    c_good = 0
    det.aggregate_window([make_sample(i, hostname=f'h{i}') for i in range(6)], set())

    def step(bad_is_slow: bool, g=guard, bg_busy=None):
        nonlocal c_bad_slow, c_bad_fast, c_good
        c_good += 100
        if bad_is_slow:
            c_bad_slow += 100
        else:
            c_bad_fast += 100
        bad_w = (c_bad_fast, 0, 0, 0, 0, 0, 0, c_bad_slow, 0, 0)
        samples = [
            make_sample(0, hostname='h0', write_buckets=bad_w, write_bytes=c_good * 4096)
        ] + [
            make_sample(i, hostname=f'h{i}', write_buckets=(c_good, 0, 0, 0, 0, 0, 0, 0, 0, 0), write_bytes=c_good * 4096)
            for i in range(1, 6)
        ]
        disks = det.aggregate_window(samples, bg_busy or set())
        evals, _ = det.evaluate_window(disks)
        return det.step_state_machine(evals, g)

    # Intermittent: 5 slow out of 6 windows -> triggers CONFIRMED -> MITIGATED (affinity=0)
    actions = []
    for is_slow in (True, True, False, True, True, True):
        actions.extend(step(is_slow))
    assert det.states['h0:nvme0n1'].state == STATE_MITIGATED
    assert any(a.action == 'set_affinity' and a.osd_id == 0 and a.value == 0.0 for a in actions)

    # Blocked by noout guardrail even after evict_after_windows
    noout_guard = default_guard(20, noout_global=True)
    assert step(True, g=noout_guard) == []
    assert step(True, g=noout_guard) == []
    assert det.states['h0:nvme0n1'].state == STATE_MITIGATED

    # Blocked by unhealthy PGs
    unhealthy_guard = default_guard(20, has_unhealthy_pgs=True)
    assert step(True, g=unhealthy_guard) == []
    assert det.states['h0:nvme0n1'].state == STATE_MITIGATED

    # Allowed when cluster healthy and noout is false
    evict_actions = step(True, g=guard)
    assert any(a.action == 'mark_out' and a.osd_id == 0 for a in evict_actions)
    assert det.states['h0:nvme0n1'].state == STATE_EVICTED


def test_bcache_device_classified_separately_from_ssd():
    meta_bcache = {
        'bluestore_bdev_devices': 'bcache0',
        'bluestore_bdev_type': 'ssd',  # Linux reports bcache as non-rotational
        'device_ids': '',
    }
    dev, media, _, _ = resolve_device_mapping('bluestore', meta_bcache)
    assert dev == 'bcache0'
    assert media == 'bcache'

    # 35ms latency on bcache (below 50ms bcache floor) must NOT false-positive
    # even alongside fast pure SSDs (<1ms).
    det = SlowDiskDetector(DetectorConfig())
    det.aggregate_window(
        [make_sample(0, hostname='h0', physical_dev='bcache0', media_type='bcache', model='')]
        + [make_sample(i, hostname=f'h{i}', physical_dev=f'sd{chr(97+i)}', media_type='ssd', model='INTEL_SSD') for i in range(1, 5)],
        set(),
    )
    disks = det.aggregate_window(
        [make_sample(0, hostname='h0', physical_dev='bcache0', media_type='bcache', model='',
                     read_buckets=(0, 0, 0, 0, 0, 100, 0, 0, 0, 0), read_bytes=100 * 4096)]
        + [make_sample(i, hostname=f'h{i}', physical_dev=f'sd{chr(97+i)}', media_type='ssd', model='INTEL_SSD',
                       read_buckets=(100, 0, 0, 0, 0, 0, 0, 0, 0, 0), read_bytes=100 * 4096) for i in range(1, 5)],
        set(),
    )
    evals, _ = det.evaluate_window(disks)
    e0 = next(e for e in evals if e.disk_key == 'h0:bcache0')
    assert not e0.anomaly


def test_bad_disk_immediate_evict_and_shared_db_protection():
    cfg = DetectorConfig(mode='deprioritize', bad_disk_io_error_threshold=3, bad_disk_auto_evict=True)
    det = SlowDiskDetector(cfg)
    guard = default_guard(10)

    # Baseline: osd.0 single disk; osd.1 & osd.2 share DB nvme1n1
    det.aggregate_window([
        make_sample(0, hostname='h0', physical_dev='sda', media_type='hdd', io_errors=0),
        make_sample(1, hostname='h1', physical_dev='nvme1n1', role='db', media_type='nvme', io_errors=0),
        make_sample(2, hostname='h1', physical_dev='nvme1n1', role='db', media_type='nvme', io_errors=0),
    ], set())

    # 3 EIOs on both disks: single-OSD disk osd.0 is immediately evicted; shared DB stays BAD_DISK (warn-only)
    disks = det.aggregate_window([
        make_sample(0, hostname='h0', physical_dev='sda', media_type='hdd', io_errors=3),
        make_sample(1, hostname='h1', physical_dev='nvme1n1', role='db', media_type='nvme', io_errors=2),
        make_sample(2, hostname='h1', physical_dev='nvme1n1', role='db', media_type='nvme', io_errors=2),
    ], set())
    evals, _ = det.evaluate_window(disks)
    actions = det.step_state_machine(evals, guard)

    assert det.states['h0:sda'].state == STATE_EVICTED
    assert any(a.action == 'mark_out' and a.osd_id == 0 for a in actions)
    assert det.states['h1:nvme1n1'].state == STATE_BAD_DISK
    assert not any(a.osd_id in (1, 2) for a in actions)


def test_host_correlated_multi_disk_slowness():
    cfg = DetectorConfig(mode='deprioritize', confirm_hits=1, confirm_window=1)
    det = SlowDiskDetector(cfg)
    guard = default_guard(10)

    # hostA has 3 distinct disks, 2 of them slow (67% >= 50%); hostB has 4 healthy disks
    def mk(step: int):
        s = [
            make_sample(0, hostname='hostA', physical_dev='nvme0n1', read_buckets=(0, 0, 0, 0, 0, 0, 0, 100 * step, 0, 0), read_bytes=100 * step * 4096),
            make_sample(1, hostname='hostA', physical_dev='nvme1n1', read_buckets=(0, 0, 0, 0, 0, 0, 0, 100 * step, 0, 0), read_bytes=100 * step * 4096),
            make_sample(2, hostname='hostA', physical_dev='nvme2n1', read_buckets=(100 * step, 0, 0, 0, 0, 0, 0, 0, 0, 0), read_bytes=100 * step * 4096),
        ]
        for i in range(3, 7):
            s.append(make_sample(i, hostname='hostB', physical_dev=f'nvme{i}n1', read_buckets=(100 * step, 0, 0, 0, 0, 0, 0, 0, 0, 0), read_bytes=100 * step * 4096))
        return s

    det.aggregate_window(mk(0), set())
    disks = det.aggregate_window(mk(1), set())
    evals, slow_hosts = det.evaluate_window(disks)
    actions = det.step_state_machine(evals, guard)

    assert 'hostA' in slow_hosts
    assert len(slow_hosts['hostA']) == 2
    assert actions == []


def test_bg_busy_relaxes_threshold_not_pauses():
    cfg = DetectorConfig(floor_ms={'nvme': 5.0, 'ssd': 15.0, 'bcache': 30.0, 'hdd': 60.0})
    det = SlowDiskDetector(cfg)

    # Cohort of 5 NVMe disks (median ~1ms -> normal thr = 5ms, bg_busy thr = 10ms)
    det.aggregate_window([make_sample(i, hostname=f'h{i}') for i in range(5)], set())

    # osd.0 is scrubbing and has ~7ms p95 (between 5ms and 10ms -> relaxed, NOT flagged)
    s1 = [
        make_sample(0, hostname='h0', read_buckets=(0, 0, 0, 100, 0, 0, 0, 0, 0, 0), read_bytes=100 * 4096)
    ] + [
        make_sample(i, hostname=f'h{i}', read_buckets=(100, 0, 0, 0, 0, 0, 0, 0, 0, 0), read_bytes=100 * 4096)
        for i in range(1, 5)
    ]
    evals1, _ = det.evaluate_window(det.aggregate_window(s1, {0}))
    assert not next(e for e in evals1 if e.disk_key == 'h0:nvme0n1').anomaly

    # osd.0 is scrubbing and has ~190ms p95 (> 2*T = 10ms -> MUST still be flagged!)
    s2 = [
        make_sample(0, hostname='h0', read_buckets=(0, 0, 0, 100, 0, 0, 0, 100, 0, 0), read_bytes=200 * 4096)
    ] + [
        make_sample(i, hostname=f'h{i}', read_buckets=(200, 0, 0, 0, 0, 0, 0, 0, 0, 0), read_bytes=200 * 4096)
        for i in range(1, 5)
    ]
    evals2, _ = det.evaluate_window(det.aggregate_window(s2, {0}))
    assert next(e for e in evals2 if e.disk_key == 'h0:nvme0n1').anomaly


def test_buffered_read_ge_500ms_and_persistent_device_id_key():
    det = SlowDiskDetector(DetectorConfig(min_slow_ios=5))
    # Same physical disk has stable device_id even if sda -> sdb across reboot
    det.aggregate_window([
        make_sample(0, hostname='h0', physical_dev='sda', device_id='SAMSUNG_S64H1', buffered_read_ge_500ms=0),
    ], set())
    disks = det.aggregate_window([
        make_sample(0, hostname='h0', physical_dev='sdb', device_id='SAMSUNG_S64H1', buffered_read_ge_500ms=6),
    ], set())
    evals, _ = det.evaluate_window(disks)
    assert len(evals) == 1
    assert evals[0].disk_key == 'h0:SAMSUNG_S64H1'
    assert evals[0].anomaly
    assert any('buffered_read_ge500ms=6ops' in r for r in evals[0].reasons)


def test_load_curve_distinguishes_busy_normal_vs_idle_slow():
    """Disk A (high load, 40ms vs 50ms UB -> 0.8x) is healthy;
    Disk B (low load, 40ms vs 8ms UB -> 5.0x) is confirmed slow."""
    cfg = DetectorConfig(
        poll_interval=60,
        min_samples=30,
        min_curve_samples=10,
        risk_trigger_ratio=1.5,
        risk_threshold=4.0,
        floor_avg_ms={'nvme': 2.0, 'ssd': 5.0, 'bcache': 15.0, 'hdd': 8.0},
    )
    det = SlowDiskDetector(cfg)
    guard = default_guard(4)

    # Pre-seed historical load curves for HDD model ST8000:
    # large_high (>100 MB/s): normal latency ~45-50ms
    # large_low  (<20 MB/s):  normal latency ~6-8ms
    for _ in range(15):
        det.load_curves.record('model:ST8000', 'read', 'large_high', 50.0)
        det.load_curves.record('model:ST8000', 'read', 'large_low', 8.0)

    # Baseline snapshot
    det.aggregate_window([
        make_sample(0, hostname='h0', physical_dev='sda', media_type='hdd', model='ST8000'),
        make_sample(1, hostname='h1', physical_dev='sdb', media_type='hdd', model='ST8000'),
    ], set())

    # 2 windows:
    # osd.0 (Disk A): 200 MB/s large IO (3000 x 4MB / 60s), avg_lat = 40ms -> 40/50 = 0.8x -> HEALTHY
    # osd.1 (Disk B): 10 MB/s large IO (150 x 4MB / 60s),   avg_lat = 40ms -> 40/8  = 5.0x -> CONFIRMED_SLOW
    a_ops, a_bytes, a_sum = 0, 0, 0
    b_ops, b_bytes, b_sum = 0, 0, 0
    for _ in range(2):
        a_ops += 3000
        a_bytes += 3000 * (4 * 1024 * 1024)
        a_sum += 3000 * 40000  # 40ms
        b_ops += 150
        b_bytes += 150 * (4 * 1024 * 1024)
        b_sum += 150 * 40000   # 40ms
        disks = det.aggregate_window([
            make_sample(0, hostname='h0', physical_dev='sda', media_type='hdd', model='ST8000',
                        read_buckets=(0, 0, 0, 0, 0, a_ops, 0, 0, 0, 0),
                        read_bytes=a_bytes, read_lat_sum_us=a_sum),
            make_sample(1, hostname='h1', physical_dev='sdb', media_type='hdd', model='ST8000',
                        read_buckets=(0, 0, 0, 0, 0, b_ops, 0, 0, 0, 0),
                        read_bytes=b_bytes, read_lat_sum_us=b_sum),
        ], set())
        evals, _ = det.evaluate_window(disks)
        det.step_state_machine(evals, guard)

    assert det.states['h0:sda'].state == STATE_HEALTHY
    assert det.states['h1:sdb'].state == STATE_CONFIRMED
    assert det.states['h1:sdb'].risk_score >= 4.0


def test_load_curve_does_not_pollute_baseline_and_risk_decays():
    cfg = DetectorConfig(
        poll_interval=60,
        min_samples=30,
        min_curve_samples=5,
        risk_trigger_ratio=1.5,
        risk_threshold=4.0,
        risk_max_step=3.0,
        risk_decay=1.0,
        floor_avg_ms={'nvme': 2.0, 'ssd': 5.0, 'bcache': 15.0, 'hdd': 8.0},
    )
    det = SlowDiskDetector(cfg)
    guard = default_guard(2)

    for _ in range(10):
        det.load_curves.record('model:PM9A3', 'write', 'small_low', 1.5)

    det.aggregate_window([
        make_sample(0, hostname='h0', physical_dev='nvme0n1', media_type='nvme', model='PM9A3'),
    ], set())

    # 1 single spike window (20ms vs 2ms UB -> +3.0 risk < 4.0 threshold -> SUSPECT, NOT confirmed!)
    disks = det.aggregate_window([
        make_sample(0, hostname='h0', physical_dev='nvme0n1', media_type='nvme', model='PM9A3',
                    write_buckets=(0, 0, 0, 0, 100, 0, 0, 0, 0, 0),
                    write_bytes=100 * 4096, write_lat_sum_us=100 * 20000),
    ], set())
    evals, _ = det.evaluate_window(disks)
    det.step_state_machine(evals, guard)

    # Anomalous sample must NOT enter the baseline (still 10 samples, UB still 2.0ms)
    assert len(det.load_curves._bins[('model:PM9A3', 'write', 'small_low')]) == 10
    assert det.states['h0:nvme0n1'].state == STATE_SUSPECT
    assert det.states['h0:nvme0n1'].risk_score == 3.0

    # Verify persistence round-trip preserves risk_score
    dumped = det.dump_states()
    det2 = SlowDiskDetector(cfg)
    det2.load_states(dumped)
    assert det2.states['h0:nvme0n1'].risk_score == 3.0

    # 3 clean windows decay risk_score 3.0 -> 2.0 -> 1.0 -> 0.0 -> HEALTHY
    w_ops, w_sum = 100, 100 * 20000
    for _ in range(3):
        w_ops += 100
        w_sum += 100 * 1000  # 1ms
        disks = det.aggregate_window([
            make_sample(0, hostname='h0', physical_dev='nvme0n1', media_type='nvme', model='PM9A3',
                        write_buckets=(w_ops - 100, 0, 0, 0, 100, 0, 0, 0, 0, 0),
                        write_bytes=w_ops * 4096, write_lat_sum_us=w_sum),
        ], set())
        evals, _ = det.evaluate_window(disks)
        det.step_state_machine(evals, guard)

    assert det.states['h0:nvme0n1'].risk_score == 0.0
    assert det.states['h0:nvme0n1'].state == STATE_HEALTHY

