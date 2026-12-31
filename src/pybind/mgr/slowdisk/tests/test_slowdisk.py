"""Unit tests for slowdisk detector engine and state machine."""

import bisect
import random

from slowdisk.detector import (
    BUCKET_SUFFIXES,
    ClusterGuardContext,
    DetectorConfig,
    InstanceSample,
    LatencyHistory,
    STATE_BAD_DISK,
    STATE_CONFIRMED,
    STATE_EVICTED,
    STATE_HEALTHY,
    STATE_MITIGATED,
    STATE_SUSPECT,
    SlowDiskDetector,
    estimate_percentile_ms,
    resolve_device_mapping,
)

EDGES_MS = [1, 2, 5, 10, 20, 50, 100, 200, 500]
KB4 = 4096
MB4 = 4 << 20


class Disk:
    def __init__(self, host, dev, osds, media='hdd', model='ST8000', role='bluestore'):
        self.host, self.dev, self.osds = host, dev, osds
        self.media, self.model, self.role = media, model, role
        self.key = f'{host}:{dev}'
        self.zero()

    def zero(self):
        n = len(BUCKET_SUFFIXES)
        self.b = {op: [0] * n for op in ('read', 'write', 'flush')}
        self.us = dict.fromkeys(self.b, 0)
        self.bytes = dict.fromkeys(self.b, 0)
        self.err = self.stall = self.oldest = self.buf_slow = 0

    def io(self, op, count, ms, size=KB4):
        self.b[op][bisect.bisect_right(EDGES_MS, ms)] += count
        self.us[op] += int(count * ms * 1000)
        self.bytes[op] += count * size

    def samples(self, down, up_from):
        # the first OSD that is up carries the counters of the disk
        live = [o for o in self.osds if o not in down]
        zero = [0] * len(BUCKET_SUFFIXES)
        out = []
        for i, osd in enumerate(live):
            mine = i == 0
            out.append(InstanceSample(
                osd_id=osd, role=self.role, hostname=self.host, physical_dev=self.dev,
                media_type=self.media, model=self.model,
                read_buckets=tuple(self.b['read'] if mine else zero),
                write_buckets=tuple(self.b['write'] if mine else zero),
                flush_buckets=tuple(self.b['flush'] if mine else zero),
                read_bytes=self.bytes['read'] if mine else 0,
                write_bytes=self.bytes['write'] if mine else 0,
                read_lat_sum_us=self.us['read'] if mine else 0,
                write_lat_sum_us=self.us['write'] if mine else 0,
                flush_lat_sum_us=self.us['flush'] if mine else 0,
                buffered_read_ops=0, buffered_read_ge_500ms=self.buf_slow if mine else 0,
                inflight=1 if mine and self.oldest else 0,
                oldest_inflight_ms=self.oldest if mine else 0,
                stall_ms_total=self.stall if mine else 0,
                io_errors=self.err if mine else 0,
                up_from=up_from.get(osd, 1)))
        return out


class Cluster:
    """Feeds synthetic windows to the detector and applies its actions."""

    def __init__(self, disks, **cfg):
        self.disks = disks
        self.det = SlowDiskDetector(DetectorConfig(**cfg))
        self.now = 1e6
        self.down, self.out, self.busy = set(), set(), set()
        self.up_from = {}
        self.aff = {o: 1.0 for d in disks for o in d.osds}
        self.guard = {}
        self.fail = False
        self.log = []
        self.slow_now = {}
        self.sample()

    def disk_osds(self):
        out = {}
        for d in self.disks:
            out.setdefault(d.key, set()).update(d.osds)
        return out

    def ctx(self):
        args = dict(
            total_osds=len(self.aff), noout=False, noout_osds=set(), has_unhealthy_pgs=False,
            osd_primary_affinities=dict(self.aff),
            projected_used_ratio_without_osd={o: 0.4 for o in self.aff},
            in_osds=set(self.aff) - self.out)
        args.update(self.guard)
        return ClusterGuardContext(**args)

    def apply(self, actions):
        for a in actions:
            self.log.append((a.action, a.osd_id, a.value))
            if not self.fail:
                if a.action == 'mark_out':
                    self.out.add(a.osd_id)
                else:
                    self.aff[a.osd_id] = a.value
            self.det.action_done(a, not self.fail)

    def sample(self, step=60.0):
        self.now += step
        self.apply(self.det.reconcile(self.ctx(), self.disk_osds(), set()))
        s = [x for d in self.disks for x in d.samples(self.down | self.out, self.up_from)]
        disks = self.det.aggregate_window(s, self.busy, self.now, self.disk_osds())
        self.evals, self.slow_now = self.det.evaluate_window(disks, self.now)
        self.apply(self.det.step_state_machine(self.evals, self.ctx(), self.now))

    def run(self, windows, load, step=60.0):
        """load(i, disk) does the IO of one window."""
        for _ in range(windows):
            for i, d in enumerate(self.disks):
                load(i, d)
            self.sample(step)

    def state(self, i):
        st = self.det.states.get(self.disks[i].key)
        return st.state if st else None

    def alerts(self):
        return [k for k, s in self.det.states.items()
                if s.state not in (STATE_HEALTHY, STATE_SUSPECT)]


def hdds(n=12, per_host=4):
    return [Disk(f'h{i // per_host}', f'sd{i}', [i]) for i in range(n)]


def reads(ms, slow=None, slow_ms=0.0, count=600):
    rnd = random.Random(1)

    def load(i, d):
        d.io('read', count, (slow_ms if i == slow else ms) * rnd.uniform(0.8, 1.25))
    return load


# -- mapping and metrics


def test_resolve_device_mapping_rules():
    meta = {
        'bluestore_bdev_devices': 'sda',
        'bluestore_bdev_type': 'hdd',
        'device_ids': 'sda=ST8000NM000A_WSD123',
    }
    for role in ('bluestore', 'db', 'slow'):
        assert resolve_device_mapping(role, meta) == (
            'sda', 'hdd', 'ST8000NM000A', 'ST8000NM000A_WSD123')

    meta.update({
        'bluefs_db_devices': 'nvme0n1',
        'bluefs_db_type': 'ssd',
        'device_ids': 'sda=ST8000NM000A_WSD1,nvme0n1=SAMSUNG_PM9A3_S64H1',
    })
    assert resolve_device_mapping('db', meta) == (
        'nvme0n1', 'nvme', 'SAMSUNG_PM9A3', 'SAMSUNG_PM9A3_S64H1')
    assert resolve_device_mapping('slow', meta)[0] == 'sda'

    # Linux reports bcache as non-rotational
    meta = {'bluestore_bdev_devices': 'bcache0', 'bluestore_bdev_type': 'ssd'}
    assert resolve_device_mapping('bluestore', meta)[:2] == ('bcache0', 'bcache')


def test_estimate_percentile():
    assert estimate_percentile_ms([0] * 10) is None
    assert estimate_percentile_ms([100] + [0] * 9) <= 1.0
    assert 200 < estimate_percentile_ms([90, 0, 0, 0, 0, 0, 0, 0, 10, 0]) < 500


# -- a slow disk is found, and only that one


def test_slow_disk_confirmed_and_cleared():
    c = Cluster(hdds())
    c.run(10, reads(12))
    assert not c.alerts()
    c.run(4, reads(12, slow=3, slow_ms=90))
    assert c.state(3) == STATE_SUSPECT
    c.run(1, reads(12, slow=3, slow_ms=90))
    assert c.alerts() == ['h0:sd3'] and c.log == []
    c.run(14, reads(12))
    assert c.state(3) == STATE_CONFIRMED
    c.run(1, reads(12))
    assert c.state(3) == STATE_HEALTHY


def test_works_right_after_a_mgr_start():
    c = Cluster(hdds())
    c.run(5, reads(12, slow=3, slow_ms=90))
    assert c.alerts() == ['h0:sd3']


def test_short_spike_is_not_an_alert():
    c = Cluster(hdds())
    for _ in range(5):
        c.run(2, reads(12, slow=3, slow_ms=300))
        c.run(8, reads(12))
    assert not c.alerts()


def test_intermittent_slowness_found_by_tail():
    c = Cluster(hdds())

    def load(i, d):
        d.io('read', 1000, 8)
        if i == 2:
            d.io('read', 30, 700)
    c.run(5, load)
    assert c.alerts() == ['h0:sd2']


def test_rare_slow_ios_are_ignored():
    c = Cluster(hdds())
    for _ in range(10):
        c.run(1, lambda i, d: d.io('read', 40, 8) or (i == 2 and d.io('read', 3, 600)))
        c.run(2, lambda i, d: d.io('read', 40, 8))
    assert not c.alerts()


def test_buffered_read_tail():
    c = Cluster(hdds())

    def load(i, d):
        reads(12)(i, d)
        d.buf_slow += 6 if i == 1 else 0
    c.run(5, load)
    assert c.alerts() == ['h0:sd1']


# -- normal situations that must not raise an alert


def test_buffered_read_tail_of_the_only_busy_disk():
    """A backfill target reads its metadata slowly while its peers are idle."""
    c = Cluster(hdds())

    def load(i, d):
        d.io('read', 2000 if i == 1 else 100, 12)
        d.buf_slow += 6 if i == 1 else 0
    c.run(10, load)
    assert not c.alerts()


def test_cluster_wide_workload_change():
    """All disks get slower at the same load: also right after, also for ever."""
    c = Cluster(hdds())
    c.run(50, reads(12))
    for _ in range(200):
        c.run(1, reads(45))
        assert not c.alerts() and not c.slow_now
    # and a slow disk is still found against the new normal
    c.run(5, reads(45, slow=5, slow_ms=250))
    assert c.alerts() == ['h1:sd5']


def test_busy_disk_is_not_slow():
    """Few small reads on a disk that streams large writes."""
    c = Cluster(hdds())

    def load(i, d):
        d.io('read', 600, 90 if i == 0 else 12)
        d.io('write', 1500 if i == 0 else 600, 60 if i == 0 else 10, MB4 if i == 0 else KB4)
    c.run(40, load)
    assert not c.alerts()


def test_light_load_is_judged_by_less_loaded_peers():
    c = Cluster(hdds())

    def load(ms):
        return lambda i, d: d.io('read', 2400 if i == 1 else 200, ms if i == 1 else 8)
    c.run(10, load(50))  # above the usual limit, but it has more load
    assert not c.alerts()
    c.run(5, load(90))
    assert c.alerts() == ['h0:sd1']


def test_light_load_with_larger_ios():
    """A hot disk that got slow: little load is left, with larger IOs than its peers."""
    c = Cluster(hdds())

    def load(ms, size=170 * 1024):
        return lambda i, d: (d.io('write', 370, ms, size) if i == 1 else d.io('write', 200, 8, 14 * 1024))
    c.run(10, load(20))
    assert not c.alerts()
    c.run(5, load(180))
    assert c.alerts() == ['h0:sd1']
    c = Cluster(hdds())
    c.run(10, load(180, MB4))  # these take long on every disk
    assert not c.alerts()


def test_queueing_of_the_only_loaded_disk_is_not_slow():
    c = Cluster(hdds())
    c.run(10, lambda i, d: d.io('read', 6600 if i == 1 else 200, 200 if i == 1 else 8))
    assert not c.alerts()
    ev = next(e for e in c.evals if e.disk_key == 'h0:sd1')
    assert ev.metrics_summary['judged_by']['read'].startswith('nothing: too few peers')


def test_hot_disk_is_judged_by_history():
    """One disk always has most of the load, and then gets slower."""
    c = Cluster(hdds())
    rnd = random.Random(2)

    def load(n, ms):
        return lambda i, d: d.io('read', n if i == 1 else 200, ms * rnd.uniform(0.8, 1.25) if i == 1 else 8)
    c.run(26 * 60, load(9000, 25))
    assert not c.alerts()
    c.run(5, load(9000, 90))
    assert c.alerts() == ['h0:sd1']


def test_scrubbing_disk_is_judged_by_the_history_of_scrubs():
    """Only the disk that scrubs has a high load; every disk scrubs now and then."""
    c = Cluster(hdds())
    rnd = random.Random(3)

    def run(windows, slow_ms=0):
        for w in range(windows):
            n = 1 if slow_ms else w // 10 % len(c.disks)
            c.busy = set(c.disks[n].osds)
            c.run(1, lambda i, d: d.io('read', 22000 if i == n else 1000,
                                       (slow_ms or 19) * rnd.uniform(0.8, 1.25) if i == n else 5, 64 * 1024))
    run(60)
    run(8, slow_ms=110)
    assert not c.alerts()  # not known yet
    c.det.states.clear()
    run(27 * 60)
    assert not c.alerts()
    assert any(k.endswith('+background') for k in c.det.history.cohorts)
    run(5, slow_ms=110)
    assert c.alerts() == ['h0:sd1']


def test_slow_scrub_with_less_load_than_any_healthy_scrub():
    """Seen on real HDDs: 25 ms at a load of 2500, with 90 ms more only half of it."""
    c = Cluster(hdds())
    everyone = {o for d in c.disks for o in d.osds}
    c.busy = everyone
    c.run(26 * 60, lambda i, d: d.io('read', 150000, 25, 64 * 1024))
    assert not c.alerts()
    c.busy = set(c.disks[2].osds)
    c.run(20, lambda i, d: d.io('read', 45000 if i == 2 else 600, 38 if i == 2 else 5, 64 * 1024))
    assert not c.alerts()
    c.run(5, lambda i, d: d.io('read', 45000 if i == 2 else 600, 114 if i == 2 else 5, 64 * 1024))
    assert c.alerts() == ['h0:sd2']


def test_slow_disk_among_scrubbing_disks():
    c = Cluster(hdds())
    c.busy = {o for d in c.disks for o in d.osds}
    c.run(20, lambda i, d: d.io('read', 9000, 41 if i == 2 else 25, 64 * 1024))
    assert not c.alerts()
    c.run(5, lambda i, d: d.io('read', 9000, 114 if i == 2 else 25, 64 * 1024))
    assert c.alerts() == ['h0:sd2']


def test_less_loaded_but_slower_disk_is_slow():
    c = Cluster(hdds())

    def load(i, d):
        d.io('read', 200 if i == 0 else 900, 100 if i == 0 else 12)
    c.run(5, load)
    assert c.alerts() == ['h0:sd0']


def test_different_io_size_is_not_compared():
    c = Cluster(hdds())
    c.run(20, lambda i, d: d.io('read', 100, 60 if i == 0 else 8, MB4 if i == 0 else KB4))
    assert not c.alerts()


def test_disks_with_another_use_are_not_peers():
    """HDDs that also hold RocksDB are slower than those with a DB on flash."""
    disks = hdds(12)
    for d in disks[6:]:
        d.role = 'slow'
    c = Cluster(disks)
    c.run(20, lambda i, d: d.io('write', 600, 80 if i < 6 else 9))
    assert not c.alerts() and not c.det.slow_hosts


def test_background_work_relaxes_but_does_not_hide():
    c = Cluster(hdds())
    c.busy = {0}
    c.run(20, reads(12, slow=0, slow_ms=50))
    assert not c.alerts()
    c.run(5, reads(12, slow=0, slow_ms=200))
    assert c.alerts() == ['h0:sd0']


def test_low_absolute_latency_is_never_slow():
    disks = [Disk(f'h{i}', 'nvme0n1', [i], 'nvme', 'PM9A3') for i in range(6)]
    c = Cluster(disks)
    c.run(20, lambda i, d: d.io('write', 9000, 1.2 if i == 0 else 0.05))
    assert not c.alerts()


def test_volatile_write_cache_settings_may_differ():
    """Seen on real HDDs: the same commit cost, paid in the write or in the flush."""
    c = Cluster(hdds())

    def load(i, d):
        if i % 4 == 0:
            d.io('write', 1200, 0.7)
            d.io('flush', 1100, 25, 0)
        else:
            d.io('write', 1200, 9)
            d.io('flush', 1100, 0.5, 0)
    c.run(20, load)
    assert not c.alerts() and not c.slow_now

    def slow(i, d):
        load(i, d)
        if i == 4:
            d.io('flush', 200, 600, 0)
    c.run(5, slow)
    assert c.alerts() == ['h1:sd4']


# -- few peers: history, then an absolute limit


def few(n=2):
    return [Disk(f'h{i}', 'nvme9n1', [i], 'nvme', 'DBDISK', 'db') for i in range(n)]


def test_history_needs_a_day_and_then_works():
    c = Cluster(few())
    c.run(23 * 60, reads(3))
    c.run(20, reads(3, slow=0, slow_ms=15))
    assert not c.alerts()
    c.run(120, reads(3))
    c.run(5, reads(3, slow=0, slow_ms=15))
    assert c.alerts() == ['h0:nvme9n1']


def test_history_learns_a_new_workload():
    c = Cluster(few())
    c.run(26 * 60, reads(3))
    c.run(300, reads(9))
    assert not c.alerts()


def test_absolute_limit_without_peers():
    c = Cluster(few(1))
    c.run(5, reads(20))
    assert not c.alerts()
    c.run(5, reads(60))
    assert c.alerts() == ['h0:nvme9n1']


def test_history_size_does_not_grow_with_time():
    h = LatencyHistory()
    for i in range(20000):
        h.record('c', 'read', 100, KB4, 10 + i % 7, i * 60.0, f'sd{i % 50}')
    assert len(h.cohorts['c']) == 1 and len(h.cohorts['c']['read|6|0']['h']) < 8
    ub = h.upper_bound('c', 'read', 100, KB4, 20000 * 60.0, 24)
    assert 16 <= ub <= 20
    assert all(len(v) <= h.MIN_DISKS for v in h.cohorts['c']['read|6|0']['d'].values())


def test_slow_disks_do_not_become_normal():
    """Two disks were slow before there was enough history to judge them."""
    h = LatencyHistory()

    def limit():
        return h.upper_bound('c', 'read', 100, KB4, 5000 * 60.0, 24)
    for i in range(1000):
        h.record('c', 'read', 100, KB4, 100, i * 60.0, f'slow{i % 2}')
    for i in range(1000, 1150):
        h.record('c', 'read', 100, KB4, 10, i * 60.0, f'sd{i % 4}')
    assert limit() is None  # what is known is mostly from the slow disks
    for i in range(1150, 1400):
        h.record('c', 'read', 100, KB4, 10, i * 60.0, f'sd{i % 4}')
    assert 10 <= limit() <= 12.5
    for i in range(1400, 1700):  # a third disk: this is what the load does
        h.record('c', 'read', 100, KB4, 100, i * 60.0, 'sd0')
    assert 100 <= limit() <= 125


# -- stalls


def test_stall_without_any_completed_io():
    c = Cluster(hdds())
    c.run(5, reads(12))

    def load(i, d):
        if i == 0:
            d.oldest += 60000
            d.stall += 60000
        else:
            d.io('read', 600, 12)
    c.run(1, load)
    assert not c.alerts()
    c.run(1, load)
    assert c.alerts() == ['h0:sd0']


def test_hung_disk_whose_osd_went_down():
    c = Cluster(hdds())
    c.run(5, reads(12))
    c.disks[0].oldest = 18000  # last report before the OSD was marked down

    def load(i, d):
        if i:
            d.io('read', 600, 12)
    c.run(2, load)
    assert c.alerts() == ['h0:sd0']
    c.run(30, load)
    assert c.alerts() == ['h0:sd0']
    c.disks[0].zero()
    c.up_from[0] = 2
    c.run(16, reads(12))
    assert not c.alerts()


def test_stall_streak_needs_consecutive_windows():
    c = Cluster(hdds())
    for _ in range(4):
        c.disks[0].stall += 10000
        c.run(1, lambda i, d: None)
        c.run(1, lambda i, d: None)
    assert not c.alerts()


def test_stalls_on_all_peers_are_load():
    c = Cluster(hdds())

    def load(i, d):
        d.stall += 20000
        d.io('write', 600, 200, MB4)
    c.run(20, load)
    assert not c.alerts()


def test_bcache_ignores_flash_stall_counter():
    disks = [Disk(f'h{i}', 'bcache0', [i], 'bcache', '') for i in range(6)]
    c = Cluster(disks)

    def load(i, d):
        d.io('read', 600, 12)
        d.stall += 30000 if i == 0 else 0
    c.run(20, load)
    assert not c.alerts()


# -- hosts


def test_slow_host_needs_several_windows():
    c = Cluster(hdds(), mode='deprioritize')

    def load(i, d):
        d.io('read', 600, 100 if i < 3 else 12)
    c.run(1, load)
    assert c.slow_now and not c.det.slow_hosts
    c.run(4, load)
    assert list(c.det.slow_hosts) == ['h0 hdd'] and not c.alerts() and not c.log
    c.run(8, reads(12))
    assert not c.det.slow_hosts


# -- shared disks


def test_shared_disk_with_one_osd_up_is_still_shared():
    disks = [Disk(f'h{i}', 'nvme0n1', [i * 3, i * 3 + 1, i * 3 + 2], 'nvme', 'PM9A3')
             for i in range(6)]
    c = Cluster(disks, mode='evict', evict_after_windows=1, bad_disk_auto_evict=True)
    c.down = {0, 1}
    c.run(10, reads(0.5, slow=0, slow_ms=40))
    assert c.state(0) == STATE_CONFIRMED and c.det.states['h0:nvme0n1'].osd_ids == [0, 1, 2]
    disks[0].err = 5
    c.run(3, reads(0.5, slow=0, slow_ms=40))
    assert c.state(0) == STATE_BAD_DISK and c.log == []


# -- windows


def test_rate_uses_the_real_interval():
    c = Cluster(hdds())
    c.run(1, reads(12, count=600), step=60)
    a = c.det.states['h0:sd0'].last_summary['load']
    c.run(1, reads(12, count=1200), step=120)
    b = c.det.states['h0:sd0'].last_summary['load']
    assert abs(a - b) < 0.5


def test_window_after_a_pause_is_dropped():
    c = Cluster(hdds())
    c.run(1, reads(12, slow=0, slow_ms=500), step=3600)
    assert c.evals == []


def test_restarted_osd_starts_a_new_window():
    c = Cluster(hdds())
    c.run(3, reads(12))
    c.disks[0].zero()
    c.disks[0].io('read', 50000, 400)  # already more than before the restart
    c.up_from[0] = 2
    c.sample()
    assert 'h0:sd0' not in [e.disk_key for e in c.evals]


# -- bad disks


def test_io_errors_warn_only_and_expire():
    c = Cluster(hdds(), mode='deprioritize')
    c.disks[0].err = 3
    c.run(1, reads(12))
    assert c.state(0) == STATE_BAD_DISK and c.log == []
    c.run(23 * 60, reads(12))
    assert c.state(0) == STATE_BAD_DISK
    c.run(61, reads(12))
    assert c.state(0) == STATE_HEALTHY


def test_bad_disk_evict_is_opt_in():
    c = Cluster(hdds(), mode='evict', bad_disk_auto_evict=True)
    c.disks[0].err = 3
    c.run(1, reads(12))
    assert c.log == [('mark_out', 0, None)] and c.state(0) == STATE_EVICTED


# -- deprioritize


def mitigated(**cfg):
    c = Cluster(hdds(), **dict(dict(mode='deprioritize', recover_windows=3), **cfg))
    c.aff[0] = 0.8
    c.run(5, reads(12, slow=0, slow_ms=90))
    assert c.state(0) == STATE_MITIGATED and c.aff[0] == 0.0
    return c


def test_gradual_recovery_restores_the_original_affinity():
    c = mitigated()
    c.run(20, reads(12))
    assert [v for _, _, v in c.log] == [0.0, 0.2, 0.4, 0.8]
    assert c.state(0) == STATE_HEALTHY and not c.det.states['h0:sd0'].orig_affinities


def test_relapse_during_recovery():
    c = mitigated()
    c.run(4, reads(12))
    assert c.aff[0] == 0.2
    c.run(6, reads(12, slow=0, slow_ms=90))
    assert c.aff[0] == 0.0 and c.det.states['h0:sd0'].relapse_count == 1


def test_mode_warn_undoes_and_changes_nothing_more():
    c = mitigated()
    c.det.cfg.mode = 'warn'
    c.run(1, reads(12, slow=0, slow_ms=90))
    assert c.aff[0] == 0.8 and c.state(0) == STATE_CONFIRMED
    del c.log[:]
    c.run(30, reads(12, slow=0, slow_ms=90))
    assert c.log == []


def test_failed_command_is_retried():
    c = Cluster(hdds(), mode='deprioritize', recover_windows=3)
    c.fail = True
    c.run(6, reads(12, slow=0, slow_ms=90))
    assert c.state(0) == STATE_CONFIRMED and c.aff[0] == 1.0
    c.fail = False
    c.run(1, reads(12, slow=0, slow_ms=90))
    assert c.state(0) == STATE_MITIGATED and c.aff[0] == 0.0
    c.run(8, reads(12))
    c.fail = True
    c.run(5, reads(12))
    assert c.state(0) == STATE_HEALTHY and c.aff[0] != 1.0
    c.fail = False
    c.run(1, reads(12))
    assert c.aff[0] == 1.0


def test_affinity_changed_by_admin_is_kept():
    c = mitigated()
    c.aff[0] = 0.5
    c.run(20, reads(12))
    assert c.aff[0] == 0.5 and c.state(0) == STATE_HEALTHY


def test_state_survives_failover():
    c = mitigated()
    from slowdisk.detector import DiskStateRecord
    stored = {k: s.to_store() for k, s in c.det.states.items() if s.worth_storing()}
    assert list(stored) == ['h0:sd0']
    det = SlowDiskDetector(c.det.cfg)
    det.states = {k: DiskStateRecord.from_dict(v) for k, v in stored.items()}
    c.det = det
    c.run(25, reads(12))
    assert c.aff[0] == 0.8 and c.state(0) == STATE_HEALTHY


def test_mitigation_limit():
    c = Cluster(hdds(40), mode='deprioritize')
    c.run(6, lambda i, d: d.io('read', 600, 100 if i % 13 == 0 else 12))
    assert len(c.alerts()) == 4
    assert sum(1 for a in c.aff.values() if a == 0.0) == 2


# -- evict


def test_evict_guardrails():
    for guard in (dict(noout=True), dict(noout_osds={0}), dict(has_unhealthy_pgs=True),
                  dict(projected_used_ratio_without_osd={0: 0.9})):
        c = mitigated(mode='evict', evict_after_windows=2)
        c.guard = guard
        c.run(10, reads(12, slow=0, slow_ms=90))
        assert c.state(0) == STATE_MITIGATED and not c.out
        c.guard = {}
        c.run(1, reads(12, slow=0, slow_ms=90))
        assert c.out == {0} and c.state(0) == STATE_EVICTED


def test_evicted_record_ends():
    # taken back in by an admin
    c = mitigated(mode='evict', evict_after_windows=1)
    c.run(1, reads(12, slow=0, slow_ms=90))
    assert c.out == {0}
    c.out = set()
    c.run(1, reads(12))
    assert c.state(0) == STATE_HEALTHY and c.aff[0] == 0.8
    # disk replaced
    c = mitigated(mode='evict', evict_after_windows=1)
    c.run(1, reads(12, slow=0, slow_ms=90))
    c.disks[0] = Disk('h0', 'new', [0])
    c.out = set()
    c.run(1, reads(12))
    assert 'h0:sd0' not in c.det.states
    # the slot is free again
    c.run(10, reads(12, slow=5, slow_ms=90))
    assert c.out == {5}


def test_disk_without_metadata_is_not_forgotten():
    c = mitigated()
    known = c.disk_osds()
    del known['h0:sd0']
    c.det.reconcile(c.ctx(), known, {0})
    assert 'h0:sd0' in c.det.states and known['h0:sd0'] == {0}
