"""Tests of the slowdisk module against a small fake cluster."""

import errno
import json
from datetime import datetime, timezone
from typing import Any, Dict
from unittest import mock

import pytest

from slowdisk import module as sd
from slowdisk.detector import BUCKET_SUFFIXES, STATE_CONFIRMED, STATE_EVICTED, STATE_MITIGATED
from slowdisk.module import MAX_STORE_VALUE, Module

N = 12


class FakeCluster:
    """12 HDD OSDs in 3 hosts; IO of one window is added by tick()."""

    def __init__(self) -> None:
        self.now = 1e6
        self.options: Dict[str, Any] = {'enabled': True}
        self.osds = [{'osd': i, 'up': 1, 'in': 1, 'primary_affinity': 1.0, 'up_from': 5,
                      'state': ['exists', 'up']} for i in range(N)]
        self.osd_map: Dict[str, Any] = {'osds': self.osds, 'flags_set': [],
                                        'crush_node_flags': {}, 'device_class_flags': {}}
        self.pgs = [{'state': 'active+clean', 'acting': [0, 4, 8], 'up': [0, 4, 8]}]
        self.meta = {i: {'hostname': f'h{i // 4}', 'bluestore_bdev_devices': f'sd{i}',
                         'bluestore_bdev_type': 'hdd',
                         'device_ids': f'sd{i}=ST8000_S{i}'} for i in range(N)}
        self.counters: Dict[int, Dict[str, int]] = {i: {} for i in range(N)}
        self.health: Dict[str, Any] = {}
        self.fail = 0
        self.crashes: Any = []

    def add_reads(self, osd: int, ms: float, count: int = 600) -> None:
        c = self.counters[osd]
        bucket = 'lt_20ms' if ms < 20 else 'lt_200ms'
        for k, v in ((f'read_lat_{bucket}', count), ('read_lat_sum_us', int(ms * count * 1000)),
                     ('read_bytes', count * 4096)):
            c[k] = c.get(k, 0) + v

    def make(self) -> Module:
        m = Module('slowdisk', '', '')
        self.attach(m)
        return m

    def attach(self, m: Module) -> None:
        defaults = {o['name']: o['default'] for o in Module.MODULE_OPTIONS}
        data = {
            'osd_map': lambda: self.osd_map,
            'pg_stats': lambda: {'pg_stats': self.pgs},
            'osd_stats': lambda: {'osd_stats': [
                {'osd': i, 'kb': 100, 'kb_used': 40} for i in range(N)]},
            'osd_map_crush': lambda: {'devices': [
                {'id': i, 'class': 'hdd'} for i in range(N)]},
        }

        def counter(osd: str, path: str) -> Any:
            role, name = path[len('blk-kernel-device-'):].split('.')
            if role != 'bluestore' or int(osd) not in self.counters:
                return None
            return self.counters[int(osd)].get(name, 0)

        def command(cmd: Dict[str, Any], *_: Any) -> Any:
            if self.fail:
                return self.fail, '', 'failed'
            if cmd['prefix'] == 'osd primary-affinity':
                self.osds[cmd['id']]['primary_affinity'] = cmd['weight']
            elif cmd['prefix'] == 'osd out':
                self.osds[int(cmd['ids'][0])]['in'] = 0
            else:
                raise AssertionError(cmd)
            return 0, '', ''

        m.get_module_option = lambda k, d=None: self.options.get(k, defaults[k])  # type: ignore
        m.get = lambda k: data[k]()  # type: ignore
        m.get_metadata = lambda t, i, d=None: self.meta.get(int(i))  # type: ignore
        m._get_latest_u64 = counter  # type: ignore
        m.mon_command = command  # type: ignore
        m.set_health_checks = lambda c: setattr(self, 'health', c)  # type: ignore

        def remote(module: str, method: str, *args: Any) -> Any:
            assert (module, method, args) == ('crash', 'do_ls_all', ('json',))
            if self.crashes is None:
                raise ImportError('no crash module')
            return 0, json.dumps(self.crashes), ''
        m.remote = remote  # type: ignore

    def crash(self, osd: int, age: float = 0, **kw: Any) -> None:
        ts = datetime.fromtimestamp(self.now - age, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')
        self.crashes.append(dict({
            'crash_id': f'{ts}_{len(self.crashes)}', 'timestamp': ts, 'entity_name': f'osd.{osd}',
            'io_error': True, 'io_error_code': -5,
            'io_error_path': f'/var/lib/ceph/osd/ceph-{osd}/block'}, **kw))

    def tick(self, m: Module, windows: int = 1, slow: int = -1) -> None:
        for _ in range(windows):
            for i in range(N):
                self.add_reads(i, 100 if i == slow else 10)
            self.now += 60
            m._run_once()


@pytest.fixture
def c():
    cluster = FakeCluster()
    with mock.patch.object(sd.time, 'time', lambda: cluster.now):
        yield cluster


def reload(c: FakeCluster, old: Module) -> Module:
    """A mgr failover: only the store survives."""
    m = Module('slowdisk', '', '')
    m._store = old._store
    m._load_persisted_state()
    c.attach(m)
    return m


def test_all_options_build_a_config(c):
    cfg = c.make()._build_config()
    assert cfg.poll_interval == 60 and cfg.mode == 'warn' and not cfg.bad_disk_auto_evict
    assert cfg.floor_ms['hdd'] == 30.0


def test_option_defaults_match_the_detector(c):
    from slowdisk.detector import DetectorConfig
    assert c.make()._build_config() == DetectorConfig()


def test_slow_disk_health_warning(c):
    m = c.make()
    c.tick(m, 3)
    assert c.health == {}
    c.tick(m, 5, slow=3)
    assert list(c.health) == ['OSD_SLOW_DISK']
    assert c.health['OSD_SLOW_DISK']['count'] == 1
    assert 'osd.3' in c.health['OSD_SLOW_DISK']['detail'][0]
    assert all(o['primary_affinity'] == 1.0 for o in c.osds)
    c.tick(m, 15)
    assert c.health == {}


def test_failover_keeps_state_and_original_affinity(c):
    c.options['mode'] = 'deprioritize'
    c.osds[3]['primary_affinity'] = 0.5
    m = c.make()
    c.tick(m, 6, slow=3)
    assert c.osds[3]['primary_affinity'] == 0.0
    m = reload(c, m)
    st = m._detector.states['h0:ST8000_S3']
    assert st.state == STATE_MITIGATED and st.orig_affinities == {'3': 0.5}
    c.options['mode'] = 'warn'
    c.tick(m, 1, slow=3)
    assert c.osds[3]['primary_affinity'] == 0.5 and st.state == STATE_CONFIRMED


def test_original_affinity_is_stored_before_the_command(c):
    c.options['mode'] = 'deprioritize'
    m = c.make()
    seen = []
    run = m.mon_command
    m.mon_command = lambda cmd: (
        seen.append(json.loads(m.get_store('disk/h0:ST8000_S3'))['orig_affinities']), run(cmd))[1]
    c.tick(m, 6, slow=3)
    assert seen == [{'3': 1.0}]


def test_only_changed_records_are_written_and_old_ones_removed(c):
    m = c.make()
    c.tick(m, 3)
    assert m.get_store_prefix('disk/') == {}
    c.tick(m, 6, slow=3)
    assert list(m.get_store_prefix('disk/')) == ['disk/h0:ST8000_S3']
    c.tick(m, 25)
    assert m.get_store_prefix('disk/') == {}


def test_broken_store_is_ignored(c):
    m = c.make()
    m.set_store('disk/a', '{not json')
    m.set_store('disk/b', '{}')
    m.set_store('disk/c', '[1]')
    m.set_store('history/d', '')
    assert reload(c, m)._detector.states == {}


def test_history_is_stored_and_fits(c):
    m = c.make()
    c.tick(m, 62)
    stored = m.get_store_prefix('history/')
    assert 'history/model:ST8000/bluestore' in stored
    assert reload(c, m)._detector.history.cohorts.keys() == m._detector.history.cohorts.keys()
    entry = {'first': 0, 'last': 0, 'h': {str(k): 1.0 for k in range(40)},
             'd': {str(k): [1, 2, 3] for k in range(40)}}
    big = {f'read|{i}|0': entry for i in range(500)}
    m._detector.history.cohorts['big'] = big
    c.now += 3600
    m._save_history(c.now)
    raw = m.get_store('history/big')
    assert len(raw) <= MAX_STORE_VALUE and len(json.loads(raw)) > 10


@pytest.mark.parametrize('state,healthy', [
    ('active+clean', True),
    ('active+clean+scrubbing+deep', True),
    ('active+clean+snaptrim', True),
    ('active+undersized+degraded', False),
    ('down', False),
    ('incomplete', False),
    ('unknown', False),
    ('active+clean+inconsistent', False),
    ('active+recovery_unfound+degraded', False),
    ('active+remapped+backfill_toofull', False),
    ('peering', False),
])
def test_pg_states(c, state, healthy):
    m = c.make()
    c.pgs.append({'state': state, 'acting': [1], 'up': [1]})
    assert m._collect_bg_and_guard(c.osd_map)[1].has_unhealthy_pgs is not healthy


def test_no_pg_stats_is_not_healthy(c):
    c.pgs = []
    assert c.make()._collect_bg_and_guard(c.osd_map)[1].has_unhealthy_pgs


def test_background_work_includes_backfill_targets(c):
    c.pgs = [
        {'state': 'active+remapped+backfilling', 'acting': [0, 4, 2147483647], 'up': [0, 4, 9]},
        {'state': 'active+remapped+backfill_wait', 'acting': [1], 'up': [2]},
        {'state': 'active+clean+scrubbing', 'acting': [3], 'up': [3]},
    ]
    assert c.make()._collect_bg_and_guard(c.osd_map)[0] == {0, 4, 9}


@pytest.mark.parametrize('where', ['flags', 'osd', 'node', 'class'])
def test_noout_blocks_evict(c, where):
    c.options.update(mode='evict', evict_after_windows=1)
    if where == 'flags':
        c.osd_map['flags_set'] = ['noout']
    elif where == 'osd':
        c.osds[3]['state'].append('noout')
    elif where == 'node':
        c.osd_map['crush_node_flags'] = {'h0': ['noout']}
    else:
        c.osd_map['device_class_flags'] = {'hdd': ['noout']}
    m = c.make()
    c.tick(m, 12, slow=3)
    assert c.osds[3]['in']
    c.osd_map.update(flags_set=[], crush_node_flags={}, device_class_flags={})
    c.osds[3]['state'] = ['exists', 'up']
    c.tick(m, 1, slow=3)
    assert not c.osds[3]['in']
    assert m._detector.states['h0:ST8000_S3'].state == STATE_EVICTED
    c.tick(m, 3)
    assert 'state=EVICTED' in c.health['OSD_SLOW_DISK']['detail'][0]


def test_projected_usage_is_per_device_class(c):
    m = c.make()
    stats = [{'osd': 0, 'kb': 100, 'kb_used': 60}, {'osd': 1, 'kb': 100, 'kb_used': 60},
             {'osd': 2, 'kb': 9000, 'kb_used': 0}]
    devices = [{'id': 0, 'class': 'ssd'}, {'id': 1, 'class': 'ssd'}, {'id': 2, 'class': 'hdd'}]
    m.get = lambda k: {'osd_stats': {'osd_stats': stats}, 'osd_map_crush': {'devices': devices}}[k]
    usage = m._projected_usage()
    assert usage[0] == pytest.approx(1.2) and usage[2] == 1.0


def test_disable_restores_and_clears(c):
    c.options['mode'] = 'deprioritize'
    m = c.make()
    c.tick(m, 6, slow=3)
    assert c.osds[3]['primary_affinity'] == 0.0
    c.fail = -errno.EAGAIN
    m._stand_down()
    assert c.health == {} and c.osds[3]['primary_affinity'] == 0.0
    c.fail = 0
    m._stand_down()
    assert c.osds[3]['primary_affinity'] == 1.0


def test_down_osd_is_sampled_but_out_osd_is_not(c):
    m = c.make()
    c.osds[0]['up'] = 0
    c.osds[1]['in'] = 0
    ids = {s.osd_id for s in m._collect_samples(c.osd_map)}
    assert 0 in ids and 1 not in ids


def test_shared_disk_counts_osds_that_are_down_or_unknown(c):
    c.options.update(mode='deprioritize')
    for i in (0, 1):
        c.meta[i].update(bluestore_bdev_devices='sdx', device_ids='sdx=ST8000_X')
    c.osds[1]['up'] = 0
    m = c.make()
    c.tick(m, 2)
    del c.meta[1]  # its metadata is gone for a while
    c.tick(m, 8, slow=0)
    st = m._detector.states['h0:ST8000_X']
    assert st.state == STATE_CONFIRMED and st.osd_ids == [0, 1]
    assert c.osds[0]['primary_affinity'] == 1.0


def test_check_command(c):
    m = c.make()
    c.tick(m, 2)
    before = dict(m._detector._prev_samples)
    c.now += 10
    r = m.cmd_check()
    assert r.retval == 0 and json.loads(r.stdout)['physical_disks'] == N
    assert m._detector._prev_samples == before  # the window was not cut short
    c.now += 25
    assert m.cmd_check().retval == 0
    assert m._last_run == c.now
    c.options['enabled'] = False
    assert m.cmd_check().retval == -errno.EINVAL


def test_status_ls_and_clear_commands(c):
    c.options['mode'] = 'deprioritize'
    m = c.make()
    c.tick(m, 6, slow=3)
    assert json.loads(m.cmd_status().stdout)['flagged_disks'] == 1
    assert [d['osd_ids'] for d in json.loads(m.cmd_ls().stdout)] == [[3]]
    assert len(json.loads(m.cmd_ls(all_disks=True).stdout)) == N
    assert m.cmd_clear(99).retval == -errno.ENOENT
    assert m.cmd_clear(3).retval == 0
    assert json.loads(m.cmd_ls().stdout) == [] and c.osds[3]['primary_affinity'] == 1.0
    assert c.health == {}


def test_config_change_does_not_cut_a_window_short(c):
    m = c.make()
    runs, waits = [], []
    m._run_once = lambda: (runs.append(c.now), setattr(m, '_last_run', c.now))

    def wait(t):
        waits.append(t)
        c.now += 20 if len(waits) == 1 else t  # woken early by a config change once
        m._running = len(waits) < 3
    m._event.wait = wait
    m.serve()
    assert [r - runs[0] for r in runs] == [0, 60]
    assert waits == [60, 40, 60]


def test_bucket_names_match_the_osd():
    import os
    src = os.path.join(os.path.dirname(__file__), '../../../../blk/kernel/KernelDevice.cc')
    if not os.path.exists(src):
        pytest.skip('no source tree')
    text = open(src).read()
    for op in ('read', 'write', 'flush'):
        for s in BUCKET_SUFFIXES:
            assert f'"{op}_lat_{s}"' in text


def bad(c):
    return c.health.get('OSD_BAD_DISK', {}).get('detail', [])


def test_io_error_crash_is_a_bad_disk(c):
    m = c.make()
    c.tick(m, 2)
    c.crash(3, age=500)
    c.osds[3]['up'] = 0
    c.tick(m)
    assert len(bad(c)) == 1 and 'osd.3' in bad(c)[0] and 'osd_crashes_on_io_error=1' in bad(c)[0]
    m = reload(c, m)
    c.tick(m, 3)
    assert 'osd_crashes_on_io_error=1' in bad(c)[0]  # counted once, also after a failover
    c.now += 86400
    c.tick(m, 2)
    assert c.health == {}


def test_io_error_crash_without_any_report(c):
    """The OSD died before the mgr saw its counters, and is out."""
    c.crash(3)
    c.osds[3].update(up=0)
    c.osds[3]['in'] = 0
    del c.counters[3]
    c.add_reads = lambda i, ms, f=c.add_reads: f(i, ms) if i != 3 else None
    m = c.make()
    c.tick(m, 2)
    assert 'osd.3' in bad(c)[0]
    c.now += 86400
    c.tick(m, 2)
    assert c.health == {}


def test_cleared_or_replaced_disk_is_not_blamed_again(c):
    m = c.make()
    c.crash(3)
    c.tick(m, 2)
    assert bad(c)
    assert m.cmd_clear(3).retval == 0
    c.meta[3]['device_ids'] = 'sd3=ST8000_NEW'
    c.tick(m, 2)
    m = reload(c, m)
    c.tick(m, 2)
    assert c.health == {}
    c.crash(3)
    c.tick(m)
    assert 'NEW' in bad(c)[0]


def test_other_crashes_are_ignored(c):
    m = c.make()
    c.crash(1, io_error=False)
    c.crash(2, age=90000)
    c.crash(3, io_error_code=-errno.ENOMEM)
    c.crash(4, entity_name='mon.a')
    c.crash(5, timestamp='nonsense')
    c.tick(m, 2)
    assert c.health == {}
    c.crashes = None  # no crash module: the rest goes on
    c.tick(m, 5, slow=3)
    assert list(c.health) == ['OSD_SLOW_DISK']


def test_io_error_crash_of_a_db_device(c):
    for i in range(4):
        c.meta[i].update(bluefs_dedicated_db='1', bluefs_db_devices='nvme0n1', bluefs_db_type='ssd',
                         device_ids=f'nvme0n1=FAST_S,sd{i}=ST8000_S{i}')
    m = c.make()
    c.crash(2, io_error_path='/var/lib/ceph/osd/ceph-2/block.db')
    c.tick(m)
    assert len(bad(c)) == 1 and 'FAST_S' in bad(c)[0] and 'osd.0,osd.1,osd.2,osd.3' in bad(c)[0]
