Slow Disk Module
================

.. meta::
   :description: The Manager slowdisk module, which finds drives that still work but are much slower than comparable drives, raises health alerts for them and can optionally move load away from them.
   :ceph-page-type: reference

.. mgr_module:: slowdisk

A drive can keep working and pass its SMART checks while it is many times slower
than it should be. One such drive slows down every placement group it is part of.
The ``slowdisk`` module finds these drives and raises a health alert. By default
it does nothing else.

How a slow drive is found
-------------------------

Each OSD counts the latency of every IO it sends to its devices. Once per
:confval:`mgr/slowdisk/poll_interval` the module compares each physical drive with its
peers. Peers are drives of the same model and the same use (for example, HDDs
whose RocksDB is on flash) that carry at least half as much load. Reads are
compared with reads. Writes are compared together with the flushes that follow
them, because a volatile write cache moves time from one to the other.

A drive is anomalous in a window if one of the following is true:

* Its average latency is above :confval:`mgr/slowdisk/latency_ratio` times the median of
  its peers, clearly outside their spread, and above a minimum that depends on
  the type of drive (:confval:`mgr/slowdisk/floor_ms_hdd` and similar).
* The share of its IOs that take 500 ms or longer is far above that of its peers.
* An IO is stuck, even if no IO completes at all.

A drive that is anomalous in :confval:`mgr/slowdisk/confirm_hits` of the last
:confval:`mgr/slowdisk/confirm_window` windows is reported. A drive with stuck IO is
reported after :confval:`mgr/slowdisk/stall_confirm_windows` windows.

Under a light load, IOs hardly queue in a healthy drive. If a drive with a light
load has too few such peers, it is therefore compared with all drives of its kind,
whatever their load and the size of their IOs, with twice the usual limits.

If a drive still has fewer than four peers, for example because it is much busier
than all others, the module uses the latency that drives of this kind had before
under the same load. Scrub and backfill have a history of their own. A latency
counts as normal only if at least three drives reached it, so one or two slow drives
do not spoil the history. If fewer than three drives ever had such a load, each is
compared with what these drives did before, so a drive that was slow from the start is
not found. The history needs
:confval:`mgr/slowdisk/history_min_hours` hours of data. Until then the
average latency of such a drive is not judged, but stuck IOs are still reported.

If the cluster has fewer than four drives of a kind, there is nothing to compare
with. Only very high latencies are reported for these drives until there is enough
history.

A change in the workload that makes all drives slower does not raise an alert.
``ceph slowdisk ls --all-disks`` shows in ``judged_by``
what each drive was compared with in the last window.

Enabling
--------

.. prompt:: bash #

   ceph mgr module enable slowdisk
   ceph config set mgr mgr/slowdisk/enabled true

Commands
--------

Show the drives that are not healthy, or all drives:

.. prompt:: bash #

   ceph slowdisk ls
   ceph slowdisk ls --all-disks

Show the reference values and the result of the last window:

.. prompt:: bash #

   ceph slowdisk status

Evaluate now instead of at the end of the window:

.. prompt:: bash #

   ceph slowdisk check

Forget what is known about the drives of an OSD, and undo what the module
changed for it:

.. prompt:: bash #

   ceph slowdisk clear <osd-id>

Health alerts
-------------

The module raises :ref:`OSD_SLOW_DISK <health-check-osd-slow-disk>`,
:ref:`OSD_SLOW_HOST <health-check-osd-slow-host>` and
:ref:`OSD_BAD_DISK <health-check-osd-bad-disk>`.

An IO error can crash the OSD before it reports the error to the Manager. The module
finds such errors in the crash reports, so ``ceph-crash`` must run on every OSD host
(see :doc:`/mgr/crash`).

Automatic actions
-----------------

:confval:`mgr/slowdisk/mode` selects what happens to a confirmed slow drive:

``warn``
   Raise the alert only. This is the default.

``deprioritize``
   Also set the primary affinity of its OSD to 0, so that clients read from other
   OSDs. When the drive is fast again, the original value is restored in steps.
   At most :confval:`mgr/slowdisk/max_mitigated_ratio` of all OSDs are affected.

``evict``
   Also mark the OSD ``out`` if the drive stays slow for
   :confval:`mgr/slowdisk/evict_after_windows` more windows. This happens only if all
   placement groups are ``active+clean``, no ``noout`` flag is set, and enough
   space remains (:confval:`mgr/slowdisk/max_used_ratio_after_evict`). At most
   :confval:`mgr/slowdisk/max_evict_osds` OSDs are marked ``out`` at a time.

A drive that is used by more than one OSD is never acted upon. If you set the
mode back to ``warn`` or disable the module, the original primary affinity is
restored. An OSD that was marked ``out`` stays ``out`` until you mark it ``in``.

Configuring
-----------

.. confval:: enabled
.. confval:: mode
.. confval:: poll_interval
.. confval:: min_samples
.. confval:: min_slow_ios
.. confval:: latency_ratio
.. confval:: mad_multiplier
.. confval:: floor_ms_nvme
.. confval:: floor_ms_ssd
.. confval:: floor_ms_hdd
.. confval:: floor_ms_bcache
.. confval:: history_min_hours
.. confval:: confirm_hits
.. confval:: confirm_window
.. confval:: stall_confirm_windows
.. confval:: recover_windows
.. confval:: evict_after_windows
.. confval:: max_mitigated_ratio
.. confval:: max_evict_osds
.. confval:: max_used_ratio_after_evict
.. confval:: bad_disk_io_error_threshold
.. confval:: bad_disk_clear_hours
.. confval:: bad_disk_auto_evict

.. mgr_module:: None
