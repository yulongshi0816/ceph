// -*- mode:C++; tab-width:8; c-basic-offset:2; indent-tabs-mode:nil -*-
// vim: ts=8 sw=2 sts=2 expandtab

/*
 * Ceph - scalable distributed file system
 *
 * Copyright (C) 2014 Red Hat
 *
 * This is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License version 2.1, as published by the Free Software
 * Foundation.  See file COPYING.
 *
 */

#ifndef CEPH_BLK_KERNELDEVICE_H
#define CEPH_BLK_KERNELDEVICE_H

#include <atomic>

#include "include/types.h"
#include "include/interval_set.h"
#include "common/config_obs.h"
#include "common/Thread.h"
#include "include/utime.h"

#include "aio/aio.h"
#include "InflightTracker.h"
#include "BlockDevice.h"
#include "extblkdev/ExtBlkDevPlugin.h"

#define RW_IO_MAX (INT_MAX & CEPH_PAGE_MASK)

enum {
  l_blk_kernel_device_first = 1000,
  l_blk_kernel_device_discard_op,
  l_blk_kernel_discard_threads,
  // 10-bucket direct read latency histogram
  l_blk_kernel_device_read_lat_lt_1ms,
  l_blk_kernel_device_read_lat_lt_2ms,
  l_blk_kernel_device_read_lat_lt_5ms,
  l_blk_kernel_device_read_lat_lt_10ms,
  l_blk_kernel_device_read_lat_lt_20ms,
  l_blk_kernel_device_read_lat_lt_50ms,
  l_blk_kernel_device_read_lat_lt_100ms,
  l_blk_kernel_device_read_lat_lt_200ms,
  l_blk_kernel_device_read_lat_lt_500ms,
  l_blk_kernel_device_read_lat_ge_500ms,
  // 10-bucket write latency histogram
  l_blk_kernel_device_write_lat_lt_1ms,
  l_blk_kernel_device_write_lat_lt_2ms,
  l_blk_kernel_device_write_lat_lt_5ms,
  l_blk_kernel_device_write_lat_lt_10ms,
  l_blk_kernel_device_write_lat_lt_20ms,
  l_blk_kernel_device_write_lat_lt_50ms,
  l_blk_kernel_device_write_lat_lt_100ms,
  l_blk_kernel_device_write_lat_lt_200ms,
  l_blk_kernel_device_write_lat_lt_500ms,
  l_blk_kernel_device_write_lat_ge_500ms,
  // 10-bucket flush latency histogram
  l_blk_kernel_device_flush_lat_lt_1ms,
  l_blk_kernel_device_flush_lat_lt_2ms,
  l_blk_kernel_device_flush_lat_lt_5ms,
  l_blk_kernel_device_flush_lat_lt_10ms,
  l_blk_kernel_device_flush_lat_lt_20ms,
  l_blk_kernel_device_flush_lat_lt_50ms,
  l_blk_kernel_device_flush_lat_lt_100ms,
  l_blk_kernel_device_flush_lat_lt_200ms,
  l_blk_kernel_device_flush_lat_lt_500ms,
  l_blk_kernel_device_flush_lat_ge_500ms,
  // auxiliary counters
  l_blk_kernel_device_read_lat_sum_us,
  l_blk_kernel_device_write_lat_sum_us,
  l_blk_kernel_device_flush_lat_sum_us,
  l_blk_kernel_device_read_bytes,
  l_blk_kernel_device_write_bytes,
  l_blk_kernel_device_buffered_read_ops,
  l_blk_kernel_device_buffered_read_ge_500ms,
  l_blk_kernel_device_inflight,
  l_blk_kernel_device_oldest_inflight_ms,
  l_blk_kernel_device_stall_ms_total,
  l_blk_kernel_device_io_errors,
  l_blk_kernel_device_last,
};

class KernelDevice : public BlockDevice,
                     public md_config_obs_t {
protected:
  std::string path;
private:
  std::vector<int> fd_directs, fd_buffereds;
  bool enable_wrt = true;
  bool aio, dio;

  ExtBlkDevInterfaceRef ebd_impl;  // structure for retrieving compression state from extended block device

  std::string devname;  ///< kernel dev name (/sys/block/$devname), if any

  ceph::mutex debug_lock = ceph::make_mutex("KernelDevice::debug_lock");
  interval_set<uint64_t> debug_inflight;

  std::atomic<bool> io_since_flush = {false};
  enum class sort_io_t : uint8_t { AUTO, ON, OFF };
  std::atomic<sort_io_t> sort_io_mode = {sort_io_t::AUTO};  ///< bdev_sort_io
  ceph::mutex flush_mutex = ceph::make_mutex("KernelDevice::flush_mutex");

  std::unique_ptr<io_queue_t> io_queue;
  aio_callback_t discard_callback;
  void *discard_callback_priv;
  bool aio_stop;
  bool need_notify = false;
  std::unique_ptr<PerfCounters> logger;

  ceph::mutex discard_lock = ceph::make_mutex("KernelDevice::discard_lock");
  ceph::condition_variable discard_cond;
  int discard_running = 0;
  interval_set<uint64_t> discard_queued;

  InflightTracker inflight_tracker;
  uint64_t last_inflight_poll_ms = 0;

  static inline int _lat_us_to_bucket(uint64_t lat_us) {
    if (lat_us < 1000) return 0;
    if (lat_us < 2000) return 1;
    if (lat_us < 5000) return 2;
    if (lat_us < 10000) return 3;
    if (lat_us < 20000) return 4;
    if (lat_us < 50000) return 5;
    if (lat_us < 100000) return 6;
    if (lat_us < 200000) return 7;
    if (lat_us < 500000) return 8;
    return 9;
  }

  void _record_io_lat(int base_counter, uint64_t lat_us) const;
  void _update_inflight_stats(uint64_t now_ms);
  void _note_io_error(int r, bool write, uint64_t off, uint64_t len);

  struct AioCompletionThread : public Thread {
    KernelDevice *bdev;
    explicit AioCompletionThread(KernelDevice *b) : bdev(b) {}
    void *entry() override {
      bdev->_aio_thread();
      return NULL;
    }
  } aio_thread;

  struct DiscardThread : public Thread {
    KernelDevice *bdev;
    bool stop = false;
    explicit DiscardThread(KernelDevice *b) : bdev(b) {
    }
    void *entry() override {
      bdev->_discard_thread(this);
      return NULL;
    }
  };
  std::vector<DiscardThread*> discard_threads;

  std::atomic_int injecting_crash;

  virtual int _post_open() { return 0; }  // hook for child implementations
  virtual void  _pre_close() { }  // hook for child implementations

  void _aio_thread();
  void _discard_thread(DiscardThread* thr);
  bool _queue_discard(interval_set<uint64_t> &to_release);
  int _discard(uint64_t offset, uint64_t len);

  int _aio_start();
  void _aio_stop();
  void _update_sort_io(const ConfigProxy& conf);

  void _discard_update_threads(bool discard_stop = false);
  void _discard_stop();
  bool _discard_started();

  void _aio_log_start(IOContext *ioc, uint64_t offset, uint64_t length);
  void _aio_log_finish(IOContext *ioc, uint64_t offset, uint64_t length);

  int _sync_write(uint64_t off, ceph::buffer::list& bl, bool buffered, int write_hint);

  int _lock();

  int direct_read_unaligned(uint64_t off, uint64_t len, char *buf);

  // stalled aio debugging
  aio_list_t debug_queue;
  ceph::mutex debug_queue_lock = ceph::make_mutex("KernelDevice::debug_queue_lock");
  aio_t *debug_oldest = nullptr;
  utime_t debug_stall_since;
  void debug_aio_link(aio_t& aio);
  void debug_aio_unlink(aio_t& aio);

  int choose_fd(bool buffered, int write_hint) const;

  ceph::unique_leakable_ptr<buffer::raw> create_custom_aligned(size_t len, IOContext* ioc) const;

public:
  KernelDevice(CephContext* cct, aio_callback_t cb, void *cbpriv, aio_callback_t d_cb,
    void *d_cbpriv, const char* dev_name = "");
  ~KernelDevice();

  void aio_submit(IOContext *ioc) override;
  void discard_drain() override;
  void swap_discard_queued(interval_set<uint64_t>& other) override;
  int collect_metadata(const std::string& prefix, std::map<std::string,std::string> *pm) const override;
  int get_devname(std::string *s) const override {
    if (devname.empty()) {
      return -ENOENT;
    }
    *s = devname;
    return 0;
  }
  int get_devices(std::set<std::string> *ls) const override;
  int refresh_size() override;

  int get_ebd_state(ExtBlkDevState &state) const override;
  int detect_ebd(std::string& id) override;

  int read(uint64_t off, uint64_t len, ceph::buffer::list *pbl,
	   IOContext *ioc,
	   bool buffered) override;
  int aio_read(uint64_t off, uint64_t len, ceph::buffer::list *pbl,
	       IOContext *ioc) override;
  int read_random(uint64_t off, uint64_t len, char *buf, bool buffered) override;

  int write(uint64_t off, ceph::buffer::list& bl, bool buffered, int write_hint = WRITE_LIFE_NOT_SET) override;
  int aio_write(uint64_t off, ceph::buffer::list& bl,
		IOContext *ioc,
		bool buffered,
		int write_hint = WRITE_LIFE_NOT_SET) override;
  int flush() override;

  bool try_discard(interval_set<uint64_t> &to_release,
                   bool async = true,
                   bool force = false) override;

  void collect_alerts(osd_alert_list_t& alerts, const std::string& device_name) override;

  // for managing buffered readers/writers
  int invalidate_cache(uint64_t off, uint64_t len) override;
  int open(const std::string& path) override;
  void close() override;

  // config observer bits
  std::vector<std::string> get_tracked_keys() const noexcept override;
  void handle_conf_change(const ConfigProxy& conf,
                          const std::set <std::string> &changed) override;
};

#endif
